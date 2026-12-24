//! [`Speak`]: text to speech, stoppable at once.

use std::collections::{HashMap, VecDeque};
use std::future::pending;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tokio::sync::mpsc::{self, error::SendError, OwnedPermit};
use tokio::sync::Notify;

use super::wav::write_wav;
use super::{AudioSink, SpokenStream, SpokenText};
use crate::audio::{Audio, AudioChunk, AudioFormat, Busy, Resampler};
use crate::provider::{SentenceChunker, StreamingTts, StreamingTtsConfig, TtsEvent, TtsInput, TtsSession};

/// How often a waiting [`SpeakHandle::say`] re-checks the sink. A stop
/// wakes it at once; this bounds how late it sees the sink go idle.
const POLL: Duration = Duration::from_millis(10);

/// How a [`Speak`] says things.
#[derive(Clone, Debug, Default)]
pub struct SpeakOptions {
    /// How a reply is cleaned for speech, and its caps. [`SpeakHandle::say`]
    /// cleans the same way without the caps.
    pub text: SpokenText,
    /// Write each finished utterance here as a WAV file, as the sink got
    /// it, for inspecting speech that is not heard.
    pub last_utterance_wav: Option<PathBuf>,
    /// Extra TTS session settings (language, accent, expressiveness, phoneme
    /// hints, voice cloning reference audio). A non-empty `voice` passed to
    /// [`Speak::open`] overrides `tts.voice`.
    pub tts: StreamingTtsConfig,
}

/// How one [`SpeakHandle::say`] went.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spoken {
    /// Sentences the text was cut into.
    pub sentences: usize,
    /// From the call to its first audio reaching the sink.
    pub first_audio: Option<Duration>,
    /// Sentences that failed to synthesize, with why; the others played.
    pub failed: Vec<String>,
    /// Ended early: by [`SpeakHandle::stop`], by its own [`SayStop::stop`]
    /// ([`Saying::stop`]), or by the [`Speak`] closing.
    pub stopped: bool,
}

/// When the first audio of the speech a [`SpeakHandle::on_first_audio`]
/// watches came: given to its callback once each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstAudio {
    /// The TTS gave it, and it was queued on the sink.
    Synthesized(Instant),
    /// It started playing ([`AudioSink::play_marked`]).
    Playable(Instant),
}

/// A [`SpeakHandle::on_first_audio`] callback, shared by the utterances
/// queued while it was set.
struct Watch {
    on_first_audio: Box<dyn Fn(FirstAudio) + Send + Sync>,
    /// Some utterance it watches got audio: it is told no more.
    fired: AtomicBool,
}

impl Watch {
    /// Whether this is the first audio it hears of.
    fn first(&self) -> bool {
        !self.fired.swap(true, Ordering::Relaxed)
    }
}

/// One flushed sentence waiting for its answer.
struct Utterance {
    id: u64,
    text: String,
    /// The [`SpeakHandle::say`] it belongs to.
    say: Option<u64>,
    /// Handed to the session (or queued for it).
    sent: bool,
    /// Its first audio reached the sink.
    heard: bool,
    /// The first-audio watch set when it was queued.
    watch: Option<Arc<Watch>>,
    /// Its say was stopped while it was with the session: the session
    /// answers it as usual, and its audio is dropped.
    muted: bool,
}

/// What a waiting [`SpeakHandle::say`] reads.
struct SayRecord {
    started: Instant,
    /// Its utterances not yet answered.
    remaining: usize,
    failed: Vec<String>,
    first_audio: Option<Duration>,
    /// Stopped on its own ([`SayStop::stop`]).
    stopped: bool,
}

struct State {
    /// Bumped by every stop.
    epoch: u64,
    /// The [`Speak`] is gone: nothing more is spoken.
    closed: bool,
    next_id: u64,
    /// Oldest first, in the order the session answers them.
    utterances: VecDeque<Utterance>,
    /// Cancels sent and not yet answered: events before the answer are
    /// the stopped speech's.
    cancels: usize,
    /// The reply being spoken through `text`/`flush`.
    reply: Option<SpokenStream>,
    chunker: SentenceChunker,
    says: HashMap<u64, SayRecord>,
    /// The say whose audio was the last written to the sink, if it was a
    /// say's and the sink has not been cleared since: its audio may still
    /// be playing after its sentences are answered, with nothing behind it.
    tail: Option<u64>,
    /// Given to every utterance queued while it is set.
    watch: Option<Arc<Watch>>,
    /// The latest TTS session config, preserved across [`Speak::rebind`].
    tts_cfg: StreamingTtsConfig,
}

/// What the handles ask of the pump, in order.
enum Cmd {
    Sentence { id: u64, text: String },
    Cancel,
    Rebind { tts: Arc<dyn StreamingTts>, cfg: StreamingTtsConfig, session: Option<TtsSession> },
}

struct Shared {
    state: Mutex<State>,
    sink: Arc<dyn AudioSink>,
    /// Woken on every answer and every stop.
    changed: Notify,
    cmds: mpsc::UnboundedSender<Cmd>,
    reply_text: SpokenText,
    say_text: SpokenText,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        // Poisoning only means a panic mid-update; the state is still sound.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queue each sentence as its own utterance.
    fn enqueue(&self, st: &mut State, sentences: Vec<String>, say: Option<u64>) {
        if sentences.is_empty() {
            return;
        }
        for text in sentences {
            let id = st.next_id;
            st.next_id += 1;
            let watch = st.watch.clone();
            st.utterances.push_back(Utterance { id, text: text.clone(), say, sent: false, heard: false, watch, muted: false });
            // The pump only ends with the `Speak`, which closes the state first.
            let _ = self.cmds.send(Cmd::Sentence { id, text });
        }
        self.sink.more_coming(true);
    }

    /// Forget everything queued and silence the sink, under the lock.
    fn silence(&self, st: &mut State) {
        st.epoch += 1;
        st.utterances.clear();
        st.reply = None;
        st.chunker.clear();
        st.tail = None;
        self.sink.clear();
        self.sink.more_coming(false);
    }

    fn stop(&self) {
        let mut st = self.state();
        self.silence(&mut st);
        if !st.closed {
            st.cancels += 1;
            let _ = self.cmds.send(Cmd::Cancel);
        }
        drop(st);
        self.changed.notify_waiters();
    }

    /// Stop one say's speech, and only it: its sentences are dropped and
    /// its waiter ends; the epoch stays. Under the lock, as [`Shared::stop`].
    ///
    /// - The say is the oldest utterance and with the session (being
    ///   synthesized, or playing): the sink is cleared if it has its audio,
    ///   the session's work is cancelled, and every other sentence still
    ///   owed is sent again, in order. None of those has audio yet, so none
    ///   is heard twice.
    /// - Otherwise speech before it is still playing: its sentences not yet
    ///   sent are forgotten, and those with the session are muted, answered
    ///   by the session as usual but never played, so nothing before it is
    ///   cut off.
    /// - Its sentences are all answered and the sink still plays: when its
    ///   audio is the last the sink was given, the sink is cleared. When
    ///   later speech's audio is behind it, the sink is left alone: the sink
    ///   does not say how far it has played, so clearing could cut off or
    ///   repeat speech already heard; only its waiter ends.
    fn stop_say(&self, id: u64) {
        let mut guard = self.state();
        let st = &mut *guard;
        let ours = |u: &Utterance| u.say == Some(id);
        let queued = st.utterances.iter().any(ours);
        // Its audio was the last written: clearing the sink cuts only it,
        // and earlier audio still buffered.
        let last = st.tail == Some(id);
        let playing = !self.sink.is_idle();
        let answered = st.says.get(&id).is_some_and(|r| r.remaining == 0 && r.first_audio.is_some());
        if st.closed || !(queued || (playing && (last || answered))) {
            return; // over
        }
        if let Some(record) = st.says.get_mut(&id) {
            record.stopped = true;
        }
        if last {
            st.tail = None;
            self.sink.clear();
        }
        if queued {
            match st.utterances.front() {
                Some(front) if ours(front) && front.sent => {
                    // The cancel ends what is muted too: it is not sent again.
                    st.utterances.retain(|u| !ours(u) && !u.muted);
                    st.cancels += 1;
                    let _ = self.cmds.send(Cmd::Cancel);
                    for u in st.utterances.iter_mut() {
                        u.sent = false;
                        let _ = self.cmds.send(Cmd::Sentence { id: u.id, text: u.text.clone() });
                    }
                }
                _ => {
                    st.utterances.retain(|u| !ours(u) || u.sent);
                    for u in st.utterances.iter_mut().filter(|u| ours(u)) {
                        u.muted = true;
                    }
                }
            }
            if st.utterances.iter().all(|u| u.muted) {
                self.sink.more_coming(false);
            }
        }
        drop(guard);
        self.changed.notify_waiters();
    }

    fn close(&self) {
        let mut st = self.state();
        st.closed = true;
        self.silence(&mut st);
        drop(st);
        self.changed.notify_waiters();
    }
}

/// Speaks text through one [`StreamingTts`] session kept open into an
/// [`AudioSink`]. Dropping it closes the session, silences the sink and
/// ends every waiting [`SpeakHandle::say`].
///
/// **Text in.** [`SpeakHandle::text`] takes a reply delta by delta. It is
/// cleaned for speech by one [`SpokenStream`] per reply (so the reply's
/// caps count across its flushes), cut into sentences by a
/// [`SentenceChunker`], and each sentence is sent to the session as its own
/// flushed utterance as soon as the whitespace after its end arrives, with
/// no wait for the next delta: the first plays while the next is
/// synthesized, and a sentence that fails is reported while the others
/// still play.
/// [`SpeakHandle::flush`] sends the rest now (before a tool call);
/// [`SpeakHandle::end_reply`] does too and ends the reply.
/// [`SpeakHandle::say`] speaks a whole text and resolves once it is heard;
/// [`SpeakHandle::queue`] queues one and returns at once.
/// [`SpeakHandle::on_first_audio`] tells the host when the speech it
/// watches first has audio, and when that audio plays.
///
/// **Audio out.** The pump reads the session's events, resamples the audio
/// to the sink's rate with a [`Resampler`] and queues it on the
/// [`AudioSink`]. With [`SpeakOptions::last_utterance_wav`] each finished
/// utterance is also written there, as the sink got it.
///
/// **Stop.** [`SpeakHandle::stop`] never blocks: under the lock the pump
/// holds while it queues a chunk, it bumps the epoch, forgets every
/// utterance and clears the sink, so no chunk of what was stopped reaches
/// the sink after `stop()` returns. It then sends the session a `Cancel`;
/// everything the session sends before it answers `Cancelled` belongs to
/// the stopped speech and is dropped. The session stays open.
///
/// **The session.** It is opened by [`Speak::open`] and kept for every
/// utterance. When it closes it is reopened at the next sentence; the
/// utterances it owed are reported failed. [`Speak::rebind`] opens a session
/// with another provider or voice, which takes over once the old one is
/// quiet: never mid-utterance.
pub struct Speak {
    shared: Arc<Shared>,
    pump: tokio::task::JoinHandle<()>,
}

impl Speak {
    /// Open a session on `tts` in `voice` (empty: keep `opts.tts.voice`, or
    /// the provider's default when both are empty) and start playing into
    /// `sink`. Fails when the session does not open.
    pub async fn open(
        tts: Arc<dyn StreamingTts>,
        voice: impl Into<String>,
        sink: Arc<dyn AudioSink>,
        opts: SpeakOptions,
    ) -> anyhow::Result<Self> {
        let voice = voice.into();
        let mut cfg = opts.tts;
        if !voice.is_empty() {
            cfg.voice = voice;
        }
        let session = tts.open(cfg.clone()).await?;
        let (cmds, cmds_rx) = mpsc::unbounded_channel();
        let say_text = SpokenText { max_sentences: None, max_chars: None, ..opts.text.clone() };
        let state = State {
            epoch: 0,
            closed: false,
            next_id: 0,
            utterances: VecDeque::new(),
            cancels: 0,
            reply: None,
            chunker: SentenceChunker::new(),
            says: HashMap::new(),
            tail: None,
            watch: None,
            tts_cfg: cfg.clone(),
        };
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
            sink,
            changed: Notify::new(),
            cmds,
            reply_text: opts.text,
            say_text,
        });
        let mut pump = Pump {
            shared: Arc::clone(&shared),
            cmds: cmds_rx,
            tts,
            cfg,
            session: None,
            next: None,
            outbox: VecDeque::new(),
            wav_path: opts.last_utterance_wav,
            wav: Vec::new(),
        };
        pump.session = Some(pump.session(session));
        let pump = tokio::spawn(pump.run());
        Ok(Self { shared, pump })
    }

    /// A handle that speaks and stops; cheap to clone.
    pub fn handle(&self) -> SpeakHandle {
        SpeakHandle { shared: Arc::clone(&self.shared) }
    }

    /// Speak with `tts` in `voice` from now on, preserving the other
    /// [`StreamingTtsConfig`] settings. The new session opens now and takes
    /// over once the current one is quiet, so nothing is cut off. An error
    /// means it did not open: the next sentence spoken while quiet opens it
    /// again, with the new provider and voice.
    pub async fn rebind(&self, tts: Arc<dyn StreamingTts>, voice: impl Into<String>) -> anyhow::Result<()> {
        let mut cfg = self.shared.state().tts_cfg.clone();
        cfg.voice = voice.into();
        self.rebind_config(tts, cfg).await
    }

    /// Speak with `tts` and a full [`StreamingTtsConfig`] from now on
    /// (updating voice, language, accent, expressiveness, phoneme hints, or
    /// reference audio). The new session opens now and takes over once the
    /// current one is quiet, so nothing is cut off.
    pub async fn rebind_config(&self, tts: Arc<dyn StreamingTts>, cfg: StreamingTtsConfig) -> anyhow::Result<()> {
        self.shared.state().tts_cfg = cfg.clone();
        let (session, result) = match tts.open(cfg.clone()).await {
            Ok(session) => (Some(session), Ok(())),
            Err(e) => (None, Err(e)),
        };
        let _ = self.shared.cmds.send(Cmd::Rebind { tts, cfg, session });
        result
    }
}

impl Drop for Speak {
    fn drop(&mut self) {
        self.shared.close();
        self.pump.abort();
    }
}

/// Speaks on a [`Speak`]; cheap to clone. Once the `Speak` is dropped,
/// text is ignored and [`SpeakHandle::say`] returns stopped.
#[derive(Clone)]
pub struct SpeakHandle {
    shared: Arc<Shared>,
}

impl SpeakHandle {
    /// More of the reply's text: cleaned, and each sentence spoken as soon
    /// as it is complete, which is once the whitespace after its end has
    /// arrived: `"Hi Chris, good to hear you! "` goes to the TTS now.
    pub async fn text(&self, delta: &str) {
        let mut guard = self.shared.state();
        let st = &mut *guard;
        if st.closed {
            return;
        }
        let reply = st.reply.get_or_insert_with(|| self.shared.reply_text.stream());
        let sentences = reply_sentences(reply, &mut st.chunker, delta);
        self.shared.enqueue(st, sentences, None);
    }

    /// Speak the rest of the text now: a tool call follows, or the text
    /// paused. The reply goes on: its caps keep counting.
    pub async fn flush(&self) {
        self.finish(false);
    }

    /// The reply is complete: speak the rest of it now. The next
    /// [`SpeakHandle::text`] starts a new reply.
    pub async fn end_reply(&self) {
        self.finish(true);
    }

    fn finish(&self, end: bool) {
        let mut guard = self.shared.state();
        let st = &mut *guard;
        if st.closed {
            return;
        }
        let said = st.reply.as_mut().map(SpokenStream::finish).unwrap_or_default();
        let mut sentences = st.chunker.push(&said);
        sentences.extend(st.chunker.finish());
        if end {
            st.reply = None;
        }
        self.shared.enqueue(st, sentences, None);
    }

    /// Speak `text` whole, after what is queued, cleaned like a reply but
    /// without its caps. Resolves once it has been heard (its sentences are
    /// answered and the sink is idle) or stopped. [`SpeakHandle::saying`]
    /// is the same with a stop of its own.
    pub async fn say(&self, text: &str) -> Spoken {
        self.saying(text).finished().await
    }

    /// Queue `text` as [`SpeakHandle::say`] does, now, and return the say
    /// in flight: [`Saying::finished`] waits for it as `say` does, and
    /// [`Saying::stop`] (or a [`SayStop`] from [`Saying::stopper`]) stops
    /// this text alone. The epoch stays, the reply in progress and other
    /// speech queued before or after it still play, so a speaker watching
    /// the epoch is not told it was cut off.
    pub fn saying(&self, text: &str) -> Saying {
        let sentences = self.say_sentences(text);
        let mut saying = Saying {
            shared: Arc::clone(&self.shared),
            id: None,
            epoch: 0,
            spoken: Spoken { sentences: sentences.len(), ..Spoken::default() },
        };
        if sentences.is_empty() {
            return saying;
        }
        let mut st = self.shared.state();
        if st.closed {
            saying.spoken.stopped = true;
            return saying;
        }
        let id = st.next_id;
        st.next_id += 1;
        let record = SayRecord {
            started: Instant::now(),
            remaining: sentences.len(),
            failed: Vec::new(),
            first_audio: None,
            stopped: false,
        };
        st.says.insert(id, record);
        self.shared.enqueue(&mut st, sentences, Some(id));
        saying.id = Some(id);
        saying.epoch = st.epoch;
        saying
    }

    /// Queue `text` whole, after what is queued, cleaned as
    /// [`SpeakHandle::say`] cleans it, and return at once: its sentences
    /// play in order after everything queued before this call, and before
    /// anything queued after it. Returns how many sentences were queued.
    /// The rest of a reply that is not yet a whole sentence stays where it
    /// is, as it does for `say`: it follows once it is complete.
    pub fn queue(&self, text: &str) -> usize {
        let sentences = self.say_sentences(text);
        let n = sentences.len();
        let mut st = self.shared.state();
        if st.closed {
            return 0;
        }
        self.shared.enqueue(&mut st, sentences, None);
        n
    }

    /// `text` cleaned for [`SpeakHandle::say`] and cut into sentences.
    fn say_sentences(&self, text: &str) -> Vec<String> {
        let cleaned = self.shared.say_text.clean(text);
        let mut chunker = SentenceChunker::new();
        let mut sentences = chunker.push(&cleaned);
        sentences.extend(chunker.finish());
        sentences
    }

    /// Watch the speech queued from now on, by any handle (reply text,
    /// [`SpeakHandle::say`], [`SpeakHandle::queue`]): `f` is called with
    /// [`FirstAudio::Synthesized`] when the first of it to have audio gets
    /// its first chunk, and with [`FirstAudio::Playable`] when that chunk
    /// starts playing; then never again. A host sets it as a turn starts to
    /// time the turn's speech, and clears it
    /// ([`SpeakHandle::clear_first_audio`]) as the turn ends.
    ///
    /// Replaces the watch set before; speech already queued keeps the
    /// one set when it was queued. `f` is dropped once it is cleared or
    /// replaced and the speech it watches is answered, stopped or played.
    /// It is called from the pump or the sink, sometimes under their
    /// locks: it must return at once and must not call into this `Speak`.
    pub fn on_first_audio(&self, f: impl Fn(FirstAudio) + Send + Sync + 'static) {
        let watch = Watch { on_first_audio: Box::new(f), fired: AtomicBool::new(false) };
        self.shared.state().watch = Some(Arc::new(watch));
    }

    /// Speech queued from now on is not watched; speech already queued
    /// keeps its watch.
    pub fn clear_first_audio(&self) {
        self.shared.state().watch = None;
    }

    /// Silence now: clear the sink, cancel the synthesis in flight, drop
    /// everything queued, the reply in progress included, and end every
    /// waiting [`SpeakHandle::say`]. Never blocks; idempotent.
    pub fn stop(&self) {
        self.shared.stop();
    }

    /// Bumped by every [`SpeakHandle::stop`]: a change tells a speaker it
    /// was cut off.
    pub fn epoch(&self) -> u64 {
        self.shared.state().epoch
    }

    /// Busy from the first audio queued until the sink is idle, and while
    /// an utterance that started playing still has audio to come: what an
    /// echo gate must not hear.
    pub fn speaking(&self) -> Arc<dyn Busy> {
        Arc::new(Speaking(Arc::clone(&self.shared)))
    }
}

/// One [`SpeakHandle::saying`] in flight. Dropping it stops waiting, not
/// the speech: that goes on unless stopped.
pub struct Saying {
    shared: Arc<Shared>,
    /// `None`: nothing was queued (no sentences, or the [`Speak`] closed).
    id: Option<u64>,
    /// The epoch when it was queued: a change is a [`SpeakHandle::stop`].
    epoch: u64,
    /// What is known so far.
    spoken: Spoken,
}

impl Saying {
    /// A stop for this say alone, for whoever must stop it while another
    /// task waits on [`Saying::finished`]; cheap to clone.
    pub fn stopper(&self) -> SayStop {
        SayStop { shared: Arc::clone(&self.shared), id: self.id }
    }

    /// Stop this say alone; see [`SayStop::stop`].
    pub fn stop(&self) {
        self.stopper().stop();
    }

    /// Resolves once the say has been heard (its sentences are answered and
    /// the sink is idle) or stopped, with how it went.
    pub async fn finished(mut self) -> Spoken {
        let Some(id) = self.id else { return std::mem::take(&mut self.spoken) };
        loop {
            let woken = self.shared.changed.notified();
            tokio::pin!(woken);
            woken.as_mut().enable();
            {
                let st = self.shared.state();
                let record = &st.says[&id];
                let stopped = st.epoch != self.epoch || record.stopped;
                if stopped || (record.remaining == 0 && self.shared.sink.is_idle()) {
                    self.spoken.failed = record.failed.clone();
                    self.spoken.first_audio = record.first_audio;
                    self.spoken.stopped = stopped;
                    tracing::debug!(spoken = ?self.spoken, "spoken");
                    drop(st);
                    return std::mem::take(&mut self.spoken);
                }
            }
            tokio::select! {
                _ = woken => {}
                _ = tokio::time::sleep(POLL) => {}
            }
        }
    }
}

impl Drop for Saying {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            self.shared.state().says.remove(&id);
        }
    }
}

/// Stops one [`Saying`] and nothing else; cheap to clone.
#[derive(Clone)]
pub struct SayStop {
    shared: Arc<Shared>,
    id: Option<u64>,
}

impl SayStop {
    /// Silence this say now, and only it: none of its sentences plays after
    /// this returns, and its [`Saying::finished`] resolves stopped. The
    /// epoch stays, and other speech still plays: speech queued before it
    /// is not cut off, what was queued after it follows, and the reply in
    /// progress goes on. Never blocks; idempotent, and a no-op once the say
    /// is over.
    ///
    /// When the say is what is being synthesized or played, the sink is
    /// cleared and the synthesis cancelled, as [`SpeakHandle::stop`] does;
    /// earlier audio still buffered in the sink goes with it. That holds
    /// once its sentences are synthesized and their audio still plays, as
    /// long as nothing later has reached the sink. When later speech's
    /// audio is already behind it, the sink is left alone and its audio
    /// may play out: the sink does not say how far it has played, and
    /// clearing it could cut off or repeat speech already heard.
    pub fn stop(&self) {
        if let Some(id) = self.id {
            self.shared.stop_say(id);
        }
    }
}

struct Speaking(Arc<Shared>);

impl Busy for Speaking {
    fn is_busy(&self) -> bool {
        let st = self.0.state();
        !self.0.sink.is_idle() || st.utterances.front().is_some_and(|u| u.heard)
    }
}

/// An open session, and the resampler from its rate to the sink's.
struct Session {
    format: AudioFormat,
    /// The rate the sink gets.
    rate: u32,
    tx: mpsc::Sender<TtsInput>,
    rx: mpsc::Receiver<TtsEvent>,
    resampler: Resampler,
}

/// What woke the pump.
enum Step {
    Cmd(Option<Cmd>),
    Event(Option<TtsEvent>),
    Send(Result<OwnedPermit<TtsInput>, SendError<()>>),
}

/// Owns the session: sends it what the handles queue, and plays what it
/// answers.
struct Pump {
    shared: Arc<Shared>,
    cmds: mpsc::UnboundedReceiver<Cmd>,
    tts: Arc<dyn StreamingTts>,
    cfg: StreamingTtsConfig,
    session: Option<Session>,
    /// A session for another binding, waiting for quiet.
    next: Option<(Arc<dyn StreamingTts>, StreamingTtsConfig, Option<TtsSession>)>,
    /// Inputs for the session, with the utterance a text belongs to.
    outbox: VecDeque<(Option<u64>, TtsInput)>,
    wav_path: Option<PathBuf>,
    /// The utterance so far, for `wav_path`.
    wav: Vec<f32>,
}

impl Pump {
    async fn run(mut self) {
        loop {
            let tx = self.session.as_ref().filter(|_| !self.outbox.is_empty()).map(|s| s.tx.clone());
            let rx = self.session.as_mut().map(|s| &mut s.rx);
            let step = tokio::select! {
                biased;
                cmd = self.cmds.recv() => Step::Cmd(cmd),
                ev = recv(rx) => Step::Event(ev),
                permit = reserve(tx) => Step::Send(permit),
            };
            match step {
                Step::Cmd(None) => return,
                Step::Cmd(Some(cmd)) => self.command(cmd).await,
                Step::Event(ev) => self.event(ev),
                Step::Send(Ok(permit)) => {
                    if let Some((_, input)) = self.outbox.pop_front() {
                        permit.send(input);
                    }
                }
                Step::Send(Err(_)) => self.closed(),
            }
        }
    }

    fn session(&self, (format, tx, rx): TtsSession) -> Session {
        let rate = self.shared.sink.rate().unwrap_or(format.sample_rate);
        Session { format, rate, tx, rx, resampler: Resampler::new(format.sample_rate, rate) }
    }

    async fn command(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::Sentence { id, text } => {
                {
                    let mut st = self.shared.state();
                    let Some(u) = st.utterances.iter_mut().find(|u| u.id == id) else {
                        return; // stopped before it was sent
                    };
                    u.sent = true;
                }
                self.take_over_if_quiet(Some(id));
                if self.session.is_none() {
                    match self.tts.open(self.cfg.clone()).await {
                        Ok(session) => {
                            tracing::debug!("tts session reopened");
                            self.session = Some(self.session(session));
                        }
                        Err(e) => {
                            tracing::warn!("tts session did not open: {e:#}");
                            self.fail(|u| u.id == id, &format!("the TTS session did not open: {e:#}"));
                            return;
                        }
                    }
                }
                self.outbox.push_back((Some(id), TtsInput::Text(text)));
                self.outbox.push_back((None, TtsInput::Flush));
            }
            Cmd::Cancel => {
                // What was queued before the stop is dropped; earlier
                // cancels still go, each answered by its own `Cancelled`.
                self.outbox.retain(|(_, input)| *input == TtsInput::Cancel);
                if self.session.is_some() {
                    self.outbox.push_back((None, TtsInput::Cancel));
                } else {
                    let mut st = self.shared.state();
                    st.cancels = st.cancels.saturating_sub(1);
                }
                self.take_over_if_quiet(None);
            }
            Cmd::Rebind { tts, cfg, session } => {
                self.next = Some((tts, cfg, session));
                self.take_over_if_quiet(None);
            }
        }
    }

    /// Switch to the rebound session once nothing sent to the current one
    /// is unanswered or playing. `starting` is an utterance about to be
    /// sent, which goes to whichever session is current after this.
    fn take_over_if_quiet(&mut self, starting: Option<u64>) {
        if self.next.is_none() {
            return;
        }
        {
            let mut st = self.shared.state();
            let busy = st.utterances.iter().any(|u| u.sent && Some(u.id) != starting);
            if busy || !self.shared.sink.is_idle() {
                return;
            }
            // The old session's stale events will never be read.
            st.cancels = 0;
        }
        let Some((tts, cfg, session)) = self.next.take() else { return };
        tracing::debug!(voice = %cfg.voice, "tts session rebound");
        self.tts = tts;
        self.cfg = cfg;
        self.outbox.clear();
        self.wav.clear();
        self.session = session.map(|s| self.session(s));
    }

    fn event(&mut self, ev: Option<TtsEvent>) {
        let Some(ev) = ev else {
            return self.closed();
        };
        match ev {
            TtsEvent::Cancelled => {
                let mut st = self.shared.state();
                st.cancels = st.cancels.saturating_sub(1);
                drop(st);
                if let Some(s) = self.session.as_mut() {
                    s.resampler.reset();
                }
                self.wav.clear();
            }
            TtsEvent::Audio(chunk) => {
                if self.shared.state().cancels > 0 {
                    return; // the stopped speech's
                }
                let Some(s) = self.session.as_mut() else { return };
                let samples = s.resampler.process(&decode(s.format, chunk));
                let rate = s.rate;
                let shared = Arc::clone(&self.shared);
                let mut st = shared.state();
                if st.cancels == 0 {
                    self.queue(&mut st, samples, rate);
                }
            }
            TtsEvent::UtteranceDone => self.answer(None),
            TtsEvent::Error(e) => self.answer(Some(e)),
        }
    }

    /// The oldest utterance is answered: its tail plays, and its say hears.
    fn answer(&mut self, error: Option<String>) {
        if self.shared.state().cancels > 0 {
            return;
        }
        let Some(s) = self.session.as_mut() else { return };
        let tail = s.resampler.flush();
        let rate = s.rate;
        let shared = Arc::clone(&self.shared);
        let mut guard = shared.state();
        if guard.cancels > 0 {
            return;
        }
        self.queue(&mut guard, tail, rate);
        let st = &mut *guard;
        let mut muted = false;
        if let Some(u) = st.utterances.pop_front() {
            muted = u.muted;
            if let Some(e) = &error {
                tracing::warn!(sentence = %u.text, "tts: {e}");
            }
            if let Some(record) = u.say.and_then(|id| st.says.get_mut(&id)) {
                record.remaining = record.remaining.saturating_sub(1);
                if let Some(e) = &error {
                    record.failed.push(failure(&u.text, e));
                }
            }
        }
        if st.utterances.iter().all(|u| u.muted) {
            shared.sink.more_coming(false);
        }
        drop(guard);
        shared.changed.notify_waiters();
        let wav = std::mem::take(&mut self.wav);
        if let (None, false, Some(path)) = (&error, muted, &self.wav_path) {
            write_wav(path.clone(), wav, rate);
        }
    }

    /// Queue `samples` on the sink, under the lock `stop` takes.
    fn queue(&mut self, st: &mut State, samples: Vec<f32>, rate: u32) {
        if samples.is_empty() || st.utterances.front().is_some_and(|u| u.muted) {
            return;
        }
        let mut watch = None;
        if let Some(u) = st.utterances.front_mut().filter(|u| !u.heard) {
            u.heard = true;
            if let Some(record) = u.say.and_then(|id| st.says.get_mut(&id)) {
                record.first_audio.get_or_insert_with(|| record.started.elapsed());
            }
            watch = u.watch.take().filter(|w| w.first());
        }
        st.tail = st.utterances.front().and_then(|u| u.say);
        if self.wav_path.is_some() {
            self.wav.extend_from_slice(&samples);
        }
        match watch {
            Some(w) => {
                (w.on_first_audio)(FirstAudio::Synthesized(Instant::now()));
                let playing = Box::new(move || (w.on_first_audio)(FirstAudio::Playable(Instant::now())));
                self.shared.sink.play_marked(samples, rate, playing);
            }
            None => self.shared.sink.play(samples, rate),
        }
    }

    /// The session closed: what it owed failed; the next sentence opens a
    /// new one.
    fn closed(&mut self) {
        tracing::warn!("tts session closed");
        self.session = None;
        self.outbox.clear();
        self.wav.clear();
        self.shared.state().cancels = 0;
        self.fail(|u| u.sent, "the TTS session closed");
    }

    /// Answer the utterances `which` picks with `why`.
    fn fail(&self, which: impl Fn(&Utterance) -> bool, why: &str) {
        let mut guard = self.shared.state();
        let st = &mut *guard;
        let mut kept = VecDeque::with_capacity(st.utterances.len());
        for u in st.utterances.drain(..) {
            if !which(&u) {
                kept.push_back(u);
                continue;
            }
            if let Some(record) = u.say.and_then(|id| st.says.get_mut(&id)) {
                record.remaining = record.remaining.saturating_sub(1);
                record.failed.push(failure(&u.text, why));
            }
        }
        st.utterances = kept;
        if st.utterances.is_empty() {
            self.shared.sink.more_coming(false);
        }
        drop(guard);
        self.shared.changed.notify_waiters();
    }
}

/// A reply delta's sentences that are complete: cleaned by `reply`, cut by
/// `chunker`. A sentence end the cleaner gives last is followed by
/// whitespace in the text, so its sentence is cut now rather than when the
/// next delta brings that whitespace: a model that pauses after a sentence
/// is not kept waiting for it.
pub(super) fn reply_sentences(reply: &mut SpokenStream, chunker: &mut SentenceChunker, delta: &str) -> Vec<String> {
    let said = reply.push(delta);
    let mut sentences = chunker.push(&said);
    sentences.extend(chunker.whitespace_follows());
    sentences
}

async fn recv(rx: Option<&mut mpsc::Receiver<TtsEvent>>) -> Option<TtsEvent> {
    match rx {
        Some(rx) => rx.recv().await,
        None => pending().await,
    }
}

async fn reserve(tx: Option<mpsc::Sender<TtsInput>>) -> Result<OwnedPermit<TtsInput>, SendError<()>> {
    match tx {
        Some(tx) => tx.reserve_owned().await,
        None => pending().await,
    }
}

/// A chunk's samples as mono f32 at the session's rate.
fn decode(format: AudioFormat, chunk: AudioChunk) -> Vec<f32> {
    let samples = Audio { format, data: chunk.data }.to_f32_samples();
    match format.channels {
        0 | 1 => samples,
        c => samples.chunks(c as usize).map(|f| f.iter().sum::<f32>() / f.len() as f32).collect(),
    }
}

fn failure(sentence: &str, why: &str) -> String {
    format!("{sentence:?}: {why}")
}
