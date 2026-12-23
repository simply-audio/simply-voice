//! [`ScriptedStt`]: a streaming speech-to-text provider for tests.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use tokio::sync::mpsc;

use crate::audio::{pcm16_samples, rms, samples_in, FRAME};
use crate::provider::{SttCaps, SttEvent, SttInput, SttSession, StreamingStt, StreamingSttConfig, TurnEnd};

/// A step louder than this RMS is a word.
const WORD_LEVEL: f32 = 0.05;
/// How many inputs and events a scripted session buffers.
const CHANNEL: usize = 256;

/// What a [`ScriptedStt`] session was sent, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SttGot {
    Audio(Vec<i16>),
    EndOfTurn,
    Flush,
    /// The caller dropped its input sender.
    Closed,
}

/// The test's end of a hand-driven session ([`ScriptedStt::manual`]): what
/// the caller sent arrives on `inputs`, and the test sends the provider's
/// events on `events`. Dropping `events` closes the session from the
/// provider's side.
pub struct ScriptedSession {
    pub inputs: mpsc::UnboundedReceiver<SttInput>,
    pub events: mpsc::Sender<SttEvent>,
}

#[derive(Clone, Copy, Debug)]
enum Script {
    /// Loud steps are words; the provider ends turns.
    Words { delay: usize, eot: usize },
    /// Loud steps are words, sent on `EndOfTurn`.
    Batch,
    /// The test drives each session.
    Manual,
}

/// A scripted [`StreamingStt`]. Audio is read in [`FRAME`] steps at the
/// session's rate; a step louder than 0.05 RMS is one word, `w1`, `w2`, …
/// counted per session. Every mode counts opens and records what each
/// session was sent ([`ScriptedStt::got`]).
///
/// - [`ScriptedStt::words`] ends turns itself, like Kyutai: a word comes out
///   `delay` steps after it was heard (the ASR delay), the first one opening
///   a turn with `SpeechStarted`; once `eot` quiet steps in a row have
///   passed and no word is still due, the turn ends with
///   `TurnEnded { Silence }`. `EndOfTurn` is recorded and ignored.
///   Closing the input sends every word still due and ends an open turn
///   with `TurnEnded { Closed }`. [`ScriptedStt::eager`] adds Voxtral's
///   `EagerEnd` (the first quiet step after a word) and `Resumed` (a word
///   after it). It never sends a word after its own end of turn; drive a
///   [`ScriptedStt::manual`] session to model Kyutai's trailing words.
/// - [`ScriptedStt::batch`] doesn't end turns: each `EndOfTurn` answers with
///   the words since the previous one as one `Final` (none if there were
///   none) and `TurnEnded { Requested }`.
/// - [`ScriptedStt::manual`] hands each session to the test, which sends
///   the events itself.
pub struct ScriptedStt {
    script: Script,
    caps: SttCaps,
    opens: Mutex<usize>,
    fail_opens: Mutex<usize>,
    configs: Mutex<Vec<StreamingSttConfig>>,
    got: Arc<Mutex<Vec<SttGot>>>,
    sessions: Option<mpsc::UnboundedSender<ScriptedSession>>,
}

impl ScriptedStt {
    /// A provider that ends turns, at 16 kHz.
    pub fn words(delay: usize, eot: usize) -> Self {
        Self::new(Script::Words { delay, eot }, true, None)
    }

    /// A provider that doesn't end turns, at 16 kHz.
    pub fn batch() -> Self {
        Self::new(Script::Batch, false, None)
    }

    /// A provider whose sessions the test drives, at 16 kHz: each `open`
    /// sends its [`ScriptedSession`] to the receiver returned here.
    pub fn manual(ends_turns: bool) -> (Self, mpsc::UnboundedReceiver<ScriptedSession>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (Self::new(Script::Manual, ends_turns, Some(tx)), rx)
    }

    fn new(script: Script, ends_turns: bool, sessions: Option<mpsc::UnboundedSender<ScriptedSession>>) -> Self {
        Self {
            script,
            caps: SttCaps {
                ends_turns,
                eager_end: false,
                on_demand_flush: false,
                sample_rate: crate::audio::SAMPLE_RATE,
            },
            opens: Mutex::new(0),
            fail_opens: Mutex::new(0),
            configs: Mutex::new(Vec::new()),
            got: Arc::default(),
            sessions,
        }
    }

    /// Declare `eager_end`. [`ScriptedStt::words`] then sends `EagerEnd` and
    /// `Resumed`; a manual provider only declares it.
    pub fn eager(mut self) -> Self {
        self.caps.eager_end = true;
        self
    }

    /// Declare `on_demand_flush` (`SttInput::Flush` → `SttEvent::Flushed`).
    pub fn on_demand_flush(mut self) -> Self {
        self.caps.on_demand_flush = true;
        self
    }

    /// The one rate sessions must declare; 16 kHz by default. Opening at
    /// another rate fails.
    pub fn with_rate(mut self, rate: u32) -> Self {
        self.caps.sample_rate = rate;
        self
    }

    /// The next `n` opens fail (they are counted all the same).
    pub fn fail_opens(&self, n: usize) {
        *self.fail_opens.lock().unwrap() = n;
    }

    /// Sessions opened, failed ones included.
    pub fn opens(&self) -> usize {
        *self.opens.lock().unwrap()
    }

    /// The [`StreamingSttConfig`] passed to each `open` call, in order.
    pub fn configs(&self) -> Vec<StreamingSttConfig> {
        self.configs.lock().unwrap().clone()
    }

    /// What every session was sent, in order, sessions one after another.
    pub fn got(&self) -> Vec<SttGot> {
        self.got.lock().unwrap().clone()
    }

    /// Every sample sent, in order.
    pub fn audio(&self) -> Vec<i16> {
        self.got()
            .into_iter()
            .filter_map(|g| match g {
                SttGot::Audio(a) => Some(a),
                _ => None,
            })
            .flatten()
            .collect()
    }
}

#[async_trait]
impl StreamingStt for ScriptedStt {
    fn caps(&self) -> SttCaps {
        self.caps
    }

    async fn open(&self, cfg: StreamingSttConfig) -> anyhow::Result<SttSession> {
        *self.opens.lock().unwrap() += 1;
        self.configs.lock().unwrap().push(cfg.clone());
        {
            let mut fail = self.fail_opens.lock().unwrap();
            if *fail > 0 {
                *fail -= 1;
                anyhow::bail!("scripted open failure");
            }
        }
        crate::provider::streaming_stt::require_rate(&cfg, self.caps.sample_rate, "the scripted provider")?;
        let (in_tx, in_rx) = mpsc::channel::<SttInput>(CHANNEL);
        let (ev_tx, ev_rx) = mpsc::channel(CHANNEL);
        let got = Arc::clone(&self.got);
        match self.script {
            Script::Manual => {
                let (seen_tx, seen_rx) = mpsc::unbounded_channel();
                if let Some(sessions) = &self.sessions {
                    let _ = sessions.send(ScriptedSession { inputs: seen_rx, events: ev_tx });
                }
                tokio::spawn(relay(in_rx, seen_tx, got));
            }
            script => {
                let run = Run {
                    script,
                    eager: self.caps.eager_end,
                    step_len: samples_in(FRAME, cfg.sample_rate).max(1),
                    got,
                    events: ev_tx,
                };
                tokio::spawn(run.run(in_rx));
            }
        }
        Ok((in_tx, ev_rx))
    }
}

/// A manual session: record each input and pass it to the test.
async fn relay(mut inputs: mpsc::Receiver<SttInput>, seen: mpsc::UnboundedSender<SttInput>, got: Arc<Mutex<Vec<SttGot>>>) {
    while let Some(input) = inputs.recv().await {
        got.lock().unwrap().push(record(&input));
        let _ = seen.send(input);
    }
    got.lock().unwrap().push(SttGot::Closed);
}

fn record(input: &SttInput) -> SttGot {
    match input {
        SttInput::Audio(chunk) => SttGot::Audio(pcm16_samples(&chunk.data)),
        SttInput::EndOfTurn => SttGot::EndOfTurn,
        SttInput::Flush => SttGot::Flush,
    }
}

/// One scripted session's state.
struct Run {
    script: Script,
    eager: bool,
    step_len: usize,
    got: Arc<Mutex<Vec<SttGot>>>,
    events: mpsc::Sender<SttEvent>,
}

impl Run {
    async fn run(self, mut inputs: mpsc::Receiver<SttInput>) {
        let (mut step, mut words) = (0usize, 0usize);
        let mut due: VecDeque<(usize, String)> = VecDeque::new();
        let mut batch: Vec<String> = Vec::new();
        let (mut in_turn, mut eager_sent, mut quiet_steps) = (false, false, 0usize);
        // A partial step waits for the samples that complete it.
        let mut carry: Vec<i16> = Vec::new();
        while let Some(input) = inputs.recv().await {
            self.got.lock().unwrap().push(record(&input));
            let SttInput::Audio(chunk) = input else {
                if matches!(input, SttInput::EndOfTurn) && matches!(self.script, Script::Batch) {
                    if !batch.is_empty() {
                        self.send(SttEvent::Final(batch.join(" "))).await;
                        batch.clear();
                    }
                    self.send(SttEvent::TurnEnded { reason: TurnEnd::Requested }).await;
                }
                continue;
            };
            carry.extend(pcm16_samples(&chunk.data));
            let whole = carry.len() / self.step_len * self.step_len;
            let steps: Vec<i16> = carry.drain(..whole).collect();
            for sub in steps.chunks(self.step_len) {
                step += 1;
                let voiced = rms(sub) > WORD_LEVEL;
                if voiced {
                    words += 1;
                    let w = format!("w{words}");
                    match self.script {
                        Script::Words { delay, .. } => due.push_back((step + delay, w)),
                        _ => batch.push(w),
                    }
                }
                let Script::Words { eot, .. } = self.script else { continue };
                while due.front().is_some_and(|(at, _)| *at <= step) {
                    let (_, w) = due.pop_front().unwrap();
                    if eager_sent {
                        eager_sent = false;
                        self.send(SttEvent::Resumed).await;
                    }
                    self.word(&mut in_turn, w).await;
                }
                quiet_steps = if voiced { 0 } else { quiet_steps + 1 };
                if self.eager && in_turn && quiet_steps == 1 && due.is_empty() && !eager_sent {
                    eager_sent = true;
                    self.send(SttEvent::EagerEnd).await;
                }
                // A word that came out late, after `eot` quiet steps had
                // already passed, ends its turn on the step it comes out.
                if in_turn && quiet_steps >= eot && due.is_empty() {
                    in_turn = false;
                    eager_sent = false;
                    self.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await;
                }
            }
        }
        self.got.lock().unwrap().push(SttGot::Closed);
        for (_, w) in std::mem::take(&mut due) {
            self.word(&mut in_turn, w).await;
        }
        if in_turn {
            self.send(SttEvent::TurnEnded { reason: TurnEnd::Closed }).await;
        }
    }

    /// A word comes out: the first opens the turn.
    async fn word(&self, in_turn: &mut bool, w: String) {
        if !*in_turn {
            *in_turn = true;
            self.send(SttEvent::SpeechStarted).await;
            self.send(SttEvent::Final(w)).await;
        } else {
            self.send(SttEvent::Final(format!(" {w}"))).await;
        }
    }

    async fn send(&self, ev: SttEvent) {
        let _ = self.events.send(ev).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::pcm16_bytes;
    use crate::testing::pcm::{loud, quiet};
    use crate::AudioChunk;

    const RATE: u32 = 16_000;

    async fn feed(tx: &mpsc::Sender<SttInput>, frames: impl IntoIterator<Item = Vec<i16>>) {
        for f in frames {
            tx.send(SttInput::Audio(AudioChunk::new(pcm16_bytes(&f)))).await.unwrap();
        }
    }

    async fn drain(mut rx: mpsc::Receiver<SttEvent>) -> Vec<SttEvent> {
        let mut out = Vec::new();
        while let Some(ev) = rx.recv().await {
            out.push(ev);
        }
        out
    }

    fn fin(s: &str) -> SttEvent {
        SttEvent::Final(s.into())
    }

    #[tokio::test]
    async fn words_come_out_after_the_delay_and_quiet_ends_the_turn() {
        let stt = ScriptedStt::words(2, 3);
        let (tx, rx) = stt.open(StreamingSttConfig::new(RATE)).await.unwrap();
        feed(&tx, [loud(RATE), loud(RATE), quiet(RATE), quiet(RATE), quiet(RATE), quiet(RATE)]).await;
        tx.send(SttInput::EndOfTurn).await.unwrap();
        drop(tx);
        let events = drain(rx).await;
        assert_eq!(
            events,
            [SttEvent::SpeechStarted, fin("w1"), fin(" w2"), SttEvent::TurnEnded { reason: TurnEnd::Silence }]
        );
        assert_eq!(stt.opens(), 1);
        assert_eq!(stt.got().last(), Some(&SttGot::Closed));
        assert_eq!(stt.got()[6], SttGot::EndOfTurn);
        assert_eq!(stt.audio().len(), 6 * 320);
    }

    #[tokio::test]
    async fn a_word_due_after_the_end_of_turn_point_still_ends_its_turn() {
        // Heard on steps 1 and 2, out on 6 and 7; by then the quiet count
        // has passed `eot`, so the turn ends on the step the last word is out.
        let stt = ScriptedStt::words(5, 2);
        let (tx, mut rx) = stt.open(StreamingSttConfig::new(RATE)).await.unwrap();
        feed(&tx, [loud(RATE), loud(RATE)]).await;
        feed(&tx, (0..6).map(|_| quiet(RATE))).await;
        let mut events = Vec::new();
        for _ in 0..4 {
            let ev = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv()).await;
            events.push(ev.expect("the turn never ended").unwrap());
        }
        assert_eq!(
            events,
            [SttEvent::SpeechStarted, fin("w1"), fin(" w2"), SttEvent::TurnEnded { reason: TurnEnd::Silence }],
            "ended by silence while the input is still open"
        );
        feed(&tx, [loud(RATE), quiet(RATE), quiet(RATE), quiet(RATE)]).await;
        drop(tx);
        assert_eq!(
            drain(rx).await,
            [SttEvent::SpeechStarted, fin("w3"), SttEvent::TurnEnded { reason: TurnEnd::Closed }],
            "the next turn opens and, its word not yet out, closes with the input"
        );
    }

    #[tokio::test]
    async fn closing_flushes_the_words_still_due() {
        let stt = ScriptedStt::words(5, 100);
        let (tx, rx) = stt.open(StreamingSttConfig::new(RATE)).await.unwrap();
        // Half frames: steps are counted on whole 20 ms.
        let l = loud(RATE);
        feed(&tx, [l[..160].to_vec(), l[160..].to_vec()]).await;
        drop(tx);
        assert_eq!(
            drain(rx).await,
            [SttEvent::SpeechStarted, fin("w1"), SttEvent::TurnEnded { reason: TurnEnd::Closed }]
        );
    }

    #[tokio::test]
    async fn eager_mode_predicts_the_end_and_takes_it_back() {
        let stt = ScriptedStt::words(0, 10).eager();
        assert!(stt.caps().eager_end);
        let (tx, rx) = stt.open(StreamingSttConfig::new(RATE)).await.unwrap();
        feed(&tx, [loud(RATE), quiet(RATE), loud(RATE), quiet(RATE)]).await;
        drop(tx);
        assert_eq!(
            drain(rx).await,
            [
                SttEvent::SpeechStarted,
                fin("w1"),
                SttEvent::EagerEnd,
                SttEvent::Resumed,
                fin(" w2"),
                SttEvent::EagerEnd,
                SttEvent::TurnEnded { reason: TurnEnd::Closed },
            ]
        );
    }

    #[tokio::test]
    async fn batch_mode_answers_each_end_of_turn() {
        let stt = ScriptedStt::batch();
        assert!(!stt.caps().ends_turns);
        let (tx, rx) = stt.open(StreamingSttConfig::new(RATE)).await.unwrap();
        feed(&tx, [loud(RATE), quiet(RATE), loud(RATE)]).await;
        tx.send(SttInput::EndOfTurn).await.unwrap();
        tx.send(SttInput::EndOfTurn).await.unwrap();
        drop(tx);
        let ended = SttEvent::TurnEnded { reason: TurnEnd::Requested };
        assert_eq!(drain(rx).await, [fin("w1 w2"), ended.clone(), ended]);
    }

    #[tokio::test]
    async fn opens_are_counted_and_can_fail_or_be_refused_on_rate() {
        let stt = ScriptedStt::words(0, 1);
        stt.fail_opens(1);
        assert!(stt.open(StreamingSttConfig::new(RATE)).await.is_err());
        assert!(stt.open(StreamingSttConfig::new(24_000)).await.is_err(), "wrong rate");
        assert!(stt.open(StreamingSttConfig::new(RATE)).await.is_ok());
        assert_eq!(stt.opens(), 3);
        let stt = ScriptedStt::batch().with_rate(24_000);
        assert!(stt.open(StreamingSttConfig::new(24_000)).await.is_ok());
    }

    #[tokio::test]
    async fn a_manual_session_is_driven_by_the_test() {
        let (stt, mut sessions) = ScriptedStt::manual(true);
        let (tx, mut rx) = stt.open(StreamingSttConfig::new(RATE)).await.unwrap();
        let mut s = sessions.recv().await.unwrap();
        tx.send(SttInput::EndOfTurn).await.unwrap();
        assert!(matches!(s.inputs.recv().await, Some(SttInput::EndOfTurn)));
        s.events.send(fin("hi")).await.unwrap();
        assert_eq!(rx.recv().await, Some(fin("hi")));
        drop(s);
        assert_eq!(rx.recv().await, None, "the test closed it");
        drop(tx);
        tokio::task::yield_now().await;
        assert_eq!(stt.got()[0], SttGot::EndOfTurn);
    }
}
