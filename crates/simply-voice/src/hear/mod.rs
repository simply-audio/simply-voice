//! Hear: audio frames and push-to-talk presses in, utterances and barge-in
//! out.
//!
//! A host feeds one input channel ([`input_channel`]) with
//! [`HearInput`]s in the order they happened: 20 ms frames of mono PCM16
//! at the STT provider's rate, each with who was loud in it, and the
//! push-to-talk key's presses and releases. [`Hear::spawn`] runs one task
//! over that channel and a [`StreamingStt`] provider, and sends
//! [`HearEvent`]s back. It owns no device.
//!
//! **Hearing never stops.** The task only moves audio and events between
//! channels, and never waits on whoever reads its events. Transcription
//! runs inside the provider's session, beside the intake, so speech heard
//! while a turn is being transcribed is kept for the next one.
//!
//! # Turn policies
//!
//! [`Policy`] says who decides when an utterance starts and ends.
//!
//! - **Hold-to-talk**: a press starts listening and the release ends it.
//!   Frames go to the provider while the key is held, with
//!   [`Timing::hold_preroll`] of audio from just before the press. The
//!   release sends the provider's flush silence ([`SttProfile::flush`]) and
//!   `EndOfTurn`, and the whole hold is one [`Utterance`]. A hold shorter
//!   than [`Timing::min_hold`] is [`Discard::ShortTap`]. Where the profile
//!   says so ([`SttProfile::session_per_utterance`], Kyutai) every hold gets
//!   a fresh session that the release closes and drains, within
//!   [`Timing::drain_timeout`]; every other provider keeps one session open.
//! - **Hands-free**: one session hears everything. A provider that ends
//!   turns itself gets every audible frame, and silence while a turn may be
//!   open and for [`SttProfile::silence_tail`] after the last audible frame,
//!   because it measures silence in what it hears. Its turn ends at
//!   whichever comes first:
//!   - the provider's `TurnEnded`, held [`SttProfile::hold`] longer for a
//!     provider whose last word trails its end of turn (Kyutai);
//!   - Hear's own call, where the profile has an
//!     [`early_grace`](SttProfile::early_grace) (Voxtral): the speech
//!     detector heard the speech end, the provider predicted it
//!     (`EagerEnd`), and the grace has passed since the later of the two.
//!     Words the provider still sends for that turn are dropped.
//!
//!   For a provider that doesn't end turns, the speech detector cuts each
//!   utterance: its audio (pre-roll included) goes with `EndOfTurn`, and the
//!   provider's answers come back in order. Should the frames stop
//!   altogether, a timer stands in for them after [`IDLE_GAP`].
//!
//! Every [`HearEvent::Listening`] is closed by exactly one
//! [`HearEvent::Utterance`] or [`HearEvent::Discarded`].
//!
//! # Barge-in
//!
//! [`HearEvent::BargeIn`] says someone is talking to the host now, so it can
//! stop its own speech. It fires on the [`BargeInTrigger`]s the host chose,
//! at most once per turn: a press, speech the detector heard go on for a
//! while, or the turn's first real words ([`has_words`]: a filler sound like
//! "mhm" is not one). What a barge-in stops is the host's call.
//!
//! # Echo gate
//!
//! With [`EchoPolicy::WhileBusy`], the [`EchoGate`] closes while any of its
//! [`Busy`](crate::Busy) sources holds (the host's speech playing, an agent
//! acting on the screen). While it is closed in hands-free mode the
//! provider hears zeros, so its clock keeps running; no events go out; and
//! every utterance in progress becomes [`Discard::Interrupted`]. Words the
//! provider sends for a turn it opened meanwhile are dropped up to that
//! turn's end. Hold-to-talk is never gated, except that audio from before
//! a press is not sent while the gate is closed.
//!
//! # The provider's session
//!
//! A session that closes ends the turns it owed with what was heard
//! (`TurnEnd::ConnectionLost`) and is opened again, after 1 s at first and
//! up to 30 s between failed attempts ([`REOPEN_FIRST`], [`REOPEN_MAX`]).
//! Audio meant for it meanwhile is kept, up to [`BACKLOG`], and sent to the
//! new session first. A hold whose session closed is
//! [`Discard::Failed`]. [`Hear::swap_stt`] hands Hear another provider: its
//! session opens beside the current one and takes over once no turn is open
//! or owed, so a turn is never split across two providers.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::vad::{default_detector, DetectorConfig, SpeechDetector};
use crate::StreamingStt;

mod gate;
mod input;
mod listener;
mod run;
mod text;
#[cfg(test)]
mod tests;

pub use crate::providers::profile;
pub use crate::providers::SttProfile;
pub use gate::EchoGate;
pub use input::{input_channel, HearInput, InputRx, InputTx, INPUT_QUEUE};
pub use text::{has_words, FILLERS};

/// A hold shorter than this is an accidental tap, not speech.
pub const MIN_HOLD: Duration = Duration::from_millis(250);
/// Audio kept from before a press, so a word started with the press is
/// whole.
pub const HOLD_PREROLL: Duration = Duration::from_millis(300);
/// The longest a release waits for the provider's last words.
pub const DRAIN_TIMEOUT: Duration = Duration::from_secs(10);
/// How long speech must go on past the detector's speech start for
/// [`BargeInTrigger::SustainedSpeech`], as measured on Discord: the blips
/// that cut a speaker off in practice (coughs, "mhm", noise) are well under
/// a second all told.
pub const SUSTAINED_SPEECH: Duration = Duration::from_millis(600);
/// No frame for this long: the source has stopped ticking, and Hear's timer
/// counts the time as silence.
pub const IDLE_GAP: Duration = Duration::from_millis(100);
/// A speech start this soon after the previous speech end, with no provider
/// turn open, is the same speech (a slow provider may not have opened its
/// turn yet), so its speakers are kept.
pub const SAME_SPEECH: Duration = Duration::from_secs(2);
/// The first wait before reopening a lost session; it doubles per failure.
pub const REOPEN_FIRST: Duration = Duration::from_secs(1);
/// The longest wait between attempts to reopen a lost session.
pub const REOPEN_MAX: Duration = Duration::from_secs(30);
/// Audio kept for a session being reopened; older audio is dropped and
/// counted in [`HearStats::backlog_dropped`].
pub const BACKLOG: Duration = Duration::from_secs(10);

/// Who decides when an utterance starts and ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Policy {
    /// The push-to-talk key: [`HearInput::Press`] starts an utterance,
    /// [`HearInput::Release`] ends it.
    #[default]
    HoldToTalk,
    /// The speech detector and the provider's own end of turn.
    HandsFree,
}

/// What makes Hear send [`HearEvent::BargeIn`]. Each fires at most once per
/// turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BargeInTrigger {
    /// The push-to-talk key, in either policy.
    Press,
    /// The detector heard one speech go on this long past its start (gaps
    /// shorter than its end silence are the same speech). Costs no network,
    /// so it usually comes first; a blip that ends sooner barges in on
    /// nothing.
    SustainedSpeech(Duration),
    /// The turn's first text with a real word in it ([`has_words`]): a
    /// provider that ends turns streams it as the speaker talks; for one
    /// that doesn't, it comes with the utterance's transcript.
    Words,
}

/// Whether the [`EchoGate`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EchoPolicy {
    /// The host's own output never reaches its input (a Discord call).
    None,
    /// Closed while any of the gate's busy sources holds.
    #[default]
    WhileBusy,
}

/// Hold-to-talk timing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timing {
    /// Shorter holds are [`Discard::ShortTap`].
    pub min_hold: Duration,
    /// Audio kept from before a press.
    pub hold_preroll: Duration,
    /// The longest a release waits for the provider's last words.
    pub drain_timeout: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        Self { min_hold: MIN_HOLD, hold_preroll: HOLD_PREROLL, drain_timeout: DRAIN_TIMEOUT }
    }
}

/// Timing for one utterance, in place of the configured values: given to
/// [`Hear::set_next_utterance_timing`] for, say, a question whose answer
/// may be long and paused. A `None` field keeps the configured value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UtteranceTiming {
    /// Quiet this long ends the speech, in place of
    /// [`DetectorConfig::end_silence`]: the speech detector's end of speech,
    /// which cuts a batch provider's utterance (Whisper) and ends a turn
    /// Hear closes itself.
    pub end_silence: Option<Duration>,
    /// How long a turn the provider ended is held for more words, in place
    /// of [`SttProfile::hold`] (Kyutai, Gemini and other turn-ending
    /// providers). Unlike the profile's hold, it restarts: should the
    /// provider hear speech start again during it, the utterance goes on and
    /// its next end of turn is held again, so a speaker may pause more than
    /// once. The utterance ends once a hold runs out.
    pub hold: Option<Duration>,
}

/// How a [`Hear`] listens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HearConfig {
    pub policy: Policy,
    /// The speech detector's end silence and pre-roll, as measured for the
    /// host's audio.
    pub detector: DetectorConfig,
    /// What barges in. The default is the press only: voice barge-in needs
    /// a host whose own speech can't reach its microphone, or echo
    /// cancellation.
    pub barge_in: Vec<BargeInTrigger>,
    pub echo: EchoPolicy,
    pub timing: Timing,
    /// Language codes forwarded to the STT session (empty = auto-detect).
    pub languages: Vec<String>,
    /// Context-bias terms or names forwarded to the STT session.
    pub context_bias: Vec<String>,
}

impl Default for HearConfig {
    fn default() -> Self {
        Self {
            policy: Policy::default(),
            detector: DetectorConfig::default(),
            barge_in: vec![BargeInTrigger::Press],
            echo: EchoPolicy::default(),
            timing: Timing::default(),
            languages: Vec::new(),
            context_bias: Vec::new(),
        }
    }
}

/// When an utterance's stages happened, as Hear saw them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UtteranceMarks {
    /// The last frame someone was loud in: about when they stopped talking.
    /// `None` when no frame of the utterance named a speaker.
    pub last_loud: Option<Instant>,
    /// The speech was over: the detector said so, the provider's turn ended,
    /// or the key was released.
    pub speech_end: Instant,
    /// The utterance's text was complete.
    pub transcribed: Instant,
}

/// A finished utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Utterance<S> {
    /// What was said, trimmed and never empty.
    pub text: String,
    /// Who was loud in it, first-heard order, each once.
    pub speakers: Vec<S>,
    pub marks: UtteranceMarks,
}

/// Why listening ended without an utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Discard {
    /// The key was released within [`Timing::min_hold`].
    ShortTap,
    /// The key was held but no audio arrived.
    NoAudio,
    /// The provider heard no words.
    Empty,
    /// The echo gate closed mid-utterance.
    Interrupted,
    /// Speech-to-text failed.
    Failed(String),
}

impl std::fmt::Display for Discard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Discard::ShortTap => write!(f, "too short a press"),
            Discard::NoAudio => write!(f, "no audio arrived"),
            Discard::Empty => write!(f, "no words heard"),
            Discard::Interrupted => write!(f, "interrupted while the echo gate was closed"),
            Discard::Failed(why) => write!(f, "speech recognition failed: {why}"),
        }
    }
}

/// What Hear tells its host.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum HearEvent<S> {
    /// An utterance has started: a press, the detector's speech start (for
    /// a provider that doesn't end turns), or the provider's turn opening.
    Listening,
    /// The utterance so far; each replaces the last.
    Partial(String),
    /// Someone is talking to the host now (see [`BargeInTrigger`]).
    BargeIn,
    /// The utterance's speech is over and its text is on its way.
    Transcribing,
    Utterance(Utterance<S>),
    Discarded(Discard),
    /// A lost session is open again.
    SttReopened,
    /// A provider given to [`Hear::swap_stt`] took over.
    SttSwapped,
}

/// What Hear has done so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct HearStats {
    /// Inputs [`InputTx::offer`] dropped on a full queue.
    pub frames_dropped: u64,
    /// Frames sent to the provider.
    pub frames_sent: u64,
    /// Audio dropped from the backlog kept for a session being reopened,
    /// in frames' worth of samples.
    pub backlog_dropped: u64,
    /// Utterances started and not yet out.
    pub turns_in_flight: usize,
    /// Lost sessions opened again.
    pub reopens: u64,
}

/// Builds the speech detector, at the start and after a provider swap.
pub type MakeDetector = Arc<dyn Fn() -> Box<dyn SpeechDetector> + Send + Sync>;

/// Hear's events. The channel is unbounded, so Hear never waits on its
/// reader.
pub struct HearRx<S> {
    rx: mpsc::UnboundedReceiver<HearEvent<S>>,
}

impl<S> HearRx<S> {
    /// The next event; `None` once the input has closed and everything
    /// heard is out.
    pub async fn recv(&mut self) -> Option<HearEvent<S>> {
        self.rx.recv().await
    }

    /// The next event if one is waiting.
    pub fn try_recv(&mut self) -> Option<HearEvent<S>> {
        self.rx.try_recv().ok()
    }

    /// The next utterance, skipping every other event.
    pub async fn next_utterance(&mut self) -> Option<Utterance<S>> {
        loop {
            if let HearEvent::Utterance(u) = self.recv().await? {
                return Some(u);
            }
        }
    }
}

/// A running Hear. Dropping it stops the task.
pub struct Hear<S> {
    task: JoinHandle<()>,
    swaps: mpsc::UnboundedSender<(Arc<dyn StreamingStt>, SttProfile)>,
    timings: mpsc::UnboundedSender<Option<UtteranceTiming>>,
    stats: Arc<input::Counters>,
    _speakers: std::marker::PhantomData<fn() -> S>,
}

impl<S: Clone + Eq + Send + 'static> Hear<S> {
    /// Run Hear on the current tokio runtime, with the speech detector
    /// `cfg.detector` asks for. `input` carries frames at
    /// `stt.caps().sample_rate`.
    pub fn spawn(
        cfg: HearConfig,
        stt: Arc<dyn StreamingStt>,
        profile: SttProfile,
        gate: EchoGate,
        input: InputRx<S>,
    ) -> (Self, HearRx<S>) {
        let detector = cfg.detector;
        let make: MakeDetector = Arc::new(move || default_detector(&detector));
        Self::spawn_with_detector(cfg, stt, profile, gate, input, make)
    }

    /// [`Hear::spawn`] with a speech detector of the caller's.
    pub fn spawn_with_detector(
        cfg: HearConfig,
        stt: Arc<dyn StreamingStt>,
        profile: SttProfile,
        gate: EchoGate,
        input: InputRx<S>,
        make: MakeDetector,
    ) -> (Self, HearRx<S>) {
        let (out, rx) = mpsc::unbounded_channel();
        let (swaps, swap_rx) = mpsc::unbounded_channel();
        let (timings, timing_rx) = mpsc::unbounded_channel();
        let stats = input.counters();
        let driver = run::Driver::new(cfg, stt, profile, gate, make, out, Arc::clone(&stats));
        let task = tokio::spawn(driver.run(input, swap_rx, timing_rx));
        (Self { task, swaps, timings, stats, _speakers: std::marker::PhantomData }, HearRx { rx })
    }

    /// Hear through `stt` from the next turn on: its session opens beside the
    /// current one and takes over once no turn is open or owed. A later swap
    /// replaces one not yet taken over.
    pub fn swap_stt(&self, stt: Arc<dyn StreamingStt>, profile: SttProfile) {
        if self.swaps.send((stt, profile)).is_err() {
            tracing::warn!("hear: provider not swapped, the task has stopped");
        }
    }

    /// Hear the next utterance with `timing` (the one in progress, if
    /// one is), then go back to the configured timing. The utterance is
    /// over once its speech is: the detector cut it (a provider that
    /// doesn't end turns) or its turn ended, whatever its words turn out to
    /// be. An utterance the echo gate interrupts does not use it up. The
    /// same session hears it: nothing is reopened. In hold-to-talk the
    /// release ends the utterance, so the next hold uses it up unchanged.
    /// A later call replaces one not yet used.
    pub fn set_next_utterance_timing(&self, timing: UtteranceTiming) {
        self.send_timing(Some(timing));
    }

    /// Forget a timing set by [`Hear::set_next_utterance_timing`] and not
    /// yet used: the configured timing applies again from now on.
    pub fn clear_next_utterance_timing(&self) {
        self.send_timing(None);
    }

    fn send_timing(&self, timing: Option<UtteranceTiming>) {
        if self.timings.send(timing).is_err() {
            tracing::warn!("hear: timing not set, the task has stopped");
        }
    }

    pub fn stats(&self) -> HearStats {
        self.stats.snapshot()
    }
}

impl<S> Drop for Hear<S> {
    fn drop(&mut self) {
        self.task.abort();
    }
}
