//! Voice activity detection: when is someone speaking.
//!
//! [`SpeechDetector`] is the seam: PCM16 frames in, [`VadEvent`]s out, on
//! a clock the caller passes, so a pipeline is tested on explicit
//! [`Instant`]s. [`VoiceActivityDetector`], an energy-based state machine,
//! is one implementation; [`default_detector`] picks the one every
//! pipeline uses unless its [`DetectorConfig`] pins another.

use std::collections::VecDeque;
use std::time::{Duration, Instant};
use tracing::{debug, info};

/// VAD state transitions.
#[derive(Debug, Clone)]
pub enum VadEvent {
    /// Speech started — user began talking.
    SpeechStart,
    /// Intermediate audio chunk during active speech.
    SpeechChunk(Vec<i16>),
    /// Speech ended — complete utterance ready for processing.
    SpeechEnd(Vec<i16>),
}

#[derive(Debug, Clone, PartialEq)]
enum State {
    Silence,
    PossibleSpeech,
    Speech,
    PossibleSilence,
}

#[derive(Clone)]
pub struct VoiceActivityDetector {
    energy_threshold: f32,
    silence_duration_ms: u64,
    /// The end silence it was built with, which
    /// [`SpeechDetector::set_end_silence`]`(None)` restores.
    configured_silence_ms: u64,
    speech_duration_ms: u64,
    /// Quiet this long ends a `PossibleSpeech` onset. Shorter dips (the gap
    /// between two words) keep it, so the first word is not thrown away.
    onset_dip_ms: u64,
    /// Audio kept from before an onset, so a soft start (an "h" or "s"
    /// below the threshold) reaches STT.
    pre_roll_ms: u64,
    state: State,
    state_start: Instant,
    /// Last chunk above the threshold, for `onset_dip_ms`.
    last_speech: Instant,
    accumulated: Vec<i16>,
    /// Recent chunks while silent, oldest first, each with its arrival time.
    pre_roll: VecDeque<(Instant, Vec<i16>)>,
}

impl VoiceActivityDetector {
    pub fn new() -> Self {
        Self {
            energy_threshold: 0.01,
            silence_duration_ms: 500,
            configured_silence_ms: 500,
            speech_duration_ms: 200,
            onset_dip_ms: 150,
            pre_roll_ms: 300,
            state: State::Silence,
            state_start: Instant::now(),
            last_speech: Instant::now(),
            accumulated: Vec::new(),
            pre_roll: VecDeque::new(),
        }
    }

    /// How long the speaker must be quiet before [`VadEvent::SpeechEnd`];
    /// 500 ms by default.
    pub fn with_end_silence(mut self, silence: Duration) -> Self {
        self.silence_duration_ms = silence.as_millis() as u64;
        self.configured_silence_ms = self.silence_duration_ms;
        self
    }

    /// Audio kept from before speech starts, so a soft onset (an "h" or
    /// "s" below the threshold) is part of the utterance; 300 ms by default.
    pub fn with_pre_roll(mut self, pre_roll: Duration) -> Self {
        self.pre_roll_ms = pre_roll.as_millis() as u64;
        self
    }

    /// Process a chunk of PCM16 samples. Returns a VAD event if a state transition occurred.
    pub fn process(&mut self, samples: &[i16]) -> Option<VadEvent> {
        self.process_at(samples, Instant::now())
    }

    /// Account for a time with no audio at all, as silence: call it on a
    /// timer when no chunk arrives. Speech ends once the end silence has
    /// passed since the last loud chunk, as if quiet chunks had been fed
    /// (they are not added to the utterance). Returns
    /// [`VadEvent::SpeechEnd`] when that happens.
    pub fn process_silence(&mut self) -> Option<VadEvent> {
        self.process_silence_at(Instant::now())
    }

    /// [`Self::process_silence`] at `now`.
    pub fn process_silence_at(&mut self, now: Instant) -> Option<VadEvent> {
        let quiet_for = now.duration_since(self.last_speech).as_millis();
        match self.state {
            State::Silence => None,
            State::PossibleSpeech => {
                if quiet_for >= self.onset_dip_ms as u128 {
                    debug!("VAD: PossibleSpeech -> Silence (no audio)");
                    self.transition(State::Silence, now);
                    let onset = std::mem::take(&mut self.accumulated);
                    self.push_pre_roll(now, onset);
                }
                None
            }
            State::Speech | State::PossibleSilence => {
                if self.state == State::Speech {
                    // The silence began after the last loud chunk.
                    self.transition(State::PossibleSilence, self.last_speech);
                }
                if now.duration_since(self.state_start).as_millis() >= self.silence_duration_ms as u128 {
                    Some(self.end_speech(now))
                } else {
                    None
                }
            }
        }
    }

    fn end_speech(&mut self, now: Instant) -> VadEvent {
        let audio = std::mem::take(&mut self.accumulated);
        self.transition(State::Silence, now);
        self.pre_roll.clear();
        info!("VAD: Speech ended ({} samples)", audio.len());
        VadEvent::SpeechEnd(audio)
    }

    /// [`Self::process`] for a chunk that arrived at `now`. Times must not
    /// go backwards.
    pub fn process_at(&mut self, samples: &[i16], now: Instant) -> Option<VadEvent> {
        let energy = Self::energy(samples);
        let is_speech = energy > self.energy_threshold;
        let elapsed = now.duration_since(self.state_start);

        match self.state {
            State::Silence => {
                self.push_pre_roll(now, samples.to_vec());
                if is_speech {
                    debug!("VAD: Silence -> PossibleSpeech (energy: {energy:.4})");
                    self.transition(State::PossibleSpeech, now);
                    self.last_speech = now;
                    // The onset starts with the pre-roll, this chunk included.
                    self.accumulated = self.pre_roll.drain(..).flat_map(|(_, c)| c).collect();
                }
                None
            }
            State::PossibleSpeech => {
                self.accumulated.extend_from_slice(samples);
                if is_speech {
                    self.last_speech = now;
                }

                if is_speech && elapsed.as_millis() >= self.speech_duration_ms as u128 {
                    info!("VAD: PossibleSpeech -> Speech");
                    self.transition(State::Speech, now);
                    Some(VadEvent::SpeechStart)
                } else if !is_speech
                    && now.duration_since(self.last_speech).as_millis() >= self.onset_dip_ms as u128
                {
                    debug!("VAD: PossibleSpeech -> Silence (false positive)");
                    self.transition(State::Silence, now);
                    // Keep the abandoned onset as pre-roll: if speech resumes
                    // within `pre_roll_ms`, it is the start of the utterance.
                    let onset = std::mem::take(&mut self.accumulated);
                    self.push_pre_roll(now, onset);
                    None
                } else {
                    None
                }
            }
            State::Speech => {
                self.accumulated.extend_from_slice(samples);

                if is_speech {
                    self.last_speech = now;
                } else {
                    debug!("VAD: Speech -> PossibleSilence");
                    self.transition(State::PossibleSilence, now);
                }
                Some(VadEvent::SpeechChunk(samples.to_vec()))
            }
            State::PossibleSilence => {
                self.accumulated.extend_from_slice(samples);

                if is_speech {
                    debug!("VAD: PossibleSilence -> Speech (resumed)");
                    self.last_speech = now;
                    self.transition(State::Speech, now);
                    Some(VadEvent::SpeechChunk(samples.to_vec()))
                } else if elapsed.as_millis() >= self.silence_duration_ms as u128 {
                    Some(self.end_speech(now))
                } else {
                    None
                }
            }
        }
    }

    fn energy(samples: &[i16]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_squares: f64 = samples
            .iter()
            .map(|&s| {
                let f = s as f64 / 32768.0;
                f * f
            })
            .sum();
        (sum_squares / samples.len() as f64).sqrt() as f32
    }

    /// Append a chunk to the pre-roll and drop chunks older than `pre_roll_ms`.
    fn push_pre_roll(&mut self, now: Instant, chunk: Vec<i16>) {
        self.pre_roll.push_back((now, chunk));
        let horizon = Duration::from_millis(self.pre_roll_ms);
        while self
            .pre_roll
            .front()
            .is_some_and(|(t, _)| now.duration_since(*t) > horizon)
        {
            self.pre_roll.pop_front();
        }
    }

    fn transition(&mut self, new_state: State, timestamp: Instant) {
        self.state = new_state;
        self.state_start = timestamp;
    }

    /// Back to silence: speech in progress and the pre-roll are dropped,
    /// the settings kept.
    pub fn reset(&mut self) {
        self.state = State::Silence;
        self.accumulated.clear();
        self.pre_roll.clear();
    }
}

/// Hears when someone speaks in a stream of PCM16 frames.
///
/// A detector answers each frame with at most one [`VadEvent`]: a
/// [`VadEvent::SpeechStart`] once speech is sure, a [`VadEvent::SpeechChunk`]
/// for each frame while it goes on, and one [`VadEvent::SpeechEnd`] with the
/// whole utterance (any pre-roll included) once the speaker has been quiet
/// long enough. Times are the caller's and must not go backwards.
pub trait SpeechDetector: Send {
    /// A frame that arrived at `now`.
    fn frame(&mut self, samples: &[i16], now: Instant) -> Option<VadEvent>;
    /// No audio came for a while: count the time up to `now` as silence.
    /// Speech that has been quiet long enough ends here.
    fn silence(&mut self, now: Instant) -> Option<VadEvent>;
    /// Forget speech in progress; the next frame starts afresh.
    fn reset(&mut self);
    /// End speech after `end_silence` of quiet from now on, speech in
    /// progress included, instead of the end silence the detector was built
    /// with; `None` restores that one. Hear calls it for one utterance's
    /// timing. A detector without an end silence to change ignores it (the
    /// default).
    fn set_end_silence(&mut self, end_silence: Option<Duration>) {
        let _ = end_silence;
    }
}

impl SpeechDetector for VoiceActivityDetector {
    fn frame(&mut self, samples: &[i16], now: Instant) -> Option<VadEvent> {
        self.process_at(samples, now)
    }

    fn silence(&mut self, now: Instant) -> Option<VadEvent> {
        self.process_silence_at(now)
    }

    fn reset(&mut self) {
        VoiceActivityDetector::reset(self)
    }

    fn set_end_silence(&mut self, end_silence: Option<Duration>) {
        self.silence_duration_ms = end_silence.map_or(self.configured_silence_ms, |d| d.as_millis() as u64);
    }
}

/// The speech detectors this crate has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DetectorKind {
    /// [`VoiceActivityDetector`]: frame energy against a fixed threshold.
    Energy,
}

/// How a pipeline's speech detector is built: the timing each host has
/// measured for its audio, and optionally which detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectorConfig {
    /// Quiet this long ends speech.
    pub end_silence: Duration,
    /// Audio kept from before speech starts.
    pub pre_roll: Duration,
    /// `None`: whichever [`default_detector`] picks. `Some` pins one, to
    /// keep an older detector or compare two.
    pub kind: Option<DetectorKind>,
}

impl Default for DetectorConfig {
    /// [`VoiceActivityDetector`]'s own defaults: 500 ms of end silence and
    /// 300 ms of pre-roll, and the default detector.
    fn default() -> Self {
        Self { end_silence: Duration::from_millis(500), pre_roll: Duration::from_millis(300), kind: None }
    }
}

/// The detector `cfg` asks for; with no `kind`, the crate's default.
pub fn default_detector(cfg: &DetectorConfig) -> Box<dyn SpeechDetector> {
    match cfg.kind.unwrap_or(DetectorKind::Energy) {
        DetectorKind::Energy => Box::new(
            VoiceActivityDetector::new().with_end_silence(cfg.end_silence).with_pre_roll(cfg.pre_roll),
        ),
    }
}

impl Default for VoiceActivityDetector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOUD: [i16; 320] = [8_000; 320];
    const QUIET: [i16; 320] = [0; 320];

    fn ended(ev: Option<VadEvent>) -> bool {
        matches!(ev, Some(VadEvent::SpeechEnd(_)))
    }

    /// Speech for 300 ms in 20 ms chunks from `t0`; returns the time after.
    fn speak(vad: &mut VoiceActivityDetector, t0: Instant) -> Instant {
        let mut started = false;
        for i in 0..15 {
            let t = t0 + Duration::from_millis(20 * i);
            if let Some(VadEvent::SpeechStart) = vad.process_at(&LOUD, t) {
                started = true;
            }
        }
        assert!(started, "speech started");
        t0 + Duration::from_millis(300)
    }

    #[test]
    fn silence_without_audio_ends_speech_after_the_end_silence() {
        let t0 = Instant::now();
        let mut vad = VoiceActivityDetector::new().with_end_silence(Duration::from_millis(300));
        let last = speak(&mut vad, t0) - Duration::from_millis(20);
        assert!(vad.process_silence_at(last + Duration::from_millis(100)).is_none());
        assert!(vad.process_silence_at(last + Duration::from_millis(250)).is_none());
        let Some(VadEvent::SpeechEnd(audio)) = vad.process_silence_at(last + Duration::from_millis(300)) else {
            panic!("speech ended");
        };
        assert_eq!(audio.len(), 15 * 320, "no samples added for the gap");
        assert!(vad.process_silence_at(last + Duration::from_secs(2)).is_none(), "ends once");
    }

    #[test]
    fn quiet_chunks_and_missing_audio_count_toward_the_same_silence() {
        let t0 = Instant::now();
        let mut vad = VoiceActivityDetector::new();
        let after = speak(&mut vad, t0);
        // 200 ms of quiet chunks, then nothing: 500 ms after the last loud chunk.
        for i in 0..10 {
            assert!(!ended(vad.process_at(&QUIET, after + Duration::from_millis(20 * i))));
        }
        assert!(vad.process_silence_at(after + Duration::from_millis(400)).is_none());
        assert!(matches!(vad.process_silence_at(after + Duration::from_millis(500)), Some(VadEvent::SpeechEnd(_))));
    }

    #[test]
    fn the_default_end_silence_is_unchanged() {
        let t0 = Instant::now();
        let mut vad = VoiceActivityDetector::new();
        let after = speak(&mut vad, t0);
        assert!(!ended(vad.process_at(&QUIET, after)));
        assert!(!ended(vad.process_at(&QUIET, after + Duration::from_millis(480))));
        assert!(matches!(vad.process_at(&QUIET, after + Duration::from_millis(500)), Some(VadEvent::SpeechEnd(_))));
    }

    /// Speech starts once it has gone on for 200 ms past its onset, and the
    /// first loud frame starts the onset: all on the caller's clock.
    #[test]
    fn speech_starts_200_ms_after_its_onset_on_the_callers_clock() {
        let t0 = Instant::now();
        let mut vad = VoiceActivityDetector::new();
        for i in 0..10 {
            assert!(vad.process_at(&LOUD, t0 + Duration::from_millis(20 * i)).is_none(), "frame {i}");
        }
        assert!(matches!(vad.process_at(&LOUD, t0 + Duration::from_millis(200)), Some(VadEvent::SpeechStart)));
        assert!(matches!(vad.process_at(&LOUD, t0 + Duration::from_millis(220)), Some(VadEvent::SpeechChunk(c)) if c.len() == 320));
    }

    /// A blip shorter than the onset is dropped after 150 ms of quiet, and
    /// starts nothing.
    #[test]
    fn a_blip_starts_nothing() {
        let t0 = Instant::now();
        let mut vad = VoiceActivityDetector::new();
        assert!(vad.process_at(&LOUD, t0).is_none());
        for i in 1..=20 {
            let ev = vad.process_at(&QUIET, t0 + Duration::from_millis(20 * i));
            assert!(ev.is_none(), "frame {i}: {ev:?}");
        }
        assert!(vad.process_silence_at(t0 + Duration::from_secs(5)).is_none());
    }

    /// The utterance carries the pre-roll from before the onset: quiet
    /// frames within the pre-roll are kept, older ones are not.
    #[test]
    fn the_utterance_carries_the_configured_pre_roll() {
        let t0 = Instant::now();
        let mut vad = VoiceActivityDetector::new()
            .with_pre_roll(Duration::from_millis(100))
            .with_end_silence(Duration::from_millis(200));
        // 1 s of quiet, then 300 ms loud, then quiet until it ends.
        for i in 0..50 {
            vad.process_at(&QUIET, t0 + Duration::from_millis(20 * i));
        }
        let speech = speak(&mut vad, t0 + Duration::from_secs(1));
        let mut audio = None;
        for i in 0..20 {
            if let Some(VadEvent::SpeechEnd(a)) = vad.process_at(&QUIET, speech + Duration::from_millis(20 * i)) {
                audio = Some(a);
                break;
            }
        }
        let audio = audio.expect("speech ended");
        let quiet_lead = audio.iter().take_while(|&&s| s == 0).count();
        // Frames 100 ms or less before the onset: 80, 60, 40, 20 ms and 100 ms.
        assert_eq!(quiet_lead, 5 * 320);
    }

    #[test]
    fn reset_drops_speech_in_progress() {
        let t0 = Instant::now();
        let mut vad = VoiceActivityDetector::new();
        let after = speak(&mut vad, t0);
        vad.reset();
        assert!(vad.process_silence_at(after + Duration::from_secs(2)).is_none(), "nothing left to end");
        // A fresh onset needs its full 200 ms again.
        assert!(vad.process_at(&LOUD, after + Duration::from_secs(3)).is_none());
    }

    /// The trait drives the energy detector, and the config's timing
    /// reaches it.
    #[test]
    fn the_default_detector_takes_the_configs_timing() {
        let cfg = DetectorConfig { end_silence: Duration::from_millis(300), ..DetectorConfig::default() };
        let mut det = default_detector(&cfg);
        let t0 = Instant::now();
        let mut started = false;
        for i in 0..15 {
            started |= matches!(det.frame(&LOUD, t0 + Duration::from_millis(20 * i)), Some(VadEvent::SpeechStart));
        }
        assert!(started);
        let last = t0 + Duration::from_millis(280);
        assert!(det.silence(last + Duration::from_millis(299)).is_none());
        assert!(matches!(det.silence(last + Duration::from_millis(300)), Some(VadEvent::SpeechEnd(_))));
        det.reset();
        assert_eq!(DetectorConfig::default().end_silence, Duration::from_millis(500));
        assert_eq!(cfg.kind, None);
    }

    /// A set end silence applies to speech in progress and after; `None`
    /// restores the one the detector was built with.
    #[test]
    fn a_set_end_silence_holds_until_restored() {
        let cfg = DetectorConfig { end_silence: Duration::from_millis(300), ..DetectorConfig::default() };
        let mut det = default_detector(&cfg);
        let talk = |det: &mut Box<dyn SpeechDetector>, t0: Instant| {
            for i in 0..15 {
                det.frame(&LOUD, t0 + Duration::from_millis(20 * i));
            }
            t0 + Duration::from_millis(280)
        };
        let t0 = Instant::now();
        let last = talk(&mut det, t0);
        det.set_end_silence(Some(Duration::from_millis(900)));
        assert!(det.silence(last + Duration::from_millis(899)).is_none(), "the longer silence");
        assert!(matches!(det.silence(last + Duration::from_millis(900)), Some(VadEvent::SpeechEnd(_))));
        det.set_end_silence(None);
        let last = talk(&mut det, t0 + Duration::from_secs(5));
        assert!(det.silence(last + Duration::from_millis(299)).is_none());
        assert!(matches!(det.silence(last + Duration::from_millis(300)), Some(VadEvent::SpeechEnd(_))), "back to its own");
    }
}
