//! [`ScriptedDetector`]: a speech detector whose answers a test can read
//! off its audio.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::audio::rms;
use crate::vad::{SpeechDetector, VadEvent};

/// A frame louder than this RMS is speech.
const SPEECH_LEVEL: f32 = 0.05;

/// What a [`ScriptedDetector`] was asked, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DetectorCall {
    /// A frame, and whether it counted as speech.
    Frame { loud: bool, at: Instant },
    Silence { at: Instant },
    Reset,
}

/// A [`SpeechDetector`] with no onset, no pre-roll and no threshold to
/// tune, so a pipeline's tests don't move when the real detector changes:
///
/// - a frame louder than 0.05 RMS is speech, and the first one answers
///   [`VadEvent::SpeechStart`];
/// - while speech goes on, every frame answers [`VadEvent::SpeechChunk`],
///   quiet ones included, until `end_silence` has passed since the last
///   loud frame (by a frame's time or a [`SpeechDetector::silence`] call);
///   that call answers [`VadEvent::SpeechEnd`] with every frame since the
///   start.
///
/// Clones share their call log, so a test keeps one and hands the other to
/// the pipeline as a `Box<dyn SpeechDetector>`.
#[derive(Clone)]
pub struct ScriptedDetector {
    end_silence: Duration,
    /// What [`SpeechDetector::set_end_silence`]`(None)` restores.
    configured: Duration,
    /// The utterance so far and its last loud frame's time, while in speech.
    speech: Option<(Vec<i16>, Instant)>,
    calls: Arc<Mutex<Vec<DetectorCall>>>,
}

impl ScriptedDetector {
    pub fn new(end_silence: Duration) -> Self {
        Self { end_silence, configured: end_silence, speech: None, calls: Arc::default() }
    }

    /// Every call so far, from every clone.
    pub fn calls(&self) -> Vec<DetectorCall> {
        self.calls.lock().unwrap().clone()
    }

    fn log(&self, call: DetectorCall) {
        self.calls.lock().unwrap().push(call);
    }

    /// Speech ends if it has been quiet for `end_silence` at `now`.
    fn end_if_quiet(&mut self, now: Instant) -> Option<VadEvent> {
        let (_, last) = self.speech.as_ref()?;
        if now.saturating_duration_since(*last) < self.end_silence {
            return None;
        }
        self.speech.take().map(|(audio, _)| VadEvent::SpeechEnd(audio))
    }
}

impl SpeechDetector for ScriptedDetector {
    fn frame(&mut self, samples: &[i16], now: Instant) -> Option<VadEvent> {
        let loud = rms(samples) > SPEECH_LEVEL;
        self.log(DetectorCall::Frame { loud, at: now });
        match &mut self.speech {
            None if loud => {
                self.speech = Some((samples.to_vec(), now));
                Some(VadEvent::SpeechStart)
            }
            None => None,
            Some((audio, last)) => {
                audio.extend_from_slice(samples);
                if loud {
                    *last = now;
                }
                self.end_if_quiet(now).or_else(|| Some(VadEvent::SpeechChunk(samples.to_vec())))
            }
        }
    }

    fn silence(&mut self, now: Instant) -> Option<VadEvent> {
        self.log(DetectorCall::Silence { at: now });
        self.end_if_quiet(now)
    }

    fn reset(&mut self) {
        self.log(DetectorCall::Reset);
        self.speech = None;
    }

    fn set_end_silence(&mut self, end_silence: Option<Duration>) {
        self.end_silence = end_silence.unwrap_or(self.configured);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::pcm::{loud, quiet};

    const RATE: u32 = 16_000;

    fn ms(t0: Instant, n: u64) -> Instant {
        t0 + Duration::from_millis(n)
    }

    #[test]
    fn loud_starts_and_quiet_ends_after_the_end_silence() {
        let t0 = Instant::now();
        let det = ScriptedDetector::new(Duration::from_millis(60));
        let mut boxed: Box<dyn SpeechDetector> = Box::new(det.clone());
        assert!(boxed.frame(&quiet(RATE), t0).is_none());
        assert!(matches!(boxed.frame(&loud(RATE), ms(t0, 20)), Some(VadEvent::SpeechStart)));
        assert!(matches!(boxed.frame(&quiet(RATE), ms(t0, 40)), Some(VadEvent::SpeechChunk(_))));
        assert!(matches!(boxed.frame(&quiet(RATE), ms(t0, 60)), Some(VadEvent::SpeechChunk(_))));
        let Some(VadEvent::SpeechEnd(audio)) = boxed.frame(&quiet(RATE), ms(t0, 80)) else {
            panic!("ended 60 ms after the last loud frame");
        };
        assert_eq!(audio.len(), 4 * 320);
        assert!(boxed.frame(&quiet(RATE), ms(t0, 100)).is_none());
        assert_eq!(det.calls().len(), 6);
        assert_eq!(det.calls()[1], DetectorCall::Frame { loud: true, at: ms(t0, 20) });
    }

    #[test]
    fn silence_ends_speech_and_reset_drops_it() {
        let t0 = Instant::now();
        let mut det = ScriptedDetector::new(Duration::from_millis(300));
        det.frame(&loud(RATE), t0);
        assert!(det.silence(ms(t0, 299)).is_none());
        assert!(matches!(det.silence(ms(t0, 300)), Some(VadEvent::SpeechEnd(a)) if a.len() == 320));
        det.frame(&loud(RATE), ms(t0, 400));
        det.reset();
        assert!(det.silence(ms(t0, 2_000)).is_none());
        assert_eq!(det.calls().last(), Some(&DetectorCall::Silence { at: ms(t0, 2_000) }));
    }
}
