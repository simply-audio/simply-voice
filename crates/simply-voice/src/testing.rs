//! Test fakes for code built on this crate, behind the `testing` feature:
//! synthetic audio, a scripted speech-to-text provider, a fake
//! text-to-speech provider and a scripted speech detector. None of them
//! opens a device, loads a model or touches the network.
//!
//! - [`pcm`]: tones, silence, noise and speech-like bursts as PCM16, cut
//!   into frames.
//! - [`ScriptedStt`]: a [`StreamingStt`](crate::StreamingStt) that turns
//!   loud audio into words, ends turns like a provider that does (with an
//!   ASR delay, optionally eager), answers `EndOfTurn` like a batch
//!   provider, or hands each session to the test to drive by hand.
//! - [`FakeTts`]: a [`SentenceTts`](crate::SentenceTts) whose sentences can
//!   fail or stall on cue.
//! - [`ScriptedDetector`]: a [`SpeechDetector`](crate::vad::SpeechDetector)
//!   with no thresholds to tune: a loud frame is speech.

pub mod pcm;

mod detector;
mod stt;
mod tts;

pub use detector::{DetectorCall, ScriptedDetector};
pub use stt::{ScriptedSession, ScriptedStt, SttGot};
pub use tts::FakeTts;
