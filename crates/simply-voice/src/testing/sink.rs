//! [`RecordingSink`]: an [`AudioSink`] that records what it is asked to
//! play; [`check_sink`]: what every sink must do for [`crate::Speak`].

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::speak::AudioSink;

/// How long [`AudioSink::clear`] may take: a stop must be heard within it.
pub const CLEAR_BUDGET: Duration = Duration::from_millis(50);

/// An [`AudioSink`] that records every chunk it is given.
///
/// An instant sink plays audio the moment it is queued, so it is always
/// idle. A held sink plays until [`RecordingSink::finish`] (or a clear), so
/// a test decides when the audio has been heard.
#[derive(Debug, Default)]
pub struct RecordingSink {
    rate: Option<u32>,
    held: bool,
    chunks: Mutex<Vec<Vec<f32>>>,
    /// Chunks queued and not yet played (held only).
    pending: AtomicUsize,
    clears: AtomicUsize,
    more: AtomicBool,
}

impl RecordingSink {
    /// Plays at once; takes any rate.
    pub fn instant() -> Self {
        Self::default()
    }

    /// Plays until [`RecordingSink::finish`]; takes any rate.
    pub fn held() -> Self {
        Self { held: true, ..Self::default() }
    }

    /// Wants `rate`: the speaker resamples to it, and a chunk at any other
    /// rate panics.
    pub fn at(mut self, rate: u32) -> Self {
        self.rate = Some(rate);
        self
    }

    /// The length of every chunk played, in order.
    pub fn chunks(&self) -> Vec<usize> {
        self.chunks.lock().unwrap().iter().map(Vec::len).collect()
    }

    /// Every sample played, in order.
    pub fn samples(&self) -> Vec<f32> {
        self.chunks.lock().unwrap().concat()
    }

    /// The queued audio has been heard: the sink is idle.
    pub fn finish(&self) {
        self.pending.store(0, Ordering::SeqCst);
    }

    /// How many times it was cleared.
    pub fn clears(&self) -> usize {
        self.clears.load(Ordering::SeqCst)
    }

    /// The last [`AudioSink::more_coming`] it was told.
    pub fn more_coming_now(&self) -> bool {
        self.more.load(Ordering::SeqCst)
    }
}

impl AudioSink for RecordingSink {
    fn rate(&self) -> Option<u32> {
        self.rate
    }

    fn play(&self, samples: Vec<f32>, rate: u32) {
        if let Some(want) = self.rate {
            assert_eq!(rate, want, "a chunk at another rate than the sink's");
        }
        if samples.is_empty() {
            return;
        }
        self.chunks.lock().unwrap().push(samples);
        if self.held {
            self.pending.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn clear(&self) {
        self.pending.store(0, Ordering::SeqCst);
        self.clears.fetch_add(1, Ordering::SeqCst);
    }

    fn is_idle(&self) -> bool {
        self.pending.load(Ordering::SeqCst) == 0
    }

    fn more_coming(&self, more: bool) {
        self.more.store(more, Ordering::SeqCst);
    }
}

/// Checks what [`crate::Speak`] relies on in a sink, panicking with what
/// failed. Run it in a host's tests on its own sink, on an output that
/// plays at about real time or not at all (a device-less `rodio` sink, a
/// [`crate::Feed`] nobody reads, a held [`RecordingSink`]):
///
/// - a cleared sink is idle, and an empty chunk queues nothing;
/// - five seconds of audio keep it busy;
/// - [`AudioSink::clear`] silences it within [`CLEAR_BUDGET`];
/// - audio queued after a clear plays;
/// - clearing twice, or an idle sink, is harmless, and so is
///   [`AudioSink::more_coming`].
pub fn check_sink(sink: &dyn AudioSink) {
    let rate = sink.rate().unwrap_or(24_000);
    let samples = |d: Duration| vec![0.0f32; (rate as f64 * d.as_secs_f64()) as usize];

    sink.clear();
    assert!(sink.is_idle(), "a cleared sink is idle");
    sink.play(Vec::new(), rate);
    assert!(sink.is_idle(), "an empty chunk queues nothing");

    sink.more_coming(true);
    sink.play(samples(Duration::from_secs(5)), rate);
    assert!(!sink.is_idle(), "five seconds of audio keep the sink busy");
    let t0 = Instant::now();
    sink.clear();
    let took = t0.elapsed();
    assert!(took < CLEAR_BUDGET, "clear took {took:?}, over {CLEAR_BUDGET:?}");
    assert!(sink.is_idle(), "clear silences the sink");

    sink.play(samples(Duration::from_secs(1)), rate);
    assert!(!sink.is_idle(), "audio queued after a clear plays");
    sink.more_coming(false);
    sink.clear();
    sink.clear();
    assert!(sink.is_idle(), "clearing twice is harmless");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_recording_sink_passes_the_check() {
        let sink = RecordingSink::held().at(48_000);
        check_sink(&sink);
        assert_eq!(sink.chunks(), [240_000, 48_000]);
        assert_eq!(sink.clears(), 4);
    }

    #[test]
    #[should_panic(expected = "five seconds of audio keep the sink busy")]
    fn an_instant_sink_fails_it() {
        check_sink(&RecordingSink::instant());
    }
}
