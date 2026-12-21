//! [`Feed`]: a pull-side jitter buffer for speech.

use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use tokio::sync::mpsc;

use super::AudioSink;
use crate::audio::samples_in;

/// The most a reader hands out at once: one 20 ms tick. A mixer that reads
/// ahead in growing blocks then keeps at most a tick of silence queued in
/// front of speech that arrives.
pub const FEED_TICK: Duration = Duration::from_millis(20);

/// How long a track pads late audio with silence before it ends.
pub const FEED_MAX_STARVED: Duration = Duration::from_secs(5);

/// Called once the sample at its position starts playing.
type Mark = (u64, Box<dyn FnOnce() + Send>);

#[derive(Default)]
struct State {
    /// Mono samples waiting for the track.
    samples: VecDeque<f32>,
    /// Samples ever queued, and ever handed to a track.
    queued: u64,
    played: u64,
    /// The track reading now (0: none), and the last one started.
    track: u64,
    tracks: u64,
    /// Silence padded in a row while late audio is awaited.
    starved: usize,
    /// More speech is on its way.
    more: bool,
    /// Waiting for their sample to be handed to a track, oldest first.
    marks: VecDeque<Mark>,
}

/// The queue a feed and its readers share.
struct Queue {
    tick: usize,
    max_starved: usize,
    state: Mutex<State>,
}

impl Queue {
    fn state(&self) -> MutexGuard<'_, State> {
        // Poisoning only means a panic mid-update; the queue is still sound.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A pull-side jitter buffer at one rate, for a host that pulls audio,
/// such as a voice call's mixer that reads a track a tick at a time.
///
/// Speech is queued as it arrives. The first audio after a quiet spell
/// starts a track: a [`FeedReader`] handed to the host on the receiver
/// [`Feed::new`] returns. The reader is padded with silence while the next
/// audio is late and more is coming ([`AudioSink::more_coming`]), and ends
/// once nothing more is coming or after [`FEED_MAX_STARVED`] of silence, so the
/// track plays only while there is speech. The next audio starts a new
/// track. [`AudioSink::clear`] ends the track at once.
pub struct Feed {
    rate: u32,
    queue: Arc<Queue>,
    tracks: mpsc::UnboundedSender<FeedReader>,
}

impl Feed {
    /// A feed at `rate` Hz, and the receiver each new track's reader
    /// arrives on: the host plays each one until it ends.
    pub fn new(rate: u32) -> (Arc<Self>, mpsc::UnboundedReceiver<FeedReader>) {
        let (tracks, rx) = mpsc::unbounded_channel();
        let queue = Queue {
            tick: samples_in(FEED_TICK, rate).max(1),
            max_starved: samples_in(FEED_MAX_STARVED, rate),
            state: Mutex::new(State::default()),
        };
        (Arc::new(Self { rate, queue: Arc::new(queue), tracks }), rx)
    }

    /// Samples ever queued: a position to compare with [`Feed::played`].
    pub fn queued(&self) -> u64 {
        self.queue.state().queued
    }

    /// Samples ever handed to a track, silence not counted.
    pub fn played(&self) -> u64 {
        self.queue.state().played
    }
}

impl AudioSink for Feed {
    fn rate(&self) -> Option<u32> {
        Some(self.rate)
    }

    fn play(&self, samples: Vec<f32>, rate: u32) {
        self.push(samples, rate, None);
    }

    fn play_marked(&self, samples: Vec<f32>, rate: u32, playing: Box<dyn FnOnce() + Send>) {
        self.push(samples, rate, Some(playing));
    }

    fn clear(&self) {
        let dropped = {
            let mut st = self.queue.state();
            st.samples.clear();
            st.track = 0;
            st.more = false;
            std::mem::take(&mut st.marks)
        };
        drop(dropped);
    }

    fn is_idle(&self) -> bool {
        self.queue.state().samples.is_empty()
    }

    fn more_coming(&self, more: bool) {
        self.queue.state().more = more;
    }
}

impl Feed {
    /// Queue `samples`, starting a track if none reads; `playing` is
    /// called once a track reads the first of them.
    fn push(&self, samples: Vec<f32>, rate: u32, playing: Option<Box<dyn FnOnce() + Send>>) {
        debug_assert_eq!(rate, self.rate, "a feed plays at its own rate");
        if samples.is_empty() {
            return;
        }
        let start = {
            let mut st = self.queue.state();
            if let Some(playing) = playing {
                let at = st.queued;
                st.marks.push_back((at, playing));
            }
            st.queued += samples.len() as u64;
            st.samples.extend(samples);
            (st.track == 0).then(|| {
                st.tracks += 1;
                st.track = st.tracks;
                st.starved = 0;
                st.track
            })
        };
        if let Some(track) = start {
            // Nobody listens for tracks any more: nobody would play it.
            let _ = self.tracks.send(FeedReader { queue: Arc::clone(&self.queue), track });
        }
    }
}

/// One track's view of a [`Feed`]: mono f32 at the feed's rate, never
/// seekable. Never blocks the reader: with nothing queued it pads silence
/// while more is coming, and ends otherwise.
pub struct FeedReader {
    queue: Arc<Queue>,
    track: u64,
}

impl FeedReader {
    /// Up to `out.len()` samples (at most a [`FEED_TICK`]): speech, else silence
    /// while more is coming; 0 once the track is over.
    pub fn read_samples(&self, out: &mut [f32]) -> usize {
        let mut playing = Vec::new();
        let n = self.read_locked(out, &mut playing);
        // Outside the lock: a mark may take its own.
        for (_, mark) in playing {
            mark();
        }
        n
    }

    fn read_locked(&self, out: &mut [f32], playing: &mut Vec<Mark>) -> usize {
        let mut st = self.queue.state();
        if st.track != self.track {
            return 0;
        }
        let want = out.len().min(self.queue.tick);
        let n = st.samples.len().min(want);
        if n == 0 {
            if !st.more || st.starved >= self.queue.max_starved {
                st.track = 0;
                return 0;
            }
            st.starved += want;
            out[..want].fill(0.0);
            return want;
        }
        st.starved = 0;
        for (o, s) in out.iter_mut().zip(st.samples.drain(..n)) {
            *o = s;
        }
        st.played += n as u64;
        while st.marks.front().is_some_and(|(at, _)| *at < st.played) {
            playing.extend(st.marks.pop_front());
        }
        n
    }

    /// The track has ended: it will never read audio again.
    pub fn is_over(&self) -> bool {
        self.queue.state().track != self.track
    }
}

/// The samples as little-endian f32 bytes, whole samples only.
impl Read for FeedReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let mut samples = vec![0f32; buf.len() / 4];
        let n = self.read_samples(&mut samples);
        for (chunk, s) in buf.chunks_exact_mut(4).zip(&samples[..n]) {
            chunk.copy_from_slice(&s.to_le_bytes());
        }
        Ok(n * 4)
    }
}

/// A live track can't seek.
impl Seek for FeedReader {
    fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}
