//! The one input channel: frames and key presses, in the order they
//! happened.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::mpsc;

use super::HearStats;
use crate::audio::Frame;

/// Inputs the channel holds: about five seconds of frames.
pub const INPUT_QUEUE: usize = 256;

/// What a host feeds Hear.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HearInput<S> {
    /// One 20 ms frame of mono PCM16 at the provider's rate, with who was
    /// loud in it (`()` for a single microphone, a user id on a call). All
    /// zeros when nobody spoke.
    Audio { frame: Frame, speakers: Vec<S> },
    /// The push-to-talk key went down.
    Press,
    /// The push-to-talk key came up.
    Release,
}

/// Counters shared between the input's sender and the task.
#[derive(Debug, Default)]
pub(crate) struct Counters {
    pub frames_dropped: AtomicU64,
    pub frames_sent: AtomicU64,
    pub backlog_dropped: AtomicU64,
    pub turns_in_flight: AtomicUsize,
    pub reopens: AtomicU64,
}

impl Counters {
    pub fn snapshot(&self) -> HearStats {
        HearStats {
            frames_dropped: self.frames_dropped.load(Ordering::Relaxed),
            frames_sent: self.frames_sent.load(Ordering::Relaxed),
            backlog_dropped: self.backlog_dropped.load(Ordering::Relaxed),
            turns_in_flight: self.turns_in_flight.load(Ordering::Relaxed),
            reopens: self.reopens.load(Ordering::Relaxed),
        }
    }
}

/// The host's end of the input channel. Clones feed the same Hear.
pub struct InputTx<S> {
    tx: mpsc::Sender<HearInput<S>>,
    counters: Arc<Counters>,
}

impl<S> Clone for InputTx<S> {
    fn clone(&self) -> Self {
        Self { tx: self.tx.clone(), counters: Arc::clone(&self.counters) }
    }
}

/// Hear's end of the input channel, for [`Hear::spawn`](super::Hear::spawn).
pub struct InputRx<S> {
    pub(crate) rx: mpsc::Receiver<HearInput<S>>,
    counters: Arc<Counters>,
}

impl<S> InputRx<S> {
    pub(crate) fn counters(&self) -> Arc<Counters> {
        Arc::clone(&self.counters)
    }
}

/// A bounded channel of [`INPUT_QUEUE`] inputs.
pub fn input_channel<S>() -> (InputTx<S>, InputRx<S>) {
    let (tx, rx) = mpsc::channel(INPUT_QUEUE);
    let counters = Arc::new(Counters::default());
    (InputTx { tx, counters: Arc::clone(&counters) }, InputRx { rx, counters })
}

impl<S> InputTx<S> {
    /// Queue `input` without blocking, from any thread (a device callback).
    /// A full queue drops it and counts it in
    /// [`HearStats::frames_dropped`]. False when it was not queued.
    pub fn offer(&self, input: HearInput<S>) -> bool {
        match self.tx.try_send(input) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.counters.frames_dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
            Err(mpsc::error::TrySendError::Closed(_)) => false,
        }
    }

    /// Queue `input`, waiting for room. Fails once Hear has stopped.
    pub async fn send(&self, input: HearInput<S>) -> anyhow::Result<()> {
        self.tx.send(input).await.map_err(|_| anyhow::anyhow!("hear has stopped"))
    }

    /// [`InputTx::send`] from a thread outside the runtime (a key monitor's).
    /// Must not be called from async code.
    pub fn blocking_send(&self, input: HearInput<S>) -> anyhow::Result<()> {
        self.tx.blocking_send(input).map_err(|_| anyhow::anyhow!("hear has stopped"))
    }

    /// Hear has stopped.
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}
