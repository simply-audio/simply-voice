//! Hear over synthetic frames, scripted providers and a scripted detector:
//! no device, no model, no network.
//!
//! - `desktop`: desktop-agent's trigger tests, ported.
//! - `lumina`: lumina-daemon's hearing tests, ported.
//! - `new`: what neither host had alone.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use super::*;
use crate::testing::pcm::{loud, quiet};
use crate::testing::{ScriptedStt, SttGot};
use crate::Frame;

mod desktop;
mod lumina;
mod new;

const RATE: u32 = 16_000;
/// 20 ms at 16 kHz.
const N: usize = 320;
const TICK: Duration = Duration::from_millis(20);

/// An event without its details, for comparing sequences.
#[derive(Clone, Debug, PartialEq, Eq)]
enum E {
    Listening,
    Partial(String),
    BargeIn,
    Transcribing,
    Said(String),
    Gone(Discard),
    Reopened,
    Swapped,
}

fn e<S>(ev: &HearEvent<S>) -> E {
    match ev {
        HearEvent::Listening => E::Listening,
        HearEvent::Partial(p) => E::Partial(p.clone()),
        HearEvent::BargeIn => E::BargeIn,
        HearEvent::Transcribing => E::Transcribing,
        HearEvent::Utterance(u) => E::Said(u.text.clone()),
        HearEvent::Discarded(d) => E::Gone(d.clone()),
        HearEvent::SttReopened => E::Reopened,
        HearEvent::SttSwapped => E::Swapped,
    }
}

fn said(text: &str) -> E {
    E::Said(text.into())
}

/// A running Hear and both ends of its channels.
struct Rig<S> {
    hear: Hear<S>,
    rx: HearRx<S>,
    tx: InputTx<S>,
}

fn rig<S: Clone + Eq + Send + 'static>(
    cfg: HearConfig,
    stt: Arc<dyn StreamingStt>,
    profile: SttProfile,
    gate: EchoGate,
    detector: Option<MakeDetector>,
) -> Rig<S> {
    let (tx, input) = input_channel();
    let (hear, rx) = match detector {
        Some(make) => Hear::spawn_with_detector(cfg, stt, profile, gate, input, make),
        None => Hear::spawn(cfg, stt, profile, gate, input),
    };
    Rig { hear, rx, tx }
}

impl<S: Clone + Eq + Send + std::fmt::Debug + 'static> Rig<S> {
    async fn frame(&self, frame: Frame, speakers: &[S]) {
        self.tx.send(HearInput::Audio { frame, speakers: speakers.to_vec() }).await.unwrap();
    }

    async fn press(&self) {
        self.tx.send(HearInput::Press).await.unwrap();
    }

    async fn release(&self) {
        self.tx.send(HearInput::Release).await.unwrap();
    }

    /// The next event, whatever it is.
    async fn any(&mut self) -> HearEvent<S> {
        tokio::time::timeout(Duration::from_secs(5), self.rx.recv())
            .await
            .expect("an event in time")
            .expect("hear is running")
    }

    /// Events up to and including the first utterance or discard.
    async fn until_done(&mut self) -> Vec<E> {
        let mut seen = Vec::new();
        loop {
            let ev = e(&self.any().await);
            let done = matches!(ev, E::Said(_) | E::Gone(_));
            seen.push(ev);
            if done {
                return seen;
            }
        }
    }

    /// Every event waiting now.
    fn waiting(&mut self) -> Vec<E> {
        std::iter::from_fn(|| self.rx.try_recv()).map(|ev| e(&ev)).collect()
    }
}

/// Feed quiet frames, paced, for as long as Hear runs: its clock keeps
/// running while the test waits.
fn keep_quiet<S: Send + 'static>(tx: InputTx<S>, pace: Duration) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while tx.send(HearInput::Audio { frame: quiet(RATE), speakers: Vec::new() }).await.is_ok() {
            tokio::time::sleep(pace).await;
        }
    })
}

/// A busy flag for the echo gate.
fn busy() -> (Arc<AtomicBool>, EchoGate) {
    let flag = Arc::new(AtomicBool::new(false));
    (Arc::clone(&flag), EchoGate::new().with(flag))
}

fn words(range: std::ops::RangeInclusive<usize>) -> String {
    range.map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ")
}
