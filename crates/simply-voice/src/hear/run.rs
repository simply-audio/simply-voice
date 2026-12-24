//! Hear's task: the input channel, the provider's sessions and a timer
//! around the [`Listener`]. The session handling (reopen with backoff, the
//! idle timer, the swap between turns) comes from lumina-daemon's
//! `hearing::run`; the session per hold and its drain from desktop-agent's
//! trigger.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use super::input::{Counters, InputRx};
use super::listener::{Listener, Step};
use super::{EchoGate, EchoPolicy, HearConfig, HearEvent, HearInput, MakeDetector, UtteranceTiming, BACKLOG, IDLE_GAP, REOPEN_FIRST, REOPEN_MAX};
use crate::audio::{samples_in, FRAME};
use crate::providers::SttProfile;
use crate::{SttEvent, SttInput, SttSession, StreamingStt, StreamingSttConfig};

type Opening = Pin<Box<dyn Future<Output = anyhow::Result<SttSession>> + Send>>;
type Swap = (Arc<dyn StreamingStt>, SttProfile);

/// Build the session config for `stt` from `cfg`.
fn stt_config(cfg: &HearConfig, rate: u32) -> StreamingSttConfig {
    StreamingSttConfig::new(rate)
        .with_languages(cfg.languages.iter().cloned())
        .with_context_bias(cfg.context_bias.iter().cloned())
}

/// Open a session on `stt` after `wait`.
fn open_after(stt: Arc<dyn StreamingStt>, cfg: &HearConfig, wait: Duration) -> Opening {
    let rate = stt.caps().sample_rate;
    let stt_cfg = stt_config(cfg, rate);
    Box::pin(async move {
        tokio::time::sleep(wait).await;
        stt.open(stt_cfg).await
    })
}

/// The time on tokio's clock, so a test that pauses it steers Hear too.
fn now() -> Instant {
    tokio::time::Instant::now().into_std()
}

/// What woke the task.
enum Wake<S> {
    Event(Option<SttEvent>),
    Drain(Option<SttEvent>),
    Reopened(anyhow::Result<SttSession>),
    SwapOpened(anyhow::Result<SttSession>),
    Swap(Option<Swap>),
    Timing(Option<Option<UtteranceTiming>>),
    Input(Option<HearInput<S>>),
    Tick,
}

pub(super) struct Driver<S> {
    cfg: HearConfig,
    gate: EchoGate,
    make: MakeDetector,
    out: mpsc::UnboundedSender<HearEvent<S>>,
    stats: Arc<Counters>,

    stt: Arc<dyn StreamingStt>,
    listener: Listener<S>,
    /// The current session: kept open, or the hold's own.
    session: Option<SttSession>,
    /// Sessions a release closed, oldest first, still sending their words.
    draining: VecDeque<mpsc::Receiver<SttEvent>>,
    /// A kept session is being opened (or reopened after a loss).
    reopen: Option<Opening>,
    /// The kept session has been open before: a reopen is news.
    was_open: bool,
    backoff: Duration,
    /// Inputs for a kept session that is being reopened.
    backlog: VecDeque<SttInput>,
    backlog_samples: usize,
    /// A provider being swapped in: its session opening, then opened and
    /// waiting for no turn to be open.
    swap_opening: Option<(Swap, Opening)>,
    swap_ready: Option<(Swap, Option<SttSession>)>,
    last_frame: Instant,
}

impl<S: Clone + Eq + Send + 'static> Driver<S> {
    pub fn new(
        cfg: HearConfig,
        stt: Arc<dyn StreamingStt>,
        profile: SttProfile,
        gate: EchoGate,
        make: MakeDetector,
        out: mpsc::UnboundedSender<HearEvent<S>>,
        stats: Arc<Counters>,
    ) -> Self {
        let listener = Listener::new(&cfg, stt.caps(), profile, make());
        let reopen = (!listener.per_hold()).then(|| open_after(Arc::clone(&stt), &cfg, Duration::ZERO));
        Self {
            cfg,
            gate,
            make,
            out,
            stats,
            stt,
            listener,
            session: None,
            draining: VecDeque::new(),
            reopen,
            was_open: false,
            backoff: REOPEN_FIRST,
            backlog: VecDeque::new(),
            backlog_samples: 0,
            swap_opening: None,
            swap_ready: None,
            last_frame: now(),
        }
    }

    fn closed(&self) -> bool {
        self.cfg.echo == EchoPolicy::WhileBusy && self.gate.is_closed()
    }

    pub async fn run(
        mut self,
        mut input: InputRx<S>,
        mut swaps: mpsc::UnboundedReceiver<Swap>,
        mut timings: mpsc::UnboundedReceiver<Option<UtteranceTiming>>,
    ) {
        let mut swaps_open = true;
        let mut timings_open = true;
        let mut timer = tokio::time::interval(FRAME);
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            let wake = {
                let Self { session, draining, reopen, swap_opening, .. } = &mut self;
                tokio::select! {
                    // Events first: a steady stream of frames must not starve them.
                    biased;
                    // A timing set first applies to what is heard after it.
                    timing = timings.recv(), if timings_open => Wake::Timing(timing),
                    ev = async { session.as_mut().expect("guarded").1.recv().await }, if session.is_some() => Wake::Event(ev),
                    ev = async { draining.front_mut().expect("guarded").recv().await }, if !draining.is_empty() => Wake::Drain(ev),
                    opened = async { reopen.as_mut().expect("guarded").await }, if reopen.is_some() => Wake::Reopened(opened),
                    opened = async { swap_opening.as_mut().expect("guarded").1.as_mut().await }, if swap_opening.is_some() => Wake::SwapOpened(opened),
                    next = swaps.recv(), if swaps_open => Wake::Swap(next),
                    inp = input.rx.recv() => Wake::Input(inp),
                    _ = timer.tick() => Wake::Tick,
                }
            };
            let t = now();
            let closed = self.closed();
            let steps = match wake {
                Wake::Event(Some(ev)) => self.listener.on_event(ev, t, closed),
                Wake::Event(None) => self.lost(t),
                Wake::Drain(Some(ev)) => {
                    self.listener.on_drain_event(ev);
                    Vec::new()
                }
                Wake::Drain(None) => {
                    self.draining.pop_front();
                    self.listener.on_drained(t)
                }
                Wake::Reopened(opened) => self.reopened(opened).await,
                Wake::SwapOpened(opened) => {
                    let (swap, _) = self.swap_opening.take().expect("guarded");
                    match opened {
                        Ok(session) => self.swap_ready = Some((swap, Some(session))),
                        Err(e) => tracing::error!(error = %format!("{e:#}"), "STT provider not swapped: its session did not open; hearing goes on as it was"),
                    }
                    Vec::new()
                }
                Wake::Swap(Some(swap)) => {
                    // A later swap replaces one not yet taken over.
                    self.swap_ready = None;
                    self.swap_opening = None;
                    if self.cfg.policy == super::Policy::HoldToTalk && swap.1.session_per_utterance {
                        self.swap_ready = Some((swap, None));
                    } else {
                        let opening = open_after(Arc::clone(&swap.0), &self.cfg, Duration::ZERO);
                        self.swap_opening = Some((swap, opening));
                    }
                    Vec::new()
                }
                Wake::Swap(None) => {
                    swaps_open = false;
                    Vec::new()
                }
                Wake::Timing(Some(timing)) => {
                    self.listener.set_next_timing(timing);
                    Vec::new()
                }
                Wake::Timing(None) => {
                    timings_open = false;
                    Vec::new()
                }
                Wake::Input(None) => return,
                Wake::Input(Some(HearInput::Audio { frame, speakers })) => {
                    self.last_frame = t;
                    self.listener.on_audio(&frame, &speakers, t, closed)
                }
                Wake::Input(Some(HearInput::Press)) => self.listener.on_press(t),
                Wake::Input(Some(HearInput::Release)) => self.listener.on_release(t),
                Wake::Tick if t.duration_since(self.last_frame) >= IDLE_GAP => self.listener.on_idle(t, closed),
                Wake::Tick => Vec::new(),
            };
            self.execute(steps).await;
            let steps = self.listener.on_tick(now(), self.closed());
            self.execute(steps).await;
            self.maybe_swap();
            self.stats.turns_in_flight.store(self.listener.owed(), Ordering::Relaxed);
        }
    }

    /// The current session closed under Hear.
    fn lost(&mut self, t: Instant) -> Vec<Step<S>> {
        self.session = None;
        let steps = self.listener.on_lost(t);
        if !self.listener.per_hold() {
            tracing::warn!("STT session closed; reopening");
            self.reopen = Some(open_after(Arc::clone(&self.stt), &self.cfg, Duration::ZERO));
            self.backoff = REOPEN_FIRST;
        } else {
            tracing::warn!("speech recognition session closed while the key was held");
        }
        steps
    }

    async fn reopened(&mut self, opened: anyhow::Result<SttSession>) -> Vec<Step<S>> {
        self.reopen = None;
        match opened {
            Ok(session) => {
                let news = std::mem::replace(&mut self.was_open, true);
                self.session = Some(session);
                self.backoff = REOPEN_FIRST;
                let backlog: Vec<SttInput> = self.backlog.drain(..).collect();
                self.backlog_samples = 0;
                for input in backlog {
                    self.send(input).await;
                }
                if news {
                    tracing::info!("STT session reopened");
                    self.stats.reopens.fetch_add(1, Ordering::Relaxed);
                    return vec![Step::Out(HearEvent::SttReopened)];
                }
                Vec::new()
            }
            Err(e) => {
                tracing::error!(error = %format!("{e:#}"), retry_in_s = self.backoff.as_secs(), "STT session did not open");
                self.reopen = Some(open_after(Arc::clone(&self.stt), &self.cfg, self.backoff));
                self.backoff = (self.backoff * 2).min(REOPEN_MAX);
                Vec::new()
            }
        }
    }

    async fn execute(&mut self, steps: Vec<Step<S>>) {
        let mut queue: VecDeque<Step<S>> = steps.into();
        while let Some(step) = queue.pop_front() {
            match step {
                Step::Out(ev) => {
                    // Nobody reading is no reason to stop hearing.
                    let _ = self.out.send(ev);
                }
                Step::Stt(input) => self.send(input).await,
                Step::Open => {
                    let rate = self.stt.caps().sample_rate;
                    match self.stt.open(stt_config(&self.cfg, rate)).await {
                        Ok(session) => self.session = Some(session),
                        Err(e) => {
                            for s in self.listener.on_open_failed(format!("{e:#}")).into_iter().rev() {
                                queue.push_front(s);
                            }
                        }
                    }
                }
                Step::Close => match self.session.take() {
                    Some((tx, rx)) => {
                        drop(tx); // the end of input: the session finishes and closes
                        self.draining.push_back(rx);
                    }
                    None => {
                        // Gone already: an empty, closed channel drains at once.
                        let (_, rx) = mpsc::channel(1);
                        self.draining.push_back(rx);
                    }
                },
                Step::Abandon => self.session = None,
                Step::DropDrain => {
                    self.draining.pop_front();
                }
            }
        }
    }

    /// Send to the current session; a kept session being reopened gets it
    /// later.
    async fn send(&mut self, input: SttInput) {
        let audio = matches!(input, SttInput::Audio(_));
        match &self.session {
            Some((tx, _)) => {
                if tx.send(input).await.is_err() {
                    tracing::warn!("STT session stopped taking audio");
                } else if audio {
                    self.stats.frames_sent.fetch_add(1, Ordering::Relaxed);
                }
            }
            None if !self.listener.per_hold() => self.keep(input),
            None => {}
        }
    }

    /// Keep `input` for the session being reopened, dropping the oldest
    /// audio past [`BACKLOG`].
    fn keep(&mut self, input: SttInput) {
        if let SttInput::Audio(chunk) = &input {
            self.backlog_samples += chunk.data.len() / 2;
        }
        self.backlog.push_back(input);
        let cap = samples_in(BACKLOG, self.stt.caps().sample_rate);
        let frame = samples_in(FRAME, self.stt.caps().sample_rate).max(1);
        while self.backlog_samples > cap {
            match self.backlog.pop_front() {
                Some(SttInput::Audio(chunk)) => {
                    let n = chunk.data.len() / 2;
                    self.backlog_samples -= n;
                    self.stats.backlog_dropped.fetch_add(n.div_ceil(frame) as u64, Ordering::Relaxed);
                }
                Some(SttInput::EndOfTurn | SttInput::Flush) => {}
                None => break,
            }
        }
    }

    /// Between turns (or with a kept session lost), a swapped-in provider
    /// takes over; the old session closes as it drops.
    fn maybe_swap(&mut self) {
        if self.swap_ready.is_none() || !self.draining.is_empty() {
            return;
        }
        let lost = !self.listener.per_hold() && self.session.is_none();
        if !(lost || self.listener.idle()) {
            return;
        }
        let ((stt, profile), session) = self.swap_ready.take().expect("checked");
        tracing::info!(ends_turns = stt.caps().ends_turns, "STT provider swapped");
        let timing = self.listener.next_timing();
        self.listener = Listener::new(&self.cfg, stt.caps(), profile, (self.make)());
        // A timing not yet used is for the next utterance, the new provider's.
        self.listener.set_next_timing(timing);
        self.stt = stt;
        self.session = session;
        self.reopen = None;
        self.was_open = self.session.is_some();
        self.backoff = REOPEN_FIRST;
        if !self.backlog.is_empty() {
            let frame = samples_in(FRAME, self.stt.caps().sample_rate).max(1);
            self.stats.backlog_dropped.fetch_add(self.backlog_samples.div_ceil(frame) as u64, Ordering::Relaxed);
            self.backlog.clear();
            self.backlog_samples = 0;
        }
        if self.session.is_none() && !self.listener.per_hold() {
            // Its session went (or never came): open one as after a loss.
            self.reopen = Some(open_after(Arc::clone(&self.stt), &self.cfg, Duration::ZERO));
        }
        let _ = self.out.send(HearEvent::SttSwapped);
    }
}
