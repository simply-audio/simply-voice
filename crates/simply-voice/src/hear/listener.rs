//! The turn policy: a synchronous state machine with no I/O, clocked by its
//! caller. Every input (a frame, a provider event, a press, a tick) returns
//! the [`Step`]s to take, in order: what to send the provider, what to tell
//! the host, and, for a session per hold, when to open and close it.
//!
//! Hands-free merges two hosts' pipelines: the provider-turn tracking, the
//! early close, `Pending` turns for a batch provider, the silence tail and
//! the barge-in triggers come from lumina's `Listener`; the Kyutai hold, the
//! echo gate and the `Listening`/`Partial` events from desktop-agent's
//! `hands_free`. Hold-to-talk is desktop-agent's `hold_to_talk`, with a kept
//! session for providers that don't want one per hold.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::audio::{pcm16_bytes, samples_in, FRAME};
use crate::providers::SttProfile;
use crate::vad::{SpeechDetector, VadEvent};
use crate::{AudioChunk, SttCaps, SttEvent, SttInput, TurnEnd};

use super::text::{has_words, Text};
use super::{
    BargeInTrigger, Discard, HearConfig, HearEvent, Policy, Timing, Utterance, UtteranceMarks, UtteranceTiming, SAME_SPEECH,
};

/// Something to do next.
#[derive(Debug)]
pub(crate) enum Step<S> {
    /// Send to the current session.
    Stt(SttInput),
    /// Open a fresh session for the hold now (a session per hold). On
    /// failure, call [`Listener::on_open_failed`].
    Open,
    /// End the current session's input; its remaining events belong to the
    /// oldest release ([`Listener::on_drain_event`], [`Listener::on_drained`]).
    Close,
    /// Drop the current session without waiting for its words.
    Abandon,
    /// Stop waiting for the oldest closed session: drop it.
    DropDrain,
    /// Tell the host.
    Out(HearEvent<S>),
}

/// The barge-in triggers, unpacked.
#[derive(Debug, Clone, Copy, Default)]
struct Triggers {
    press: bool,
    sustained: Option<Duration>,
    words: bool,
}

impl Triggers {
    fn new(list: &[BargeInTrigger]) -> Self {
        let mut t = Self::default();
        for trigger in list {
            match *trigger {
                BargeInTrigger::Press => t.press = true,
                BargeInTrigger::SustainedSpeech(d) => t.sustained = Some(d),
                BargeInTrigger::Words => t.words = true,
            }
        }
        t
    }
}

/// An utterance a batch provider owes: the detector ended it and its audio
/// went with `EndOfTurn`; each `TurnEnded` answers the oldest.
#[derive(Debug)]
struct Pending<S> {
    speakers: Vec<S>,
    /// Its speech barged in already.
    barged: bool,
    last_loud: Option<Instant>,
    speech_end: Instant,
    /// The echo gate closed while it was owed: its answer is dropped.
    dropped: bool,
}

/// The push-to-talk key is down.
#[derive(Debug, Default)]
struct Held {
    text: Text,
    /// Samples heard since the press, the pre-roll not included.
    samples: usize,
    /// Anything went to the session.
    sent: bool,
    /// The session closed under the hold.
    lost: bool,
}

/// What a release waits for before its utterance is complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wait {
    /// Its own session, closed, to finish (a session per hold).
    Drain,
    /// The batch provider's answer to its `EndOfTurn`.
    Answer,
    /// The turn-ending provider's end of turn, or its quiet.
    Provider,
}

/// A released hold whose text is still coming.
#[derive(Debug)]
struct Release<S> {
    text: Text,
    speakers: Vec<S>,
    last_loud: Option<Instant>,
    released: Instant,
    deadline: Instant,
    wait: Wait,
    /// False for a discarded tap on a kept session: the provider's answer is
    /// awaited only so it isn't mistaken for the next hold's.
    keep: bool,
    /// The provider ended the turn: complete once this many samples were fed.
    hold_until: Option<u64>,
}

pub(crate) struct Listener<S> {
    hold_mode: bool,
    /// A fresh session per hold.
    per_hold: bool,
    ends_turns: bool,
    on_demand_flush: bool,
    profile: SttProfile,
    rate: u32,
    timing: Timing,
    triggers: Triggers,
    detector: Box<dyn SpeechDetector>,
    /// The next utterance's timing, until its speech is over.
    next_timing: Option<UtteranceTiming>,

    // What was heard.
    heard: Vec<S>,
    last_loud: Option<Instant>,
    /// Silence goes to a turn-ending provider until then.
    tail_until: Option<Instant>,
    /// The detector hears speech.
    speaking: bool,
    /// The detector last called speech over, in the turn being assembled.
    speech_end: Option<Instant>,
    /// The detector heard the current speech start then, and it hasn't
    /// barged in yet.
    talking_since: Option<Instant>,
    /// Barge-in already sent for the turn being assembled.
    barged: bool,

    // The provider's turn (one that ends turns).
    open: bool,
    /// `Transcribing` already sent for the open provider turn.
    transcribing: bool,
    /// The provider predicted the open turn's end, and the speaker hasn't
    /// gone on since.
    eager: Option<Instant>,
    /// Sent [`SttInput::Flush`] after both `speech_end` and `EagerEnd`;
    /// waiting for [`SttEvent::Flushed`] to close the turn immediately.
    eager_flushing: bool,
    /// Hear ended the provider's open turn itself: its words until its
    /// `TurnEnded` are the closed turn's, and dropped.
    closed_early: bool,
    late: String,
    /// The provider's open turn was heard through a closed echo gate: its
    /// words are dropped up to its `TurnEnded`.
    muted: bool,

    // The hands-free utterance being assembled.
    /// `Listening` was sent and nothing has closed it yet.
    listening: bool,
    text: Text,
    /// The provider ended the turn: final once this many samples were fed.
    hold_until: Option<u64>,
    pending: VecDeque<Pending<S>>,
    /// Samples sent to the provider: the clock holds are measured on.
    fed: u64,
    gate_closed: bool,

    // Hold-to-talk.
    preroll: VecDeque<i16>,
    held: Option<Held>,
    releases: VecDeque<Release<S>>,
}

impl<S: Clone + Eq> Listener<S> {
    pub fn new(cfg: &HearConfig, caps: SttCaps, profile: SttProfile, detector: Box<dyn SpeechDetector>) -> Self {
        let hold_mode = cfg.policy == Policy::HoldToTalk;
        Self {
            hold_mode,
            per_hold: hold_mode && profile.session_per_utterance,
            ends_turns: caps.ends_turns,
            on_demand_flush: caps.on_demand_flush,
            profile,
            rate: caps.sample_rate,
            timing: cfg.timing,
            triggers: Triggers::new(&cfg.barge_in),
            detector,
            next_timing: None,
            heard: Vec::new(),
            last_loud: None,
            tail_until: None,
            speaking: false,
            speech_end: None,
            talking_since: None,
            barged: false,
            open: false,
            transcribing: false,
            eager: None,
            eager_flushing: false,
            closed_early: false,
            late: String::new(),
            muted: false,
            listening: false,
            text: Text::default(),
            hold_until: None,
            pending: VecDeque::new(),
            fed: 0,
            gate_closed: false,
            preroll: VecDeque::new(),
            held: None,
            releases: VecDeque::new(),
        }
    }

    /// Hear the next utterance with `timing` (`None`: the configured one).
    pub fn set_next_timing(&mut self, timing: Option<UtteranceTiming>) {
        self.next_timing = timing;
        if !self.hold_mode {
            self.detector.set_end_silence(timing.and_then(|t| t.end_silence));
        }
    }

    /// The timing set for the next utterance and not yet used.
    pub fn next_timing(&self) -> Option<UtteranceTiming> {
        self.next_timing
    }

    /// An utterance's speech is over: the next one has the configured timing.
    fn timing_used(&mut self) {
        if self.next_timing.is_some() {
            self.set_next_timing(None);
        }
    }

    /// How long a turn the provider ended is held.
    fn hold(&self) -> Duration {
        self.next_timing.and_then(|t| t.hold).unwrap_or(self.profile.hold)
    }

    /// The policy wants a fresh session per hold, never a kept one.
    pub fn per_hold(&self) -> bool {
        self.per_hold
    }

    /// No turn is open or owed: nothing heard is waiting to come out.
    pub fn idle(&self) -> bool {
        !self.speaking
            && !self.open
            && !self.transcribing
            && !self.listening
            && self.hold_until.is_none()
            && self.pending.is_empty()
            && self.held.is_none()
            && self.releases.is_empty()
    }

    /// Utterances started and not yet out.
    pub fn owed(&self) -> usize {
        usize::from(self.listening)
            + self.pending.iter().filter(|p| !p.dropped).count()
            + usize::from(self.held.is_some())
            + self.releases.iter().filter(|r| r.keep).count()
    }

    fn samples(&self, d: Duration) -> usize {
        samples_in(d, self.rate)
    }

    fn send_audio(&mut self, samples: &[i16], out: &mut Vec<Step<S>>) {
        self.fed += samples.len() as u64;
        out.push(Step::Stt(SttInput::Audio(AudioChunk::new(pcm16_bytes(samples)))));
    }

    fn send_silence(&mut self, out: &mut Vec<Step<S>>) {
        let frame = vec![0i16; self.samples(FRAME)];
        self.send_audio(&frame, out);
    }

    fn hear(&mut self, speakers: &[S], now: Instant) {
        for s in speakers {
            if !self.heard.contains(s) {
                self.heard.push(s.clone());
            }
        }
        if !speakers.is_empty() {
            self.last_loud = Some(now);
        }
    }

    // -----------------------------------------------------------------------
    // Inputs
    // -----------------------------------------------------------------------

    /// One frame, `speakers` loud in it, arrived at `now`; `closed`: the
    /// echo gate.
    pub fn on_audio(&mut self, frame: &[i16], speakers: &[S], now: Instant, closed: bool) -> Vec<Step<S>> {
        let mut out = Vec::new();
        if self.hold_mode {
            self.hold_audio(frame, speakers, now, closed, &mut out);
            return out;
        }
        self.sync_gate(closed, &mut out);
        if closed {
            // The provider measures silence in what it hears: zeros, not
            // nothing, keep its clock running.
            if self.ends_turns {
                self.send_audio(&vec![0; frame.len()], &mut out);
            }
            return out;
        }
        self.hear(speakers, now);
        let audible = frame.iter().any(|s| *s != 0);
        if audible {
            self.tail_until = Some(now + self.profile.silence_tail);
        }
        if self.ends_turns && (audible || self.wants_silence(now)) {
            self.send_audio(frame, &mut out);
        }
        if let Some(ev) = self.detector.frame(frame, now) {
            self.on_vad(ev, speakers, now, &mut out);
        }
        if audible {
            self.sustained(now, &mut out);
        }
        self.check_hold(now, &mut out);
        out
    }

    /// No frame for a while: the time up to `now` passes as silence.
    pub fn on_idle(&mut self, now: Instant, closed: bool) -> Vec<Step<S>> {
        let mut out = Vec::new();
        if self.hold_mode {
            if self.releases.iter().any(|r| r.wait == Wait::Provider) {
                self.send_silence(&mut out);
            }
            self.settle_releases(now, &mut out);
            return out;
        }
        self.sync_gate(closed, &mut out);
        if closed {
            return out;
        }
        if self.wants_silence(now) {
            self.send_silence(&mut out);
        }
        if let Some(ev) = self.detector.silence(now) {
            self.on_vad(ev, &[], now, &mut out);
        }
        self.check_hold(now, &mut out);
        out
    }

    /// One event from the current session.
    pub fn on_event(&mut self, ev: SttEvent, now: Instant, closed: bool) -> Vec<Step<S>> {
        let mut out = Vec::new();
        if self.hold_mode {
            self.hold_event(ev, now, &mut out);
            return out;
        }
        self.sync_gate(closed, &mut out);
        if !self.ends_turns {
            self.batch_event(ev, now, &mut out);
        } else if closed || self.muted {
            self.muted_event(ev, closed);
        } else {
            self.provider_event(ev, now, &mut out);
        }
        out
    }

    /// Time has passed: Hear's own end of a turn, and the releases' deadlines.
    pub fn on_tick(&mut self, now: Instant, closed: bool) -> Vec<Step<S>> {
        let mut out = Vec::new();
        if self.hold_mode {
            self.settle_releases(now, &mut out);
            return out;
        }
        self.sync_gate(closed, &mut out);
        if self.close_at().is_some_and(|at| now >= at) && !self.text.is_empty() {
            self.end_turn(TurnEnd::Requested, now, &mut out);
            // The provider's turn stays open until its own end.
            self.closed_early = true;
        }
        out
    }

    /// The push-to-talk key went down.
    pub fn on_press(&mut self, _now: Instant) -> Vec<Step<S>> {
        let mut out = Vec::new();
        if self.hold_mode && self.held.is_some() {
            return out; // a repeated press while held
        }
        if self.triggers.press {
            out.push(Step::Out(HearEvent::BargeIn));
        }
        if !self.hold_mode {
            return out;
        }
        out.push(Step::Out(HearEvent::Listening));
        self.heard.clear();
        self.last_loud = None;
        if self.per_hold {
            out.push(Step::Open);
        }
        let pre: Vec<i16> = self.preroll.drain(..).collect();
        let sent = !pre.is_empty();
        if sent {
            self.send_audio(&pre, &mut out);
        }
        self.held = Some(Held { sent, ..Held::default() });
        out
    }

    /// The push-to-talk key came up.
    pub fn on_release(&mut self, now: Instant) -> Vec<Step<S>> {
        let mut out = Vec::new();
        let Some(held) = self.held.take().filter(|_| self.hold_mode) else { return out };
        self.timing_used();
        let speakers = std::mem::take(&mut self.heard);
        let last_loud = self.last_loud.take();
        if held.lost {
            if self.per_hold {
                out.push(Step::Abandon);
            }
            let why = "the speech recognition session closed".to_string();
            out.push(Step::Out(HearEvent::Discarded(Discard::Failed(why))));
            return out;
        }
        let discard = if held.samples == 0 {
            Some(Discard::NoAudio)
        } else if held.samples < self.samples(self.timing.min_hold) {
            Some(Discard::ShortTap)
        } else {
            None
        };
        let wait = match (self.per_hold, self.ends_turns) {
            (true, _) => Wait::Drain,
            (false, true) => Wait::Provider,
            (false, false) => Wait::Answer,
        };
        let deadline = now + self.timing.drain_timeout;
        let release = |text, keep| Release {
            text,
            speakers,
            last_loud,
            released: now,
            deadline,
            wait,
            keep,
            hold_until: None,
        };
        if let Some(why) = discard {
            if self.per_hold {
                // Dropping the session closes it; nothing waits for its words.
                out.push(Step::Abandon);
            } else if held.sent {
                // A kept session heard the tap: its answer must not join the
                // next hold.
                out.push(Step::Stt(SttInput::EndOfTurn));
                if self.on_demand_flush && wait == Wait::Provider {
                    out.push(Step::Stt(SttInput::Flush));
                }
                self.releases.push_back(release(Text::default(), false));
            }
            out.push(Step::Out(HearEvent::Discarded(why)));
            return out;
        }
        out.push(Step::Out(HearEvent::Transcribing));
        let flush = vec![0i16; self.samples(self.profile.flush)];
        if !flush.is_empty() {
            self.send_audio(&flush, &mut out);
        }
        out.push(Step::Stt(SttInput::EndOfTurn));
        if self.on_demand_flush && wait == Wait::Provider {
            out.push(Step::Stt(SttInput::Flush));
        }
        if self.per_hold {
            out.push(Step::Close);
        }
        self.releases.push_back(release(held.text, true));
        self.settle_releases(now, &mut out);
        out
    }

    /// The session [`Step::Open`] asked for didn't open.
    pub fn on_open_failed(&mut self, why: String) -> Vec<Step<S>> {
        self.held = None;
        self.heard.clear();
        self.last_loud = None;
        vec![Step::Out(HearEvent::Discarded(Discard::Failed(why)))]
    }

    /// An event from the oldest closed session (a session per hold).
    pub fn on_drain_event(&mut self, ev: SttEvent) {
        if let Some(r) = self.releases.front_mut() {
            r.text.absorb(&ev);
        }
    }

    /// The oldest closed session has finished.
    pub fn on_drained(&mut self, now: Instant) -> Vec<Step<S>> {
        let mut out = Vec::new();
        if let Some(r) = self.releases.pop_front() {
            Self::finish_release(r, now, &mut out);
        }
        out
    }

    /// The current session is gone: what it owed ends with what was heard.
    pub fn on_lost(&mut self, now: Instant) -> Vec<Step<S>> {
        let mut out = Vec::new();
        if self.hold_mode {
            if let Some(h) = self.held.as_mut() {
                h.lost = true;
            }
            if !self.per_hold {
                for r in std::mem::take(&mut self.releases) {
                    Self::finish_release(r, now, &mut out);
                }
            }
            self.open = false;
            return out;
        }
        if std::mem::take(&mut self.closed_early) {
            self.drop_late();
        }
        self.muted = false;
        if self.listening {
            tracing::warn!("STT connection lost mid-turn; the turn ends with what was heard");
            self.end_turn(TurnEnd::ConnectionLost, now, &mut out);
        }
        self.open = false;
        self.transcribing = false;
        self.eager = None;
        self.eager_flushing = false;
        for p in std::mem::take(&mut self.pending) {
            if !p.dropped {
                let text = std::mem::take(&mut self.text).shown();
                out.push(Self::utterance(text, p.speakers, p.last_loud, p.speech_end, now));
            }
        }
        self.text = Text::default();
        out
    }

    // -----------------------------------------------------------------------
    // Hands-free
    // -----------------------------------------------------------------------

    /// Silent frames go to the provider now.
    fn wants_silence(&self, now: Instant) -> bool {
        self.ends_turns
            && (self.open || self.speaking || self.hold_until.is_some() || self.tail_until.is_some_and(|t| now < t))
    }

    /// The echo gate opened or closed since the last input.
    fn sync_gate(&mut self, closed: bool, out: &mut Vec<Step<S>>) {
        if closed == self.gate_closed {
            return;
        }
        self.gate_closed = closed;
        if !closed {
            return;
        }
        // What was being heard is not for the host: the host's own voice or
        // actions may be in it.
        let mut owed = usize::from(self.listening);
        for p in self.pending.iter_mut().filter(|p| !p.dropped) {
            p.dropped = true;
            owed += 1;
        }
        self.listening = false;
        self.text = Text::default();
        self.hold_until = None;
        self.heard.clear();
        self.last_loud = None;
        self.speaking = false;
        self.talking_since = None;
        self.speech_end = None;
        self.eager = None;
        self.eager_flushing = false;
        self.transcribing = false;
        self.barged = false;
        self.detector.reset();
        if std::mem::take(&mut self.closed_early) {
            self.late.clear();
        }
        self.muted = self.open;
        for _ in 0..owed {
            out.push(Step::Out(HearEvent::Discarded(Discard::Interrupted)));
        }
    }

    fn listen(&mut self, out: &mut Vec<Step<S>>) {
        if !self.listening {
            self.listening = true;
            out.push(Step::Out(HearEvent::Listening));
        }
    }

    fn on_vad(&mut self, ev: VadEvent, speakers: &[S], now: Instant, out: &mut Vec<Step<S>>) {
        match ev {
            VadEvent::SpeechStart => {
                let same_speech =
                    self.open || self.speech_end.is_some_and(|end| now.duration_since(end) < SAME_SPEECH);
                if !self.ends_turns || !same_speech {
                    // This speech's speakers from its start, as heard in the
                    // frame that started it.
                    self.heard = speakers.to_vec();
                    self.last_loud = (!speakers.is_empty()).then_some(now);
                }
                self.speaking = true;
                self.talking_since = Some(now);
                self.went_on();
                if !self.ends_turns {
                    self.listen(out);
                }
            }
            VadEvent::SpeechChunk(_) => {}
            VadEvent::SpeechEnd(samples) => {
                self.speaking = false;
                self.speech_end = Some(now);
                if self.talking_since.take().is_some() && self.triggers.sustained.is_some() {
                    tracing::debug!("hear: speech too short to barge in");
                }
                if self.ends_turns {
                    out.push(Step::Stt(SttInput::EndOfTurn));
                    if self.open && !self.transcribing {
                        self.transcribing = true;
                        out.push(Step::Out(HearEvent::Transcribing));
                    }
                    self.maybe_eager_flush(out);
                    return;
                }
                tracing::debug!(samples = samples.len(), "speech ended, transcribing");
                self.timing_used();
                self.listening = false;
                self.pending.push_back(Pending {
                    speakers: std::mem::take(&mut self.heard),
                    barged: std::mem::take(&mut self.barged),
                    last_loud: self.last_loud.take(),
                    speech_end: now,
                    dropped: false,
                });
                self.send_audio(&samples, out);
                out.push(Step::Stt(SttInput::EndOfTurn));
                out.push(Step::Out(HearEvent::Transcribing));
            }
        }
    }

    /// The current speech has gone on long enough: barge in.
    fn sustained(&mut self, now: Instant, out: &mut Vec<Step<S>>) {
        let Some(limit) = self.triggers.sustained else { return };
        let Some(since) = self.talking_since.filter(|_| self.speaking) else { return };
        if now.duration_since(since) < limit {
            return;
        }
        tracing::debug!("hear: sustained speech barges in");
        self.talking_since = None;
        self.barged = true;
        out.push(Step::Out(HearEvent::BargeIn));
    }

    /// The turn's first real words: barge in, unless it did already.
    fn words(&mut self, text: &str, out: &mut Vec<Step<S>>) {
        if !self.triggers.words || self.barged || !has_words(text) {
            return;
        }
        tracing::debug!("hear: words barge in");
        self.talking_since = None;
        self.barged = true;
        out.push(Step::Out(HearEvent::BargeIn));
    }

    /// When Hear ends the provider's open turn itself, if it may: once the
    /// detector heard the speech end and the provider predicted it, plus the
    /// profile's grace.
    fn close_at(&self) -> Option<Instant> {
        let grace = self.profile.early_grace?;
        if !self.ends_turns || !self.open || !self.listening || self.closed_early || self.speaking || self.muted {
            return None;
        }
        Some(self.speech_end?.max(self.eager?) + grace)
    }

    /// If the provider supports on-demand flush and both local speech end and
    /// `EagerEnd` have fired on an open turn, flush once so final words arrive
    /// without waiting for `early_grace`.
    fn maybe_eager_flush(&mut self, out: &mut Vec<Step<S>>) {
        if self.on_demand_flush
            && self.ends_turns
            && self.open
            && self.listening
            && !self.closed_early
            && !self.speaking
            && !self.muted
            && !self.eager_flushing
            && self.speech_end.is_some()
            && self.eager.is_some()
        {
            self.eager_flushing = true;
            out.push(Step::Stt(SttInput::Flush));
        }
    }

    /// The speaker went on after Hear ended the provider's turn: what the
    /// provider says next is the next turn.
    fn went_on(&mut self) {
        self.eager = None;
        self.eager_flushing = false;
        if std::mem::take(&mut self.closed_early) {
            self.drop_late();
        }
    }

    fn drop_late(&mut self) {
        let late = std::mem::take(&mut self.late);
        if !late.trim().is_empty() {
            tracing::info!(text = %late.trim(), "STT: words after the turn was taken; dropped");
        }
    }

    /// The provider's turn ended a while ago and the hold has been fed.
    fn check_hold(&mut self, now: Instant, out: &mut Vec<Step<S>>) {
        if self.hold_until.is_some_and(|until| self.fed >= until) {
            self.end_turn(TurnEnd::Silence, now, out);
        }
    }

    /// A provider event heard through a closed gate, or for a turn opened
    /// meanwhile: it moves the provider's state, nothing else.
    fn muted_event(&mut self, ev: SttEvent, closed: bool) {
        match ev {
            SttEvent::SpeechStarted => {
                self.open = true;
                self.muted = true;
            }
            SttEvent::Final(_) | SttEvent::Partial(_) if closed => {
                self.open = true;
                self.muted = true;
            }
            SttEvent::TurnEnded { .. } => {
                self.open = false;
                self.muted = false;
                self.eager = None;
                self.eager_flushing = false;
            }
            SttEvent::Error(e) => tracing::warn!(error = %e, "STT session error"),
            _ => {}
        }
    }

    fn provider_event(&mut self, ev: SttEvent, now: Instant, out: &mut Vec<Step<S>>) {
        match ev {
            SttEvent::SpeechStarted => {
                self.open = true;
                self.went_on();
                if self.next_timing.is_some_and(|t| t.hold.is_some()) && self.listening {
                    // Under a timing's own hold the speaker went on after a
                    // pause: the utterance goes on, and its next end of turn
                    // is held again. The profile's hold is not restarted.
                    self.hold_until = None;
                }
                self.listen(out);
            }
            SttEvent::Partial(_) if self.closed_early => {}
            SttEvent::Partial(p) => {
                tracing::debug!(text = %p, "STT partial");
                if self.text.absorb(&SttEvent::Partial(p)) && self.listening {
                    out.push(Step::Out(HearEvent::Partial(self.text.shown())));
                }
            }
            SttEvent::Final(t) if self.closed_early => self.late.push_str(&t),
            SttEvent::Final(t) => {
                // Text with no turn open opens one (a provider may send
                // trailing words as a turn of their own).
                self.open = true;
                self.listen(out);
                self.words(&t, out);
                self.text.absorb(&SttEvent::Final(t));
                out.push(Step::Out(HearEvent::Partial(self.text.shown())));
            }
            SttEvent::EagerEnd => {
                tracing::debug!("STT: the provider predicts the turn's end");
                if self.open && !self.closed_early {
                    self.eager.get_or_insert(now);
                    self.maybe_eager_flush(out);
                }
            }
            SttEvent::Resumed => {
                tracing::debug!("STT: the provider hears the speaker go on");
                self.went_on();
            }
            SttEvent::Flushed => {
                if self.eager_flushing {
                    self.eager_flushing = false;
                    if !self.closed_early && !self.text.is_empty() {
                        self.end_turn(TurnEnd::Requested, now, out);
                        self.closed_early = true;
                    }
                }
            }
            SttEvent::TurnEnded { .. } if self.closed_early => {
                // Hear ended this turn already.
                self.open = false;
                self.closed_early = false;
                self.eager = None;
                self.eager_flushing = false;
                self.drop_late();
            }
            SttEvent::TurnEnded { reason } => {
                self.open = false;
                self.transcribing = false;
                self.eager_flushing = false;
                if !self.listening {
                    return;
                }
                self.text.absorb(&SttEvent::TurnEnded { reason });
                let hold = self.samples(self.hold()) as u64;
                if hold == 0 {
                    self.end_turn(reason, now, out);
                } else {
                    // The last word may still follow (Kyutai's ASR delay).
                    self.hold_until.get_or_insert(self.fed + hold);
                    self.check_hold(now, out);
                }
            }
            SttEvent::Error(e) => tracing::warn!(error = %e, "STT session error"),
        }
    }

    fn batch_event(&mut self, ev: SttEvent, now: Instant, out: &mut Vec<Step<S>>) {
        match ev {
            SttEvent::Final(_) => {
                self.text.absorb(&ev);
            }
            SttEvent::TurnEnded { reason } => {
                let text = std::mem::take(&mut self.text).shown();
                let Some(p) = self.pending.pop_front() else {
                    tracing::debug!(?reason, "STT: an answer nothing was owed for");
                    return;
                };
                if p.dropped {
                    return;
                }
                // Too short to barge in, its words do with its transcript.
                if self.triggers.words && !p.barged && has_words(&text) {
                    out.push(Step::Out(HearEvent::BargeIn));
                }
                out.push(Self::utterance(text, p.speakers, p.last_loud, p.speech_end, now));
            }
            SttEvent::Error(e) => tracing::warn!(error = %e, "STT session error"),
            _ => {}
        }
    }

    /// The hands-free turn is over: its text, labelled with who was heard.
    fn end_turn(&mut self, reason: TurnEnd, now: Instant, out: &mut Vec<Step<S>>) {
        self.timing_used();
        let text = std::mem::take(&mut self.text).shown();
        self.listening = false;
        self.hold_until = None;
        self.eager = None;
        self.eager_flushing = false;
        self.transcribing = false;
        // A speech still going on is the next turn's: it barged in already,
        // unless it isn't sustained yet.
        self.barged = self.speaking && self.talking_since.is_none();
        let speech_end = self.speech_end.take().filter(|_| !self.speaking).unwrap_or(now);
        let speakers = std::mem::take(&mut self.heard);
        let last_loud = self.last_loud.take();
        if !text.is_empty() {
            tracing::info!(%text, ?reason, stt_ms = now.saturating_duration_since(speech_end).as_millis() as u64, "STT transcription");
        }
        out.push(Self::utterance(text, speakers, last_loud, speech_end, now));
    }

    fn utterance(text: String, speakers: Vec<S>, last_loud: Option<Instant>, speech_end: Instant, now: Instant) -> Step<S> {
        if text.is_empty() {
            return Step::Out(HearEvent::Discarded(Discard::Empty));
        }
        let marks = UtteranceMarks { last_loud, speech_end, transcribed: now };
        Step::Out(HearEvent::Utterance(Utterance { text, speakers, marks }))
    }

    // -----------------------------------------------------------------------
    // Hold-to-talk
    // -----------------------------------------------------------------------

    fn hold_audio(&mut self, frame: &[i16], speakers: &[S], now: Instant, closed: bool, out: &mut Vec<Step<S>>) {
        if self.held.is_some() {
            self.hear(speakers, now);
            self.send_audio(frame, out);
            let held = self.held.as_mut().expect("checked");
            held.samples += frame.len();
            held.sent = true;
            return;
        }
        // A kept provider still finishing a released hold hears the quiet
        // that ends it.
        if self.releases.iter().any(|r| r.wait == Wait::Provider) {
            self.send_audio(&vec![0; frame.len()], out);
        }
        if closed {
            // The host's own voice is no pre-roll.
            self.preroll.clear();
        } else {
            self.preroll.extend(frame);
            let excess = self.preroll.len().saturating_sub(self.samples(self.timing.hold_preroll));
            self.preroll.drain(..excess);
        }
        self.settle_releases(now, out);
    }

    fn hold_event(&mut self, ev: SttEvent, now: Instant, out: &mut Vec<Step<S>>) {
        match &ev {
            SttEvent::SpeechStarted | SttEvent::Final(_) => self.open = true,
            SttEvent::TurnEnded { .. } => self.open = false,
            _ => {}
        }
        // A kept session answers its releases first, in order.
        if !self.per_hold {
            let (hold, fed) = (self.samples(self.profile.hold) as u64, self.fed);
            if let Some(r) = self.releases.front_mut() {
                r.text.absorb(&ev);
                match ev {
                    SttEvent::TurnEnded { .. } => match r.wait {
                        Wait::Answer => {
                            let r = self.releases.pop_front().expect("checked");
                            Self::finish_release(r, now, out);
                        }
                        _ => {
                            r.hold_until.get_or_insert(fed + hold);
                        }
                    },
                    SttEvent::Flushed if r.wait == Wait::Provider => {
                        let r = self.releases.pop_front().expect("checked");
                        Self::finish_release(r, now, out);
                    }
                    _ => {}
                }
                self.settle_releases(now, out);
                return;
            }
        }
        if let Some(held) = self.held.as_mut() {
            if held.text.absorb(&ev) {
                out.push(Step::Out(HearEvent::Partial(held.text.shown())));
            }
        }
    }

    /// Complete the releases whose text is in, oldest first.
    fn settle_releases(&mut self, now: Instant, out: &mut Vec<Step<S>>) {
        while let Some(r) = self.releases.front() {
            let late = now >= r.deadline;
            let done = match r.wait {
                Wait::Drain | Wait::Answer => late,
                Wait::Provider => {
                    late || r.hold_until.is_some_and(|until| self.fed >= until)
                        || (r.hold_until.is_none() && !self.open && now >= r.released + self.profile.silence_tail)
                }
            };
            if !done {
                return;
            }
            if late {
                tracing::warn!("speech recognition did not finish within {:?}", self.timing.drain_timeout);
            }
            let r = self.releases.pop_front().expect("checked");
            if r.wait == Wait::Drain {
                out.push(Step::DropDrain);
            }
            Self::finish_release(r, now, out);
        }
    }

    fn finish_release(r: Release<S>, now: Instant, out: &mut Vec<Step<S>>) {
        if r.keep {
            out.push(Self::utterance(r.text.shown(), r.speakers, r.last_loud, r.released, now));
        }
    }
}
