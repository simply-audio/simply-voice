//! lumina-daemon's hearing tests (`hearing.rs`), ported. Its scripted
//! sessions are `ScriptedStt::manual`; `Hearing::Transcript` is
//! `HearEvent::Utterance`, `NothingSaid` is `Discarded(Empty)`, and the
//! lost session's `Error` is `SttReopened` once it is back. Lumina's
//! timing is its config: 300 ms of end silence, barge-in on 600 ms of
//! speech or words, no echo gate, and Voxtral's profile (its early close).
//! `fillers_are_not_words` lives beside `has_words`.

use std::time::Instant;

use tokio::sync::mpsc;

use super::*;
use crate::providers::profile::{BATCH, VOXTRAL};
use crate::testing::ScriptedSession;
use crate::vad::DetectorConfig;
use crate::{SttEvent, SttInput, TurnEnd};

const ANA: u64 = 1;
const BO: u64 = 2;
const END_SILENCE: Duration = Duration::from_millis(300);
const EARLY_GRACE: Duration = Duration::from_millis(250);
const SILENCE_TAIL: Duration = Duration::from_secs(1);

fn lumina() -> HearConfig {
    HearConfig {
        policy: Policy::HandsFree,
        detector: DetectorConfig { end_silence: END_SILENCE, ..DetectorConfig::default() },
        barge_in: vec![BargeInTrigger::SustainedSpeech(SUSTAINED_SPEECH), BargeInTrigger::Words],
        echo: EchoPolicy::None,
        ..HearConfig::default()
    }
}

fn silent() -> Frame {
    quiet(RATE)
}

fn loud_frame() -> Frame {
    loud(RATE)
}

struct Pipe {
    r: Rig<u64>,
    stt: Arc<ScriptedStt>,
    sessions: mpsc::UnboundedReceiver<ScriptedSession>,
}

async fn pipe(ends_turns: bool) -> (Pipe, ScriptedSession) {
    let (stt, mut sessions) = ScriptedStt::manual(ends_turns);
    let stt = Arc::new(stt);
    let profile = if ends_turns { VOXTRAL } else { BATCH };
    let r = rig(lumina(), Arc::clone(&stt) as Arc<dyn StreamingStt>, profile, EchoGate::new(), None);
    let scripted = tokio::time::timeout(Duration::from_secs(5), sessions.recv()).await.unwrap().unwrap();
    (Pipe { r, stt, sessions }, scripted)
}

impl Pipe {
    /// `n` frames, one per 20 ms as Discord ticks (the detector keeps the
    /// clock).
    async fn feed(&self, n: usize, chunk: fn() -> Frame, speakers: &[u64]) {
        for _ in 0..n {
            self.r.frame(chunk(), speakers).await;
            tokio::time::sleep(TICK).await;
        }
    }

    /// The next event that isn't `Listening` or `Partial` (lumina had none).
    async fn next(&mut self) -> HearEvent<u64> {
        loop {
            let ev = self.r.any().await;
            if !matches!(ev, HearEvent::Listening | HearEvent::Partial(_)) {
                return ev;
            }
        }
    }

    /// The next event that isn't a barge-in or a transcribing mark.
    async fn next_turn(&mut self) -> HearEvent<u64> {
        loop {
            let ev = self.next().await;
            if !matches!(ev, HearEvent::BargeIn | HearEvent::Transcribing) {
                return ev;
            }
        }
    }

    /// Nothing lumina would have sent is waiting.
    fn nothing(&mut self) -> bool {
        self.r.waiting().iter().all(|e| matches!(e, E::Listening | E::Partial(_)))
    }

    /// Nothing lumina would have sent arrives within `d`.
    async fn nothing_within(&mut self, d: Duration) -> bool {
        tokio::time::timeout(d, self.next()).await.is_err()
    }
}

fn drain(inputs: &mut mpsc::UnboundedReceiver<SttInput>) -> Vec<SttInput> {
    std::iter::from_fn(|| inputs.try_recv().ok()).collect()
}

fn is_silent(i: &SttInput) -> bool {
    matches!(i, SttInput::Audio(c) if c.data.iter().all(|b| *b == 0))
}

fn turn(ev: HearEvent<u64>) -> Utterance<u64> {
    match ev {
        HearEvent::Utterance(u) => u,
        other => panic!("not an utterance: {other:?}"),
    }
}

fn text_of(ev: HearEvent<u64>) -> E {
    e(&ev)
}

/// A provider that ends turns: its finals between `SpeechStarted` and
/// `TurnEnded` are one turn, labelled with everyone heard in it. Its speech
/// start doesn't barge in; its first words do, though the detector heard
/// too little to.
#[tokio::test]
async fn a_provider_turn_is_one_transcript_with_its_speakers() {
    let (mut p, s) = pipe(true).await;
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    // Too short for the detector to start: only the provider hears speech.
    p.feed(2, loud_frame, &[ANA]).await;
    p.feed(2, loud_frame, &[BO]).await;
    assert!(p.nothing(), "the provider's speech start doesn't barge in");
    for text in ["Hello", " there", ", Lumina."] {
        s.events.send(SttEvent::Final(text.into())).await.unwrap();
    }
    assert_eq!(p.next().await, HearEvent::BargeIn, "its first words barge in");
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    let u = turn(p.next_turn().await);
    assert_eq!(u.text, "Hello there, Lumina.");
    assert_eq!(u.speakers, [ANA, BO]);
    assert!(u.marks.last_loud.is_some() && u.marks.speech_end <= u.marks.transcribed);

    // The next turn starts with nobody heard.
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    s.events.send(SttEvent::Final("Bye.".into())).await.unwrap();
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    let u = turn(p.next_turn().await);
    assert_eq!(u.text, "Bye.");
    assert!(u.speakers.is_empty(), "{:?}", u.speakers);

    // A turn with no text says so.
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Timeout }).await.unwrap();
    assert_eq!(text_of(p.next_turn().await), E::Gone(Discard::Empty));
}

/// Speech the detector hears go on for `SUSTAINED_SPEECH` barges in, not
/// before; the turn's words later don't barge in again.
#[tokio::test]
async fn sustained_speech_barges_in_once_per_turn() {
    let (mut p, s) = pipe(true).await;
    let start = Instant::now();
    // The detector's 200 ms onset, then the sustained speech, then some.
    p.feed(45, loud_frame, &[ANA]).await;
    assert_eq!(p.next().await, HearEvent::BargeIn, "sustained speech barges in");
    let ticks = start.elapsed();
    assert!(ticks >= SUSTAINED_SPEECH + Duration::from_millis(200), "not before it is sustained: {ticks:?}");
    assert!(p.nothing(), "once");
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    s.events.send(SttEvent::Final("Hi".into())).await.unwrap();
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    let u = loop {
        let ev = p.next().await;
        assert_ne!(ev, HearEvent::BargeIn, "no second barge-in");
        if ev != HearEvent::Transcribing {
            break turn(ev);
        }
    };
    assert_eq!(u.text, "Hi");
    assert_eq!(u.speakers, [ANA]);
}

/// While a turn is open the provider gets a frame on every tick, silence
/// included; with no turn open and the tail over, silence isn't sent.
#[tokio::test]
async fn silence_reaches_the_provider_while_a_turn_is_open() {
    let (p, mut s) = pipe(true).await;
    p.feed(3, silent, &[]).await;
    assert!(drain(&mut s.inputs).is_empty(), "no speech yet: silence stays home");

    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    p.feed(2, loud_frame, &[ANA]).await;
    tokio::time::sleep(SILENCE_TAIL + TICK * 5).await;
    p.feed(5, silent, &[]).await;
    let sent = drain(&mut s.inputs);
    assert!(sent.len() >= 7, "every frame, past the tail: {} sent", sent.len());
    assert!(sent[2..].iter().all(is_silent));

    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    tokio::time::sleep(TICK * 3).await;
    drain(&mut s.inputs);
    p.feed(5, silent, &[]).await;
    assert!(drain(&mut s.inputs).is_empty(), "the turn is over");
}

/// The detector tells a turn-ending provider the speech is over too (Gemini
/// ends its turn on it; the others ignore it), after the speech and the
/// silence it measured.
#[tokio::test]
async fn the_vad_sends_end_of_turn_to_a_provider_that_ends_turns() {
    let (p, mut s) = pipe(true).await;
    p.feed(15, loud_frame, &[ANA]).await;
    assert!(!drain(&mut s.inputs).iter().any(|i| matches!(i, SttInput::EndOfTurn)), "not while speaking");
    p.feed(20, silent, &[]).await;
    let sent = drain(&mut s.inputs);
    let end = sent.iter().position(|i| matches!(i, SttInput::EndOfTurn)).expect("an EndOfTurn");
    assert!(end >= END_SILENCE.as_millis() as usize / 20, "after the end silence went out: {end} frames");
    assert_eq!(sent.iter().filter(|i| matches!(i, SttInput::EndOfTurn)).count(), 1, "once");
    assert!(sent[..end].iter().all(is_silent) && sent[end + 1..].iter().all(is_silent));
}

/// When the source stops ticking, Hear's timer sends the silence an open
/// turn needs.
#[tokio::test]
async fn the_timer_feeds_silence_when_no_frames_arrive() {
    let (p, mut s) = pipe(true).await;
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    p.feed(1, loud_frame, &[ANA]).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    let sent = drain(&mut s.inputs);
    assert!(sent.len() >= 5 && sent[1..].iter().all(is_silent), "{} sent", sent.len());
}

/// A provider that doesn't end turns: the detector ends the turn after its
/// end silence, sending the utterance and `EndOfTurn`, and the provider's
/// answer is that utterance's turn, with its speakers.
#[tokio::test]
async fn the_vad_ends_the_turn_for_a_provider_that_doesnt() {
    let (mut p, mut s) = pipe(false).await;
    p.feed(15, loud_frame, &[ANA]).await;
    assert!(drain(&mut s.inputs).is_empty(), "nothing is sent before the utterance ends");
    p.feed(20, silent, &[]).await;
    assert_eq!(p.next().await, HearEvent::Transcribing);
    let sent = drain(&mut s.inputs);
    assert_eq!(sent.len(), 2, "{sent:?}");
    assert!(matches!(&sent[0], SttInput::Audio(c) if c.data.len() >= 15 * 640));
    assert!(matches!(sent[1], SttInput::EndOfTurn));
    assert!(END_SILENCE < Duration::from_millis(400), "ended within the silence fed");

    s.events.send(SttEvent::Final("Hello".into())).await.unwrap();
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Requested }).await.unwrap();
    assert_eq!(p.next().await, HearEvent::BargeIn, "too short to barge in, its words do with its transcript");
    let u = turn(p.next().await);
    assert_eq!(u.text, "Hello");
    assert_eq!(u.speakers, [ANA]);
}

/// Speech heard while the previous turn is still being transcribed is its
/// own turn, labelled with its own speakers, in order.
#[tokio::test]
async fn speech_during_a_transcription_is_the_next_turn() {
    let (mut p, mut s) = pipe(false).await;
    p.feed(15, loud_frame, &[ANA]).await;
    p.feed(20, silent, &[]).await;
    p.feed(15, loud_frame, &[BO]).await;
    p.feed(20, silent, &[]).await;
    let ends = drain(&mut s.inputs).iter().filter(|i| matches!(i, SttInput::EndOfTurn)).count();
    assert_eq!(ends, 2);
    for text in ["one", "two"] {
        s.events.send(SttEvent::Final(text.into())).await.unwrap();
        s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Requested }).await.unwrap();
    }
    let first = turn(p.next_turn().await);
    assert_eq!((first.text.as_str(), first.speakers), ("one", vec![ANA]));
    let second = turn(p.next_turn().await);
    assert_eq!((second.text.as_str(), second.speakers), ("two", vec![BO]));
}

/// A provider turn with its words, its end predicted, and then the speaker
/// quiet long enough for the detector.
async fn predicted_turn(p: &Pipe, s: &ScriptedSession, words: &str) {
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    p.feed(15, loud_frame, &[ANA]).await;
    s.events.send(SttEvent::Final(words.into())).await.unwrap();
    s.events.send(SttEvent::EagerEnd).await.unwrap();
}

/// With the detector's speech end and the provider's predicted end, Hear
/// ends the turn itself after the grace, without waiting for the provider's
/// `TurnEnded`; the provider's later words and end for that turn are
/// dropped, and the next turn starts clean.
#[tokio::test]
async fn hear_ends_the_turn_on_the_vad_and_the_predicted_end() {
    let (mut p, s) = pipe(true).await;
    predicted_turn(&p, &s, "Run the tests.").await;
    let quiet = Instant::now();
    p.feed(40, silent, &[]).await;
    let u = turn(p.next_turn().await);
    assert_eq!((u.text.as_str(), u.speakers), ("Run the tests.", vec![ANA]));
    let ended = u.marks.transcribed.duration_since(u.marks.speech_end);
    assert!(ended >= EARLY_GRACE && ended < EARLY_GRACE + Duration::from_millis(400), "the grace after the detector's end: {ended:?}");
    assert!(u.marks.speech_end.duration_since(quiet) >= END_SILENCE, "the detector's end");

    s.events.send(SttEvent::Final(" late".into())).await.unwrap();
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    assert!(p.nothing_within(Duration::from_millis(200)).await, "the provider's end of it closes nothing");

    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    s.events.send(SttEvent::Final("Next.".into())).await.unwrap();
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    assert_eq!(text_of(p.next_turn().await), said("Next."), "the late words aren't carried over");
}

/// Without the provider's predicted end, its `TurnEnded` ends the turn,
/// however long after the detector's.
#[tokio::test]
async fn without_a_predicted_end_the_provider_ends_the_turn() {
    let (mut p, s) = pipe(true).await;
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    p.feed(15, loud_frame, &[ANA]).await;
    s.events.send(SttEvent::Final("Hold on".into())).await.unwrap();
    p.feed(40, silent, &[]).await;
    while p.next().await != HearEvent::Transcribing {}
    assert!(p.nothing_within(Duration::from_millis(100)).await, "still the provider's turn");
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    assert_eq!(text_of(p.next_turn().await), said("Hold on"));
}

/// A speaker who goes on after Hear took the turn starts the next one, in
/// the provider's still-open turn: its words barge in, and end with the
/// provider's `TurnEnded`.
#[tokio::test]
async fn going_on_after_hear_took_the_turn_is_the_next_turn() {
    let (mut p, s) = pipe(true).await;
    predicted_turn(&p, &s, "First.").await;
    p.feed(40, silent, &[]).await;
    assert_eq!(text_of(p.next_turn().await), said("First."));
    s.events.send(SttEvent::Final(" trailing".into())).await.unwrap();
    s.events.send(SttEvent::Resumed).await.unwrap();
    p.feed(5, loud_frame, &[BO]).await;
    s.events.send(SttEvent::Final("And more.".into())).await.unwrap();
    assert_eq!(p.next().await, HearEvent::BargeIn, "going on stops her");
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    let u = turn(p.next_turn().await);
    assert_eq!((u.text.as_str(), u.speakers), ("And more.", vec![BO]));
}

/// A blip (a cough, an "mhm", a knock) shorter than `SUSTAINED_SPEECH`
/// doesn't barge in, whether or not the provider writes it down as a filler
/// sound; with either kind of provider.
#[tokio::test]
async fn a_blip_does_not_barge_in() {
    for ends_turns in [false, true] {
        let (mut p, s) = pipe(ends_turns).await;
        // 300 ms of sound, then the silence that ends it.
        p.feed(15, loud_frame, &[ANA]).await;
        p.feed(20, silent, &[]).await;
        if ends_turns {
            s.events.send(SttEvent::SpeechStarted).await.unwrap();
        }
        s.events.send(SttEvent::Final("Mhm.".into())).await.unwrap();
        s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
        let u = loop {
            let ev = p.next().await;
            assert_ne!(ev, HearEvent::BargeIn, "a blip leaves her talking (ends_turns: {ends_turns})");
            if ev != HearEvent::Transcribing {
                break turn(ev);
            }
        };
        assert_eq!(u.text, "Mhm.", "still heard");
    }
}

/// A session that closes is opened again, and what it owed ends.
#[tokio::test]
async fn a_closed_session_is_reopened() {
    let (mut p, s) = pipe(true).await;
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    s.events.send(SttEvent::Final("half".into())).await.unwrap();
    drop(s);
    p.next().await; // the barge-in
    assert_eq!(text_of(p.next().await), said("half"), "the open turn ends with what was heard");
    assert_eq!(p.next().await, HearEvent::SttReopened);
    let s = tokio::time::timeout(Duration::from_secs(5), p.sessions.recv()).await.unwrap().unwrap();
    assert_eq!(p.stt.opens(), 2);
    assert_eq!(p.r.hear.stats().reopens, 1);
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    s.events.send(SttEvent::Final("again".into())).await.unwrap();
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    assert_eq!(text_of(p.next_turn().await), said("again"));
}

/// A swapped-in provider opens beside the current one and takes over once
/// the turn in progress has ended: that turn is the old provider's, the next
/// the new one's, and the old session closes.
#[tokio::test]
async fn a_swap_takes_over_between_turns() {
    let (mut p, mut old) = pipe(true).await;
    old.events.send(SttEvent::SpeechStarted).await.unwrap();
    old.events.send(SttEvent::Final("first".into())).await.unwrap();
    p.next().await; // the barge-in
    let (next, mut opened) = ScriptedStt::manual(false);
    p.r.hear.swap_stt(Arc::new(next), BATCH);
    let mut new = tokio::time::timeout(Duration::from_secs(5), opened.recv()).await.unwrap().unwrap();
    // Mid-turn: still the old session's.
    old.events.send(SttEvent::Final(" turn".into())).await.unwrap();
    old.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    assert_eq!(text_of(p.next_turn().await), said("first turn"), "the turn ends on the provider it began on");
    assert_eq!(p.next_turn().await, HearEvent::SttSwapped);
    // The next turn: the new provider, which doesn't end turns, so the
    // detector sends it the utterance.
    p.feed(20, loud_frame, &[ANA]).await;
    p.feed(25, silent, &[]).await;
    let sent = drain(&mut new.inputs);
    assert!(sent.iter().any(|i| matches!(i, SttInput::Audio(c) if !c.data.iter().all(|b| *b == 0))), "{sent:?}");
    assert!(sent.iter().any(|i| matches!(i, SttInput::EndOfTurn)));
    new.events.send(SttEvent::Final("second".into())).await.unwrap();
    new.events.send(SttEvent::TurnEnded { reason: TurnEnd::Requested }).await.unwrap();
    let u = turn(p.next_turn().await);
    assert_eq!((u.text.as_str(), u.speakers), ("second", vec![ANA]));
    let rest = drain(&mut old.inputs);
    assert!(!rest.iter().any(|i| matches!(i, SttInput::Audio(c) if !c.data.iter().all(|b| *b == 0))), "the old session hears nothing after the swap: {rest:?}");
    assert!(old.events.send(SttEvent::SpeechStarted).await.is_err(), "the old session is closed");
    assert_eq!(p.stt.opens(), 1, "the old provider isn't reopened");
}
