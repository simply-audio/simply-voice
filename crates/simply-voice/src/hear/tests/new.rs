//! What neither host had alone: the echo gate with an eager-ending
//! provider, the Kyutai hold with sustained-speech barge-in, swaps deferred
//! past a hold, no frame lost across a reopen, a kept session under
//! hold-to-talk, and the policy on an explicit clock.

use std::sync::atomic::Ordering;
use std::time::Instant;

use super::*;
use crate::providers::profile::{BATCH, ENDS_TURNS, KYUTAI, VOXTRAL};
use crate::testing::{ScriptedDetector, ScriptedSession};
use crate::vad::SpeechDetector;
use crate::{SttCaps, SttEvent, SttInput, TurnEnd};

fn scripted(end_silence: Duration) -> MakeDetector {
    let det = ScriptedDetector::new(end_silence);
    Arc::new(move || Box::new(det.clone()) as Box<dyn SpeechDetector>)
}

fn hands_free(barge_in: Vec<BargeInTrigger>) -> HearConfig {
    HearConfig { policy: Policy::HandsFree, barge_in, ..HearConfig::default() }
}

async fn paced(r: &Rig<()>, frames: impl IntoIterator<Item = Frame>) {
    for f in frames {
        r.frame(f, &[]).await;
        tokio::time::sleep(TICK).await;
    }
}

fn louds(n: usize) -> Vec<Frame> {
    (0..n).map(|_| loud(RATE)).collect()
}

fn quiets(n: usize) -> Vec<Frame> {
    (0..n).map(|_| quiet(RATE)).collect()
}

/// The echo gate closes while an eager-ending provider (Voxtral) has a turn
/// open: the turn is interrupted, the provider hears zeros, its predicted
/// end closes nothing, and its words for that turn are dropped up to its
/// end. Once the gate opens, the next turn is heard and closed early as
/// usual, with only its own words.
#[tokio::test]
async fn the_gate_with_an_eager_ending_provider() {
    let stt = Arc::new(ScriptedStt::words(0, 30).eager());
    let (speaking, gate) = busy();
    let cfg = hands_free(vec![BargeInTrigger::Words]);
    let mut r = rig::<()>(cfg, Arc::clone(&stt) as Arc<dyn StreamingStt>, VOXTRAL, gate, Some(scripted(Duration::from_millis(100))));

    paced(&r, louds(3)).await;
    tokio::time::sleep(TICK * 3).await;
    let seen = r.waiting();
    assert_eq!(seen[..2], [E::Listening, E::BargeIn], "{seen:?}");

    // The host starts speaking: its voice is loud, the provider hears zeros.
    speaking.store(true, Ordering::SeqCst);
    let before = stt.audio().len();
    paced(&r, louds(5).into_iter().chain(quiets(40))).await;
    assert_eq!(r.waiting(), [E::Gone(Discard::Interrupted)], "only the interruption goes out");
    assert!(stt.audio()[before..].iter().all(|&s| s == 0), "the provider heard zeros");
    assert!(stt.got().iter().filter(|g| matches!(g, SttGot::Audio(_))).count() >= 48, "and kept its clock");

    // The gate opens: a new turn, closed early on the detector and EagerEnd.
    speaking.store(false, Ordering::SeqCst);
    paced(&r, louds(2)).await;
    let _quiet = keep_quiet(r.tx.clone(), TICK);
    let seen = r.until_done().await;
    assert_eq!(seen.last(), Some(&said("w4 w5")), "{seen:?}");
    assert_eq!(seen.iter().filter(|e| **e == E::BargeIn).count(), 1);
}

/// Kyutai's hold keeps the words that trail its end of turn, while
/// sustained speech barged in once, early, on the detector alone.
#[tokio::test]
async fn the_kyutai_hold_with_a_sustained_speech_barge_in() {
    // Words come out 12 steps late; the end of turn after 10 quiet steps,
    // so the last two words follow it.
    let stt = Arc::new(ScriptedStt::words(12, 10));
    let cfg = hands_free(vec![BargeInTrigger::SustainedSpeech(Duration::from_millis(200))]);
    let mut r = rig::<()>(cfg, Arc::clone(&stt) as Arc<dyn StreamingStt>, KYUTAI, EchoGate::new(), Some(scripted(Duration::from_millis(200))));
    paced(&r, louds(15)).await;
    let _quiet = keep_quiet(r.tx.clone(), TICK);
    let seen = r.until_done().await;
    assert_eq!(seen[0], E::BargeIn, "sustained speech barges in before any word: {seen:?}");
    assert_eq!(seen.iter().filter(|e| **e == E::BargeIn).count(), 1, "once per turn: {seen:?}");
    assert_eq!(seen.last(), Some(&said(&words(1..=15))), "the hold kept the trailing words");
}

/// A swap asked for during a hold-to-talk hold waits for the hold's
/// utterance; the next hold is the new provider's.
#[tokio::test]
async fn a_swap_during_a_hold_is_deferred() {
    let old = Arc::new(ScriptedStt::words(0, 1000));
    let new = Arc::new(ScriptedStt::batch());
    let cfg = HearConfig { policy: Policy::HoldToTalk, ..HearConfig::default() };
    let mut r = rig::<()>(cfg, Arc::clone(&old) as Arc<dyn StreamingStt>, KYUTAI, EchoGate::new(), None);
    r.press().await;
    for f in louds(15) {
        r.frame(f, &[]).await;
    }
    r.hear.swap_stt(Arc::clone(&new) as Arc<dyn StreamingStt>, BATCH);
    for f in louds(5) {
        r.frame(f, &[]).await;
    }
    r.release().await;
    let seen = r.until_done().await;
    assert_eq!(seen.last(), Some(&said(&words(1..=20))), "the hold is the old provider's");
    assert_eq!(e(&r.any().await), E::Swapped, "then the swap");
    assert!(new.got().iter().all(|g| !matches!(g, SttGot::Audio(_))), "the new one heard none of it");

    r.press().await;
    for f in louds(15) {
        r.frame(f, &[]).await;
    }
    r.release().await;
    let seen = r.until_done().await;
    assert_eq!(seen.last(), Some(&said(&words(1..=15))), "the next hold is the new provider's");
    assert_eq!(old.opens(), 1);
    assert_eq!(new.opens(), 1, "one kept session for the batch provider");
}

/// A swap asked for during Kyutai's hold, hands-free, waits for the held
/// turn to come out whole and for the provider's turn to end.
#[tokio::test]
async fn a_swap_during_the_kyutai_hold_is_deferred() {
    let (old, mut sessions) = ScriptedStt::manual(true);
    let (new, mut opened) = ScriptedStt::manual(true);
    let mut r = rig::<()>(hands_free(vec![]), Arc::new(old), KYUTAI, EchoGate::new(), Some(scripted(Duration::from_millis(200))));
    let s = tokio::time::timeout(Duration::from_secs(5), sessions.recv()).await.unwrap().unwrap();
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    s.events.send(SttEvent::Final("w1".into())).await.unwrap();
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    assert_eq!(e(&r.any().await), E::Listening);
    // The provider ended its turn; Kyutai's hold waits for a trailing word.
    r.hear.swap_stt(Arc::new(new), ENDS_TURNS);
    let _new: ScriptedSession = tokio::time::timeout(Duration::from_secs(5), opened.recv()).await.unwrap().unwrap();
    s.events.send(SttEvent::SpeechStarted).await.unwrap();
    s.events.send(SttEvent::Final("w2".into())).await.unwrap();
    // The hold is measured in audio fed: it runs out only now.
    let _quiet = keep_quiet(r.tx.clone(), Duration::from_millis(1));
    let seen = r.until_done().await;
    assert_eq!(seen.last(), Some(&said("w1 w2")), "{seen:?}");
    assert!(!seen.contains(&E::Swapped));
    assert_eq!(r.waiting().iter().filter(|e| **e == E::Swapped).count(), 0, "the provider's turn is still open");
    s.events.send(SttEvent::TurnEnded { reason: TurnEnd::Silence }).await.unwrap();
    assert_eq!(e(&r.any().await), E::Swapped, "then the swap, and nothing else");
}

/// Audio heard while a lost session is being reopened reaches the new
/// session, every frame, in order.
#[tokio::test]
async fn no_frame_is_lost_across_a_reopen() {
    let (stt, mut sessions) = ScriptedStt::manual(true);
    let stt = Arc::new(stt);
    let mut r = rig::<()>(hands_free(vec![]), Arc::clone(&stt) as Arc<dyn StreamingStt>, ENDS_TURNS, EchoGate::new(), Some(scripted(Duration::from_millis(200))));
    let first = tokio::time::timeout(Duration::from_secs(5), sessions.recv()).await.unwrap().unwrap();
    // The next open fails, so the reopen waits a second.
    stt.fail_opens(1);
    drop(first);
    tokio::time::sleep(TICK * 2).await;
    let heard: Vec<Frame> = (0..30).map(|i| vec![1000 + i as i16; N]).collect();
    paced(&r, heard.clone()).await;
    let mut second = tokio::time::timeout(Duration::from_secs(5), sessions.recv()).await.unwrap().unwrap();
    assert_eq!(e(&r.any().await), E::Reopened);
    tokio::time::sleep(TICK * 2).await;
    let got: Vec<Frame> = std::iter::from_fn(|| second.inputs.try_recv().ok())
        .filter_map(|i| match i {
            SttInput::Audio(c) => Some(crate::audio::pcm16_samples(&c.data)),
            SttInput::EndOfTurn | SttInput::Flush => None,
        })
        .collect();
    assert!(got.len() >= heard.len(), "{} frames", got.len());
    assert_eq!(got[..heard.len()], heard[..], "every frame, in order");
    let stats = r.hear.stats();
    assert_eq!((stats.reopens, stats.backlog_dropped), (1, 0));
    assert_eq!(stt.opens(), 3, "the first, the failed one, the reopen");
}

/// Hold-to-talk over a provider that keeps one session: the release's
/// `EndOfTurn` gets the hold's answer, a tap's answer is not the next
/// hold's, and the session stays open.
#[tokio::test]
async fn a_kept_session_answers_each_hold() {
    let stt = Arc::new(ScriptedStt::batch());
    let cfg = HearConfig { policy: Policy::HoldToTalk, ..HearConfig::default() };
    let mut r = rig::<()>(cfg, Arc::clone(&stt) as Arc<dyn StreamingStt>, BATCH, EchoGate::new(), None);
    // A tap: its audio reaches the kept session, and its answer is dropped.
    r.press().await;
    for f in louds(3) {
        r.frame(f, &[]).await;
    }
    r.release().await;
    assert_eq!(r.until_done().await, [E::BargeIn, E::Listening, E::Gone(Discard::ShortTap)]);
    r.press().await;
    for f in louds(15) {
        r.frame(f, &[]).await;
    }
    r.release().await;
    let seen = r.until_done().await;
    assert_eq!(seen.last(), Some(&said(&words(4..=18))), "{seen:?}");
    assert_eq!(stt.opens(), 1);
    assert!(!stt.got().contains(&SttGot::Closed));
}

/// Hold-to-talk over a kept session that ends turns (Gemini): the release
/// waits for the provider's end of turn, feeding it the quiet it measures.
#[tokio::test]
async fn a_kept_turn_ending_session_ends_the_hold_on_its_own_end() {
    let stt = Arc::new(ScriptedStt::words(2, 5));
    let cfg = HearConfig { policy: Policy::HoldToTalk, ..HearConfig::default() };
    let mut r = rig::<()>(cfg, Arc::clone(&stt) as Arc<dyn StreamingStt>, ENDS_TURNS, EchoGate::new(), None);
    r.press().await;
    for f in louds(15) {
        r.frame(f, &[]).await;
    }
    r.release().await;
    let seen = r.until_done().await;
    assert_eq!(seen.last(), Some(&said(&words(1..=15))), "{seen:?}");
    assert_eq!(stt.opens(), 1);
}

/// Hands-free, only the press barges in by default: speech doesn't.
#[tokio::test]
async fn hands_free_barges_in_on_the_press_by_default() {
    let stt = Arc::new(ScriptedStt::words(0, 1000));
    let cfg = HearConfig { policy: Policy::HandsFree, ..HearConfig::default() };
    assert_eq!(cfg.barge_in, [BargeInTrigger::Press]);
    let mut r = rig::<()>(cfg, Arc::clone(&stt) as Arc<dyn StreamingStt>, KYUTAI, EchoGate::new(), Some(scripted(Duration::from_millis(100))));
    paced(&r, louds(40)).await;
    assert!(!r.waiting().contains(&E::BargeIn), "speech alone doesn't barge in");
    r.press().await;
    r.release().await;
    loop {
        match e(&r.any().await) {
            E::Partial(_) => {}
            other => break assert_eq!(other, E::BargeIn),
        }
    }
}

/// A full queue drops what is offered and counts it; nothing blocks.
#[tokio::test]
async fn offer_drops_and_counts_on_a_full_queue() {
    let (tx, input) = input_channel::<()>();
    for _ in 0..INPUT_QUEUE {
        assert!(tx.offer(HearInput::Press));
    }
    assert!(!tx.offer(HearInput::Press));
    assert!(!tx.offer(HearInput::Release));
    let stt = Arc::new(ScriptedStt::batch());
    let (hear, _rx) = Hear::spawn(HearConfig::default(), stt as Arc<dyn StreamingStt>, BATCH, EchoGate::new(), input);
    assert_eq!(hear.stats().frames_dropped, 2);
}

#[tokio::test]
async fn hear_forwards_languages_and_context_bias_on_open_reopen_and_swap() {
    let (stt1, mut sessions1) = ScriptedStt::manual(true);
    let stt1 = Arc::new(stt1);
    let cfg = HearConfig {
        policy: Policy::HandsFree,
        languages: vec!["en".into(), "fr".into()],
        context_bias: vec!["SimplyVoice".into(), "Voxtral".into()],
        ..HearConfig::default()
    };
    let (_tx, input) = input_channel::<u64>();
    let (hear, mut rx) = Hear::spawn(cfg, Arc::clone(&stt1) as Arc<dyn StreamingStt>, ENDS_TURNS, EchoGate::new(), input);

    // Initial open.
    let s0 = tokio::time::timeout(Duration::from_secs(2), sessions1.recv()).await.unwrap().unwrap();
    assert_eq!(stt1.configs()[0].languages, vec!["en", "fr"]);
    assert_eq!(stt1.configs()[0].context_bias, vec!["SimplyVoice", "Voxtral"]);

    // Drop session -> reopen carries the same languages & context_bias.
    drop(s0);
    let _s1 = tokio::time::timeout(Duration::from_secs(2), sessions1.recv()).await.unwrap().unwrap();
    assert_eq!(rx.recv().await, Some(HearEvent::SttReopened));
    assert_eq!(stt1.configs()[1].languages, vec!["en", "fr"]);
    assert_eq!(stt1.configs()[1].context_bias, vec!["SimplyVoice", "Voxtral"]);

    // Swap provider -> new provider gets the same languages & context_bias.
    let (stt2, mut sessions2) = ScriptedStt::manual(true);
    let stt2 = Arc::new(stt2);
    hear.swap_stt(Arc::clone(&stt2) as Arc<dyn StreamingStt>, ENDS_TURNS);
    let _s2 = tokio::time::timeout(Duration::from_secs(2), sessions2.recv()).await.unwrap().unwrap();
    assert_eq!(rx.recv().await, Some(HearEvent::SttSwapped));
    assert_eq!(stt2.configs()[0].languages, vec!["en", "fr"]);
    assert_eq!(stt2.configs()[0].context_bias, vec!["SimplyVoice", "Voxtral"]);
}

// ---------------------------------------------------------------------------
// The policy on an explicit clock
// ---------------------------------------------------------------------------

mod policy {
    use super::*;
    use crate::hear::listener::{Listener, Step};

    fn ms(t0: Instant, n: u64) -> Instant {
        t0 + Duration::from_millis(n)
    }

    fn outs(steps: Vec<Step<u64>>) -> Vec<E> {
        steps
            .into_iter()
            .filter_map(|s| match s {
                Step::Out(ev) => Some(e(&ev)),
                _ => None,
            })
            .collect()
    }

    fn voxtral() -> Listener<u64> {
        let caps = SttCaps { ends_turns: true, eager_end: true, on_demand_flush: false, sample_rate: RATE };
        let cfg = HearConfig { policy: Policy::HandsFree, echo: EchoPolicy::None, ..HearConfig::default() };
        Listener::new(&cfg, caps, VOXTRAL, Box::new(ScriptedDetector::new(Duration::from_millis(300))))
    }

    /// The early close waits for the later of the detector's end and the
    /// provider's predicted end, plus the grace.
    #[test]
    fn the_early_close_is_the_grace_after_the_later_end() {
        let t0 = Instant::now();
        let mut l = voxtral();
        l.on_event(SttEvent::SpeechStarted, t0, false);
        l.on_audio(&loud(RATE), &[7], t0, false);
        l.on_event(SttEvent::Final("Go.".into()), ms(t0, 10), false);
        // The detector's end at 300 ms of quiet.
        let ended = outs(l.on_audio(&quiet(RATE), &[], ms(t0, 300), false));
        assert_eq!(ended, [E::Transcribing]);
        l.on_event(SttEvent::EagerEnd, ms(t0, 400), false);
        assert_eq!(outs(l.on_tick(ms(t0, 649), false)), []);
        let u = l.on_tick(ms(t0, 650), false);
        let Some(Step::Out(HearEvent::Utterance(u))) = u.into_iter().next() else { panic!("closed at 650 ms") };
        assert_eq!((u.text.as_str(), u.speakers), ("Go.", vec![7]));
        assert_eq!(u.marks.speech_end, ms(t0, 300));
        // The provider's own end of that turn closes nothing.
        assert_eq!(outs(l.on_event(SttEvent::TurnEnded { reason: TurnEnd::Silence }, ms(t0, 700), false)), []);
        assert!(l.idle());
    }

    /// Kyutai's hold is measured in audio fed to the provider, not time.
    #[test]
    fn the_hold_is_measured_in_audio_fed() {
        let t0 = Instant::now();
        let caps = SttCaps { ends_turns: true, eager_end: false, on_demand_flush: false, sample_rate: RATE };
        let cfg = HearConfig { policy: Policy::HandsFree, barge_in: vec![], ..HearConfig::default() };
        let mut l: Listener<u64> = Listener::new(&cfg, caps, KYUTAI, Box::new(ScriptedDetector::new(Duration::from_secs(5))));
        l.on_audio(&loud(RATE), &[], t0, false);
        l.on_event(SttEvent::SpeechStarted, t0, false);
        l.on_event(SttEvent::Final("w1".into()), t0, false);
        assert_eq!(outs(l.on_event(SttEvent::TurnEnded { reason: TurnEnd::Silence }, t0, false)), []);
        // An hour passes with no audio: still held.
        assert_eq!(outs(l.on_tick(ms(t0, 3_600_000), false)), []);
        l.on_event(SttEvent::Final(" w2".into()), t0, false);
        let frames = (KYUTAI.hold.as_millis() / 20) as u64;
        for i in 1..frames {
            assert!(!outs(l.on_audio(&quiet(RATE), &[], ms(t0, 20 * i), false)).iter().any(|e| matches!(e, E::Said(_))));
        }
        let out = outs(l.on_audio(&quiet(RATE), &[], ms(t0, 20 * frames), false));
        assert_eq!(out, [said("w1 w2")]);
    }

    /// Closing the gate interrupts the turn and every owed answer, once.
    #[test]
    fn closing_the_gate_interrupts_what_is_owed() {
        let t0 = Instant::now();
        let caps = SttCaps { ends_turns: false, eager_end: false, on_demand_flush: false, sample_rate: RATE };
        let cfg = HearConfig { policy: Policy::HandsFree, ..HearConfig::default() };
        let mut l: Listener<u64> = Listener::new(&cfg, caps, BATCH, Box::new(ScriptedDetector::new(Duration::from_millis(100))));
        // One utterance owed by the provider, a second being heard.
        assert_eq!(outs(l.on_audio(&loud(RATE), &[], t0, false)), [E::Listening]);
        assert_eq!(outs(l.on_audio(&quiet(RATE), &[], ms(t0, 120), false)), [E::Transcribing]);
        assert_eq!(outs(l.on_audio(&loud(RATE), &[], ms(t0, 200), false)), [E::Listening]);
        assert_eq!(l.owed(), 2);
        let out = outs(l.on_audio(&loud(RATE), &[], ms(t0, 220), true));
        assert_eq!(out, [E::Gone(Discard::Interrupted), E::Gone(Discard::Interrupted)]);
        // The owed answer arrives while closed: nothing goes out.
        l.on_event(SttEvent::Final("echo".into()), ms(t0, 300), true);
        assert_eq!(outs(l.on_event(SttEvent::TurnEnded { reason: TurnEnd::Requested }, ms(t0, 300), true)), []);
        assert!(l.idle());
    }

    fn has_flush<S>(steps: &[Step<S>]) -> bool {
        steps.iter().any(|s| matches!(s, Step::Stt(SttInput::Flush)))
    }

    /// Hands-free eager end + local VAD speech end on an `on_demand_flush`
    /// provider sends `SttInput::Flush`, receives trailing `Final` +
    /// `SttEvent::Flushed`, and closes the turn immediately without waiting
    /// for `early_grace` or dropping trailing words. `Resumed` cancels the
    /// flush.
    #[test]
    fn hands_free_eager_end_and_speech_end_flush_immediately_and_resumed_cancels() {
        let t0 = Instant::now();
        let caps = SttCaps { ends_turns: true, eager_end: true, on_demand_flush: true, sample_rate: RATE };
        let cfg = HearConfig { policy: Policy::HandsFree, echo: EchoPolicy::None, ..HearConfig::default() };
        let mut l: Listener<u64> =
            Listener::new(&cfg, caps, VOXTRAL, Box::new(ScriptedDetector::new(Duration::from_millis(300))));

        // Turn 1: SpeechEnd then EagerEnd -> Flush sent -> trailing Final + Flushed -> Utterance immediately.
        l.on_event(SttEvent::SpeechStarted, t0, false);
        l.on_audio(&loud(RATE), &[7], t0, false);
        l.on_event(SttEvent::Final("Run the".into()), ms(t0, 10), false);
        // Local VAD SpeechEnd at 300 ms (no EagerEnd yet -> no Flush yet).
        let s1 = l.on_audio(&quiet(RATE), &[], ms(t0, 300), false);
        assert!(!has_flush(&s1));
        // EagerEnd arrives at 320 ms -> Flush is emitted immediately.
        let s2 = l.on_event(SttEvent::EagerEnd, ms(t0, 320), false);
        assert!(has_flush(&s2), "Flush sent once both speech_end and EagerEnd are present");
        // Trailing words arrive before Flushed, then Flushed closes immediately (well before 250 ms early_grace).
        l.on_event(SttEvent::Final(" tests.".into()), ms(t0, 350), false);
        let s3 = l.on_event(SttEvent::Flushed, ms(t0, 360), false);
        assert_eq!(outs(s3), [said("Run the tests.")]);
        // Provider's later TurnEnded closes out the already-taken turn cleanly.
        assert_eq!(outs(l.on_event(SttEvent::TurnEnded { reason: TurnEnd::Silence }, ms(t0, 500), false)), []);
        assert!(l.idle());

        // Turn 2: EagerEnd then SpeechEnd -> Flush sent -> Resumed cancels it, so late Flushed does not close.
        let t1 = ms(t0, 1000);
        l.on_event(SttEvent::SpeechStarted, t1, false);
        l.on_audio(&loud(RATE), &[7], t1, false);
        l.on_event(SttEvent::Final("Wait".into()), ms(t1, 10), false);
        let s4 = l.on_event(SttEvent::EagerEnd, ms(t1, 20), false);
        assert!(!has_flush(&s4), "no speech_end yet");
        let s5 = l.on_audio(&quiet(RATE), &[], ms(t1, 320), false);
        assert!(has_flush(&s5), "Flush sent on SpeechEnd after EagerEnd");
        // Speaker resumes before Flushed arrives.
        l.on_event(SttEvent::Resumed, ms(t1, 340), false);
        assert_eq!(outs(l.on_event(SttEvent::Flushed, ms(t1, 350), false)), [], "cancelled by Resumed");
        l.on_event(SttEvent::Final(" a second.".into()), ms(t1, 400), false);
        let s6 = l.on_event(SttEvent::TurnEnded { reason: TurnEnd::Silence }, ms(t1, 600), false);
        assert_eq!(outs(s6), [said("Wait a second.")]);
        assert!(l.idle());
    }

    /// Hold-to-talk release on an `on_demand_flush` provider sends
    /// `SttInput::Flush` and finishes the release immediately on
    /// `SttEvent::Flushed` with trailing `Final`s intact.
    #[test]
    fn hold_to_talk_release_flushes_and_finishes_on_flushed() {
        let t0 = Instant::now();
        let caps = SttCaps { ends_turns: true, eager_end: true, on_demand_flush: true, sample_rate: RATE };
        let cfg = HearConfig { policy: Policy::HoldToTalk, ..HearConfig::default() };
        let mut l: Listener<u64> =
            Listener::new(&cfg, caps, VOXTRAL, Box::new(ScriptedDetector::new(Duration::from_millis(300))));

        l.on_press(t0);
        // Hold >= min_hold (250 ms = 13 frames of 20 ms).
        for i in 0..15 {
            l.on_audio(&loud(RATE), &[], ms(t0, 20 * i), false);
        }
        l.on_event(SttEvent::SpeechStarted, ms(t0, 40), false);
        l.on_event(SttEvent::Final("Hello".into()), ms(t0, 100), false);

        let rel = l.on_release(ms(t0, 300));
        assert!(has_flush(&rel), "release sends SttInput::Flush on on_demand_flush provider");

        // Trailing words arrive, then Flushed finishes the utterance immediately.
        l.on_event(SttEvent::Final(" world.".into()), ms(t0, 350), false);
        let done = l.on_event(SttEvent::Flushed, ms(t0, 360), false);
        assert_eq!(outs(done), [said("Hello world.")]);
    }
}
