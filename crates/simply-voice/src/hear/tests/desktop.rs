//! desktop-agent's trigger tests (`trigger/tests.rs`), ported. Its fake
//! provider is `ScriptedStt::words`/`batch`; `ListeningStarted`, its
//! barge-in signal, is now `BargeIn` (on a press) and `Listening`; the
//! `Driving` flag is a `Busy`. The hotkey-monitor and scripted-trigger tests
//! stay in the host.

use std::sync::atomic::Ordering;

use super::*;
use crate::audio::samples_in;
use crate::providers::profile::{BATCH, KYUTAI};
use crate::{SttEvent, TurnEnd};

fn cfg(policy: Policy) -> HearConfig {
    HearConfig { policy, ..HearConfig::default() }
}

fn start(stt: &Arc<ScriptedStt>, cfg: HearConfig, profile: SttProfile, gate: EchoGate) -> Rig<()> {
    rig(cfg, Arc::clone(stt) as Arc<dyn StreamingStt>, profile, gate, None)
}

async fn send(r: &Rig<()>, frames: impl IntoIterator<Item = Frame>) {
    for f in frames {
        r.frame(f, &[]).await;
    }
}

fn louds(n: usize) -> impl Iterator<Item = Frame> {
    std::iter::repeat_with(|| loud(RATE)).take(n)
}

fn quiets(n: usize) -> impl Iterator<Item = Frame> {
    std::iter::repeat_with(|| quiet(RATE)).take(n)
}

// ---------------------------------------------------------------------------
// Hold-to-talk
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_hold_is_one_utterance_flushed_on_release() {
    // Words come out 5 steps late; the release must still get all three.
    let stt = Arc::new(ScriptedStt::words(5, 1000));
    let mut r = start(&stt, cfg(Policy::HoldToTalk), KYUTAI, EchoGate::new());
    r.press().await;
    send(&r, louds(3).chain(quiets(11))).await;
    r.release().await;

    let seen = r.until_done().await;
    assert_eq!(seen[..2], [E::BargeIn, E::Listening]);
    assert_eq!(seen.last(), Some(&said("w1 w2 w3")));
    let n = seen.len();
    assert_eq!(seen[n - 2], E::Transcribing);
    assert!(seen[2..n - 2].iter().all(|e| matches!(e, E::Partial(_))), "{seen:?}");

    // The release sent Kyutai's flush silence, the end of turn, and closed.
    let got = stt.got();
    let tail: Vec<_> = got.iter().rev().take(3).rev().cloned().collect();
    assert_eq!(tail, vec![SttGot::Audio(vec![0; samples_in(KYUTAI.flush, RATE)]), SttGot::EndOfTurn, SttGot::Closed]);
}

#[tokio::test]
async fn every_turn_in_one_hold_is_one_utterance() {
    // The provider ends a turn mid-hold (a pause); the hold is still one.
    let stt = Arc::new(ScriptedStt::words(0, 3));
    let mut r = start(&stt, cfg(Policy::HoldToTalk), KYUTAI, EchoGate::new());
    r.press().await;
    send(&r, [loud(RATE), quiet(RATE), quiet(RATE), quiet(RATE), quiet(RATE), loud(RATE), loud(RATE)]).await;
    send(&r, quiets(10)).await;
    r.release().await;
    let seen = r.until_done().await;
    assert_eq!(seen.last(), Some(&said("w1 w2 w3")));
}

#[tokio::test]
async fn a_short_tap_is_discarded_without_waiting_for_words() {
    let stt = Arc::new(ScriptedStt::words(0, 1000));
    let mut r = start(&stt, cfg(Policy::HoldToTalk), KYUTAI, EchoGate::new());
    r.press().await;
    send(&r, louds(5)).await; // 100 ms
    r.release().await;
    assert_eq!(r.until_done().await, vec![E::BargeIn, E::Listening, E::Gone(Discard::ShortTap)]);
    assert!(!stt.got().contains(&SttGot::EndOfTurn), "a tap is not flushed");

    // A press with no audio at all says so.
    r.press().await;
    r.release().await;
    assert_eq!(r.until_done().await, vec![E::BargeIn, E::Listening, E::Gone(Discard::NoAudio)]);
}

#[tokio::test]
async fn a_hold_that_hears_no_words_is_discarded() {
    let stt = Arc::new(ScriptedStt::words(0, 1000));
    let mut r = start(&stt, cfg(Policy::HoldToTalk), KYUTAI, EchoGate::new());
    r.press().await;
    send(&r, quiets(25)).await; // 500 ms
    r.release().await;
    assert_eq!(
        r.until_done().await,
        vec![E::BargeIn, E::Listening, E::Transcribing, E::Gone(Discard::Empty)]
    );
}

#[tokio::test]
async fn a_press_sends_the_audio_just_before_it_and_a_session_per_hold() {
    let stt = Arc::new(ScriptedStt::words(0, 1000));
    let mut r = start(&stt, cfg(Policy::HoldToTalk), KYUTAI, EchoGate::new());
    // 400 ms before the press: only the last 300 ms are kept.
    send(&r, quiets(20)).await;
    r.press().await;
    send(&r, louds(15)).await;
    r.release().await;
    r.until_done().await;
    let first = stt.got().into_iter().next().unwrap();
    assert_eq!(first, SttGot::Audio(vec![0; samples_in(HOLD_PREROLL, RATE)]));

    r.press().await;
    send(&r, louds(15)).await;
    r.release().await;
    r.until_done().await;
    assert_eq!(stt.opens(), 2);
}

#[tokio::test]
async fn a_press_while_the_host_speaks_still_listens_but_keeps_no_echo() {
    // Barge-in: the press is heard; the speaker's sound before it is not.
    let stt = Arc::new(ScriptedStt::words(0, 1000));
    let (speaking, gate) = busy();
    speaking.store(true, Ordering::SeqCst);
    let mut r = start(&stt, cfg(Policy::HoldToTalk), KYUTAI, gate);
    send(&r, louds(10)).await;
    r.press().await;
    send(&r, louds(15)).await;
    r.release().await;
    let seen = r.until_done().await;
    assert_eq!(seen[..2], [E::BargeIn, E::Listening]);
    assert_eq!(seen.last(), Some(&said(&words(1..=15))));
}

// ---------------------------------------------------------------------------
// Hands-free
// ---------------------------------------------------------------------------

#[tokio::test]
async fn hands_free_ends_the_utterance_at_the_providers_end_of_turn() {
    let stt = Arc::new(ScriptedStt::words(2, 10));
    let mut r = start(&stt, cfg(Policy::HandsFree), KYUTAI, EchoGate::new());
    send(&r, louds(3)).await;
    let _quiet = keep_quiet(r.tx.clone(), Duration::from_millis(1));
    let seen = r.until_done().await;
    assert_eq!(seen[0], E::Listening);
    assert_eq!(seen.last(), Some(&said("w1 w2 w3")));
}

#[tokio::test]
async fn the_hold_keeps_a_last_word_that_follows_the_end_of_turn() {
    // "w2" and "w3" follow the provider's end of turn, as Kyutai's do. The
    // session is driven by hand: `ScriptedStt::words` never ends a turn
    // with a word still due.
    async fn heard(profile: SttProfile) -> Vec<E> {
        let (stt, mut sessions) = ScriptedStt::manual(true);
        let mut r = rig::<()>(cfg(Policy::HandsFree), Arc::new(stt), profile, EchoGate::new(), None);
        let s = tokio::time::timeout(Duration::from_secs(5), sessions.recv()).await.unwrap().unwrap();
        for ev in [
            SttEvent::SpeechStarted,
            SttEvent::Final("w1".into()),
            SttEvent::TurnEnded { reason: TurnEnd::Silence },
            SttEvent::SpeechStarted,
            SttEvent::Final("w2".into()),
            SttEvent::Final(" w3".into()),
        ] {
            s.events.send(ev).await.unwrap();
        }
        let _quiet = keep_quiet(r.tx.clone(), Duration::from_millis(1));
        r.until_done().await
    }

    let seen = heard(KYUTAI).await;
    assert_eq!(seen.last(), Some(&said("w1 w2 w3")), "{seen:?}");

    // Without the hold the utterance is cut after its first word.
    let seen = heard(SttProfile { hold: Duration::ZERO, ..KYUTAI }).await;
    assert_eq!(seen.last(), Some(&said("w1")), "{seen:?}");
}

#[tokio::test]
async fn hands_free_hears_nothing_while_the_host_speaks() {
    let stt = Arc::new(ScriptedStt::words(0, 5));
    let (speaking, gate) = busy();
    let mut r = start(&stt, cfg(Policy::HandsFree), KYUTAI, gate);

    speaking.store(true, Ordering::SeqCst);
    send(&r, louds(10)).await;
    send(&r, quiets(40)).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(r.waiting(), [], "the speaker's echo is not an utterance");
    assert!(stt.audio().iter().all(|&s| s == 0), "the session heard silence, not the echo");
    assert_eq!(stt.audio().len(), 50 * N, "and kept its clock");

    speaking.store(false, Ordering::SeqCst);
    send(&r, [loud(RATE), loud(RATE)]).await;
    let _quiet = keep_quiet(r.tx.clone(), Duration::from_millis(1));
    let seen = r.until_done().await;
    assert_eq!(seen[0], E::Listening);
    assert_eq!(seen.last(), Some(&said("w1 w2")));
}

#[tokio::test]
async fn driving_closes_the_gate_and_drops_the_utterance_in_progress() {
    let (driving, gate) = busy();
    assert!(!gate.is_closed());
    let stt = Arc::new(ScriptedStt::words(0, 1000));
    let mut r = start(&stt, cfg(Policy::HandsFree), KYUTAI, gate.clone());
    send(&r, [loud(RATE), loud(RATE)]).await;
    assert_eq!(e(&r.any().await), E::Listening);
    driving.store(true, Ordering::SeqCst);
    assert!(gate.is_closed());
    send(&r, [loud(RATE)]).await;
    let seen = r.until_done().await;
    assert_eq!(seen.last(), Some(&E::Gone(Discard::Interrupted)));
}

#[tokio::test]
async fn hands_free_with_a_batch_provider_is_cut_by_the_energy_detector() {
    // The energy detector times itself on the clock: frames are paced as
    // the microphone would deliver them.
    let stt = Arc::new(ScriptedStt::batch());
    assert_eq!((BATCH.hold, BATCH.flush), (Duration::ZERO, Duration::ZERO));
    let mut r = start(&stt, cfg(Policy::HandsFree), BATCH, EchoGate::new());
    for _ in 0..20 {
        send(&r, [loud(RATE)]).await;
        tokio::time::sleep(TICK).await;
    }
    let _quiet = keep_quiet(r.tx.clone(), TICK);
    let seen = r.until_done().await;
    assert_eq!(seen[0], E::Listening);
    assert_eq!(seen.last(), Some(&said(&words(1..=20))), "the pre-roll kept the start");
    assert!(stt.got().contains(&SttGot::EndOfTurn));
}

#[test]
fn kyutai_gets_its_measured_timing_and_the_others_none() {
    use crate::SttCaps;
    let caps = |ends_turns| SttCaps { ends_turns, eager_end: false, on_demand_flush: false, sample_rate: RATE };
    let k = profile("kyutai", caps(true));
    assert_eq!((k.hold, k.flush), (Duration::from_millis(500), Duration::from_millis(1000)));
    assert!(k.session_per_utterance);
    let g = profile("gemini", caps(true));
    assert_eq!((g.hold, g.flush), (Duration::ZERO, Duration::ZERO));
    assert!(!g.session_per_utterance);
}
