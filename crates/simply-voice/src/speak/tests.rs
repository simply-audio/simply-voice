//! Speak's tests. Hermetic: a fake or hand-driven TTS and a recording sink
//! or a feed nobody plays; no device, no model, no network.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::*;
use crate::audio::{AudioChunk, AudioFormat};
use crate::provider::{TtsEvent, TtsInput};
use crate::testing::{check_sink, FakeTts, ManualTts, ManualTtsSession, RecordingSink, CLEAR_BUDGET};

const FIRST: &str = "The first sentence is long enough.";
const SECOND: &str = "And the second one is long too!";
/// "Short end" as it is said: a reply ends with a full stop.
const LAST: &str = "Short end.";

fn chars(s: &str) -> usize {
    s.chars().count()
}

async fn until(what: &str, cond: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !cond() {
        assert!(t0.elapsed() < Duration::from_secs(5), "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// Lets the pump take what was sent.
async fn settle() {
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    tokio::time::sleep(Duration::from_millis(5)).await;
}

async fn open_with(tts: Arc<dyn crate::StreamingTts>, sink: &Arc<RecordingSink>, opts: SpeakOptions) -> Speak {
    Speak::open(tts, "", Arc::clone(sink) as Arc<dyn AudioSink>, opts).await.expect("opens")
}

async fn fake(sink: &Arc<RecordingSink>) -> (Arc<FakeTts>, Speak) {
    let tts = FakeTts::new();
    let speak = open_with(tts.streaming(), sink, SpeakOptions::default()).await;
    (tts, speak)
}

/// A hand-driven session's TTS, a Speak on it, and its first session.
async fn manual(
    format: AudioFormat,
    sink: Arc<dyn AudioSink>,
) -> (Arc<ManualTts>, tokio::sync::mpsc::UnboundedReceiver<ManualTtsSession>, Speak, ManualTtsSession) {
    let (tts, mut sessions) = ManualTts::new(format);
    let speak = Speak::open(tts.clone(), "v", sink, SpeakOptions::default()).await.expect("opens");
    let far = sessions.recv().await.expect("a session");
    (tts, sessions, speak, far)
}

/// `n` f32 samples at `level`, as a session would send them.
fn audio(n: usize, level: f32) -> TtsEvent {
    TtsEvent::Audio(AudioChunk::new(std::iter::repeat_n(level, n).flat_map(f32::to_le_bytes).collect::<Vec<u8>>()))
}

async fn expect_inputs(far: &mut ManualTtsSession, want: &[TtsInput]) {
    for w in want {
        let got = tokio::time::timeout(Duration::from_secs(1), far.inputs.recv()).await.expect("an input");
        assert_eq!(got.as_ref(), Some(w));
    }
}

async fn say_text(h: &SpeakHandle, text: &str) {
    h.text(text).await;
    h.end_reply().await;
}

// ---- Saying: sentences, order, failures (desktop speaker's tests) ----

#[tokio::test]
async fn says_each_sentence_in_order() {
    let sink = Arc::new(RecordingSink::instant());
    let (tts, sp) = fake(&sink).await;
    let spoken = sp.handle().say(&format!("{FIRST} {SECOND} Short end")).await;
    assert_eq!(tts.said(), [FIRST, SECOND, LAST]);
    let (a, b, c) = (chars(FIRST), chars(SECOND), chars(LAST));
    assert_eq!(sink.chunks(), [a, a, b, b, c, c], "every chunk, in sentence order");
    assert_eq!(spoken.sentences, 3);
    assert!(spoken.failed.is_empty() && !spoken.stopped);
    assert!(spoken.first_audio.is_some());
}

#[tokio::test]
async fn short_pieces_join_and_blank_text_says_nothing() {
    let sink = Arc::new(RecordingSink::instant());
    let (tts, sp) = fake(&sink).await;
    assert_eq!(sp.handle().say(" \n ").await, Spoken::default());
    assert!(tts.said().is_empty() && sink.chunks().is_empty());
    let spoken = sp.handle().say("Hi. Short.").await;
    assert_eq!(spoken.sentences, 1);
    assert_eq!(tts.said(), ["Hi. Short."]);
}

#[tokio::test]
async fn say_returns_only_once_the_sink_is_idle() {
    let sink = Arc::new(RecordingSink::held());
    let (_tts, sp) = fake(&sink).await;
    let h = sp.handle();
    let task = tokio::spawn(async move { h.say(FIRST).await });
    until("audio", || sink.chunks().len() == 2).await;
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!task.is_finished(), "still playing");
    sink.finish();
    let spoken = tokio::time::timeout(Duration::from_secs(1), task).await.unwrap().unwrap();
    assert!(!spoken.stopped);
}

#[tokio::test]
async fn a_failed_sentence_is_reported_and_the_rest_still_play() {
    let sink = Arc::new(RecordingSink::instant());
    let (tts, sp) = fake(&sink).await;
    let middle = "This middle one will fail to speak.";
    let spoken = sp.handle().say(&format!("{FIRST} {middle} {SECOND}")).await;
    assert_eq!(tts.said(), [FIRST, middle, SECOND], "the sentence after the failure is asked");
    let (a, b) = (chars(FIRST), chars(SECOND));
    assert_eq!(sink.chunks(), [a, a, b, b]);
    assert_eq!(spoken.failed.len(), 1);
    assert!(spoken.failed[0].contains(middle) && spoken.failed[0].contains("fake failure"));
    assert!(!spoken.stopped);
}

#[tokio::test]
async fn say_cleans_without_the_reply_caps() {
    let sink = Arc::new(RecordingSink::instant());
    let tts = FakeTts::new();
    let opts = SpeakOptions { text: SpokenText { max_sentences: Some(1), ..SpokenText::default() }, ..SpeakOptions::default() };
    let sp = open_with(tts.streaming(), &sink, opts).await;
    let spoken = sp.handle().say(&format!("**{FIRST}** See https://example.com/a now. {SECOND}")).await;
    assert_eq!(spoken.sentences, 2, "a short sentence joins the next");
    assert_eq!(tts.said(), [FIRST.to_string(), format!("See now. {SECOND}")]);
}

// ---- Replies: streamed text, flush, end of reply ----

#[tokio::test]
async fn reply_text_is_spoken_sentence_by_sentence_as_it_streams() {
    let sink = Arc::new(RecordingSink::instant());
    let (tts, sp) = fake(&sink).await;
    let h = sp.handle();
    h.text("The first sentence is long").await;
    h.text(" enough. And the second").await;
    until("the first sentence, before any flush", || tts.said() == [FIRST]).await;
    h.text(" one is long too!\nShort").await;
    until("the second sentence, once the line break after it arrives", || tts.said().len() == 2).await;
    assert_eq!(tts.said()[1], SECOND);
    h.text(" end").await;
    h.end_reply().await;
    until("the rest", || tts.said().len() == 3).await;
    assert_eq!(tts.said(), [FIRST, SECOND, LAST]);
    let (a, b, c) = (chars(FIRST), chars(SECOND), chars(LAST));
    until("all audio", || sink.chunks().len() == 6).await;
    assert_eq!(sink.chunks(), [a, a, b, b, c, c]);
}

/// A model that pauses after its first sentence: the sentence is spoken
/// without waiting for another delta or a flush.
#[tokio::test]
async fn a_finished_sentence_goes_to_the_tts_without_another_delta() {
    let sink = Arc::new(RecordingSink::instant());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink).await;
    let h = sp.handle();
    h.text("Hi Chris, good").await;
    h.text(" to hear you! ").await;
    expect_inputs(&mut far, &[TtsInput::Text("Hi Chris, good to hear you!".into()), TtsInput::Flush]).await;
    // Not before its end has arrived whole: "you!" could still go on.
    h.text("And now the second one, still going!").await;
    settle().await;
    assert!(far.inputs.try_recv().is_err(), "the unfinished word is held");
    h.text("\n").await;
    expect_inputs(&mut far, &[TtsInput::Text("And now the second one, still going!".into()), TtsInput::Flush]).await;
    h.end_reply().await;
    settle().await;
    assert!(far.inputs.try_recv().is_err(), "nothing was left to say");
}

#[tokio::test]
async fn a_replys_caps_count_across_flushes_and_end_with_it() {
    let sink = Arc::new(RecordingSink::instant());
    let tts = FakeTts::new();
    let opts = SpeakOptions { text: SpokenText { max_sentences: Some(1), ..SpokenText::default() }, ..SpeakOptions::default() };
    let sp = open_with(tts.streaming(), &sink, opts).await;
    let h = sp.handle();
    h.text(FIRST).await;
    h.flush().await;
    h.text(SECOND).await;
    h.end_reply().await;
    h.text(SECOND).await;
    h.end_reply().await;
    until("both replies", || tts.said().len() == 2).await;
    settle().await;
    assert_eq!(tts.said(), [FIRST, SECOND], "the first reply's second sentence is over its cap");
}

#[tokio::test]
async fn stop_drops_the_reply_in_progress() {
    let sink = Arc::new(RecordingSink::instant());
    let (tts, sp) = fake(&sink).await;
    let h = sp.handle();
    h.text(&format!("{FIRST} Unfinished words")).await;
    until("the first sentence", || tts.said() == [FIRST]).await;
    h.stop();
    say_text(&h, "Next reply").await;
    until("the next reply", || tts.said().len() == 2).await;
    assert_eq!(tts.said(), [FIRST, "Next reply."]);
}

/// lumina's speech: text and a flush per utterance, in order.
#[tokio::test]
async fn each_sentence_is_its_own_flushed_utterance() {
    let sink = Arc::new(RecordingSink::instant());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink).await;
    assert_eq!(far.voice, "v");
    let h = sp.handle();
    say_text(&h, "Hello there.").await;
    say_text(&h, "Second.").await;
    let want = [TtsInput::Text("Hello there.".into()), TtsInput::Flush, TtsInput::Text("Second.".into()), TtsInput::Flush];
    expect_inputs(&mut far, &want).await;
}

// ---- Queue ----

#[tokio::test]
async fn queue_returns_at_once_and_keeps_the_order() {
    let sink = Arc::new(RecordingSink::held());
    let (tts, sp) = fake(&sink).await;
    let h = sp.handle();
    h.text(&format!("{FIRST} Short")).await;
    assert_eq!(h.queue(&format!("{SECOND} A queued line, cleaned like **say**")), 2);
    assert_eq!(h.queue(" \n "), 0, "blank text queues nothing");
    h.text(" end").await;
    h.end_reply().await;
    until("everything", || tts.said().len() == 4).await;
    let queued = "A queued line, cleaned like say.";
    assert_eq!(tts.said(), [FIRST, SECOND, queued, LAST], "in the order queued; the reply's unfinished sentence follows");
    assert!(!sink.is_idle(), "queue never waited for the audio");
    sink.finish();
    drop(sp);
    assert_eq!(h.queue(FIRST), 0, "a closed Speak queues nothing");
}

// ---- First audio ----

type Heard = Arc<Mutex<Vec<FirstAudio>>>;

fn watch(h: &SpeakHandle) -> Heard {
    let heard: Heard = Arc::default();
    let h2 = Arc::clone(&heard);
    h.on_first_audio(move |mark| h2.lock().unwrap().push(mark));
    heard
}

fn kinds(heard: &Heard) -> Vec<&'static str> {
    heard
        .lock()
        .unwrap()
        .iter()
        .map(|m| match m {
            FirstAudio::Synthesized(_) => "synthesized",
            FirstAudio::Playable(_) => "playable",
        })
        .collect()
}

#[tokio::test]
async fn first_audio_is_told_once_for_the_speech_watched() {
    let sink = Arc::new(RecordingSink::instant());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let h = sp.handle();
    say_text(&h, "Said before the watch.").await;
    expect_inputs(&mut far, &[TtsInput::Text("Said before the watch.".into()), TtsInput::Flush]).await;
    let heard = watch(&h);
    h.queue("A queued line.");
    h.text("The reply's first sentence is here. ").await;
    expect_inputs(&mut far, &[TtsInput::Text("A queued line.".into()), TtsInput::Flush]).await;
    // The earlier speech is not watched.
    far.events.send(audio(480, 0.5)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    until("the earlier speech", || sink.samples().len() == 480).await;
    assert!(kinds(&heard).is_empty());
    // A failed sentence has no audio: the next one's is the first.
    far.events.send(TtsEvent::Error("no".into())).await.unwrap();
    let t0 = Instant::now();
    far.events.send(audio(480, 0.5)).await.unwrap();
    until("the first audio", || kinds(&heard).len() == 2).await;
    assert_eq!(kinds(&heard), ["synthesized", "playable"], "a push sink plays at once");
    let at = heard.lock().unwrap().iter().map(|m| match *m { FirstAudio::Synthesized(t) | FirstAudio::Playable(t) => t }).collect::<Vec<_>>();
    assert!(at[0] >= t0 && at[1] >= at[0]);
    far.events.send(audio(480, 0.5)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    say_text(&h, "More speech, still watched.").await;
    far.events.send(audio(480, 0.5)).await.unwrap();
    until("all audio", || sink.samples().len() == 4 * 480).await;
    settle().await;
    assert_eq!(kinds(&heard).len(), 2, "told once");
}

#[tokio::test]
async fn a_cleared_watch_is_let_go_once_its_speech_is_done() {
    let sink = Arc::new(RecordingSink::instant());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let h = sp.handle();
    let heard = watch(&h);
    say_text(&h, "Watched, and stopped before any audio.").await;
    h.clear_first_audio();
    say_text(&h, "Not watched, after the clear.").await;
    let first = [TtsInput::Text("Watched, and stopped before any audio.".into()), TtsInput::Flush];
    expect_inputs(&mut far, &first).await;
    expect_inputs(&mut far, &[TtsInput::Text("Not watched, after the clear.".into()), TtsInput::Flush]).await;
    assert_eq!(Arc::strong_count(&heard), 2, "the speech queued while set holds the watch");
    h.stop();
    assert_eq!(Arc::strong_count(&heard), 1, "let go with that speech");
    expect_inputs(&mut far, &[TtsInput::Cancel]).await;
    far.events.send(TtsEvent::Cancelled).await.unwrap();
    say_text(&h, "Not watched.").await;
    expect_inputs(&mut far, &[TtsInput::Text("Not watched.".into()), TtsInput::Flush]).await;
    far.events.send(audio(480, 0.5)).await.unwrap();
    until("the audio", || sink.samples().len() == 480).await;
    assert!(kinds(&heard).is_empty());
}

/// A feed's first audio is playable once a track reads it, not when it is
/// queued.
#[tokio::test]
async fn a_feeds_first_audio_is_playable_once_read() {
    let (feed, mut tracks) = Feed::new(24_000);
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), feed.clone()).await;
    let h = sp.handle();
    let heard = watch(&h);
    say_text(&h, "Hi.").await;
    expect_inputs(&mut far, &[TtsInput::Text("Hi.".into()), TtsInput::Flush]).await;
    far.events.send(audio(480, 0.5)).await.unwrap();
    until("synthesized", || kinds(&heard).len() == 1).await;
    settle().await;
    assert_eq!(kinds(&heard), ["synthesized"], "queued, not yet read");
    let track = tracks.try_recv().expect("a track");
    assert!(!read(&track, 10).is_empty());
    assert_eq!(kinds(&heard), ["synthesized", "playable"]);
}

#[test]
fn a_feed_drops_its_marks_on_clear() {
    let (feed, mut tracks) = Feed::new(1_000);
    let marked = Arc::new(AtomicBool::new(false));
    let m = Arc::clone(&marked);
    feed.play(vec![0.5; 10], 1_000);
    feed.play_marked(vec![0.5; 10], 1_000, Box::new(move || m.store(true, Ordering::SeqCst)));
    let track = tracks.try_recv().expect("a track");
    assert_eq!(read(&track, 10).len(), 10);
    assert!(!marked.load(Ordering::SeqCst), "its samples are not read yet");
    feed.clear();
    assert_eq!(Arc::strong_count(&marked), 1, "the mark is dropped, never called");
    assert!(!marked.load(Ordering::SeqCst));
}

// ---- Stop (desktop speaker's tests) ----

/// Starts saying a stalling sentence and a queued one, and waits until the
/// first chunk is in the sink.
async fn stalled() -> (Arc<FakeTts>, Arc<RecordingSink>, Speak, tokio::task::JoinHandle<Spoken>) {
    let sink = Arc::new(RecordingSink::held());
    let (tts, sp) = fake(&sink).await;
    let h = sp.handle();
    let task = tokio::spawn(async move { h.say("This one will stall midway through. Queued and never said.").await });
    until("first chunk", || !sink.chunks().is_empty()).await;
    (tts, sink, sp, task)
}

async fn stops_in_time(task: tokio::task::JoinHandle<Spoken>, t0: Instant) -> Spoken {
    let spoken = tokio::time::timeout(Duration::from_secs(1), task).await.unwrap().unwrap();
    assert!(t0.elapsed() < CLEAR_BUDGET, "stopped after {:?}", t0.elapsed());
    assert!(spoken.stopped);
    spoken
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stop_silences_at_once_and_cancels_synthesis() {
    let (tts, sink, sp, task) = stalled().await;
    let t0 = Instant::now();
    sp.handle().stop();
    assert!(sink.is_idle(), "stop clears the sink before returning");
    assert_eq!(sink.clears(), 1);
    stops_in_time(task, t0).await;
    until("the request to be dropped", || tts.stall_dropped()).await;
    assert_eq!(tts.said(), ["This one will stall midway through."], "the queued sentence is dropped");
    assert_eq!(sink.chunks().len(), 1, "nothing plays after the stop");
}

#[tokio::test]
async fn stop_is_idempotent_and_the_next_say_speaks() {
    let sink = Arc::new(RecordingSink::instant());
    let (tts, sp) = fake(&sink).await;
    let h = sp.handle();
    assert_eq!(h.epoch(), 0);
    h.stop();
    h.stop();
    let spoken = h.say(FIRST).await;
    assert!(!spoken.stopped && spoken.failed.is_empty());
    assert_eq!(tts.said(), [FIRST]);
    h.stop();
    h.stop();
    assert_eq!(h.epoch(), 4, "bumped per stop");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stop_also_ends_a_say_waiting_its_turn() {
    let (tts, _sink, sp, first) = stalled().await;
    let h = sp.handle();
    let second = tokio::spawn(async move { h.say(SECOND).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!second.is_finished(), "waits for the first say");
    let t0 = Instant::now();
    sp.handle().stop();
    stops_in_time(first, t0).await;
    stops_in_time(second, t0).await;
    assert!(!tts.said().contains(&SECOND.to_string()));
}

/// lumina's speech: the audio a session sends before it answers
/// `Cancelled` is the stopped speech's and never plays; what follows does.
#[tokio::test]
async fn audio_before_cancelled_never_plays() {
    let sink = Arc::new(RecordingSink::instant());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let h = sp.handle();
    say_text(&h, "A long answer.").await;
    expect_inputs(&mut far, &[TtsInput::Text("A long answer.".into()), TtsInput::Flush]).await;
    far.events.send(audio(4_800, 0.5)).await.unwrap();
    until("the first audio", || sink.samples().len() == 4_800).await;
    h.stop();
    expect_inputs(&mut far, &[TtsInput::Cancel]).await;
    far.events.send(audio(4_800, 0.5)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    settle().await;
    assert_eq!(sink.samples().len(), 4_800, "stale audio never plays");
    far.events.send(TtsEvent::Cancelled).await.unwrap();
    say_text(&h, "Next.").await;
    expect_inputs(&mut far, &[TtsInput::Text("Next.".into()), TtsInput::Flush]).await;
    far.events.send(audio(480, 0.25)).await.unwrap();
    until("the new speech", || sink.samples().len() == 5_280).await;
    assert!(sink.samples()[4_800..].iter().all(|s| *s == 0.25), "the new speech, none of the old");
}

/// Stopping one say, while it plays, silences it alone: the epoch stays,
/// the speech queued after it is sent again and plays, the reply in
/// progress goes on, and a later say plays.
#[tokio::test]
async fn stopping_one_say_while_it_plays_silences_only_it() {
    let sink = Arc::new(RecordingSink::instant());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let h = sp.handle();
    h.text("I will send it").await;
    let question = h.saying("Send the mail?");
    assert_eq!(h.queue("Other speech."), 1);
    expect_inputs(
        &mut far,
        &[
            TtsInput::Text("Send the mail?".into()),
            TtsInput::Flush,
            TtsInput::Text("Other speech.".into()),
            TtsInput::Flush,
        ],
    )
    .await;
    far.events.send(audio(480, 0.5)).await.unwrap();
    until("the question's audio", || sink.samples().len() == 480).await;

    let epoch = h.epoch();
    let stop = question.stopper();
    let waiting = tokio::spawn(question.finished());
    stop.stop();
    assert_eq!(sink.clears(), 1, "its audio is cleared before stop returns");
    assert_eq!(h.epoch(), epoch, "the epoch stays");
    let spoken = tokio::time::timeout(Duration::from_secs(1), waiting).await.unwrap().unwrap();
    assert!(spoken.stopped);
    expect_inputs(&mut far, &[TtsInput::Cancel, TtsInput::Text("Other speech.".into()), TtsInput::Flush]).await;

    // The question's audio before the cancel is answered never plays.
    far.events.send(audio(480, 0.5)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    far.events.send(TtsEvent::Cancelled).await.unwrap();
    far.events.send(audio(480, 0.25)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    until("the speech after it", || sink.samples().len() == 960).await;
    assert!(sink.samples()[480..].iter().all(|s| *s == 0.25), "only the speech after it");

    // The reply in progress goes on; a later say plays.
    h.text(" now. ").await;
    h.end_reply().await;
    expect_inputs(&mut far, &[TtsInput::Text("I will send it now.".into()), TtsInput::Flush]).await;
    far.events.send(audio(480, 0.75)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    let later = tokio::spawn({
        let h = h.clone();
        async move { h.say("Sent.").await }
    });
    expect_inputs(&mut far, &[TtsInput::Text("Sent.".into()), TtsInput::Flush]).await;
    far.events.send(audio(480, 1.0)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    let spoken = tokio::time::timeout(Duration::from_secs(1), later).await.unwrap().unwrap();
    assert!(!spoken.stopped && spoken.failed.is_empty());
    assert_eq!(sink.samples().len(), 1_920);
    assert_eq!(h.epoch(), epoch);
    stop.stop();
    assert_eq!(sink.clears(), 1, "a stop once the say is over does nothing");
}

/// Stopping a say queued behind speech still playing cuts nothing off: the
/// session still answers its sentence, whose audio is dropped, and the
/// speech after it plays.
#[tokio::test]
async fn stopping_a_say_waiting_its_turn_cuts_nothing_before_it() {
    let sink = Arc::new(RecordingSink::instant());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let h = sp.handle();
    let first = tokio::spawn({
        let h = h.clone();
        async move { h.say("First.").await }
    });
    expect_inputs(&mut far, &[TtsInput::Text("First.".into()), TtsInput::Flush]).await;
    let second = h.saying("Second.");
    h.queue("Third.");
    expect_inputs(
        &mut far,
        &[TtsInput::Text("Second.".into()), TtsInput::Flush, TtsInput::Text("Third.".into()), TtsInput::Flush],
    )
    .await;
    far.events.send(audio(480, 0.25)).await.unwrap();
    until("the first audio", || sink.samples().len() == 480).await;

    let epoch = h.epoch();
    second.stop();
    assert_eq!(sink.clears(), 0, "nothing playing is cut off");
    assert_eq!(h.epoch(), epoch);
    assert!(tokio::time::timeout(Duration::from_secs(1), second.finished()).await.unwrap().stopped);

    for level in [0.25, 0.5, 0.75] {
        if level != 0.25 {
            far.events.send(audio(480, level)).await.unwrap();
        }
        far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    }
    let spoken = tokio::time::timeout(Duration::from_secs(1), first).await.unwrap().unwrap();
    assert!(!spoken.stopped, "the speech before it was not stopped");
    until("the third", || sink.samples().len() == 960).await;
    settle().await;
    let samples = sink.samples();
    assert!(samples[..480].iter().all(|s| *s == 0.25) && samples[480..].iter().all(|s| *s == 0.75));
    assert_eq!(samples.len(), 960, "the stopped say never played");
}

/// A say not yet with any session is just forgotten.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stopping_a_say_not_yet_sent_forgets_it() {
    let (tts, _sink, sp, first) = stalled().await;
    let h = sp.handle();
    let second = h.saying(SECOND);
    second.stop();
    assert!(second.finished().await.stopped);
    assert_eq!(h.epoch(), 0);
    assert!(!first.is_finished(), "the stalled say goes on");
    h.stop();
    stops_in_time(first, Instant::now()).await;
    assert!(!tts.said().contains(&SECOND.to_string()));
}

/// A say synthesized whole while its audio still plays is still stopped:
/// the sink is cleared, nothing is speaking, the epoch stays, and a later
/// say plays.
#[tokio::test]
async fn stopping_a_say_synthesized_but_still_playing_clears_the_sink() {
    let sink = Arc::new(RecordingSink::held());
    let (_tts, sp) = fake(&sink).await;
    let h = sp.handle();
    let speaking = h.speaking();
    let question = h.saying(FIRST);
    until("its audio, answered", || sink.chunks().len() == 2).await;
    settle().await;
    assert!(speaking.is_busy(), "its audio still plays");

    let epoch = h.epoch();
    question.stop();
    assert_eq!(sink.clears(), 1, "cleared before stop returns");
    assert!(!speaking.is_busy());
    assert_eq!(h.epoch(), epoch, "the epoch stays");
    assert!(tokio::time::timeout(Duration::from_secs(1), question.finished()).await.unwrap().stopped);

    let later = h.saying(SECOND);
    until("the later say's audio", || sink.chunks().len() == 4).await;
    sink.finish();
    let spoken = tokio::time::timeout(Duration::from_secs(1), later.finished()).await.unwrap();
    assert!(!spoken.stopped && spoken.failed.is_empty());
    assert_eq!(sink.clears(), 1);
}

/// A say whose first sentence is answered and still plays while its next
/// is being synthesized: its audio is cleared with the synthesis.
#[tokio::test]
async fn stopping_a_say_between_its_sentences_clears_the_one_heard() {
    let sink = Arc::new(RecordingSink::instant());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let h = sp.handle();
    let question = h.saying(&format!("{FIRST} {SECOND}"));
    expect_inputs(
        &mut far,
        &[TtsInput::Text(FIRST.into()), TtsInput::Flush, TtsInput::Text(SECOND.into()), TtsInput::Flush],
    )
    .await;
    far.events.send(audio(480, 0.5)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    until("the first sentence's audio", || sink.samples().len() == 480).await;
    settle().await;
    question.stop();
    assert_eq!(sink.clears(), 1, "the first sentence's audio is cleared");
    expect_inputs(&mut far, &[TtsInput::Cancel]).await;
    assert!(tokio::time::timeout(Duration::from_secs(1), question.finished()).await.unwrap().stopped);
}

/// When later speech's audio is already in the sink behind a synthesized
/// say, the sink is left alone: nothing is cut off or heard twice, and
/// the say's waiter still ends stopped.
#[tokio::test]
async fn stopping_a_synthesized_say_with_later_audio_behind_it_leaves_the_sink() {
    let sink = Arc::new(RecordingSink::held());
    let (_tts, sp) = fake(&sink).await;
    let h = sp.handle();
    let speaking = h.speaking();
    let question = h.saying(FIRST);
    assert_eq!(h.queue(SECOND), 1);
    until("both audio, answered", || sink.chunks().len() == 4).await;
    settle().await;

    let epoch = h.epoch();
    question.stop();
    assert_eq!(sink.clears(), 0, "the later speech is not cut off");
    assert_eq!(h.epoch(), epoch);
    assert!(tokio::time::timeout(Duration::from_secs(1), question.finished()).await.unwrap().stopped);
    assert!(speaking.is_busy(), "the sink plays on");
    sink.finish();
    assert!(!speaking.is_busy());
}

// ---- Speaking, resampling, the WAV ----

#[tokio::test]
async fn speaking_holds_from_the_first_audio_until_the_sink_is_idle() {
    let sink = Arc::new(RecordingSink::held());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let h = sp.handle();
    let speaking = h.speaking();
    assert!(!speaking.is_busy());
    say_text(&h, "Hello there.").await;
    expect_inputs(&mut far, &[TtsInput::Text("Hello there.".into()), TtsInput::Flush]).await;
    settle().await;
    assert!(!speaking.is_busy(), "nothing queued yet");
    assert!(sink.more_coming_now(), "the sink knows more is coming");
    far.events.send(audio(480, 0.5)).await.unwrap();
    until("audio", || !sink.chunks().is_empty()).await;
    assert!(speaking.is_busy(), "from the first audio queued");
    sink.finish();
    assert!(speaking.is_busy(), "the utterance has more to come");
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    settle().await;
    assert!(!speaking.is_busy(), "answered and the sink idle");
    assert!(!sink.more_coming_now());

    say_text(&h, "Again.").await;
    far.events.send(audio(480, 0.5)).await.unwrap();
    until("audio", || sink.chunks().len() == 2).await;
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    settle().await;
    assert!(speaking.is_busy(), "answered, the sink still playing");
    h.stop();
    assert!(!speaking.is_busy(), "a stop is quiet at once");
}

#[tokio::test]
async fn audio_is_resampled_to_the_sinks_rate() {
    let sink = Arc::new(RecordingSink::instant().at(48_000));
    let (_tts, sp) = fake(&sink).await;
    let spoken = sp.handle().say(FIRST).await;
    assert!(spoken.failed.is_empty());
    assert_eq!(sink.samples().len(), 2 * 2 * chars(FIRST), "24 kHz doubled, the filter's tail included");
}

#[tokio::test]
async fn several_channels_are_mixed_to_mono() {
    let sink = Arc::new(RecordingSink::instant());
    let stereo = AudioFormat { channels: 2, ..AudioFormat::f32(24_000) };
    let (_tts, _sessions, sp, mut far) = manual(stereo, sink.clone()).await;
    say_text(&sp.handle(), "Hello there.").await;
    expect_inputs(&mut far, &[TtsInput::Text("Hello there.".into()), TtsInput::Flush]).await;
    let pairs: Vec<u8> = [0.2f32, 0.4].repeat(100).into_iter().flat_map(f32::to_le_bytes).collect();
    far.events.send(TtsEvent::Audio(AudioChunk::new(pairs))).await.unwrap();
    until("audio", || sink.samples().len() == 100).await;
    assert!(sink.samples().iter().all(|s| (s - 0.3).abs() < 1e-6));
}

#[tokio::test]
async fn the_last_utterance_is_written_as_a_wav() {
    let path = std::env::temp_dir().join(format!("simply-voice-speak-test-{}.wav", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let sink = Arc::new(RecordingSink::instant());
    let tts = FakeTts::new();
    let opts = SpeakOptions { last_utterance_wav: Some(path.clone()), ..SpeakOptions::default() };
    let sp = open_with(tts.streaming(), &sink, opts).await;
    sp.handle().say(FIRST).await;
    let want = 44 + 4 * 2 * chars(FIRST);
    until("the wav", || std::fs::metadata(&path).is_ok_and(|m| m.len() as usize == want)).await;
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 24_000);
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn tts_config_is_forwarded_preserved_across_reopen_and_rebind_and_updated_by_rebind_config() {
    let sink = Arc::new(RecordingSink::instant());
    let (tts, mut sessions) = ManualTts::new(AudioFormat::f32(24_000));
    let opts = SpeakOptions {
        tts: crate::StreamingTtsConfig::default()
            .with_language("en")
            .with_voice_locale("en-GB")
            .with_expressiveness(2.5)
            .with_phoneme_hint("Voxtral", ["v", "ɔ", "k", "s", "t", "r", "ə", "l"]),
        ..SpeakOptions::default()
    };
    let sp = Speak::open(tts.clone(), "voice_478", sink.clone(), opts).await.unwrap();
    let s0 = sessions.recv().await.unwrap();
    assert_eq!(s0.cfg.voice, "voice_478");
    assert_eq!(s0.cfg.language.as_deref(), Some("en"));
    assert_eq!(s0.cfg.voice_locale.as_deref(), Some("en-GB"));
    assert_eq!(s0.cfg.expressiveness, Some(2.5));
    assert!(s0.cfg.phoneme_hints.contains_key("Voxtral"));

    // Session closes -> reopen preserves the full StreamingTtsConfig.
    drop(s0);
    settle().await;
    say_text(&sp.handle(), "Reopen me.").await;
    let mut s1 = sessions.recv().await.unwrap();
    assert_eq!(s1.cfg.voice, "voice_478");
    assert_eq!(s1.cfg.language.as_deref(), Some("en"));
    assert_eq!(s1.cfg.expressiveness, Some(2.5));
    expect_inputs(&mut s1, &[TtsInput::Text("Reopen me.".into()), TtsInput::Flush]).await;
    s1.events.send(TtsEvent::UtteranceDone).await.unwrap();
    settle().await;

    // rebind updates voice while keeping the other StreamingTtsConfig fields.
    sp.rebind(tts.clone(), "voice_592").await.unwrap();
    let s2 = sessions.recv().await.unwrap();
    assert_eq!(s2.cfg.voice, "voice_592");
    assert_eq!(s2.cfg.language.as_deref(), Some("en"));
    assert_eq!(s2.cfg.expressiveness, Some(2.5));

    // rebind_config replaces the full StreamingTtsConfig.
    let new_cfg = crate::StreamingTtsConfig::new("voice_478")
        .with_language("fr")
        .with_expressiveness(3.5);
    sp.rebind_config(tts.clone(), new_cfg.clone()).await.unwrap();
    let s3 = sessions.recv().await.unwrap();
    assert_eq!(s3.cfg, new_cfg);
}

// ---- The session: reopen, rebind, close ----

#[tokio::test]
async fn a_closed_session_fails_what_it_owed_and_reopens() {
    let sink = Arc::new(RecordingSink::instant());
    let (tts, mut sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let h = sp.handle();
    let first = tokio::spawn({
        let h = h.clone();
        async move { h.say("Hello there.").await }
    });
    expect_inputs(&mut far, &[TtsInput::Text("Hello there.".into()), TtsInput::Flush]).await;
    drop(far);
    let spoken = tokio::time::timeout(Duration::from_secs(1), first).await.unwrap().unwrap();
    assert_eq!(spoken.failed.len(), 1);
    assert!(spoken.failed[0].contains("closed"), "{:?}", spoken.failed);

    let second = tokio::spawn({
        let h = h.clone();
        async move { h.say("Second one.").await }
    });
    let mut far = sessions.recv().await.expect("reopened");
    expect_inputs(&mut far, &[TtsInput::Text("Second one.".into()), TtsInput::Flush]).await;
    far.events.send(audio(480, 0.5)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    let spoken = tokio::time::timeout(Duration::from_secs(1), second).await.unwrap().unwrap();
    assert!(spoken.failed.is_empty() && spoken.first_audio.is_some());
    assert_eq!(tts.opens(), 2);
}

#[tokio::test]
async fn a_failed_open_fails_the_sentence_and_the_next_tries_again() {
    let sink = Arc::new(RecordingSink::instant());
    let (tts, mut sessions, sp, far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    drop(far);
    settle().await;
    tts.fail_opens(1);
    let h = sp.handle();
    let spoken = h.say("Hello there.").await;
    assert_eq!(spoken.failed.len(), 1);
    assert!(spoken.failed[0].contains("did not open"), "{:?}", spoken.failed);
    say_text(&h, "Second one.").await;
    let mut far = sessions.recv().await.expect("opened again");
    expect_inputs(&mut far, &[TtsInput::Text("Second one.".into()), TtsInput::Flush]).await;
    assert_eq!(tts.opens(), 3);
}

/// lumina's voice switch: a rebound session takes over once the old one is
/// quiet, never mid-utterance.
#[tokio::test]
async fn rebind_takes_over_only_when_quiet() {
    let sink = Arc::new(RecordingSink::held());
    let (_a, _sa, sp, mut far_a) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let (b, mut sb) = ManualTts::new(AudioFormat::f32(24_000));
    let h = sp.handle();
    say_text(&h, "Hello there.").await;
    expect_inputs(&mut far_a, &[TtsInput::Text("Hello there.".into()), TtsInput::Flush]).await;
    far_a.events.send(audio(480, 0.5)).await.unwrap();
    until("audio", || !sink.chunks().is_empty()).await;

    sp.rebind(b.clone(), "b").await.expect("opens");
    let mut far_b = sb.recv().await.expect("the new session");
    assert_eq!(far_b.voice, "b");
    say_text(&h, "Still the old voice.").await;
    expect_inputs(&mut far_a, &[TtsInput::Text("Still the old voice.".into()), TtsInput::Flush]).await;

    far_a.events.send(TtsEvent::UtteranceDone).await.unwrap();
    far_a.events.send(TtsEvent::UtteranceDone).await.unwrap();
    settle().await;
    sink.finish();
    say_text(&h, "Now the new one.").await;
    expect_inputs(&mut far_b, &[TtsInput::Text("Now the new one.".into()), TtsInput::Flush]).await;
    assert_eq!(far_a.inputs.recv().await, None, "the old session is closed");
}

#[tokio::test]
async fn a_rebind_that_fails_to_open_opens_at_the_next_speech() {
    let sink = Arc::new(RecordingSink::instant());
    let (_a, _sa, sp, mut far_a) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let (b, mut sb) = ManualTts::new(AudioFormat::f32(24_000));
    b.fail_opens(1);
    assert!(sp.rebind(b.clone(), "b").await.is_err());
    say_text(&sp.handle(), "Hello there.").await;
    let mut far_b = sb.recv().await.expect("opened at the next speech");
    expect_inputs(&mut far_b, &[TtsInput::Text("Hello there.".into()), TtsInput::Flush]).await;
    assert_eq!(b.opens(), 2);
    assert_eq!(far_a.inputs.recv().await, None, "the old session is closed");
}

/// lumina's speech: dropping it closes its session; a waiting say ends.
#[tokio::test]
async fn dropping_speak_closes_its_session_and_ends_a_waiting_say() {
    let sink = Arc::new(RecordingSink::held());
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), sink.clone()).await;
    let h = sp.handle();
    let waiting = tokio::spawn({
        let h = h.clone();
        async move { h.say("Hello there.").await }
    });
    expect_inputs(&mut far, &[TtsInput::Text("Hello there.".into()), TtsInput::Flush]).await;
    drop(sp);
    let spoken = tokio::time::timeout(Duration::from_secs(1), waiting).await.unwrap().unwrap();
    assert!(spoken.stopped);
    assert!(sink.is_idle());
    settle().await;
    assert!(far.events.send(TtsEvent::UtteranceDone).await.is_err(), "nobody reads the session's events");
    assert_eq!(far.inputs.recv().await, None, "and nobody pushes to it");
    assert!(h.say("Too late.").await.stopped);
    h.text("Ignored.").await;
    h.stop();
}

// ---- Feed (lumina's speech track) ----

/// Reads up to `n` samples, a tick at a time as a mixer would.
fn read(track: &FeedReader, n: usize) -> Vec<f32> {
    let mut out = Vec::new();
    while out.len() < n {
        let mut buf = vec![0f32; n - out.len()];
        let got = track.read_samples(&mut buf);
        if got == 0 {
            break;
        }
        out.extend_from_slice(&buf[..got]);
    }
    out
}

/// Audio plays as it arrives, resampled to 48 kHz on one track, padded with
/// silence while the next audio is late, and the track ends once the
/// utterances are answered and played.
#[tokio::test]
async fn a_feed_plays_audio_as_it_arrives() {
    const TICK: usize = 960;
    let (feed, mut tracks) = Feed::new(48_000);
    let (_tts, _sessions, sp, mut far) = manual(AudioFormat::f32(24_000), feed.clone()).await;
    say_text(&sp.handle(), "Hi.").await;
    expect_inputs(&mut far, &[TtsInput::Text("Hi.".into()), TtsInput::Flush]).await;
    settle().await;
    assert!(tracks.try_recv().is_err(), "no track before the first audio");
    far.events.send(audio(480, 0.8)).await.unwrap();
    settle().await;
    let track = tracks.try_recv().expect("a track");
    let first = read(&track, 4 * TICK);
    assert_eq!(first.len(), 4 * TICK, "the 20 ms of speech, then silence while more is coming");
    assert!(first[100..900].iter().all(|s| (s - 0.8).abs() < 0.01), "level kept through the resampler");
    assert!(first[2 * TICK..].iter().all(|s| *s == 0.0));
    far.events.send(audio(480, 0.8)).await.unwrap();
    far.events.send(TtsEvent::UtteranceDone).await.unwrap();
    settle().await;
    assert!(tracks.try_recv().is_err(), "late audio goes on the same track");
    let rest = read(&track, 10 * TICK);
    assert!(rest.len() > TICK && rest.len() < 2 * TICK, "the rest, its filter tail, then the end: {}", rest.len());
    assert!(read(&track, TICK).is_empty() && track.is_over(), "the track is over");
    far.events.send(audio(480, 0.8)).await.unwrap();
    settle().await;
    assert!(tracks.try_recv().is_ok(), "new audio starts a new track");
}

#[tokio::test]
async fn a_feed_passes_the_sink_check_and_a_clear_ends_its_track() {
    let (feed, mut tracks) = Feed::new(48_000);
    check_sink(&*feed);
    for _ in 0..2 {
        assert!(tracks.try_recv().expect("the check's tracks").is_over(), "cleared");
    }
    feed.more_coming(true);
    feed.play(vec![0.5; 4_800], 48_000);
    let track = tracks.try_recv().expect("the next track");
    assert_eq!(read(&track, 960).len(), 960);
    feed.clear();
    assert!(read(&track, 960).is_empty() && track.is_over());
    assert_eq!(feed.played(), 960);
}

#[test]
fn a_starved_feed_ends_its_track_in_time() {
    let (feed, mut tracks) = Feed::new(1_000);
    feed.more_coming(true);
    feed.play(vec![0.5; 20], 1_000);
    let track = tracks.try_recv().expect("a track");
    let got = read(&track, 100_000);
    assert_eq!(got.len(), 20 + 5_000, "the audio, then five seconds of silence");
    assert!(track.is_over());
}

#[test]
fn a_feed_reader_reads_bytes() {
    use std::io::{Read, Seek, SeekFrom};
    let (feed, mut tracks) = Feed::new(48_000);
    feed.play(vec![0.25; 4], 48_000);
    let mut track = tracks.try_recv().expect("a track");
    let mut buf = [0u8; 18];
    assert_eq!(track.read(&mut buf).unwrap(), 16, "whole samples only");
    assert_eq!(f32::from_le_bytes(buf[..4].try_into().unwrap()), 0.25);
    assert!(track.seek(SeekFrom::Start(0)).is_err());
}
