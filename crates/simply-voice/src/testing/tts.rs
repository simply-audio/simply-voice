//! [`FakeTts`]: a text-to-speech provider for tests.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::stream::{self, StreamExt};
use tokio::sync::mpsc;

use crate::audio::AudioFormat;
use crate::provider::{
    AudioStream, SentenceStreamingTts, SentenceTts, StreamingTts, StreamingTtsConfig, TtsEvent, TtsInput, TtsSession,
};

/// How many inputs and events a manual session buffers.
const CHANNEL: usize = 256;

/// The text that makes a sentence fail.
const FAIL: &str = "fail";
/// The text that makes a sentence stall after its first chunk.
const STALL: &str = "stall";

/// A [`SentenceTts`] at 24 kHz PCM16 that speaks each text as two chunks
/// of one sample per character (value `0x1010`), so a test can tell
/// sentences apart by the length of their audio.
///
/// Markers in the text:
/// - "fail": the request fails before any audio;
/// - "stall": the request sends its first chunk and then hangs until it is
///   dropped; [`FakeTts::stall_dropped`] reports the drop.
///
/// [`FakeTts::streaming`] puts it behind [`StreamingTts`] with
/// [`SentenceStreamingTts`], one request per sentence.
#[derive(Default)]
pub struct FakeTts {
    said: Mutex<Vec<String>>,
    dropped: Arc<AtomicBool>,
}

impl FakeTts {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The same provider as a [`StreamingTts`].
    pub fn streaming(self: &Arc<Self>) -> Arc<dyn StreamingTts> {
        Arc::new(SentenceStreamingTts::new(Arc::clone(self)))
    }

    /// Every text requested, in order.
    pub fn said(&self) -> Vec<String> {
        self.said.lock().unwrap().clone()
    }

    /// A stalled request has been dropped.
    pub fn stall_dropped(&self) -> bool {
        self.dropped.load(Ordering::SeqCst)
    }
}

/// Sets its flag when dropped.
struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

impl SentenceTts for FakeTts {
    fn format(&self) -> AudioFormat {
        AudioFormat::pcm16(24_000)
    }

    fn speak(&self, text: String, _voice: String) -> AudioStream {
        self.said.lock().unwrap().push(text.clone());
        let dropped = Arc::clone(&self.dropped);
        let half: Vec<u8> = vec![0x10; 2 * text.chars().count()];
        stream::unfold(0, move |step| {
            let (text, half, dropped) = (text.clone(), half.clone(), Arc::clone(&dropped));
            async move {
                match step {
                    0 if text.contains(FAIL) => Some((Err(anyhow::anyhow!("fake failure")), 9)),
                    0 => Some((Ok(half.into()), 1)),
                    1 if text.contains(STALL) => {
                        let _flag = DropFlag(dropped);
                        std::future::pending::<()>().await;
                        None
                    }
                    1 => Some((Ok(half.into()), 2)),
                    _ => None,
                }
            }
        })
        .boxed()
    }
}

/// The test's end of a hand-driven session ([`ManualTts`]): what the
/// caller sent arrives on `inputs`, and the test sends the provider's
/// events on `events`. Dropping `events` closes the session from the
/// provider's side.
pub struct ManualTtsSession {
    /// The voice it was opened with.
    pub voice: String,
    /// The full config it was opened with.
    pub cfg: StreamingTtsConfig,
    pub inputs: mpsc::Receiver<TtsInput>,
    pub events: mpsc::Sender<TtsEvent>,
}

/// A [`StreamingTts`] whose sessions the test drives: each open hands a
/// [`ManualTtsSession`] to the receiver [`ManualTts::new`] returns.
pub struct ManualTts {
    format: AudioFormat,
    sessions: mpsc::UnboundedSender<ManualTtsSession>,
    opens: Mutex<usize>,
    fail_opens: Mutex<usize>,
}

impl ManualTts {
    /// Sessions that declare `format`, and where the test gets them.
    pub fn new(format: AudioFormat) -> (Arc<Self>, mpsc::UnboundedReceiver<ManualTtsSession>) {
        let (sessions, rx) = mpsc::unbounded_channel();
        (Arc::new(Self { format, sessions, opens: Mutex::new(0), fail_opens: Mutex::new(0) }), rx)
    }

    /// The next `n` opens fail (they are counted all the same).
    pub fn fail_opens(&self, n: usize) {
        *self.fail_opens.lock().unwrap() = n;
    }

    /// Opens asked for, failed ones included.
    pub fn opens(&self) -> usize {
        *self.opens.lock().unwrap()
    }
}

#[async_trait]
impl StreamingTts for ManualTts {
    async fn open(&self, cfg: StreamingTtsConfig) -> anyhow::Result<TtsSession> {
        *self.opens.lock().unwrap() += 1;
        {
            let mut fail = self.fail_opens.lock().unwrap();
            if *fail > 0 {
                *fail -= 1;
                anyhow::bail!("fake open failure");
            }
        }
        let (in_tx, in_rx) = mpsc::channel(CHANNEL);
        let (ev_tx, ev_rx) = mpsc::channel(CHANNEL);
        self.sessions
            .send(ManualTtsSession { voice: cfg.voice.clone(), cfg, inputs: in_rx, events: ev_tx })
            .map_err(|_| anyhow::anyhow!("the test stopped taking sessions"))?;
        Ok((self.format, in_tx, ev_rx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn sentences_speak_fail_and_stall_on_cue() {
        let tts = FakeTts::new();
        let ok: Vec<_> = tts.speak("hello".into(), String::new()).collect().await;
        assert_eq!(ok.iter().map(|c| c.as_ref().unwrap().len()).collect::<Vec<_>>(), [10, 10]);
        let failed: Vec<_> = tts.speak("please fail".into(), String::new()).collect().await;
        assert_eq!(failed.len(), 1);
        assert!(failed[0].is_err());

        let mut stalled = tts.speak("stall here".into(), String::new());
        assert!(stalled.next().await.unwrap().is_ok());
        let pending = tokio::time::timeout(std::time::Duration::from_millis(20), stalled.next()).await;
        assert!(pending.is_err(), "the second chunk never comes");
        assert!(!tts.stall_dropped());
        drop(stalled);
        assert!(tts.stall_dropped());
        assert_eq!(tts.said(), ["hello", "please fail", "stall here"]);
    }

    #[tokio::test]
    async fn it_streams_as_a_session() {
        let tts = FakeTts::new();
        let (format, tx, mut rx) = tts.streaming().open(StreamingTtsConfig::default()).await.unwrap();
        assert_eq!(format.sample_rate, 24_000);
        tx.send(TtsInput::Text("Hi there.".into())).await.unwrap();
        tx.send(TtsInput::Flush).await.unwrap();
        let mut bytes = 0;
        loop {
            match rx.recv().await.unwrap() {
                TtsEvent::Audio(chunk) => bytes += chunk.data.len(),
                TtsEvent::UtteranceDone => break,
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(bytes, 2 * 2 * "Hi there.".len());
    }
}
