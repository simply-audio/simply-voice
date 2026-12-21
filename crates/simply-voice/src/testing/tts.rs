//! [`FakeTts`]: a text-to-speech provider for tests.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures::stream::{self, StreamExt};

use crate::audio::AudioFormat;
use crate::provider::{AudioStream, SentenceStreamingTts, SentenceTts, StreamingTts};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{StreamingTtsConfig, TtsEvent, TtsInput};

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
