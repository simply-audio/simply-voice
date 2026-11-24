use anyhow::Result;
use async_trait::async_trait;
use tokio::sync::mpsc;

use crate::audio::{Audio, AudioChunk};

/// Text-to-speech provider: takes text, produces audio.
#[async_trait]
pub trait TtsProvider: Send + Sync {
    /// Synthesize a complete text string into audio (non-streaming).
    /// `voice` is a provider-specific voice ID. Empty string uses the provider default.
    /// Returns `Audio` which includes format metadata (encoding, sample rate).
    async fn synthesize(&self, text: &str, voice: &str) -> Result<Audio>;

    /// Start a streaming synthesis session.
    ///
    /// Returns a sender for text fragments and a receiver for audio chunks.
    /// Send text as it arrives (e.g., token-by-token from an LLM); receive audio chunks.
    /// Drop the sender to signal end of input.
    async fn stream(&self) -> Result<(mpsc::Sender<String>, mpsc::Receiver<AudioChunk>)>;

    /// List available voices for this provider.
    async fn voices(&self) -> Result<Vec<Voice>>;
}

/// A voice available from a TTS provider.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Voice {
    /// Provider-specific voice ID.
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// BCP 47 language tag (e.g. `"en-US"`, `"fr"`), when the provider reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Voice gender (e.g. `"female"`, `"male"`, `"neutral"`), when the provider reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gender: Option<String>,
}

impl Voice {
    /// A voice known only by its provider ID and display name.
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            language: None,
            gender: None,
        }
    }
}
