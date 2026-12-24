pub mod audio;
pub mod hear;
pub mod provider;
pub mod providers;
pub mod session;
pub mod speak;
pub mod vad;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use audio::{Audio, AudioChunk, AudioEncoding, AudioFormat};
pub use audio::{Busy, Frame, Framer, Resampler};
pub use provider::{
    SttProvider, TtsProvider, RealtimeProvider,
    Transcription, Voice,
    RealtimeConfig, RealtimeEvent, RealtimeInput,
    StreamingTts, StreamingTtsConfig, TtsEvent, TtsInput, TtsSession, BatchStreamingTts,
    SentenceTts, SentenceStreamingTts, SentenceChunker, AudioStream,
    StreamingStt, StreamingSttConfig, SttCaps, SttEvent, SttInput, SttSession, TurnEnd,
    BatchStreamingStt,
};
pub use session::{VoiceEvent, VoiceInput, VoiceState};
pub use speak::{SpokenStream, SpokenText};
pub use speak::{AudioSink, Feed, FirstAudio, SayStop, Saying, Speak, SpeakHandle, SpeakOptions, Spoken};
pub use vad::{VoiceActivityDetector, VadEvent};
pub use vad::{default_detector, DetectorConfig, DetectorKind, SpeechDetector};

#[cfg(feature = "whisper")]
pub use providers::WhisperProvider;

#[cfg(feature = "voxtral")]
pub use providers::{
    VoxtralProvider, VoxtralRealtimeStt, VoxtralRealtimeTts, VoxtralStreamingMode, VoxtralTurnDetection,
};

#[cfg(feature = "gemini")]
pub use providers::{GeminiProvider, GeminiRealtimeStt, GeminiRealtimeTts};

#[cfg(feature = "elevenlabs")]
pub use providers::ElevenLabsProvider;

#[cfg(feature = "pocket-tts")]
pub use providers::PocketTtsProvider;

#[cfg(feature = "kyutai")]
pub use providers::KyutaiSttProvider;
