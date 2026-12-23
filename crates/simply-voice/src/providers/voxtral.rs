//! Voxtral provider — STT via realtime transcription WebSocket,
//! TTS via speech generation REST API. Streaming TTS over the realtime
//! WebSocket is [`VoxtralRealtimeTts`](super::VoxtralRealtimeTts)
//! (`VoxtralProvider::realtime_tts`).
//!
//! Works with both Mistral's hosted API and local vLLM serving.
//! Set `base_url` to point at your local vLLM instance.

use std::collections::BTreeMap;

use anyhow::Result;
use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD, Engine};
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use reqwest::Client;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;
use tracing::{debug, error, warn};

use crate::audio::{Audio, AudioChunk};
use crate::provider::{SttProvider, TtsProvider, Transcription, Voice};

pub(crate) const DEFAULT_BASE_URL: &str = "https://api.mistral.ai";
/// Voxtral Mini Transcribe Realtime 3.1: both `transcribe` (one connection per
/// utterance, no session settings) and the streaming
/// [`VoxtralRealtimeStt`](super::VoxtralRealtimeStt) use it.
pub(crate) const DEFAULT_STT_MODEL: &str = "voxtral-mini-transcribe-realtime-3-1";
/// Voxtral TTS 3.1: the REST endpoint and the realtime one
/// ([`VoxtralRealtimeTts`](super::VoxtralRealtimeTts)) both serve it, and it
/// takes Voxtral 2's voices as well as its own.
pub(crate) const DEFAULT_TTS_MODEL: &str = "voxtral-mini-tts-3-1";
/// Default English voice when callers pass an empty voice ID: Sheila
/// (`en-US`, female), Mistral's documented Voxtral TTS 3.1 preset.
pub(crate) const DEFAULT_VOICE: &str = "voice_478";

/// Maximum reference audio clip duration for voice cloning on Voxtral 3.1.
const MAX_REF_AUDIO_SECS: f64 = 30.0;

/// Voxtral 3.1 TTS generation options shared between REST and realtime.
#[derive(Debug, Clone, Default)]
pub(crate) struct VoxtralTtsOptions {
    pub(crate) language: Option<String>,
    pub(crate) voice_locale: Option<String>,
    pub(crate) expressiveness: Option<f32>,
    pub(crate) phoneme_hints: BTreeMap<String, Vec<String>>,
    pub(crate) ref_audio: Option<Bytes>,
}

impl VoxtralTtsOptions {
    pub(crate) fn validate(&self, label: &str) -> Result<()> {
        if let Some(expr) = self.expressiveness {
            if !expr.is_finite() || !(1.0..=4.0).contains(&expr) {
                anyhow::bail!("{label}: expressiveness {expr} must be between 1.0 and 4.0");
            }
        }
        if let Some(ref audio) = self.ref_audio {
            if let Some(secs) = wav_duration_secs(audio) {
                if secs > MAX_REF_AUDIO_SECS {
                    anyhow::bail!(
                        "{label}: ref_audio duration ({secs:.1}s) exceeds the 30-second cloning clip cap"
                    );
                }
            }
        }
        Ok(())
    }

    pub(crate) fn apply_to_json(&self, obj: &mut serde_json::Map<String, Value>, voice: &str) {
        if let Some(ref audio) = self.ref_audio {
            obj.insert("ref_audio".into(), json!(STANDARD.encode(audio)));
        } else {
            let voice_id = if voice.is_empty() { DEFAULT_VOICE } else { voice };
            obj.insert("voice".into(), json!(voice_id));
        }
        if let Some(ref lang) = self.language {
            if !lang.is_empty() {
                obj.insert("language".into(), json!(lang));
            }
        }
        if let Some(ref locale) = self.voice_locale {
            if !locale.is_empty() {
                obj.insert("voice_locale".into(), json!(locale));
            }
        }
        if let Some(expr) = self.expressiveness {
            obj.insert("expressiveness".into(), json!(expr));
        }
        if !self.phoneme_hints.is_empty() {
            obj.insert("phoneme_hints".into(), json!(self.phoneme_hints));
        }
    }
}

/// Duration in seconds of a RIFF/WAVE clip, or `None` if `bytes` does not
/// carry a recognizable WAV header.
pub(crate) fn wav_duration_secs(bytes: &[u8]) -> Option<f64> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut offset = 12usize;
    let mut byte_rate = 0u32;
    let mut data_size: Option<u64> = None;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        let data_start = offset + 8;
        if id == b"fmt " && size >= 16 && data_start + 16 <= bytes.len() {
            byte_rate = u32::from_le_bytes([
                bytes[data_start + 8],
                bytes[data_start + 9],
                bytes[data_start + 10],
                bytes[data_start + 11],
            ]);
        } else if id == b"data" {
            let actual = if size == u32::MAX {
                bytes.len().saturating_sub(data_start) as u64
            } else {
                size as u64
            };
            data_size = Some(actual);
        }
        let step = (size as usize).saturating_add((size as usize) & 1);
        offset = data_start.saturating_add(step);
    }
    let data = data_size?;
    if byte_rate == 0 {
        return None;
    }
    Some(data as f64 / byte_rate as f64)
}

/// Maximum voices requested per page (Mistral's documented cap is 100).
const VOICES_PAGE_SIZE: usize = 100;
/// Guard against a misbehaving server repeating pagination cursors forever.
const MAX_VOICE_PAGES: usize = 100;

pub struct VoxtralProvider {
    client: Client,
    api_key: String,
    base_url: String,
    stt_model: String,
    tts_model: String,
    tts_options: VoxtralTtsOptions,
}

impl VoxtralProvider {
    /// Connect to Mistral's hosted API.
    pub fn new(api_key: String) -> Self {
        Self {
            client: Client::new(),
            api_key,
            base_url: DEFAULT_BASE_URL.to_string(),
            stt_model: DEFAULT_STT_MODEL.to_string(),
            tts_model: DEFAULT_TTS_MODEL.to_string(),
            tts_options: VoxtralTtsOptions::default(),
        }
    }

    /// Connect to a local vLLM instance (or any compatible server).
    pub fn local(base_url: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: String::new(),
            base_url: base_url.into(),
            stt_model: "mistralai/Voxtral-Mini-4B-Realtime-2602".to_string(),
            tts_model: "mistralai/Voxtral-4B-TTS-2603".to_string(),
            tts_options: VoxtralTtsOptions::default(),
        }
    }

    pub fn with_stt_model(mut self, model: impl Into<String>) -> Self {
        self.stt_model = model.into();
        self
    }

    pub fn with_tts_model(mut self, model: impl Into<String>) -> Self {
        self.tts_model = model.into();
        self
    }

    /// Base language code for TTS (e.g. `"en"`, `"fr"`, `"yue"`).
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.tts_options.language = Some(language.into());
        self
    }

    /// Accent or locale code for TTS (e.g. `"en-GB"`, `"fr"`).
    pub fn with_voice_locale(mut self, locale: impl Into<String>) -> Self {
        self.tts_options.voice_locale = Some(locale.into());
        self
    }

    /// Expressiveness / prosody strength for TTS (1.0–4.0 on Voxtral 3.1).
    pub fn with_expressiveness(mut self, expressiveness: f32) -> Self {
        self.tts_options.expressiveness = Some(expressiveness);
        self
    }

    /// Replace the word-to-IPA phoneme hints map for TTS.
    pub fn with_phoneme_hints(mut self, hints: BTreeMap<String, Vec<String>>) -> Self {
        self.tts_options.phoneme_hints = hints;
        self
    }

    /// Add a single word-to-IPA phoneme hint for TTS.
    pub fn with_phoneme_hint(
        mut self,
        word: impl Into<String>,
        phonemes: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.tts_options
            .phoneme_hints
            .insert(word.into(), phonemes.into_iter().map(Into::into).collect());
        self
    }

    /// Reference audio clip for zero-shot voice cloning (up to 30 s on
    /// Voxtral 3.1). When set, `"voice"` is omitted from the request.
    pub fn with_ref_audio(mut self, audio: impl Into<Bytes>) -> Self {
        self.tts_options.ref_audio = Some(audio.into());
        self
    }

    /// Realtime TTS on the same server, key, TTS model and TTS options,
    /// behind [`StreamingTts`](crate::StreamingTts).
    pub fn realtime_tts(&self) -> super::VoxtralRealtimeTts {
        super::VoxtralRealtimeTts::new(self.api_key.clone())
            .with_base_url(self.base_url.clone())
            .with_model(self.tts_model.clone())
            .with_tts_options(self.tts_options.clone())
    }

    /// Realtime transcription with turn detection on the same server, key and
    /// STT model, behind [`StreamingStt`](crate::StreamingStt).
    pub fn realtime_stt(&self) -> super::VoxtralRealtimeStt {
        super::VoxtralRealtimeStt::new(self.api_key.clone())
            .with_base_url(self.base_url.clone())
            .with_model(self.stt_model.clone())
    }

    /// HTTP base URL (e.g. "https://api.mistral.ai" or "http://localhost:8000").
    fn http_url(&self, path: &str) -> String {
        format!("{}{path}", self.base_url.trim_end_matches('/'))
    }

    /// Cursor-paginated voice list (`GET /v2/audio/voices`). Returns `Ok(None)`
    /// when the server answers 404 or 405 so callers can fall back to the
    /// legacy `/v1/audio/voices` endpoint.
    async fn voices_v2(&self) -> Result<Option<Vec<Voice>>> {
        let mut voices = Vec::new();
        let mut page_token: Option<String> = None;

        for _ in 0..MAX_VOICE_PAGES {
            let mut url = reqwest::Url::parse(&self.http_url("/v2/audio/voices"))?;
            {
                let mut pairs = url.query_pairs_mut();
                pairs.append_pair("page_size", &VOICES_PAGE_SIZE.to_string());
                if let Some(ref token) = page_token {
                    pairs.append_pair("page_token", token);
                }
            }

            let mut req = self.client.get(url);
            if !self.api_key.is_empty() {
                req = req.bearer_auth(&self.api_key);
            }

            let resp = req.send().await?;
            let status = resp.status();
            if page_token.is_none()
                && (status == reqwest::StatusCode::NOT_FOUND
                    || status == reqwest::StatusCode::METHOD_NOT_ALLOWED)
            {
                return Ok(None);
            }
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                anyhow::bail!("Voxtral voices error ({status}): {body}");
            }

            let json: Value = resp.json().await?;
            let items = json["data"]
                .as_array()
                .or_else(|| json["items"].as_array());
            if let Some(arr) = items {
                voices.extend(arr.iter().filter_map(parse_voice));
            }

            match json["next_page_token"].as_str().filter(|s| !s.is_empty()) {
                Some(next) if page_token.as_deref() != Some(next) => {
                    page_token = Some(next.to_string());
                }
                _ => break,
            }
        }

        Ok(Some(voices))
    }

    /// Offset-paginated voice list (`GET /v1/audio/voices`), used as fallback
    /// for servers that do not expose `/v2/audio/voices`.
    async fn voices_v1(&self) -> Result<Vec<Voice>> {
        let mut voices = Vec::new();
        let mut offset = 0usize;

        for _ in 0..MAX_VOICE_PAGES {
            let mut url = reqwest::Url::parse(&self.http_url("/v1/audio/voices"))?;
            url.query_pairs_mut()
                .append_pair("limit", &VOICES_PAGE_SIZE.to_string())
                .append_pair("offset", &offset.to_string());

            let mut req = self.client.get(url);
            if !self.api_key.is_empty() {
                req = req.bearer_auth(&self.api_key);
            }

            let resp = req.send().await?;
            let status = resp.status();
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                anyhow::bail!("Voxtral voices error ({status}): {body}");
            }

            let json: Value = resp.json().await?;
            let Some(arr) = json["items"].as_array() else {
                break;
            };
            if arr.is_empty() {
                break;
            }
            let count = arr.len();
            voices.extend(arr.iter().filter_map(parse_voice));
            offset += count;

            if let Some(total) = json["total"].as_u64() {
                if offset >= total as usize {
                    break;
                }
            } else if let (Some(page), Some(total_pages)) =
                (json["page"].as_u64(), json["total_pages"].as_u64())
            {
                if page >= total_pages {
                    break;
                }
            } else if count < VOICES_PAGE_SIZE {
                break;
            }
        }

        Ok(voices)
    }
}

fn parse_voice(v: &Value) -> Option<Voice> {
    let id = v["id"].as_str()?.to_string();
    let name = v["name"].as_str()?.to_string();
    let language = v["languages"].as_array().and_then(|arr| {
        arr.iter()
            .filter_map(|s| s.as_str().map(str::trim))
            .find(|s| !s.is_empty())
            .map(str::to_string)
    });
    let gender = v["gender"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());
    Some(Voice {
        id,
        name,
        language,
        gender,
    })
}

// ---------------------------------------------------------------------------
// STT — Realtime transcription via WebSocket
// ---------------------------------------------------------------------------

#[async_trait]
impl SttProvider for VoxtralProvider {
    async fn transcribe(&self, audio: AudioChunk) -> Result<Transcription> {
        tracing::info!(audio_bytes = audio.data.len(), "voxtral transcribe");
        let (tx, mut rx) = SttProvider::stream(self).await?;
        tx.send(audio).await.map_err(|_| anyhow::anyhow!("send failed"))?;
        drop(tx);

        let mut full_text = String::new();

        // Timeout to prevent hanging if Mistral WS gets stuck
        let deadline = tokio::time::sleep(std::time::Duration::from_secs(15));
        tokio::pin!(deadline);

        loop {
            tokio::select! {
                result = rx.recv() => {
                    match result {
                        Some(t) => full_text.push_str(&t.text),
                        None => break,
                    }
                }
                _ = &mut deadline => {
                    tracing::warn!("voxtral transcribe: timeout after 15s");
                    break;
                }
            }
        }

        Ok(Transcription {
            text: full_text.trim().to_string(),
            is_final: true,
        })
    }

    async fn stream(&self) -> Result<(mpsc::Sender<AudioChunk>, mpsc::Receiver<Transcription>)> {
        let url = super::realtime_ws::ws_url(
            &self.base_url,
            &format!("/v1/audio/transcriptions/realtime?model={}", self.stt_model),
        );
        tracing::info!(url = %url, has_api_key = !self.api_key.is_empty(), "voxtral STT: connecting WS");
        let ws_stream = super::realtime_ws::connect(&url, &self.api_key).await
            .map_err(|e| {
                tracing::error!(error = %e, "voxtral STT: WS connect failed");
                e
            })?;
        let (mut ws_tx, mut ws_rx) = ws_stream.split();

        // Wait for session.created handshake
        tracing::debug!("voxtral STT: waiting for session.created");
        loop {
            match ws_rx.next().await {
                Some(Ok(Message::Text(text))) => {
                    tracing::debug!(raw = %text, "voxtral STT: handshake msg");
                    if let Ok(msg) = serde_json::from_str::<Value>(&text) {
                        match msg.get("type").and_then(|t| t.as_str()) {
                            Some("session.created") => {
                                tracing::info!("voxtral STT: session created");
                                break;
                            }
                            Some("error") => {
                                let err = msg["error"]["message"].as_str().unwrap_or("unknown");
                                anyhow::bail!("voxtral STT session error: {err}");
                            }
                            _ => {}
                        }
                    }
                }
                Some(Err(e)) => anyhow::bail!("voxtral STT: WS error during handshake: {e}"),
                None => anyhow::bail!("voxtral STT: WS closed during handshake"),
                _ => continue,
            }
        }

        let (audio_tx, mut audio_rx) = mpsc::channel::<AudioChunk>(64);
        let (text_tx, text_rx) = mpsc::channel::<Transcription>(64);

        // Sender: audio chunks as base64 JSON messages (Mistral protocol)
        tokio::spawn(async move {
            while let Some(chunk) = audio_rx.recv().await {
                let b64 = STANDARD.encode(&chunk.data);
                let msg = json!({"type": "input_audio.append", "audio": b64});
                if let Err(e) = ws_tx.send(Message::Text(msg.to_string().into())).await {
                    warn!("voxtral STT send error: {e}");
                    break;
                }
            }
            // Signal end of audio
            let _ = ws_tx.send(Message::Text(json!({"type": "input_audio.flush"}).to_string().into())).await;
            let _ = ws_tx.send(Message::Text(json!({"type": "input_audio.end"}).to_string().into())).await;
            debug!("voxtral STT sender exited");
        });

        // Receiver: parse transcription events
        tokio::spawn(async move {
            while let Some(result) = ws_rx.next().await {
                match result {
                    Ok(Message::Text(text)) => {
                        tracing::debug!(raw = %text, "voxtral STT: event");
                        let msg: Value = match serde_json::from_str(&text) {
                            Ok(v) => v,
                            Err(e) => {
                                warn!(error = %e, "voxtral STT: parse error");
                                continue;
                            }
                        };

                        match msg.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                            "transcription.text.delta" => {
                                if let Some(t) = msg.get("text").and_then(|t| t.as_str()) {
                                    if !t.is_empty() {
                                        debug!(text = %t, "voxtral STT: delta");
                                        let _ = text_tx.send(Transcription {
                                            text: t.to_string(),
                                            is_final: false,
                                        }).await;
                                    }
                                }
                            }
                            "transcription.done" => {
                                tracing::info!("voxtral STT: done");
                                break;
                            }
                            "error" => {
                                let err = msg["error"]["message"].as_str().unwrap_or("unknown");
                                error!(error = %err, "voxtral STT: server error");
                                break;
                            }
                            other => {
                                debug!(msg_type = %other, "voxtral STT: unhandled event");
                            }
                        }
                    }
                    Ok(Message::Close(_)) => break,
                    Err(e) => {
                        error!("voxtral STT ws error: {e}");
                        break;
                    }
                    _ => {}
                }
            }
            debug!("voxtral STT receiver exited");
        });

        Ok((audio_tx, text_rx))
    }
}

// ---------------------------------------------------------------------------
// TTS — Speech generation via REST
// ---------------------------------------------------------------------------

#[async_trait]
impl TtsProvider for VoxtralProvider {
    async fn synthesize(&self, text: &str, voice: &str) -> Result<Audio> {
        self.tts_options.validate("Voxtral TTS")?;

        let mut body = serde_json::Map::new();
        body.insert("model".into(), json!(self.tts_model));
        body.insert("input".into(), json!(text));
        body.insert("response_format".into(), json!("pcm"));
        self.tts_options.apply_to_json(&mut body, voice);

        let mut req = self.client
            .post(self.http_url("/v1/audio/speech"))
            .json(&Value::Object(body));

        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }

        let resp = req.send().await?;
        let status = resp.status();
        let json: Value = resp.json().await?;

        if !status.is_success() {
            let err = json["message"].as_str()
                .or(json["error"]["message"].as_str())
                .unwrap_or("unknown error");
            anyhow::bail!("Voxtral TTS error ({status}): {err}");
        }

        let audio_b64 = json["audio_data"].as_str()
            .ok_or_else(|| anyhow::anyhow!("no audio_data in response"))?;

        // PCM format returns raw float32 LE samples — keep as f32
        let raw_bytes = STANDARD.decode(audio_b64)?;
        Ok(Audio::from_f32_bytes(raw_bytes, 24_000))
    }

    async fn stream(&self) -> Result<(mpsc::Sender<String>, mpsc::Receiver<AudioChunk>)> {
        self.tts_options.validate("Voxtral TTS")?;

        // Voxtral TTS is not streaming — accumulate text, synthesize once.
        let (text_tx, mut text_rx) = mpsc::channel::<String>(32);
        let (audio_tx, audio_rx) = mpsc::channel::<AudioChunk>(32);

        let client = self.client.clone();
        let api_key = self.api_key.clone();
        let url = self.http_url("/v1/audio/speech");
        let model = self.tts_model.clone();
        let tts_options = self.tts_options.clone();

        tokio::spawn(async move {
            let mut full_text = String::new();
            while let Some(fragment) = text_rx.recv().await {
                full_text.push_str(&fragment);
            }

            if full_text.trim().is_empty() {
                return;
            }

            let mut body = serde_json::Map::new();
            body.insert("model".into(), json!(model));
            body.insert("input".into(), json!(full_text));
            body.insert("response_format".into(), json!("pcm"));
            tts_options.apply_to_json(&mut body, "");

            let mut req = client.post(&url).json(&Value::Object(body));
            if !api_key.is_empty() {
                req = req.bearer_auth(&api_key);
            }

            match req.send().await {
                Ok(resp) => {
                    if let Ok(json) = resp.json::<Value>().await {
                        if let Some(b64) = json["audio_data"].as_str() {
                            if let Ok(raw_bytes) = STANDARD.decode(b64) {
                                let pcm16: Vec<u8> = raw_bytes
                                    .chunks_exact(4)
                                    .flat_map(|chunk| {
                                        let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                                        let i = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
                                        i.to_le_bytes()
                                    })
                                    .collect();
                                let _ = audio_tx.send(AudioChunk::new(pcm16)).await;
                            }
                        }
                    }
                }
                Err(e) => error!("Voxtral TTS failed: {e}"),
            }
        });

        Ok((text_tx, audio_rx))
    }

    async fn voices(&self) -> Result<Vec<Voice>> {
        if let Some(voices) = self.voices_v2().await? {
            return Ok(voices);
        }
        self.voices_v1().await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        method: String,
        target: String,
        body: String,
    }

    type Handler = Arc<dyn Fn(&RecordedRequest) -> (u16, String) + Send + Sync>;

    struct FakeHttpServer {
        url: String,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
    }

    impl FakeHttpServer {
        async fn start<F>(handler: F) -> Self
        where
            F: Fn(&RecordedRequest) -> (u16, String) + Send + Sync + 'static,
        {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let reqs = Arc::clone(&requests);
            let handler: Handler = Arc::new(handler);

            tokio::spawn(async move {
                while let Ok((mut stream, _)) = listener.accept().await {
                    let reqs = Arc::clone(&reqs);
                    let handler = Arc::clone(&handler);
                    tokio::spawn(async move {
                        let mut buf = Vec::new();
                        let mut chunk = [0u8; 4096];
                        let header_end = loop {
                            let n = match stream.read(&mut chunk).await {
                                Ok(0) | Err(_) => return,
                                Ok(n) => n,
                            };
                            buf.extend_from_slice(&chunk[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break pos;
                            }
                        };
                        let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
                        let content_length: usize = headers
                            .lines()
                            .skip(1)
                            .find_map(|line| {
                                let (k, v) = line.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        let body_start = header_end + 4;
                        while buf.len() < body_start + content_length {
                            let n = match stream.read(&mut chunk).await {
                                Ok(0) | Err(_) => break,
                                Ok(n) => n,
                            };
                            buf.extend_from_slice(&chunk[..n]);
                        }
                        let mut first = headers.lines().next().unwrap_or("").split_whitespace();
                        let method = first.next().unwrap_or("").to_string();
                        let target = first.next().unwrap_or("").to_string();
                        let body = String::from_utf8_lossy(
                            &buf[body_start..(body_start + content_length).min(buf.len())],
                        )
                        .to_string();
                        let rec = RecordedRequest { method, target, body };
                        reqs.lock().unwrap().push(rec.clone());

                        let (status, resp_body) = handler(&rec);
                        let reason = match status {
                            200 => "OK",
                            404 => "Not Found",
                            _ => "Error",
                        };
                        let resp = format!(
                            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                            resp_body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes()).await;
                    });
                }
            });

            Self {
                url: format!("http://{addr}"),
                requests,
            }
        }
    }

    #[tokio::test]
    async fn voices_reads_all_v2_pages_with_language_and_gender() {
        let server = FakeHttpServer::start(|req| match req.target.as_str() {
            "/v2/audio/voices?page_size=100" => (
                200,
                json!({
                    "data": [
                        {
                            "id": "voice_478",
                            "name": "Sheila",
                            "languages": ["en-US"],
                            "gender": "female",
                            "type": "preset"
                        },
                        {
                            "id": "voice_485",
                            "name": "Rob",
                            "languages": ["en-US", "en"],
                            "gender": "MALE",
                            "type": "preset"
                        }
                    ],
                    "next_page_token": "tok_page_2"
                })
                .to_string(),
            ),
            "/v2/audio/voices?page_size=100&page_token=tok_page_2" => (
                200,
                json!({
                    "data": [
                        {
                            "id": "voice_592",
                            "name": "Marie",
                            "languages": ["fr"],
                            "gender": "female",
                            "type": "preset"
                        },
                        {
                            "id": "custom_1",
                            "name": "My Clone",
                            "languages": [],
                            "gender": null,
                            "type": "custom"
                        }
                    ],
                    "next_page_token": null
                })
                .to_string(),
            ),
            other => (404, json!({ "error": other }).to_string()),
        })
        .await;

        let provider = VoxtralProvider::local(&server.url);
        let voices = provider.voices().await.unwrap();

        assert_eq!(
            voices,
            vec![
                Voice {
                    id: "voice_478".into(),
                    name: "Sheila".into(),
                    language: Some("en-US".into()),
                    gender: Some("female".into()),
                },
                Voice {
                    id: "voice_485".into(),
                    name: "Rob".into(),
                    language: Some("en-US".into()),
                    gender: Some("male".into()),
                },
                Voice {
                    id: "voice_592".into(),
                    name: "Marie".into(),
                    language: Some("fr".into()),
                    gender: Some("female".into()),
                },
                Voice::new("custom_1", "My Clone"),
            ]
        );
        let reqs = server.requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(reqs.iter().all(|r| r.method == "GET"));
    }

    #[tokio::test]
    async fn voices_falls_back_to_paginated_v1_when_v2_is_missing() {
        let server = FakeHttpServer::start(|req| match req.target.as_str() {
            t if t.starts_with("/v2/audio/voices") => (404, json!({"detail": "Not Found"}).to_string()),
            "/v1/audio/voices?limit=100&offset=0" => (
                200,
                json!({
                    "items": [
                        {
                            "id": "voice_478",
                            "name": "Sheila",
                            "languages": ["en-US"],
                            "gender": "female"
                        },
                        {
                            "id": "voice_1787",
                            "name": "Mary",
                            "languages": ["en-GB"],
                            "gender": "female"
                        }
                    ],
                    "page": 1,
                    "page_size": 2,
                    "total": 3,
                    "total_pages": 2
                })
                .to_string(),
            ),
            "/v1/audio/voices?limit=100&offset=2" => (
                200,
                json!({
                    "items": [
                        {
                            "id": "gb_jane_neutral",
                            "name": "Jane",
                            "languages": ["en"],
                            "gender": "NEUTRAL"
                        }
                    ],
                    "page": 2,
                    "page_size": 2,
                    "total": 3,
                    "total_pages": 2
                })
                .to_string(),
            ),
            other => (404, json!({ "error": other }).to_string()),
        })
        .await;

        let provider = VoxtralProvider::local(&server.url);
        let voices = provider.voices().await.unwrap();

        assert_eq!(voices.len(), 3);
        assert_eq!(voices[0].id, "voice_478");
        assert_eq!(voices[0].language.as_deref(), Some("en-US"));
        assert_eq!(voices[0].gender.as_deref(), Some("female"));
        assert_eq!(voices[2].id, "gb_jane_neutral");
        assert_eq!(voices[2].language.as_deref(), Some("en"));
        assert_eq!(voices[2].gender.as_deref(), Some("neutral"));
    }

    #[tokio::test]
    async fn synthesize_and_stream_use_fixed_english_default_when_voice_empty() {
        let pcm_f32: Vec<u8> = [0.25f32, -0.25f32]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let audio_b64 = STANDARD.encode(&pcm_f32);

        let server = FakeHttpServer::start(move |req| match req.target.as_str() {
            "/v1/audio/speech" => (200, json!({ "audio_data": audio_b64 }).to_string()),
            other => (404, json!({ "error": other }).to_string()),
        })
        .await;

        let provider = VoxtralProvider::local(&server.url);

        // Empty voice -> fixed English default (no /audio/voices call).
        let audio = provider.synthesize("Hello", "").await.unwrap();
        assert_eq!(audio.data, pcm_f32);

        // Explicit voice is preserved.
        let _ = provider.synthesize("Bonjour", "voice_592").await.unwrap();

        // Stream (REST fallback) also sends fixed English default.
        let (tx, mut rx) = TtsProvider::stream(&provider).await.unwrap();
        tx.send("Hi there".into()).await.unwrap();
        drop(tx);
        let chunk = rx.recv().await.unwrap();
        assert!(!chunk.data.is_empty());

        let reqs = server.requests.lock().unwrap();
        assert_eq!(reqs.len(), 3, "must not call /audio/voices to pick a default");
        assert!(reqs.iter().all(|r| r.method == "POST"));
        let body0: Value = serde_json::from_str(&reqs[0].body).unwrap();
        let body1: Value = serde_json::from_str(&reqs[1].body).unwrap();
        let body2: Value = serde_json::from_str(&reqs[2].body).unwrap();
        assert_eq!(body0["voice"], DEFAULT_VOICE);
        assert_eq!(body1["voice"], "voice_592");
        assert_eq!(body2["voice"], DEFAULT_VOICE);
    }

    #[test]
    fn voice_serde_is_backwards_compatible() {
        let old_json = r#"{"id":"v1","name":"Alice"}"#;
        let v: Voice = serde_json::from_str(old_json).unwrap();
        assert_eq!(v, Voice::new("v1", "Alice"));
        assert_eq!(serde_json::to_string(&v).unwrap(), old_json);
    }

    #[test]
    fn default_models_are_voxtral_3_1_and_local_stays_open_weights() {
        let hosted = VoxtralProvider::new("k".into());
        assert_eq!(hosted.stt_model, "voxtral-mini-transcribe-realtime-3-1");
        assert_eq!(hosted.tts_model, "voxtral-mini-tts-3-1");
        let local = VoxtralProvider::local("http://127.0.0.1:8000");
        assert_eq!(local.stt_model, "mistralai/Voxtral-Mini-4B-Realtime-2602");
        assert_eq!(local.tts_model, "mistralai/Voxtral-4B-TTS-2603");
    }

    #[tokio::test]
    async fn rest_tts_carries_3_1_options_and_validates_ref_audio_and_expressiveness() {
        let pcm_f32: Vec<u8> = [0.25f32, -0.25f32].iter().flat_map(|s| s.to_le_bytes()).collect();
        let audio_b64 = STANDARD.encode(&pcm_f32);
        let server = FakeHttpServer::start(move |req| match req.target.as_str() {
            "/v1/audio/speech" => (200, json!({ "audio_data": audio_b64 }).to_string()),
            other => (404, json!({ "error": other }).to_string()),
        })
        .await;

        let provider = VoxtralProvider::local(&server.url)
            .with_language("en")
            .with_voice_locale("en-GB")
            .with_expressiveness(2.0)
            .with_phoneme_hint("Lumina", ["l", "u", "m", "i", "n", "ə"]);
        provider.synthesize("Hello", "voice_478").await.unwrap();

        // With ref_audio, voice is omitted.
        let raw_clip = b"not-a-wav-header-bytes".to_vec();
        let cloned = VoxtralProvider::local(&server.url).with_ref_audio(raw_clip.clone());
        cloned.synthesize("Hello", "voice_478").await.unwrap();

        {
            let reqs = server.requests.lock().unwrap();
            let body0: Value = serde_json::from_str(&reqs[0].body).unwrap();
            assert_eq!(body0["voice"], "voice_478");
            assert_eq!(body0["language"], "en");
            assert_eq!(body0["voice_locale"], "en-GB");
            assert_eq!(body0["expressiveness"].as_f64().unwrap() as f32, 2.0);
            assert_eq!(body0["phoneme_hints"]["Lumina"], json!(["l", "u", "m", "i", "n", "ə"]));

            let body1: Value = serde_json::from_str(&reqs[1].body).unwrap();
            assert!(body1.get("voice").is_none());
            assert_eq!(body1["ref_audio"], STANDARD.encode(&raw_clip));
        }

        // Invalid expressiveness fails before hitting the server.
        let bad_expr = VoxtralProvider::local(&server.url).with_expressiveness(5.0);
        assert!(bad_expr.synthesize("Hi", "").await.is_err());

        // > 30 s WAV fails with 30-second cap error.
        let mut wav_31s = Vec::with_capacity(44);
        wav_31s.extend_from_slice(b"RIFF");
        wav_31s.extend_from_slice(&(36u32 + 16_000 * 2 * 31).to_le_bytes());
        wav_31s.extend_from_slice(b"WAVEfmt ");
        wav_31s.extend_from_slice(&16u32.to_le_bytes());
        wav_31s.extend_from_slice(&1u16.to_le_bytes());
        wav_31s.extend_from_slice(&1u16.to_le_bytes());
        wav_31s.extend_from_slice(&16_000u32.to_le_bytes());
        wav_31s.extend_from_slice(&(16_000u32 * 2).to_le_bytes());
        wav_31s.extend_from_slice(&2u16.to_le_bytes());
        wav_31s.extend_from_slice(&16u16.to_le_bytes());
        wav_31s.extend_from_slice(b"data");
        wav_31s.extend_from_slice(&(16_000u32 * 2 * 31).to_le_bytes());
        let too_long = VoxtralProvider::local(&server.url).with_ref_audio(wav_31s);
        let err = too_long.synthesize("Hi", "").await.unwrap_err();
        assert!(format!("{err:#}").contains("30-second"), "{err:#}");
    }
}
