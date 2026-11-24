//! Pocket TTS provider — fully local text-to-speech via Kyutai's pocket-tts
//! (candle port). Runs on CPU, ~2x faster with the `metal` feature on Apple
//! Silicon. Model weights auto-download from Hugging Face on first load.
//!
//! API verified against the pocket-tts 0.6.2 sources:
//! - `TTSModel::load_with_params_device(variant, ...)` builds the model on a
//!   chosen device (plain `load()` is CPU-only); weights auto-download from
//!   HF (`HF_TOKEN` env respected). `model.sample_rate` is `usize`.
//! - Voice resolution is a CLI-level concern upstream, not a library one:
//!   `get_voice_state(path)` reads a .wav ONLY;
//!   `get_voice_state_from_prompt_file(path)` reads a .safetensors embedding
//!   (single "audio_prompt" tensor); stock voice names map to embeddings in
//!   the kyutai/pocket-tts-without-voice-cloning HF repo. [`resolve_voice_state`]
//!   below mirrors the upstream CLI's resolution.
//! - `generate(&self, text, &ModelState) -> Result<Tensor>` ([C, T] f32);
//!   `generate_stream(&self, ...) -> Box<dyn Iterator<Item = Result<Tensor>>>`
//!   with [B, C, T] chunks.

use anyhow::{Context, Result};
use bytes::Bytes;
use futures::StreamExt;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tracing::{debug, error, info};

use crate::audio::{Audio, AudioChunk, AudioFormat};
use crate::provider::{
    AudioStream, SentenceStreamingTts, SentenceTts, StreamingTts, StreamingTtsConfig, TtsProvider,
    TtsSession, Voice,
};

/// Default model variant published by kyutai.
const DEFAULT_VARIANT: &str = pocket_tts::config::defaults::DEFAULT_VARIANT;

/// Stock voices published alongside the released weights (embeddings in the
/// [`STOCK_VOICE_REPO`] HF repo). A voice spec may also be a path to a .wav
/// (cloned on the fly, slow), a precomputed .safetensors embedding (fast), or
/// an `hf://owner/repo/file` URL — see [`resolve_voice_state`] — or the stem
/// of a file in the provider's voice directory ([`PocketTtsProvider::with_voice_dir`]).
pub const BUNDLED_VOICES: &[&str] = &[
    "alba", "marius", "javert", "jean", "fantine", "cosette", "eponine", "azelma",
];

/// HF repo holding the stock voice embeddings (same one the upstream CLI uses).
const STOCK_VOICE_REPO: &str = "kyutai/pocket-tts-without-voice-cloning";

/// Weight files `TTSModel::load_with_params_device` resolves for the default
/// variant, mirrored verbatim (repo, filename, pinned revision) from the
/// crate's bundled `config/b6369a24.yaml`: `weights_path` and
/// `flow_lm.lookup_table.tokenizer_path`. Pre-fetching them through a tokened
/// hf-hub API (below) leaves the crate's own `download_if_necessary` a
/// guaranteed cache hit, so its token handling never matters.
const DEFAULT_VARIANT_FILES: &[&str] = &[
    "hf://kyutai/pocket-tts/tts_b6369a24.safetensors@427e3d61b276ed69fdd03de0d185fa8a8d97fc5b",
    "hf://kyutai/pocket-tts-without-voice-cloning/tokenizer.model@d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3",
];

/// A Hugging Face hub client that authenticates like the rest of the
/// ecosystem: `ApiBuilder::new()` reads the huggingface-cli token file
/// (`~/.cache/huggingface/token`, via `Cache::default()`) — no env var
/// needed. `$HF_TOKEN_PATH` is honored as an explicit override. The
/// pocket-tts crate itself builds its API with `.with_token(env HF_TOKEN)`,
/// which *clears* the token-file token whenever the env var is unset — hence
/// the pre-fetching in this module. Uses `Cache::default()` (not `from_env`)
/// deliberately: it must be the same cache directory pocket-tts hardcodes.
fn hf_api() -> Result<hf_hub::api::sync::Api> {
    let mut builder = hf_hub::api::sync::ApiBuilder::new();
    if let Ok(token_path) = std::env::var("HF_TOKEN_PATH") {
        if let Ok(contents) = std::fs::read_to_string(&token_path) {
            let token = contents.trim();
            if !token.is_empty() {
                builder = builder.with_token(Some(token.to_string()));
            }
        }
    }
    builder
        .build()
        .context("pocket-tts: failed to build HF hub client")
}

/// Download one `hf://owner/repo/file[@revision]` spec into the shared hf-hub
/// cache, parsing the spec exactly like pocket-tts's
/// `weights::download_if_necessary` so both resolve to the same cached path.
fn fetch_hf_file(spec: &str) -> Result<std::path::PathBuf> {
    use hf_hub::{Repo, RepoType};
    let path = spec.trim_start_matches("hf://");
    let parts: Vec<&str> = path.split('/').collect();
    if parts.len() < 3 {
        anyhow::bail!("pocket-tts: invalid hf:// spec '{spec}'");
    }
    let repo_id = format!("{}/{}", parts[0], parts[1]);
    let filename_with_revision = parts[2..].join("/");
    let (filename, revision) = match filename_with_revision.rfind('@') {
        Some(at) => {
            let (f, r) = filename_with_revision.split_at(at);
            (f.to_string(), Some(r[1..].to_string()))
        }
        None => (filename_with_revision, None),
    };
    let repo = match revision {
        Some(rev) => Repo::with_revision(repo_id, RepoType::Model, rev),
        None => Repo::model(repo_id),
    };
    Ok(hf_api()?.repo(repo).get(&filename)?)
}

/// Pre-fetch the default variant's weight files (instant cache hits once
/// downloaded). Failures are logged, not fatal: the crate then retries the
/// download itself, and the load error carries the actionable message.
fn prefetch_default_variant_weights() {
    for spec in DEFAULT_VARIANT_FILES {
        if let Err(e) = fetch_hf_file(spec) {
            tracing::warn!("pocket-tts: pre-fetch of {spec} failed: {e:#}");
        }
    }
}

/// Resolve a voice spec to a `ModelState`, mirroring the upstream pocket-tts
/// CLI: a bundled name downloads its stock embedding from HF; an `hf://` URL
/// downloads then dispatches on extension; otherwise the spec is a local
/// .safetensors embedding or .wav reference clip.
pub fn resolve_voice_state(
    model: &pocket_tts::TTSModel,
    spec: &str,
) -> Result<pocket_tts::ModelState> {
    let spec = spec.trim();
    if BUNDLED_VOICES.contains(&spec) {
        let url = format!("hf://{STOCK_VOICE_REPO}/embeddings/{spec}.safetensors");
        let path = fetch_hf_file(&url)
            .with_context(|| format!("pocket-tts: failed to download stock voice '{spec}'"))?;
        return model
            .get_voice_state_from_prompt_file(&path)
            .with_context(|| format!("pocket-tts: failed to load stock voice '{spec}'"));
    }
    if spec.starts_with("hf://") {
        let path = fetch_hf_file(spec)
            .with_context(|| format!("pocket-tts: failed to download voice '{spec}'"))?;
        return voice_state_from_file(model, &path);
    }
    voice_state_from_file(model, Path::new(spec))
}

/// Voice-file extensions [`voice_state_from_file`] loads, lowercased.
const EMBEDDING_EXT: &str = "safetensors";
const CLIP_EXTS: &[&str] = &["wav", "wave"];

/// Lowercased extension of `path`, empty when it has none.
fn lower_ext(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// Custom voices in `dir`: one `(stem, path)` per `*.safetensors` or `*.wav`
/// file, sorted by stem. When a stem has both, the embedding wins (it loads
/// fast). Stems that shadow a bundled name are skipped, so stock names keep
/// meaning the stock voice. A missing or unreadable directory yields none.
fn custom_voices(dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: std::collections::BTreeMap<String, PathBuf> = Default::default();
    for path in entries.flatten().map(|e| e.path()) {
        let ext = lower_ext(&path);
        let is_embedding = ext == EMBEDDING_EXT;
        if !(is_embedding || CLIP_EXTS.contains(&ext.as_str())) || !path.is_file() {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if BUNDLED_VOICES.contains(&stem) {
            continue;
        }
        let keep_existing = found
            .get(stem)
            .is_some_and(|p| lower_ext(p) == EMBEDDING_EXT);
        if !keep_existing || is_embedding {
            found.insert(stem.to_string(), path.clone());
        }
    }
    found.into_iter().collect()
}

/// Load a voice from a local file: .safetensors embedding (fast path) or .wav
/// reference clip (encoded through Mimi, slow).
fn voice_state_from_file(
    model: &pocket_tts::TTSModel,
    path: &Path,
) -> Result<pocket_tts::ModelState> {
    let ext = lower_ext(path);
    match ext.as_str() {
        EMBEDDING_EXT => model
            .get_voice_state_from_prompt_file(path)
            .with_context(|| format!("pocket-tts: failed to load embedding {path:?}")),
        e if CLIP_EXTS.contains(&e) => model
            .get_voice_state(path)
            .with_context(|| format!("pocket-tts: failed to encode reference clip {path:?}")),
        _ => anyhow::bail!(
            "pocket-tts: voice '{}' is not a bundled name ({}) and not a \
             .wav/.safetensors path",
            path.display(),
            BUNDLED_VOICES.join(", ")
        ),
    }
}

/// Flatten a generated audio tensor ([C, T] or [B, C, T], mono, f32) into raw
/// samples.
fn tensor_to_f32_samples(audio: &candle::Tensor) -> Result<Vec<f32>> {
    Ok(audio.flatten_all()?.to_vec1::<f32>()?)
}

/// Sets its flag when dropped. The async `synthesize` future holds one, so a
/// caller that drops or aborts that future (barge-in) tells the blocking synth
/// to stop: work on a `spawn_blocking` thread is not cancelled by dropping the
/// task awaiting it.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Run `job` on a blocking thread, handing it a `cancelled()` check that turns
/// true once the returned future is dropped or aborted.
async fn spawn_cancellable<T: Send + 'static>(
    job: impl FnOnce(&dyn Fn() -> bool) -> Result<T> + Send + 'static,
) -> Result<T> {
    let cancel = Arc::new(AtomicBool::new(false));
    // Dropped with this future, completed or not; once the blocking job has
    // returned, the flag is read by nobody.
    let _cancel_on_drop = CancelOnDrop(Arc::clone(&cancel));
    tokio::task::spawn_blocking(move || job(&|| cancel.load(Ordering::Relaxed))).await?
}

/// Pull `chunks` one at a time into `sink`, checking `cancelled` before each.
/// `generate_stream` computes a frame only when it is pulled, so a cancel
/// stops generation within the chunk in flight. Returns `Ok(false)` if
/// cancelled, `Ok(true)` once the iterator is exhausted; the first chunk or
/// sink error ends the loop.
fn drain_chunks<T>(
    chunks: impl IntoIterator<Item = Result<T>>,
    cancelled: impl Fn() -> bool,
    mut sink: impl FnMut(T) -> Result<()>,
) -> Result<bool> {
    let mut chunks = chunks.into_iter();
    loop {
        if cancelled() {
            return Ok(false);
        }
        match chunks.next() {
            Some(chunk) => sink(chunk?)?,
            None => return Ok(true),
        }
    }
}

/// How many generated audio frames a streaming sentence buffers ahead of
/// the caller. Small enough to keep backpressure tight (a slow reader
/// doesn't run the model far ahead) and big enough not to stall a frame.
const STREAM_FRAME_CHANNEL: usize = 16;

/// Run a blocking frame producer behind an [`AudioStream`]. The blocking job
/// starts when the stream is first polled; dropping the stream closes the
/// channel so `cancelled()` turns true and any blocked `emit` wakes at once.
fn spawn_frame_stream<F>(job: F) -> AudioStream
where
    F: FnOnce(&dyn Fn() -> bool, &mut dyn FnMut(Bytes)) -> Result<()> + Send + 'static,
{
    enum State<F> {
        Start(F),
        Running(mpsc::Receiver<Result<Bytes>>),
    }

    futures::stream::unfold(State::Start(job), |state| async move {
        let mut rx = match state {
            State::Start(job) => {
                let (tx, rx) = mpsc::channel(STREAM_FRAME_CHANNEL);
                tokio::task::spawn_blocking(move || {
                    let cancelled = || tx.is_closed();
                    let mut emit = |bytes: Bytes| {
                        let _ = tx.blocking_send(Ok(bytes));
                    };
                    if let Err(e) = job(&cancelled, &mut emit) {
                        let _ = tx.blocking_send(Err(e));
                    }
                });
                rx
            }
            State::Running(rx) => rx,
        };
        rx.recv().await.map(|item| (item, State::Running(rx)))
    })
    .boxed()
}

/// Turn a caller's voice id into the spec [`resolve_voice_state`] loads:
/// empty means `default_voice`, and a custom voice's stem in `voice_dir`
/// becomes its file path. Anything else (stock name, path, `hf://` URL)
/// passes through. The result is also the voice-state cache key, so a custom
/// voice is cached under its path, not under its bare stem.
fn resolve_voice_spec(voice: &str, default_voice: &str, voice_dir: Option<&Path>) -> String {
    let voice = if voice.is_empty() {
        default_voice
    } else {
        voice
    };
    if !BUNDLED_VOICES.contains(&voice) {
        if let Some(dir) = voice_dir {
            if let Some((_, path)) = custom_voices(dir).into_iter().find(|(s, _)| s == voice) {
                return path.to_string_lossy().into_owned();
            }
        }
    }
    voice.to_string()
}

/// Best available device: Metal when the feature is enabled and the device
/// initializes, CPU otherwise.
fn best_device() -> candle::Device {
    #[cfg(feature = "metal")]
    {
        match candle::Device::new_metal(0) {
            Ok(d) => return d,
            Err(e) => tracing::warn!("pocket-tts: Metal unavailable ({e}); falling back to CPU"),
        }
    }
    candle::Device::Cpu
}

struct Inner {
    model: pocket_tts::TTSModel,
    /// Voice states are expensive to compute from .wav; cache per voice key.
    voice_states: HashMap<String, pocket_tts::ModelState>,
}

impl Inner {
    /// Ensure the voice state for `voice` is cached. Callers then split-borrow
    /// `model` and `voice_states` so generation can take the model mutably.
    fn ensure_voice_state(&mut self, voice: &str) -> Result<()> {
        if !self.voice_states.contains_key(voice) {
            info!("pocket-tts: preparing voice state for {voice}");
            let state = resolve_voice_state(&self.model, voice)?;
            self.voice_states.insert(voice.to_string(), state);
        }
        Ok(())
    }

    /// Generate `text` in `voice` one Mimi frame at a time into `on_frame`,
    /// stopping before the next frame once `cancelled()` turns true. Returns
    /// `Ok(true)` if generation ran to completion, `Ok(false)` if cancelled.
    fn generate_frames(
        &mut self,
        text: &str,
        voice: &str,
        cancelled: impl Fn() -> bool,
        mut on_frame: impl FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<bool> {
        self.ensure_voice_state(voice)?;
        // Split borrows: state from the cache, model taken separately.
        let Inner { model, voice_states } = self;
        let state = &voice_states[voice];
        // Each chunk is a [B, C, T] mono f32 tensor (one Mimi frame).
        let chunks = model.generate_stream(text, state);
        drain_chunks(chunks, cancelled, |t| on_frame(tensor_to_f32_samples(&t)?))
    }
}

/// Fully local TTS on Kyutai's pocket-tts model.
///
/// The model lives behind one mutex: **only one synth can run at a time**
/// (and a legacy [`TtsProvider::stream`] holds the lock for its lifetime).
/// Implements [`StreamingTts`] natively: sentences start as soon as they
/// complete, each Mimi frame is emitted as it is produced (f32 mono at
/// [`Self::sample_rate`]), and `StreamingTtsConfig::voice` is honoured.
/// Dropping a `synthesize()` future, a `StreamingTts` session's cancel or
/// dropped receiver, or a legacy `stream()`'s audio receiver stops the synth
/// within one `generate_stream` frame and releases the lock, so the next
/// synth starts at once.
pub struct PocketTtsProvider {
    inner: Arc<Mutex<Inner>>,
    default_voice: String,
    sample_rate: u32,
    /// Directory of custom voices, see [`Self::with_voice_dir`].
    voice_dir: Option<PathBuf>,
}

impl PocketTtsProvider {
    /// Load the default model variant. `default_voice` is a bundled voice
    /// name, a .wav path, or a .safetensors voice-embedding path; used when
    /// callers pass an empty voice.
    pub fn new(default_voice: impl Into<String>) -> Result<Self> {
        Self::with_variant(DEFAULT_VARIANT, default_voice)
    }

    pub fn with_variant(variant: &str, default_voice: impl Into<String>) -> Result<Self> {
        let default_voice = default_voice.into();
        info!("pocket-tts: loading model variant {variant}");
        // Pre-fetch through the token-file-authenticated client; the crate's
        // internal downloads then hit the cache. Other variants have no
        // bundled config upstream, so there is nothing to mirror for them.
        if variant == "b6369a24" {
            prefetch_default_variant_weights();
        }
        use pocket_tts::config::defaults;
        let model = pocket_tts::TTSModel::load_with_params_device(
            variant,
            defaults::TEMPERATURE,
            defaults::LSD_DECODE_STEPS,
            defaults::EOS_THRESHOLD,
            defaults::NOISE_CLAMP,
            &best_device(),
        )
        .with_context(|| {
            format!(
                "pocket-tts: failed to load model variant '{variant}' — if this is a \
                 401, accept the terms at huggingface.co/kyutai/pocket-tts, log in \
                 with `huggingface-cli login`, or pre-download with `hf download \
                 kyutai/pocket-tts --revision 427e3d61b276ed69fdd03de0d185fa8a8d97fc5b`"
            )
        })?;
        let sample_rate = model.sample_rate as u32;
        Ok(Self {
            inner: Arc::new(Mutex::new(Inner {
                model,
                voice_states: HashMap::new(),
            })),
            default_voice,
            sample_rate,
            voice_dir: None,
        })
    }

    /// Add a directory of custom voices: every `*.safetensors` embedding or
    /// `*.wav` reference clip in it becomes a voice whose id is the file
    /// stem. The directory is re-read on each lookup, so voices dropped in
    /// later appear without a restart. A missing directory is not an error:
    /// only the stock voices are offered.
    pub fn with_voice_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.voice_dir = Some(dir.into());
        self
    }

    /// Custom voices in the voice directory, if one is set.
    fn custom_voices(&self) -> Vec<(String, PathBuf)> {
        self.voice_dir
            .as_deref()
            .map(custom_voices)
            .unwrap_or_default()
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Pre-compute and cache the voice state for `voice` (empty = the default
    /// voice) so the first `synthesize()`/`stream()` doesn't pay it — a .wav
    /// reference clip in particular costs seconds to encode. Blocking (takes
    /// the model mutex); call from `spawn_blocking`.
    pub fn warm_voice(&self, voice: &str) -> Result<()> {
        let voice = self.resolve_voice(voice);
        let mut inner = self.inner.lock().expect("pocket-tts mutex poisoned");
        inner.ensure_voice_state(&voice)
    }

    /// Turn a caller's voice id into the spec [`resolve_voice_state`] loads.
    fn resolve_voice(&self, voice: &str) -> String {
        resolve_voice_spec(voice, &self.default_voice, self.voice_dir.as_deref())
    }

    fn f32_to_pcm16_bytes(samples: &[f32]) -> Bytes {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        Bytes::from(out)
    }

    fn f32_bytes(samples: &[f32]) -> Bytes {
        let mut out = Vec::with_capacity(samples.len() * 4);
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        Bytes::from(out)
    }
}

#[async_trait::async_trait]
impl TtsProvider for PocketTtsProvider {
    async fn synthesize(&self, text: &str, voice: &str) -> Result<Audio> {
        let voice = self.resolve_voice(voice);
        let text = text.to_string();
        let inner = Arc::clone(&self.inner);
        let sample_rate = self.sample_rate;

        let samples: Vec<f32> = spawn_cancellable(move |cancelled| {
            let mut inner = inner.lock().expect("pocket-tts mutex poisoned");
            // Dropped while queued behind another synth: don't start.
            if cancelled() {
                return Ok(Vec::new());
            }
            // `model.generate` is this same loop without the cancel check.
            // Appending each frame's samples concatenates along T.
            let mut samples = Vec::new();
            let completed = inner.generate_frames(&text, &voice, cancelled, |frame| {
                samples.extend(frame);
                Ok(())
            })?;
            if completed && samples.is_empty() {
                anyhow::bail!("pocket-tts: no audio generated");
            }
            Ok(samples)
        })
        .await?;

        Ok(Audio::from_f32_bytes(Self::f32_bytes(&samples), sample_rate))
    }

    async fn stream(&self) -> Result<(mpsc::Sender<String>, mpsc::Receiver<AudioChunk>)> {
        let (text_tx, mut text_rx) = mpsc::channel::<String>(32);
        let (audio_tx, audio_rx) = mpsc::channel::<AudioChunk>(32);

        let inner = Arc::clone(&self.inner);
        let voice = self.resolve_voice("");

        tokio::task::spawn_blocking(move || {
            // The lock is held for the life of the stream — see the type-level
            // doc comment about single-session use.
            let mut inner = inner.lock().expect("pocket-tts mutex poisoned");
            if let Err(e) = inner.ensure_voice_state(&voice) {
                error!("pocket-tts stream: {e:#}");
                return;
            }

            // A dropped audio receiver cancels the stream: mid-synth between
            // frames, and while idle waiting for text (so the lock is not held
            // until the text sender goes too).
            let cancelled = || audio_tx.is_closed();
            let next_text = |text_rx: &mut mpsc::Receiver<String>| {
                let recv = std::pin::pin!(text_rx.recv());
                let closed = std::pin::pin!(audio_tx.closed());
                match futures::executor::block_on(futures::future::select(recv, closed)) {
                    futures::future::Either::Left((text, _)) => text,
                    futures::future::Either::Right(((), _)) => None,
                }
            };

            while let Some(text) = next_text(&mut text_rx) {
                if text.trim().is_empty() {
                    continue;
                }
                let sent = inner.generate_frames(&text, &voice, cancelled, |frame| {
                    let data = Self::f32_to_pcm16_bytes(&frame);
                    // Fails only when the receiver is gone; the next
                    // `cancelled()` check then ends the loop.
                    let _ = audio_tx.blocking_send(AudioChunk { data });
                    Ok(())
                });
                match sent {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => error!("pocket-tts stream chunk failed: {e:#}"),
                }
            }
            debug!("pocket-tts stream: closed");
        });

        Ok((text_tx, audio_rx))
    }

    async fn voices(&self) -> Result<Vec<Voice>> {
        let stock = BUNDLED_VOICES.iter().map(|name| (*name).to_string());
        let custom = self.custom_voices().into_iter().map(|(stem, _)| stem);
        Ok(stock
            .chain(custom)
            .map(|name| Voice::new(name.clone(), name))
            .collect())
    }
}

/// Per-sentence streaming speaker behind [`SentenceStreamingTts`]. Each
/// sentence locks the model only while it generates, emitting one f32 audio
/// chunk per Mimi frame as it is produced; dropping the stream cancels the
/// sentence within one frame and releases the lock.
struct PocketSpeaker {
    inner: Arc<Mutex<Inner>>,
    sample_rate: u32,
}

impl SentenceTts for PocketSpeaker {
    fn format(&self) -> AudioFormat {
        AudioFormat::f32(self.sample_rate)
    }

    fn speak(&self, text: String, voice: String) -> AudioStream {
        let inner = Arc::clone(&self.inner);
        spawn_frame_stream(move |cancelled, emit| {
            let mut inner = inner.lock().expect("pocket-tts mutex poisoned");
            // Dropped while queued behind another synth: don't start.
            if cancelled() {
                return Ok(());
            }
            let mut emitted = false;
            let completed = inner.generate_frames(&text, &voice, cancelled, |frame| {
                if !frame.is_empty() {
                    emitted = true;
                    emit(PocketTtsProvider::f32_bytes(&frame));
                }
                Ok(())
            })?;
            if completed && !emitted {
                anyhow::bail!("pocket-tts: no audio generated");
            }
            Ok(())
        })
    }
}

#[async_trait::async_trait]
impl StreamingTts for PocketTtsProvider {
    async fn open(&self, cfg: StreamingTtsConfig) -> Result<TtsSession> {
        let voice = self.resolve_voice(&cfg.voice);
        let speaker = Arc::new(PocketSpeaker {
            inner: Arc::clone(&self.inner),
            sample_rate: self.sample_rate,
        });
        SentenceStreamingTts::new(speaker)
            .open(StreamingTtsConfig::new(voice))
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_voices_lists_voice_files_by_stem() {
        let dir = std::env::temp_dir().join(format!("pocket-tts-voices-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["chris.wav", "chris.safetensors", "bob.WAV", "alba.wav", "notes.txt"] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let found = custom_voices(&dir);
        let _ = std::fs::remove_dir_all(&dir);

        let stems: Vec<&str> = found.iter().map(|(s, _)| s.as_str()).collect();
        // Sorted, stock names skipped, non-voice files ignored.
        assert_eq!(stems, ["bob", "chris"]);
        // The embedding wins over the clip for the same stem.
        assert_eq!(lower_ext(&found[1].1), EMBEDDING_EXT);
    }

    /// Stands in for `generate_stream` under the model mutex: an endless,
    /// lazy iterator of slow chunks that counts how many were pulled.
    fn fake_synth(
        model: &Mutex<()>,
        pulled: &std::sync::atomic::AtomicUsize,
        frames: Option<usize>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>> {
        let _model = model.lock().unwrap();
        let chunks = (0..frames.unwrap_or(usize::MAX)).map(|i| {
            pulled.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(20));
            Ok(i)
        });
        let mut out = Vec::new();
        drain_chunks(chunks, cancelled, |i| {
            out.push(i);
            Ok(())
        })?;
        Ok(out)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn dropped_synth_stops_within_one_chunk_and_releases_the_model() {
        use std::sync::atomic::AtomicUsize;
        let model = Arc::new(Mutex::new(()));
        let pulled = Arc::new(AtomicUsize::new(0));
        let task = tokio::spawn(spawn_cancellable({
            let (model, pulled) = (Arc::clone(&model), Arc::clone(&pulled));
            move |cancelled| fake_synth(&model, &pulled, None, cancelled)
        }));
        while pulled.load(Ordering::SeqCst) < 3 {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        // Barge-in: the caller aborts the task awaiting the synth.
        task.abort();
        let at_abort = pulled.load(Ordering::SeqCst);

        // The next synth gets the model once the frame in flight is done.
        let next = spawn_cancellable({
            let (model, pulled) = (Arc::clone(&model), Arc::new(AtomicUsize::new(0)));
            move |cancelled| fake_synth(&model, &pulled, Some(2), cancelled)
        });
        let out = tokio::time::timeout(std::time::Duration::from_secs(2), next)
            .await
            .expect("model mutex was not released")
            .unwrap();
        assert_eq!(out, [0, 1]);
        let after = pulled.load(Ordering::SeqCst);
        assert!(after <= at_abort + 1, "pulled {after} chunks, {at_abort} at abort");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn completed_synth_yields_every_chunk() {
        let model = Arc::new(Mutex::new(()));
        let pulled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let out = spawn_cancellable(move |cancelled| fake_synth(&model, &pulled, Some(5), cancelled))
            .await
            .unwrap();
        assert_eq!(out, [0, 1, 2, 3, 4]);
    }

    #[test]
    fn drain_chunks_stops_on_cancel_and_on_error() {
        let mut seen = Vec::new();
        let calls = std::cell::Cell::new(0);
        // Cancelled before the third pull.
        let cancelled = || {
            calls.set(calls.get() + 1);
            calls.get() > 2
        };
        let done = drain_chunks((0..10).map(Ok), cancelled, |i| {
            seen.push(i);
            Ok(())
        })
        .unwrap();
        assert!(!done);
        assert_eq!(seen, [0, 1]);

        let chunks = vec![Ok(0), Err(anyhow::anyhow!("boom")), Ok(2)];
        assert!(drain_chunks(chunks, || false, |_| Ok(())).is_err());
    }

    #[test]
    fn missing_voice_dir_is_empty() {
        assert!(custom_voices(Path::new("/nonexistent/pocket-tts-voices")).is_empty());
    }

    #[test]
    fn resolve_voice_spec_honours_chosen_voice_default_and_custom_dir() {
        let dir = std::env::temp_dir().join(format!(
            "pocket-tts-resolve-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("chris.safetensors"), b"").unwrap();
        std::fs::write(dir.join("alba.wav"), b"").unwrap();

        assert_eq!(resolve_voice_spec("", "alba", Some(&dir)), "alba");
        assert_eq!(resolve_voice_spec("cosette", "alba", Some(&dir)), "cosette");
        // Stock names are never shadowed by a file in voice_dir.
        assert_eq!(resolve_voice_spec("alba", "cosette", Some(&dir)), "alba");
        assert_eq!(
            resolve_voice_spec("chris", "alba", Some(&dir)),
            dir.join("chris.safetensors").to_string_lossy()
        );
        assert_eq!(
            resolve_voice_spec("/tmp/other.wav", "alba", Some(&dir)),
            "/tmp/other.wav"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Fake [`SentenceTts`] using the same `spawn_frame_stream` + `drain_chunks`
    /// + model mutex path as [`PocketSpeaker`], without loading weights.
    struct FakePocketSpeaker {
        model: Arc<Mutex<()>>,
        pulled: Arc<std::sync::atomic::AtomicUsize>,
        said: Arc<Mutex<Vec<(String, String)>>>,
        /// Optional gate held after frame 0 of a sentence: proves frame 0 is
        /// delivered before the sentence finishes generating.
        after_first_frame: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
    }

    impl FakePocketSpeaker {
        fn new() -> Self {
            Self {
                model: Arc::new(Mutex::new(())),
                pulled: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                said: Arc::new(Mutex::new(Vec::new())),
                after_first_frame: Arc::new(Mutex::new(None)),
            }
        }
    }

    impl SentenceTts for FakePocketSpeaker {
        fn format(&self) -> AudioFormat {
            AudioFormat::f32(24_000)
        }

        fn speak(&self, text: String, voice: String) -> AudioStream {
            let model = Arc::clone(&self.model);
            let pulled = Arc::clone(&self.pulled);
            let said = Arc::clone(&self.said);
            let gate = self.after_first_frame.lock().unwrap().take();

            spawn_frame_stream(move |cancelled, emit| {
                let _guard = model.lock().unwrap();
                if cancelled() {
                    return Ok(());
                }
                said.lock().unwrap().push((text.clone(), voice));
                if text.contains("fail") {
                    anyhow::bail!("pocket-tts: fake error");
                }
                let endless = text.contains("endless");
                let count = if endless { usize::MAX } else { 4 };
                let chunks = (0..count).map(move |i| {
                    if i == 1 {
                        if let Some(ref rx) = gate {
                            let _ = rx.recv();
                        }
                    }
                    pulled.fetch_add(1, Ordering::SeqCst);
                    if endless {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                    Ok(vec![i as f32])
                });
                drain_chunks(chunks, cancelled, |frame| {
                    emit(PocketTtsProvider::f32_bytes(&frame));
                    Ok(())
                })?;
                Ok(())
            })
        }
    }

    async fn next_event(rx: &mut mpsc::Receiver<crate::provider::TtsEvent>) -> crate::provider::TtsEvent {
        tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("streaming TTS event in time")
            .expect("streaming TTS session still open")
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn streaming_tts_emits_frames_before_sentence_finishes_and_honours_voice() {
        use crate::provider::{TtsEvent, TtsInput};

        let speaker = Arc::new(FakePocketSpeaker::new());
        let (gate_tx, gate_rx) = std::sync::mpsc::channel();
        *speaker.after_first_frame.lock().unwrap() = Some(gate_rx);

        let voice = resolve_voice_spec("cosette", "alba", None);
        let (format, tx, mut rx) = SentenceStreamingTts::new(Arc::clone(&speaker))
            .open(StreamingTtsConfig::new(voice))
            .await
            .unwrap();
        assert_eq!(
            (format.encoding, format.sample_rate, format.channels),
            (crate::audio::AudioEncoding::F32, 24_000, 1)
        );

        // Send a complete sentence without Flush: eager sentence start + frame-by-frame.
        tx.send(TtsInput::Text("This sentence is long enough to start. ".into()))
            .await
            .unwrap();

        // Frame 0 must arrive while frame 1 is still blocked on the gate.
        let TtsEvent::Audio(first) = next_event(&mut rx).await else {
            panic!("expected first audio frame before gate release");
        };
        assert_eq!(first.data.as_ref(), 0.0f32.to_le_bytes());

        // Release the remaining frames and finish the utterance.
        gate_tx.send(()).unwrap();
        tx.send(TtsInput::Flush).await.unwrap();
        for expected in 1..4 {
            let TtsEvent::Audio(chunk) = next_event(&mut rx).await else {
                panic!("expected audio frame {expected}");
            };
            assert_eq!(chunk.data.as_ref(), (expected as f32).to_le_bytes());
        }
        assert!(matches!(next_event(&mut rx).await, TtsEvent::UtteranceDone));
        assert_eq!(
            speaker.said.lock().unwrap().as_slice(),
            [("This sentence is long enough to start.".to_string(), "cosette".to_string())]
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn streaming_tts_cancel_stops_synth_within_one_frame_and_frees_model() {
        use crate::provider::{TtsEvent, TtsInput};

        let speaker = Arc::new(FakePocketSpeaker::new());
        let (_, tx, mut rx) = SentenceStreamingTts::new(Arc::clone(&speaker))
            .open(StreamingTtsConfig::new("javert"))
            .await
            .unwrap();

        tx.send(TtsInput::Text("This endless utterance runs forever.".into()))
            .await
            .unwrap();
        tx.send(TtsInput::Flush).await.unwrap();

        // Wait for two frames to arrive so generation is mid-stream.
        assert!(matches!(next_event(&mut rx).await, TtsEvent::Audio(_)));
        assert!(matches!(next_event(&mut rx).await, TtsEvent::Audio(_)));

        tx.send(TtsInput::Cancel).await.unwrap();
        loop {
            match next_event(&mut rx).await {
                TtsEvent::Cancelled => break,
                TtsEvent::Audio(_) => {}
                other => panic!("unexpected event before Cancelled: {other:?}"),
            }
        }
        let at_cancel = speaker.pulled.load(Ordering::SeqCst);

        // Next utterance acquires the model mutex promptly.
        tx.send(TtsInput::Text("Short follow-up.".into())).await.unwrap();
        tx.send(TtsInput::Flush).await.unwrap();
        let mut frames = 0;
        loop {
            match next_event(&mut rx).await {
                TtsEvent::Audio(_) => frames += 1,
                TtsEvent::UtteranceDone => break,
                other => panic!("unexpected event after cancel: {other:?}"),
            }
        }
        assert_eq!(frames, 4);
        let total = speaker.pulled.load(Ordering::SeqCst);
        // At most 1 extra frame from the cancelled synth + 4 frames from the follow-up.
        assert!(
            total <= at_cancel + 1 + 4,
            "cancelled synth pulled too many frames: total={total}, at_cancel={at_cancel}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn streaming_tts_dropped_receiver_stops_synth_and_frees_model() {
        use crate::provider::{TtsEvent, TtsInput};

        let speaker = Arc::new(FakePocketSpeaker::new());
        let (_format, tx, mut rx) = SentenceStreamingTts::new(Arc::clone(&speaker))
            .open(StreamingTtsConfig::new("fantine"))
            .await
            .unwrap();

        tx.send(TtsInput::Text("This endless utterance runs forever.".into()))
            .await
            .unwrap();
        tx.send(TtsInput::Flush).await.unwrap();
        assert!(matches!(next_event(&mut rx).await, TtsEvent::Audio(_)));

        // Drop the event receiver while keeping the input sender alive.
        drop(rx);
        let at_drop = speaker.pulled.load(Ordering::SeqCst);

        // Another caller must acquire the model mutex promptly.
        let model = Arc::clone(&speaker.model);
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            tokio::task::spawn_blocking(move || {
                let _guard = model.lock().unwrap();
            }),
        )
        .await
        .expect("model mutex was not released after receiver drop")
        .unwrap();

        // Keep `tx` alive until after the mutex check so it was `drop(rx)`
        // that stopped the synth.
        drop(tx);
        let after = speaker.pulled.load(Ordering::SeqCst);
        // Up to STREAM_FRAME_CHANNEL frames may already be buffered + 1 in flight,
        // so check it stopped promptly rather than running indefinitely.
        assert!(
            after <= at_drop + STREAM_FRAME_CHANNEL + 2,
            "pulled {after} frames after drop (at_drop={at_drop})"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn streaming_tts_error_fails_only_that_utterance_and_session_continues() {
        use crate::provider::{TtsEvent, TtsInput};

        let speaker = Arc::new(FakePocketSpeaker::new());
        let (_, tx, mut rx) = SentenceStreamingTts::new(Arc::clone(&speaker))
            .open(StreamingTtsConfig::new("marius"))
            .await
            .unwrap();

        tx.send(TtsInput::Text("Please fail this utterance.".into())).await.unwrap();
        tx.send(TtsInput::Flush).await.unwrap();
        let TtsEvent::Error(e) = next_event(&mut rx).await else {
            panic!("expected Error for failed utterance");
        };
        assert!(e.contains("fake error"), "{e}");

        tx.send(TtsInput::Text("Second utterance works.".into())).await.unwrap();
        tx.send(TtsInput::Flush).await.unwrap();
        let mut frames = 0;
        loop {
            match next_event(&mut rx).await {
                TtsEvent::Audio(_) => frames += 1,
                TtsEvent::UtteranceDone => break,
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert_eq!(frames, 4);
    }

    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "loads real pocket-tts model weights (~200 MB from HF cache)"]
    async fn real_model_streams_frames_with_chosen_voice() {
        use crate::provider::{TtsEvent, TtsInput};

        let provider = PocketTtsProvider::new("alba").unwrap();
        let (format, tx, mut rx) = provider
            .open(StreamingTtsConfig::new("cosette"))
            .await
            .unwrap();
        assert_eq!(
            (format.encoding, format.sample_rate, format.channels),
            (crate::audio::AudioEncoding::F32, provider.sample_rate(), 1)
        );

        tx.send(TtsInput::Text("Hello from streaming pocket TTS.".into()))
            .await
            .unwrap();
        tx.send(TtsInput::Flush).await.unwrap();

        let mut frames = 0usize;
        let mut bytes = 0usize;
        loop {
            match rx.recv().await.expect("session open") {
                TtsEvent::Audio(chunk) => {
                    frames += 1;
                    bytes += chunk.data.len();
                }
                TtsEvent::UtteranceDone => break,
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert!(frames > 1, "expected multiple streamed frames, got {frames}");
        assert!(bytes > 0);
    }
}
