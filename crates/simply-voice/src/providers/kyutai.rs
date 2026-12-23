//! Kyutai STT provider — fully local streaming speech-to-text via the moshi
//! candle port (kyutai-labs delayed-streams-modeling). Model weights
//! auto-download from Hugging Face on first load.
//
// API assumptions compile-verified against moshi 0.6.4 (mirrors the upstream
// kyutai stt-rs example): asr::State::new, step_pcm, AsrMsg variants,
// lm::Config/ExtraHeadsConfig fields, and the Send bounds needed for
// Arc<Mutex<Inner>> to cross into spawn_blocking. `asr::State::reset` clears
// the LM and Mimi streaming caches and the per-item word state (read in the
// moshi 0.6.4 source). prs semantics — P(no voice activity) at horizons
// [0.5s, 1s, 2s, 3s] — hold only because we load with VAD extra heads enabled.

use anyhow::{Context, Result};
use async_trait::async_trait;
use candle::{Device, Tensor};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tracing::{debug, error, info};

use crate::audio::AudioChunk;
use crate::provider::streaming_stt::{require_rate, SESSION_CHANNEL};
use crate::provider::{
    SttCaps, SttEvent as StreamEvent, SttInput, SttProvider, SttSession, StreamingStt,
    StreamingSttConfig, Transcription, TurnEnd,
};

/// Default HF repo for the 1B English/French streaming STT model.
const DEFAULT_HF_REPO: &str = "kyutai/stt-1b-en_fr-candle";
/// Weights file within the repo.
const MODEL_FILE: &str = "model.safetensors";
/// The model consumes 24 kHz mono f32 PCM.
const MODEL_SAMPLE_RATE: u32 = 24_000;
/// The model steps in 80 ms frames (12.5 Hz token rate).
const STEP_SAMPLES: usize = 1920;
/// Token frame rate, used to convert the ASR delay from seconds to tokens.
const FRAMES_PER_SECOND: f64 = 12.5;
/// End-of-turn detection uses the VAD extra heads: on every 80 ms `Step`,
/// `prs[h][0]` is P(no voice activity within the next horizon window), for
/// horizon windows [0.5 s, 1 s, 2 s, 3 s] indexed by `h`. A larger horizon
/// asks "will the silence LAST longer?", so it waits out longer thinking
/// pauses before declaring the turn over. Defaults below; tune with
/// [`KyutaiSttProvider::with_end_of_turn`].
const EOT_HORIZON: usize = 2;
/// P(no voice activity) must exceed this to count toward end of turn.
const EOT_THRESHOLD: f32 = 0.6;
/// Consecutive Steps (80 ms each) that must exceed the threshold before
/// end-of-turn fires — a single-step spike no longer cuts the speaker off.
const EOT_CONSECUTIVE: u32 = 3;

/// Model config as stored in the HF repo's config.json
/// (mirrors kyutai's stt-rs example).
#[derive(Debug, serde::Deserialize)]
struct SttConfig {
    audio_silence_prefix_seconds: f64,
    audio_delay_seconds: f64,
}

#[derive(Debug, serde::Deserialize)]
struct Config {
    mimi_name: String,
    tokenizer_name: String,
    card: usize,
    text_card: usize,
    dim: usize,
    n_q: usize,
    context: usize,
    max_period: f64,
    num_heads: usize,
    num_layers: usize,
    causal: bool,
    stt_config: SttConfig,
}

impl Config {
    fn model_config(&self, vad: bool) -> moshi::lm::Config {
        let lm_cfg = moshi::transformer::Config {
            d_model: self.dim,
            num_heads: self.num_heads,
            num_layers: self.num_layers,
            dim_feedforward: self.dim * 4,
            causal: self.causal,
            norm_first: true,
            bias_ff: false,
            bias_attn: false,
            layer_scale: None,
            context: self.context,
            max_period: self.max_period as usize,
            use_conv_block: false,
            use_conv_bias: true,
            cross_attention: None,
            gating: Some(candle_nn::Activation::Silu),
            norm: moshi::NormType::RmsNorm,
            positional_embedding: moshi::transformer::PositionalEmbedding::Rope,
            conv_layout: false,
            conv_kernel_size: 3,
            kv_repeat: 1,
            max_seq_len: 4096 * 4,
            shared_cross_attn: false,
        };
        let extra_heads = if vad {
            Some(moshi::lm::ExtraHeadsConfig {
                num_heads: 4,
                dim: 6,
            })
        } else {
            None
        };
        moshi::lm::Config {
            transformer: lm_cfg,
            depformer: None,
            audio_vocab_size: self.card + 1,
            text_in_vocab_size: self.text_card + 1,
            text_out_vocab_size: self.text_card,
            audio_codebooks: self.n_q,
            conditioners: Default::default(),
            extra_heads,
        }
    }
}

/// Minimal SentencePiece decoder over the parsed .model proto — all this
/// provider needs is id -> piece lookup. Pure Rust (`sentencepiece-model`,
/// prost-based) rather than the `sentencepiece` C++ binding, whose
/// libprotobuf clashes with onnxruntime's (loaded via fastembed) and aborts
/// the process at startup.
struct SpmDecoder {
    /// Piece text by token id; `None` for non-decodable pieces (unk/bos/eos
    /// and other control/byte pieces).
    pieces: Vec<Option<String>>,
}

impl SpmDecoder {
    fn open(path: &std::path::Path) -> Result<Self> {
        use sentencepiece_model::Type;
        let model = sentencepiece_model::SentencePieceModel::from_file(path)
            .with_context(|| format!("kyutai: bad sentencepiece model {}", path.display()))?;
        let pieces = model
            .pieces()
            .iter()
            .map(|p| match p.r#type() {
                Type::Normal | Type::UserDefined => Some(p.piece().to_string()),
                _ => None,
            })
            .collect();
        Ok(Self { pieces })
    }

    /// Decode a run of token ids: concatenate the pieces, map the "▁"
    /// (U+2581) word-boundary marker to a space, and trim the leading space.
    /// Out-of-range ids and control pieces contribute nothing.
    fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if let Some(Some(piece)) = self.pieces.get(id as usize) {
                out.push_str(piece);
            }
        }
        out.replace('\u{2581}', " ").trim_start().to_string()
    }
}

/// Silent steps past the ASR delay when flushing ended input: a word is only
/// emitted once the model writes the boundary after it, which the delay alone
/// does not reach (measured: the last word of `run-the-tests.wav` was lost
/// with 2 steps). One second, as in the upstream example.
const FLUSH_MARGIN_STEPS: usize = FRAMES_PER_SECOND as usize + 1;

/// Events distilled from one model step, decoupled from moshi types so the
/// stream loop stays simple.
enum SttEvent {
    /// A recognized word (already decoded).
    Word(String),
    /// The VAD head crossed the end-of-turn threshold.
    EndOfTurn,
}

/// The stateful model. `moshi::asr::State` owns the weights and its streaming
/// KV/conv caches, so everything lives behind one mutex.
struct Inner {
    state: moshi::asr::State,
    text_tokenizer: SpmDecoder,
    config: Config,
    dev: Device,
    /// End-of-turn tuning (see the `EOT_*` constants for semantics).
    eot: EotConfig,
    /// Consecutive Steps whose P(no voice activity) exceeded the threshold.
    eot_streak: u32,
    /// End of turn was detected; this many more Steps run before it is
    /// emitted, so words still inside the ASR delay join the turn they were
    /// spoken in.
    eot_countdown: Option<usize>,
    /// Set once end-of-turn fired, cleared on the next word — avoids emitting
    /// EndOfTurn on every step while silence continues.
    eot_fired: bool,
}

/// Tunable end-of-turn detection parameters.
struct EotConfig {
    /// Index into the VAD horizons [0.5 s, 1 s, 2 s, 3 s].
    horizon: usize,
    /// P(no voice activity) that must be exceeded.
    threshold: f32,
    /// Consecutive qualifying Steps (80 ms each) required to fire.
    consecutive: u32,
}

impl Default for EotConfig {
    fn default() -> Self {
        Self { horizon: EOT_HORIZON, threshold: EOT_THRESHOLD, consecutive: EOT_CONSECUTIVE }
    }
}

impl Inner {
    /// Start a new session: clear the model's streaming state (KV and Mimi
    /// caches, word in progress) and the end-of-turn tracking, so nothing from
    /// the previous `stream()` or `transcribe()` leaks into this one.
    fn reset(&mut self) -> Result<()> {
        self.state.reset()?;
        self.eot_streak = 0;
        self.eot_countdown = None;
        self.eot_fired = false;
        Ok(())
    }

    /// Step the model over one `STEP_SAMPLES` frame of 24 kHz f32 PCM.
    ///
    /// End of turn is emitted `asr_delay_in_tokens` Steps after the VAD head
    /// calls it: the head reads the audio as it arrives, but words come out
    /// that many Steps later, so emitting at once would cut off the last word.
    /// It is pushed after this step's words, which belong to the turn.
    fn step(&mut self, frame: &[f32]) -> Result<Vec<SttEvent>> {
        let pcm = Tensor::new(frame, &self.dev)?.reshape((1, 1, ()))?;
        let asr_msgs = self.state.step_pcm(pcm, None, &().into(), |_, _, _| ())?;
        let mut events = Vec::new();
        let mut end_of_turn = false;
        for asr_msg in asr_msgs.iter() {
            match asr_msg {
                moshi::asr::AsrMsg::Step { prs, .. } => {
                    let pr = prs[self.eot.horizon][0];
                    if let Some(left) = self.eot_countdown {
                        self.eot_countdown = left.checked_sub(1).filter(|&n| n > 0);
                        end_of_turn = self.eot_countdown.is_none();
                    } else if pr > self.eot.threshold {
                        if !self.eot_fired {
                            self.eot_streak += 1;
                            if self.eot_streak >= self.eot.consecutive {
                                self.eot_fired = true;
                                self.eot_streak = 0;
                                debug!(pr, "kyutai: end of turn");
                                let delay = self.state.asr_delay_in_tokens();
                                self.eot_countdown = Some(delay).filter(|&n| n > 0);
                                end_of_turn = self.eot_countdown.is_none();
                            }
                        }
                    } else {
                        self.eot_streak = 0;
                    }
                }
                // A word still inside the delay of a pending end of turn is
                // the tail of that turn, not the start of a new one.
                moshi::asr::AsrMsg::EndWord { .. } => {
                    if self.eot_countdown.is_none() {
                        self.eot_fired = false;
                        self.eot_streak = 0;
                    }
                }
                moshi::asr::AsrMsg::Word { tokens, .. } => {
                    if self.eot_countdown.is_none() {
                        self.eot_fired = false;
                        self.eot_streak = 0;
                    }
                    let word = self.text_tokenizer.decode(tokens);
                    if !word.is_empty() {
                        events.push(SttEvent::Word(word));
                    }
                }
            }
        }
        if end_of_turn {
            events.push(SttEvent::EndOfTurn);
        }
        Ok(events)
    }

    /// Step `pcm` through the model in whole frames. The remainder that does
    /// not fill a frame is left in `pcm` for the next call.
    fn feed(&mut self, pcm: &mut Vec<f32>) -> Result<Vec<SttEvent>> {
        let whole = pcm.len() / STEP_SAMPLES * STEP_SAMPLES;
        let mut events = Vec::new();
        for frame in pcm.drain(..whole).as_slice().chunks_exact(STEP_SAMPLES) {
            events.extend(self.step(frame)?);
        }
        Ok(events)
    }

    /// The input has ended: pad what is left of `pcm` to a whole frame, then
    /// step silence through the ASR delay so the words it still holds come out
    /// and a pending end of turn is emitted.
    fn finish(&mut self, mut pcm: Vec<f32>) -> Result<Vec<SttEvent>> {
        let flush = self.state.asr_delay_in_tokens() + FLUSH_MARGIN_STEPS;
        let padded = pcm.len().div_ceil(STEP_SAMPLES) * STEP_SAMPLES;
        pcm.resize(padded + flush * STEP_SAMPLES, 0.0);
        self.feed(&mut pcm)
    }
}

/// Streaming local STT on Kyutai's delayed-streams model.
///
/// The moshi ASR state is stateful and owns the model weights, so the provider
/// serializes all use behind a mutex: **only one `stream()` or `transcribe()`
/// call can run at a time**. Each call starts from a reset model, so one
/// provider serves any number of sessions.
///
/// A stream's final (`is_final`) arrives one ASR delay (0.5 s for the default
/// model) after the end-of-turn head fires, carrying every word of the turn.
/// Dropping the audio sender flushes the delay with silence, so the last words
/// of a cut-off utterance still arrive, in one last final.
pub struct KyutaiSttProvider {
    inner: Arc<Mutex<Inner>>,
}

impl KyutaiSttProvider {
    /// Load the model. `hf_repo` defaults to `kyutai/stt-1b-en_fr-candle`;
    /// `cpu` forces CPU (otherwise cuda -> metal -> cpu). Weights download
    /// from the Hugging Face hub on first run (HF_TOKEN env if needed).
    /// The VAD extra heads are always enabled — end-of-turn detection
    /// depends on them.
    pub fn new(hf_repo: Option<String>, cpu: bool) -> Result<Self> {
        let hf_repo = hf_repo.unwrap_or_else(|| DEFAULT_HF_REPO.to_string());
        let dev = Self::device(cpu)?;
        info!(repo = %hf_repo, device = ?dev, "kyutai: loading STT model");

        let api = hf_hub::api::sync::Api::new()?;
        let repo = api.model(hf_repo.clone());
        let config_file = repo.get("config.json")?;
        let config: Config = serde_json::from_str(&std::fs::read_to_string(&config_file)?)
            .with_context(|| format!("kyutai: bad config.json in '{hf_repo}'"))?;
        let tokenizer_file = repo.get(&config.tokenizer_name)?;
        let model_file = repo.get(MODEL_FILE)?;
        let mimi_file = repo.get(&config.mimi_name)?;
        let is_quantized = model_file.to_str().unwrap().ends_with(".gguf");

        let text_tokenizer = SpmDecoder::open(&tokenizer_file)?;

        let lm = if is_quantized {
            let vb_lm = candle_transformers::quantized_var_builder::VarBuilder::from_gguf(
                &model_file,
                &dev,
            )?;
            moshi::lm::LmModel::new(
                &config.model_config(true),
                moshi::nn::MaybeQuantizedVarBuilder::Quantized(vb_lm),
            )?
        } else {
            let dtype = dev.bf16_default_to_f32();
            let vb_lm = unsafe {
                candle_nn::VarBuilder::from_mmaped_safetensors(&[&model_file], dtype, &dev)?
            };
            moshi::lm::LmModel::new(
                &config.model_config(true),
                moshi::nn::MaybeQuantizedVarBuilder::Real(vb_lm),
            )?
        };

        let audio_tokenizer = moshi::mimi::load(mimi_file.to_str().unwrap(), Some(32), &dev)?;
        let asr_delay_in_tokens =
            (config.stt_config.audio_delay_seconds * FRAMES_PER_SECOND) as usize;
        let state = moshi::asr::State::new(1, asr_delay_in_tokens, 0., audio_tokenizer, lm)?;
        info!("kyutai: STT model loaded");

        Ok(Self {
            inner: Arc::new(Mutex::new(Inner {
                state,
                text_tokenizer,
                config,
                dev,
                eot: EotConfig::default(),
                eot_streak: 0,
                eot_countdown: None,
                eot_fired: false,
            })),
        })
    }

    /// Tune end-of-turn detection. `horizon` indexes the VAD prediction
    /// windows [0.5 s, 1 s, 2 s, 3 s] — `prs[horizon][0]` is P(no voice
    /// activity within that window), so a larger horizon waits out longer
    /// thinking pauses. `threshold` is the probability that must be exceeded
    /// and `consecutive` how many successive 80 ms steps must exceed it
    /// before end-of-turn fires. `None` keeps the default (horizon 2 = the
    /// 2 s window, threshold 0.6, consecutive 3).
    pub fn with_end_of_turn(
        self,
        horizon: Option<usize>,
        threshold: Option<f32>,
        consecutive: Option<u32>,
    ) -> Self {
        {
            let mut inner = self.inner.lock().expect("kyutai mutex poisoned");
            if let Some(h) = horizon {
                inner.eot.horizon = h.min(3);
            }
            if let Some(t) = threshold {
                inner.eot.threshold = t;
            }
            if let Some(c) = consecutive {
                inner.eot.consecutive = c.max(1);
            }
        }
        self
    }

    fn device(cpu: bool) -> Result<Device> {
        if cpu {
            Ok(Device::Cpu)
        } else if candle::utils::cuda_is_available() {
            Ok(Device::new_cuda(0)?)
        } else if candle::utils::metal_is_available() {
            Ok(Device::new_metal(0)?)
        } else {
            Ok(Device::Cpu)
        }
    }

    /// Convert PCM16 LE bytes to f32 samples.
    fn pcm16_to_f32(data: &[u8]) -> Vec<f32> {
        data.chunks_exact(2)
            .map(|chunk| {
                let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
                sample as f32 / 32768.0
            })
            .collect()
    }

    /// Linear interpolation resampler — fine for speech, avoids pulling in
    /// rubato/kaudio. Used to lift pipeline audio (16 kHz) to the model's
    /// 24 kHz input rate.
    fn resample_linear(src: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
        if src.is_empty() || src_rate == dst_rate {
            return src.to_vec();
        }
        let ratio = src_rate as f64 / dst_rate as f64;
        let out_len = (src.len() as f64 / ratio) as usize;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let pos = i as f64 * ratio;
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            let a = src.get(idx).copied().unwrap_or(0.0);
            let b = src.get(idx + 1).copied().unwrap_or(a);
            out.push(a + (b - a) * frac);
        }
        out
    }

    /// Pipeline PCM16 @ 16 kHz -> model f32 @ 24 kHz.
    fn to_model_pcm(data: &[u8]) -> Vec<f32> {
        let samples = Self::pcm16_to_f32(data);
        Self::resample_linear(&samples, crate::audio::SAMPLE_RATE, MODEL_SAMPLE_RATE)
    }

    /// Run one session on the blocking pool, holding the model for its whole
    /// life (see the type-level doc): reset, step every input's audio
    /// (`pcm16` picks it out; `None` carries none), and when the input ends,
    /// flush the ASR delay. `emit` gets each step's events, and `done` with
    /// the flush's; it returns false once its receiver is gone.
    fn drive<T: Send + 'static>(
        &self,
        mut input: mpsc::Receiver<T>,
        pcm16: impl Fn(T) -> Option<bytes::Bytes> + Send + 'static,
        mut emit: impl FnMut(Vec<SttEvent>, bool) -> bool + Send + 'static,
    ) {
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let mut inner = inner.lock().expect("kyutai mutex poisoned");
            if let Err(e) = inner.reset() {
                error!("kyutai stream reset failed: {e:#}");
                return;
            }
            // Resampled 24 kHz samples waiting to fill a full model frame.
            let mut pending: Vec<f32> = Vec::new();
            while let Some(item) = input.blocking_recv() {
                let Some(data) = pcm16(item) else { continue };
                pending.extend_from_slice(&Self::to_model_pcm(&data));
                match inner.feed(&mut pending) {
                    Ok(events) => {
                        if !emit(events, false) {
                            return;
                        }
                    }
                    Err(e) => {
                        error!("kyutai stream step failed: {e:#}");
                        return;
                    }
                }
            }
            // Input ended: flush the ASR delay so the last words come out.
            match inner.finish(std::mem::take(&mut pending)) {
                Ok(events) => {
                    emit(events, true);
                }
                Err(e) => error!("kyutai stream flush failed: {e:#}"),
            }
        });
    }
}

#[async_trait]
impl SttProvider for KyutaiSttProvider {
    async fn transcribe(&self, audio: AudioChunk) -> Result<Transcription> {
        let inner = Arc::clone(&self.inner);
        let mut pcm = Self::to_model_pcm(&audio.data);

        let text = tokio::task::spawn_blocking(move || -> Result<String> {
            let mut inner = inner.lock().expect("kyutai mutex poisoned");
            inner.reset()?;

            // Leading silence to warm up the model, as the upstream example
            // does; `finish` flushes the words held back by the ASR delay.
            let prefix =
                (inner.config.stt_config.audio_silence_prefix_seconds * MODEL_SAMPLE_RATE as f64)
                    as usize;
            if prefix > 0 {
                pcm.splice(0..0, vec![0.0; prefix]);
            }

            let mut events = inner.feed(&mut pcm)?;
            events.extend(inner.finish(pcm)?);
            let words: Vec<String> = events
                .into_iter()
                .filter_map(|event| match event {
                    SttEvent::Word(word) => Some(word),
                    SttEvent::EndOfTurn => None,
                })
                .collect();
            Ok(words.join(" "))
        })
        .await??;

        Ok(Transcription {
            text,
            is_final: true,
        })
    }

    async fn stream(&self) -> Result<(mpsc::Sender<AudioChunk>, mpsc::Receiver<Transcription>)> {
        let (audio_tx, audio_rx) = mpsc::channel::<AudioChunk>(32);
        let (text_tx, text_rx) = mpsc::channel::<Transcription>(32);

        // Words of the utterance in progress, flushed at end of turn.
        let mut utterance: Vec<String> = Vec::new();
        // Forward events: each word as an interim result, and at end of turn
        // (or when the input ends) the accumulated utterance as a final.
        let emit = move |mut events: Vec<SttEvent>, done: bool| {
            if done {
                events.push(SttEvent::EndOfTurn);
            }
            for event in events {
                let msg = match event {
                    SttEvent::Word(word) => {
                        utterance.push(word.clone());
                        Transcription {
                            text: word,
                            is_final: false,
                        }
                    }
                    SttEvent::EndOfTurn if utterance.is_empty() => continue,
                    SttEvent::EndOfTurn => Transcription {
                        text: std::mem::take(&mut utterance).join(" "),
                        is_final: true,
                    },
                };
                if text_tx.blocking_send(msg).is_err() {
                    debug!("kyutai stream: receiver dropped");
                    return false;
                }
            }
            true
        };
        self.drive(audio_rx, |chunk| Some(chunk.data), emit);

        Ok((audio_tx, text_rx))
    }
}

/// Kyutai behind [`StreamingStt`]: its end-of-turn head ends turns, so
/// `ends_turns` is true. A turn opens with `SpeechStarted` at its first word
/// (one ASR delay after the speech, so the caller's own detector is the
/// faster barge-in trigger), each word is a `Final`, and the head's end of
/// turn is `TurnEnded` with [`TurnEnd::Silence`]. `EndOfTurn` is ignored.
/// Takes 16 kHz only. One session at a time per provider, as with `stream()`.
#[async_trait]
impl StreamingStt for KyutaiSttProvider {
    fn caps(&self) -> SttCaps {
        SttCaps { ends_turns: true, eager_end: false, on_demand_flush: false, sample_rate: crate::audio::SAMPLE_RATE }
    }

    async fn open(&self, cfg: StreamingSttConfig) -> Result<SttSession> {
        require_rate(&cfg, crate::audio::SAMPLE_RATE, "Kyutai")?;
        let (in_tx, in_rx) = mpsc::channel(SESSION_CHANNEL);
        let (ev_tx, ev_rx) = mpsc::channel(SESSION_CHANNEL);
        let mut in_turn = false;
        let emit = move |events: Vec<SttEvent>, done: bool| {
            let mut out = Vec::new();
            for event in events {
                match event {
                    SttEvent::Word(word) if in_turn => out.push(StreamEvent::Final(format!(" {word}"))),
                    SttEvent::Word(word) => {
                        in_turn = true;
                        out.extend([StreamEvent::SpeechStarted, StreamEvent::Final(word)]);
                    }
                    SttEvent::EndOfTurn if in_turn => {
                        in_turn = false;
                        out.push(StreamEvent::TurnEnded { reason: TurnEnd::Silence });
                    }
                    SttEvent::EndOfTurn => {}
                }
            }
            if done && in_turn {
                out.push(StreamEvent::TurnEnded { reason: TurnEnd::Closed });
            }
            out.into_iter().all(|ev| ev_tx.blocking_send(ev).is_ok())
        };
        self.drive(
            in_rx,
            |input| match input {
                SttInput::Audio(chunk) => Some(chunk.data),
                SttInput::EndOfTurn | SttInput::Flush => None,
            },
            emit,
        );
        Ok((in_tx, ev_rx))
    }
}
