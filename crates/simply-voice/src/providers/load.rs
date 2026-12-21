//! Build a provider by its id: one place that knows how each provider is
//! constructed, which key it takes and which timing it needs.
//!
//! A host names a provider (`"kyutai"`, `"voxtral"`, …) and passes a lookup
//! for named values, [`Keys`]: environment variables on a desktop, a
//! server's own keys in a multi-tenant host. [`load_stt`] returns the
//! provider with its [`SttProfile`]; [`load_tts`] returns the provider,
//! whose voice is chosen per session (`StreamingTtsConfig::voice`).
//!
//! Each provider is behind its crate feature, as before: [`stt_ids`] and
//! [`tts_ids`] list the ones this build has, and an id the build left out
//! is an error naming the feature that adds it.
//!
//! The local models (`kyutai`, `pocket-tts`, `whisper`) load their weights
//! inside `load_*`, downloading them on first use: call those from a
//! blocking thread (`tokio::task::spawn_blocking`). The hosted ones only
//! build a client; nothing touches the network until a session opens.
//!
//! The values each provider reads through [`Keys`]:
//!
//! | Provider | Values |
//! | -- | -- |
//! | `kyutai` | [`KYUTAI_REPO`], [`KYUTAI_EOT_HORIZON`], [`KYUTAI_EOT_THRESHOLD`], [`KYUTAI_EOT_CONSECUTIVE`], all optional |
//! | `whisper` | [`WHISPER_MODEL`] |
//! | `voxtral` | [`VOXTRAL_BASE_URL`] (a local server), else [`MISTRAL_API_KEY`] |
//! | `gemini` | [`GEMINI_API_KEY`], else [`GOOGLE_API_KEY`] |
//! | `elevenlabs` | [`ELEVENLABS_API_KEY`] |
//! | `pocket-tts` | [`POCKET_TTS_VOICE`], optional |

use std::sync::{Arc, LazyLock};

use anyhow::{bail, Result};

use super::profile::{profile, SttProfile};
use crate::{StreamingStt, StreamingTts};

/// Looks up a named value: a key or a setting, by the names below. `None`
/// (or a blank value) means it is not set.
pub type Keys<'a> = &'a dyn Fn(&str) -> Option<String>;

/// Mistral's API key, for hosted Voxtral.
pub const MISTRAL_API_KEY: &str = "MISTRAL_API_KEY";
/// A Voxtral-compatible server (vLLM, say) to use instead of Mistral's API,
/// as a base URL. It takes no key.
pub const VOXTRAL_BASE_URL: &str = "VOXTRAL_BASE_URL";
/// The Google AI key for Gemini.
pub const GEMINI_API_KEY: &str = "GEMINI_API_KEY";
/// Read for Gemini when [`GEMINI_API_KEY`] is not set: the same kind of key.
pub const GOOGLE_API_KEY: &str = "GOOGLE_API_KEY";
/// ElevenLabs' API key.
pub const ELEVENLABS_API_KEY: &str = "ELEVENLABS_API_KEY";
/// The path of the ggml model file Whisper loads.
pub const WHISPER_MODEL: &str = "WHISPER_MODEL";
/// The Hugging Face repo Kyutai loads; unset: `kyutai/stt-1b-en_fr-candle`.
pub const KYUTAI_REPO: &str = "KYUTAI_REPO";
/// Kyutai's end-of-turn window, 0–3 (see `KyutaiSttProvider::with_end_of_turn`).
pub const KYUTAI_EOT_HORIZON: &str = "KYUTAI_EOT_HORIZON";
/// The probability Kyutai's end-of-turn head must exceed.
pub const KYUTAI_EOT_THRESHOLD: &str = "KYUTAI_EOT_THRESHOLD";
/// How many 80 ms steps in a row must exceed [`KYUTAI_EOT_THRESHOLD`].
pub const KYUTAI_EOT_CONSECUTIVE: &str = "KYUTAI_EOT_CONSECUTIVE";
/// pocket-tts's default voice: a bundled name, a `.wav` clip or a
/// `.safetensors` embedding. Unset: the first bundled voice.
pub const POCKET_TTS_VOICE: &str = "POCKET_TTS_VOICE";

/// How long hosted Voxtral's realtime transcription holds a turn open after
/// its `turn.end` for the last words' text. The text trails the audio by the
/// streaming delay (240 ms), less than the 300 ms of silence its turn end
/// takes, so the last words are in before the end: the hold is a margin,
/// and the provider's default (the whole streaming delay) only adds to
/// every turn.
pub const VOXTRAL_END_HOLD: std::time::Duration = std::time::Duration::from_millis(80);

/// A provider id and whether this build has it.
struct Known {
    id: &'static str,
    feature: &'static str,
    built: bool,
}

const fn known(id: &'static str, feature: &'static str, built: bool) -> Known {
    Known { id, feature, built }
}

const STT: &[Known] = &[
    known("kyutai", "kyutai", cfg!(feature = "kyutai")),
    known("voxtral", "voxtral", cfg!(feature = "voxtral")),
    known("gemini", "gemini", cfg!(feature = "gemini")),
    known("elevenlabs", "elevenlabs", cfg!(feature = "elevenlabs")),
    known("whisper", "whisper", cfg!(feature = "whisper")),
];

const TTS: &[Known] = &[
    known("pocket-tts", "pocket-tts", cfg!(feature = "pocket-tts")),
    known("voxtral", "voxtral", cfg!(feature = "voxtral")),
    known("gemini", "gemini", cfg!(feature = "gemini")),
    known("elevenlabs", "elevenlabs", cfg!(feature = "elevenlabs")),
];

fn built(table: &'static [Known]) -> Vec<&'static str> {
    table.iter().filter(|k| k.built).map(|k| k.id).collect()
}

static STT_IDS: LazyLock<Vec<&'static str>> = LazyLock::new(|| built(STT));
static TTS_IDS: LazyLock<Vec<&'static str>> = LazyLock::new(|| built(TTS));

/// The STT provider ids this build can load.
pub fn stt_ids() -> &'static [&'static str] {
    &STT_IDS
}

/// The TTS provider ids this build can load.
pub fn tts_ids() -> &'static [&'static str] {
    &TTS_IDS
}

/// [`Keys`] over the process environment.
pub fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// The streaming STT provider `id` and its timing. Blocking for a local
/// model (see the module docs).
pub fn load_stt(id: &str, keys: Keys) -> Result<(Arc<dyn StreamingStt>, SttProfile)> {
    let stt = stt(id, keys)?;
    let profile = profile(id, stt.caps());
    Ok((stt, profile))
}

/// The streaming TTS provider `id`. Blocking for a local model (see the
/// module docs).
pub fn load_tts(id: &str, keys: Keys) -> Result<Arc<dyn StreamingTts>> {
    tts(id, keys)
}

fn stt(id: &str, keys: Keys) -> Result<Arc<dyn StreamingStt>> {
    let _ = &keys; // unused in a build with no STT provider
    match id {
        #[cfg(feature = "kyutai")]
        "kyutai" => {
            use anyhow::Context as _;
            let horizon = parsed(keys, KYUTAI_EOT_HORIZON)?;
            let threshold = parsed(keys, KYUTAI_EOT_THRESHOLD)?;
            let consecutive = parsed(keys, KYUTAI_EOT_CONSECUTIVE)?;
            let provider = super::KyutaiSttProvider::new(value(keys, KYUTAI_REPO), false)
                .context("loading Kyutai speech recognition")?
                .with_end_of_turn(horizon, threshold, consecutive);
            Ok(Arc::new(provider))
        }
        #[cfg(feature = "voxtral")]
        "voxtral" => Ok(match value(keys, VOXTRAL_BASE_URL) {
            Some(url) => batch_stt(super::VoxtralProvider::local(url)),
            None => {
                let provider = super::VoxtralProvider::new(required(keys, id, &[MISTRAL_API_KEY])?);
                Arc::new(provider.realtime_stt().with_end_hold(VOXTRAL_END_HOLD))
            }
        }),
        #[cfg(feature = "gemini")]
        "gemini" => Ok(Arc::new(super::GeminiRealtimeStt::new(gemini_key(keys)?))),
        #[cfg(feature = "elevenlabs")]
        "elevenlabs" => {
            let key = required(keys, id, &[ELEVENLABS_API_KEY])?;
            Ok(batch_stt(super::ElevenLabsProvider::new(key)))
        }
        #[cfg(feature = "whisper")]
        "whisper" => {
            use anyhow::Context as _;
            let Some(path) = value(keys, WHISPER_MODEL) else {
                bail!("voice provider 'whisper' needs {WHISPER_MODEL}, the path of a ggml model file");
            };
            let provider = super::WhisperProvider::new(&path)
                .with_context(|| format!("loading whisper model {path}"))?;
            Ok(batch_stt(provider))
        }
        _ => Err(not_here("STT", id, STT)),
    }
}

fn tts(id: &str, keys: Keys) -> Result<Arc<dyn StreamingTts>> {
    let _ = &keys; // unused in a build with no TTS provider
    match id {
        #[cfg(feature = "pocket-tts")]
        "pocket-tts" => {
            use anyhow::Context as _;
            let voice = value(keys, POCKET_TTS_VOICE)
                .unwrap_or_else(|| super::pocket_tts::BUNDLED_VOICES[0].to_string());
            let provider =
                super::PocketTtsProvider::new(voice.clone()).context("loading pocket-tts")?;
            provider.warm_voice("").with_context(|| format!("loading pocket-tts voice {voice}"))?;
            Ok(Arc::new(provider))
        }
        #[cfg(feature = "voxtral")]
        "voxtral" => Ok(match value(keys, VOXTRAL_BASE_URL) {
            Some(url) => Arc::new(crate::BatchStreamingTts::new(
                Arc::new(super::VoxtralProvider::local(url)),
                crate::AudioFormat::f32(24_000),
            )),
            None => {
                let provider = super::VoxtralProvider::new(required(keys, id, &[MISTRAL_API_KEY])?);
                Arc::new(provider.realtime_tts())
            }
        }),
        #[cfg(feature = "gemini")]
        "gemini" => Ok(Arc::new(super::GeminiProvider::new(gemini_key(keys)?).realtime_tts())),
        #[cfg(feature = "elevenlabs")]
        "elevenlabs" => {
            let key = required(keys, id, &[ELEVENLABS_API_KEY])?;
            Ok(Arc::new(crate::BatchStreamingTts::new(
                Arc::new(super::ElevenLabsProvider::new(key)),
                crate::AudioFormat::pcm16(24_000),
            )))
        }
        _ => Err(not_here("TTS", id, TTS)),
    }
}

/// Why `id` can't be loaded here: this build left its feature out, or no
/// provider has that id.
fn not_here(what: &str, id: &str, table: &[Known]) -> anyhow::Error {
    match table.iter().find(|k| k.id == id) {
        Some(k) => anyhow::anyhow!(
            "voice provider '{id}' is not in this build: it needs simply-voice's `{}` feature",
            k.feature
        ),
        None => {
            let ids: Vec<&str> = table.iter().filter(|k| k.built).map(|k| k.id).collect();
            let known = if ids.is_empty() { "none".to_string() } else { ids.join(", ") };
            anyhow::anyhow!("unknown {what} provider '{id}' (this build has: {known})")
        }
    }
}

/// `name`'s value, trimmed; blank counts as unset.
#[allow(dead_code)]
fn value(keys: Keys, name: &str) -> Option<String> {
    keys(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// The first of `names` that is set, else an error naming them.
#[allow(dead_code)]
fn required(keys: Keys, id: &str, names: &[&str]) -> Result<String> {
    if let Some(v) = names.iter().find_map(|n| value(keys, n)) {
        return Ok(v);
    }
    let (first, rest) = names.split_first().expect("at least one name");
    match rest {
        [] => bail!("voice provider '{id}' needs {first}"),
        _ => bail!("voice provider '{id}' needs {first} (or {})", rest.join(" or ")),
    }
}

#[allow(dead_code)]
fn gemini_key(keys: Keys) -> Result<String> {
    required(keys, "gemini", &[GEMINI_API_KEY, GOOGLE_API_KEY])
}

/// `name` parsed, when it is set.
#[allow(dead_code)]
fn parsed<T: std::str::FromStr>(keys: Keys, name: &str) -> Result<Option<T>> {
    value(keys, name)
        .map(|v| v.parse().map_err(|_| anyhow::anyhow!("{name} = {v:?} is not a valid value")))
        .transpose()
}

#[allow(dead_code)]
fn batch_stt<P: crate::SttProvider + 'static>(provider: P) -> Arc<dyn StreamingStt> {
    Arc::new(crate::BatchStreamingStt::new(Arc::new(provider)))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn keys(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> =
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |name| map.get(name).cloned()
    }

    fn err_stt(id: &str, pairs: &[(&str, &str)]) -> String {
        match load_stt(id, &keys(pairs)) {
            Ok(_) => panic!("{id} loaded"),
            Err(e) => format!("{e:#}"),
        }
    }

    fn err_tts(id: &str, pairs: &[(&str, &str)]) -> String {
        match load_tts(id, &keys(pairs)) {
            Ok(_) => panic!("{id} loaded"),
            Err(e) => format!("{e:#}"),
        }
    }

    #[test]
    fn the_ids_are_the_providers_this_build_has() {
        for (ids, table) in [(stt_ids(), STT), (tts_ids(), TTS)] {
            for k in table {
                assert_eq!(ids.contains(&k.id), k.built, "{}", k.id);
            }
        }
        assert_eq!(stt_ids().contains(&"kyutai"), cfg!(feature = "kyutai"));
        assert_eq!(tts_ids().contains(&"pocket-tts"), cfg!(feature = "pocket-tts"));
        assert_eq!(stt_ids().contains(&"voxtral"), cfg!(feature = "voxtral"));
    }

    #[test]
    fn an_unknown_id_is_an_error_listing_what_the_build_has() {
        let e = err_stt("nope", &[]);
        assert!(e.contains("unknown STT provider 'nope'"), "{e}");
        for id in stt_ids() {
            assert!(e.contains(id), "{e}");
        }
        assert!(err_tts("nope", &[]).contains("unknown TTS provider 'nope'"));
    }

    #[test]
    fn a_provider_left_out_of_the_build_names_its_feature() {
        for k in STT.iter().filter(|k| !k.built) {
            let e = err_stt(k.id, &[]);
            assert!(e.contains(&format!("`{}` feature", k.feature)), "{e}");
        }
        for k in TTS.iter().filter(|k| !k.built) {
            let e = err_tts(k.id, &[]);
            assert!(e.contains(&format!("`{}` feature", k.feature)), "{e}");
        }
    }

    #[test]
    fn env_reads_the_process_environment() {
        assert_eq!(env("SIMPLY_VOICE_SURELY_UNSET_VARIABLE"), None);
        assert!(env("PATH").is_some());
    }

    #[cfg(feature = "voxtral")]
    mod voxtral {
        use super::*;
        use crate::providers::profile;

        #[test]
        fn a_missing_key_names_the_variable() {
            assert_eq!(err_stt("voxtral", &[]), "voice provider 'voxtral' needs MISTRAL_API_KEY");
            assert_eq!(err_tts("voxtral", &[("MISTRAL_API_KEY", "  ")]), "voice provider 'voxtral' needs MISTRAL_API_KEY");
        }

        #[test]
        fn hosted_voxtral_hears_in_realtime_with_its_profile() {
            let (stt, p) = load_stt("voxtral", &keys(&[("MISTRAL_API_KEY", "k")])).unwrap();
            assert!(stt.caps().ends_turns && stt.caps().eager_end);
            assert_eq!(p, profile::VOXTRAL);
            assert!(load_tts("voxtral", &keys(&[("MISTRAL_API_KEY", "k")])).is_ok());
        }

        #[test]
        fn a_local_server_takes_no_key_and_is_batch() {
            let k = keys(&[("VOXTRAL_BASE_URL", "http://127.0.0.1:9")]);
            let (stt, p) = load_stt("voxtral", &k).unwrap();
            assert!(!stt.caps().ends_turns);
            assert_eq!(p, profile::BATCH);
            assert!(load_tts("voxtral", &k).is_ok());
        }
    }

    #[cfg(feature = "gemini")]
    mod gemini {
        use super::*;
        use crate::providers::profile;

        #[test]
        fn a_missing_key_names_both_variables() {
            let e = err_stt("gemini", &[]);
            assert_eq!(e, "voice provider 'gemini' needs GEMINI_API_KEY (or GOOGLE_API_KEY)");
            assert_eq!(err_tts("gemini", &[("GEMINI_API_KEY", "")]), e);
        }

        #[test]
        fn gemini_hears_through_the_live_api_and_takes_a_google_key_too() {
            let (stt, p) = load_stt("gemini", &keys(&[("GOOGLE_API_KEY", "k")])).unwrap();
            assert!(stt.caps().ends_turns && !stt.caps().eager_end);
            assert_eq!(stt.caps().sample_rate, 16_000);
            assert_eq!(p, profile::ENDS_TURNS);
            assert!(load_tts("gemini", &keys(&[("GEMINI_API_KEY", "k")])).is_ok());
        }
    }

    #[cfg(feature = "elevenlabs")]
    mod elevenlabs {
        use super::*;
        use crate::providers::profile;

        #[test]
        fn a_missing_key_names_the_variable() {
            assert_eq!(err_stt("elevenlabs", &[]), "voice provider 'elevenlabs' needs ELEVENLABS_API_KEY");
            assert_eq!(err_tts("elevenlabs", &[]), "voice provider 'elevenlabs' needs ELEVENLABS_API_KEY");
        }

        #[test]
        fn elevenlabs_is_batch_both_ways() {
            let k = keys(&[("ELEVENLABS_API_KEY", "k")]);
            let (stt, p) = load_stt("elevenlabs", &k).unwrap();
            assert!(!stt.caps().ends_turns);
            assert_eq!(p, profile::BATCH);
            assert!(load_tts("elevenlabs", &k).is_ok());
        }
    }

    #[cfg(feature = "kyutai")]
    #[test]
    fn a_bad_kyutai_setting_names_the_variable_before_any_model_loads() {
        let e = err_stt("kyutai", &[("KYUTAI_EOT_THRESHOLD", "high")]);
        assert_eq!(e, "KYUTAI_EOT_THRESHOLD = \"high\" is not a valid value");
    }

    #[cfg(feature = "whisper")]
    #[test]
    fn whisper_without_a_model_names_the_variable() {
        let e = err_stt("whisper", &[]);
        assert!(e.contains("needs WHISPER_MODEL"), "{e}");
    }
}
