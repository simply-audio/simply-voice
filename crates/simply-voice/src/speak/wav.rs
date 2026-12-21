//! The last utterance as a WAV file, for inspecting speech that measures
//! fine but is not heard.

/// Write `samples` to `path` off the async threads; a failure is only
/// logged.
pub(crate) fn write_wav(path: std::path::PathBuf, samples: Vec<f32>, sample_rate: u32) {
    if samples.is_empty() {
        return;
    }
    tokio::task::spawn_blocking(move || {
        if let Err(e) = std::fs::write(&path, crate::audio::wav::float(&samples, sample_rate)) {
            tracing::debug!(error = %e, path = %path.display(), "could not write the last utterance");
        }
    });
}
