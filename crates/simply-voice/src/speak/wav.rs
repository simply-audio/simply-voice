//! The last utterance as a WAV file, for inspecting speech that measures
//! fine but is not heard.

/// Mono f32 samples as a WAV file (IEEE float, format tag 3).
pub(crate) fn wav_f32(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    const CHANNELS: u16 = 1;
    let data_len = (samples.len() * 4) as u32;
    let block_align = CHANNELS * 4;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&CHANNELS.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * block_align as u32).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend(samples.iter().flat_map(|s| s.to_le_bytes()));
    out
}

/// Write `samples` to `path` off the async threads; a failure is only
/// logged.
pub(crate) fn write_wav(path: std::path::PathBuf, samples: Vec<f32>, sample_rate: u32) {
    if samples.is_empty() {
        return;
    }
    tokio::task::spawn_blocking(move || {
        if let Err(e) = std::fs::write(&path, wav_f32(&samples, sample_rate)) {
            tracing::debug!(error = %e, path = %path.display(), "could not write the last utterance");
        }
    });
}
