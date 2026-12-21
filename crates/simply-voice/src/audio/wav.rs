//! Mono audio as a WAV file in memory: PCM16 for upload to providers that
//! take files, IEEE float for inspecting what was said.

/// Mono PCM16 little-endian bytes as a WAV file (PCM, format tag 1).
#[cfg_attr(not(any(test, feature = "gemini", feature = "elevenlabs")), allow(dead_code))]
pub(crate) fn pcm16(data: &[u8], sample_rate: u32) -> Vec<u8> {
    let mut out = header(PCM, 16, sample_rate, data.len());
    out.extend_from_slice(data);
    out
}

/// Mono f32 samples as a WAV file (IEEE float, format tag 3).
pub(crate) fn float(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let mut out = header(IEEE_FLOAT, 32, sample_rate, samples.len() * 4);
    out.extend(samples.iter().flat_map(|s| s.to_le_bytes()));
    out
}

const PCM: u16 = 1;
const IEEE_FLOAT: u16 = 3;
const CHANNELS: u16 = 1;
const HEADER_LEN: usize = 44;

/// The 44-byte RIFF header for one mono `data` chunk of `data_len` bytes,
/// in a buffer with room for the data.
fn header(format_tag: u16, bits_per_sample: u16, sample_rate: u32, data_len: usize) -> Vec<u8> {
    let block_align = CHANNELS * bits_per_sample / 8;
    let byte_rate = sample_rate * block_align as u32;
    let chunk_len = data_len as u32;
    let mut out = Vec::with_capacity(HEADER_LEN + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + chunk_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&CHANNELS.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&chunk_len.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u16_at(b: &[u8], at: usize) -> u16 {
        u16::from_le_bytes([b[at], b[at + 1]])
    }

    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn pcm16_is_a_mono_16_bit_pcm_file_around_the_bytes() {
        let data = [1u8, 2, 3, 4, 5, 6];
        let wav = pcm16(&data, 16_000);
        assert_eq!(wav.len(), 44 + data.len());
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32_at(&wav, 4), 36 + data.len() as u32);
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(u32_at(&wav, 16), 16, "fmt chunk length");
        assert_eq!(u16_at(&wav, 20), 1, "PCM");
        assert_eq!(u16_at(&wav, 22), 1, "mono");
        assert_eq!(u32_at(&wav, 24), 16_000);
        assert_eq!(u32_at(&wav, 28), 32_000, "byte rate");
        assert_eq!(u16_at(&wav, 32), 2, "block align");
        assert_eq!(u16_at(&wav, 34), 16, "bits per sample");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32_at(&wav, 40), data.len() as u32);
        assert_eq!(&wav[44..], data);
    }

    #[test]
    fn float_is_a_mono_float_file_of_the_samples() {
        let samples = [0.0f32, 0.5, -1.0];
        let wav = float(&samples, 24_000);
        assert_eq!(wav.len(), 44 + 12);
        assert_eq!(u32_at(&wav, 4), 36 + 12);
        assert_eq!(u16_at(&wav, 20), 3, "IEEE float");
        assert_eq!(u16_at(&wav, 22), 1, "mono");
        assert_eq!(u32_at(&wav, 24), 24_000);
        assert_eq!(u32_at(&wav, 28), 96_000, "byte rate");
        assert_eq!(u16_at(&wav, 32), 4, "block align");
        assert_eq!(u16_at(&wav, 34), 32, "bits per sample");
        assert_eq!(u32_at(&wav, 40), 12);
        let back: Vec<f32> = wav[44..].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(back, samples);
    }

    #[test]
    fn no_audio_is_a_header_alone() {
        assert_eq!(pcm16(&[], 16_000).len(), 44);
        assert_eq!(float(&[], 16_000).len(), 44);
        assert_eq!(u32_at(&pcm16(&[], 16_000), 4), 36);
    }
}
