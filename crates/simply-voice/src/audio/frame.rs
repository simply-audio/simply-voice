//! Fixed frames of mono PCM16, and the small conversions around them.
//!
//! A [`Framer`] turns what an audio device delivers (interleaved samples,
//! any channel count, any rate, any buffer size) into [`FRAME`]-long frames
//! of mono PCM16 at the rate a speech-to-text session declared. It is pure:
//! a host calls it from its capture callback, and tests feed it synthetic
//! samples.

use std::time::Duration;

use super::Resampler;

/// One frame of mono PCM16, [`FRAME`] long at its stream's rate.
pub type Frame = Vec<i16>;

/// How much audio one [`Frame`] holds: short enough for a speech detector,
/// and for a push-to-talk release to cut close to where the speaker stopped.
pub const FRAME: Duration = Duration::from_millis(20);

/// Samples in `d` at `rate` Hz (whole milliseconds).
pub fn samples_in(d: Duration, rate: u32) -> usize {
    (rate as u128 * d.as_millis() / 1000) as usize
}

/// RMS level of PCM16 samples, 0..1.
pub fn rms(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|&s| (s as f64 / 32768.0).powi(2)).sum();
    (sum / samples.len() as f64).sqrt() as f32
}

/// PCM16 samples as little-endian bytes, the form
/// [`AudioChunk`](crate::AudioChunk) carries.
pub fn pcm16_bytes(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

/// Little-endian PCM16 bytes as samples: the inverse of [`pcm16_bytes`]. A
/// trailing odd byte is ignored.
pub fn pcm16_samples(bytes: &[u8]) -> Vec<i16> {
    bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
}

/// Turns interleaved samples, whatever their channel count and rate, into
/// fixed [`FRAME`]s of mono PCM16 at a target rate.
///
/// Channels are averaged, then resampled with [`Resampler`], so the
/// output lags the input by the filter's few held-back samples (about
/// 1.5 ms); a partial frame waits for the next call.
#[derive(Clone, Debug)]
pub struct Framer {
    channels: usize,
    resampler: Resampler,
    frame_len: usize,
    mono: Vec<f32>,
    pending: Vec<i16>,
}

impl Framer {
    /// `channels`-wide interleaved input at `from` Hz, [`FRAME`]s out at `to` Hz.
    pub fn new(channels: u16, from: u32, to: u32) -> Self {
        Self {
            channels: channels.max(1) as usize,
            resampler: Resampler::new(from, to),
            frame_len: samples_in(FRAME, to).max(1),
            mono: Vec::new(),
            pending: Vec::new(),
        }
    }

    /// Samples per frame out.
    pub fn frame_len(&self) -> usize {
        self.frame_len
    }

    /// Take interleaved samples in -1..1 (louder is clamped); call `emit`
    /// with each whole frame they complete.
    pub fn push(&mut self, interleaved: impl Iterator<Item = f32>, mut emit: impl FnMut(Frame)) {
        self.mono.clear();
        let mut sum = 0.0;
        let mut n = 0;
        for s in interleaved {
            sum += s;
            n += 1;
            if n == self.channels {
                self.mono.push(sum / n as f32);
                sum = 0.0;
                n = 0;
            }
        }
        let resampled = self.resampler.process(&self.mono);
        self.pending.extend(resampled.iter().map(|s| (s.clamp(-1.0, 1.0) * 32767.0) as i16));
        while self.pending.len() >= self.frame_len {
            let rest = self.pending.split_off(self.frame_len);
            emit(std::mem::replace(&mut self.pending, rest));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frames(framer: &mut Framer, input: &[f32]) -> Vec<Frame> {
        let mut out = Vec::new();
        framer.push(input.iter().copied(), |f| out.push(f));
        out
    }

    #[test]
    fn stereo_48k_becomes_mono_16k_frames() {
        let mut framer = Framer::new(2, 48_000, 16_000);
        assert_eq!(framer.frame_len(), 320);
        // 30 ms of stereo at 48 kHz, left 0.5 and right -0.5: mono silence.
        let input: Vec<f32> = (0..1440).flat_map(|_| [0.5, -0.5]).collect();
        let out = frames(&mut framer, &input);
        assert_eq!(out.len(), 1, "30 ms is one whole 20 ms frame");
        assert!(out[0].iter().all(|&s| s == 0));
        // 10 ms more is not quite the second frame (the filter holds back
        // its last few samples); 20 ms more is.
        assert!(frames(&mut framer, &input[..960]).is_empty());
        assert_eq!(frames(&mut framer, &input[..960]).len(), 1);
    }

    #[test]
    fn odd_buffers_keep_the_rate_and_the_level() {
        // One second of 44.1 kHz mono at 0.25 in odd-sized callbacks: 49
        // whole frames at 16 kHz, the 50th waiting on the held-back tail.
        let mut framer = Framer::new(1, 44_100, 16_000);
        let mut out = Vec::new();
        for chunk in vec![0.25f32; 44_100].chunks(441 + 7) {
            framer.push(chunk.iter().copied(), |f| out.push(f));
        }
        assert_eq!(out.len(), 49);
        let level = (0.25 * 32767.0) as i16;
        assert!(out[1..].iter().flatten().all(|&s| (s - level).abs() <= 2));
    }

    #[test]
    fn a_ramp_stays_smooth_at_buffer_edges() {
        let ramp: Vec<f32> = (0..9600).map(|i| i as f32 / 9600.0).collect();
        let mut framer = Framer::new(1, 48_000, 16_000);
        let mut out: Vec<i16> = Vec::new();
        for chunk in ramp.chunks(333) {
            framer.push(chunk.iter().copied(), |f| out.extend(f));
        }
        // Past the filter's start-up, each step is the ramp's: 3 input samples.
        let step = 3.0 / 9600.0 * 32767.0;
        for w in out[100..].windows(2) {
            let d = (w[1] - w[0]) as f32;
            assert!((d - step).abs() <= 1.5, "a step of {d}, want {step}");
        }
    }

    #[test]
    fn the_same_rate_passes_through_and_clamps() {
        let mut framer = Framer::new(1, 16_000, 16_000);
        let out = frames(&mut framer, &[2.0; 320]);
        assert_eq!(out, vec![vec![32767i16; 320]]);
        assert_eq!(samples_in(FRAME, 24_000), 480);
    }

    #[test]
    fn levels_and_bytes() {
        assert_eq!(rms(&[]), 0.0);
        assert_eq!(rms(&[0; 160]), 0.0);
        assert!((rms(&[i16::MAX; 160]) - 1.0).abs() < 1e-3);
        assert_eq!(pcm16_bytes(&[1, -2]), vec![1, 0, 0xFE, 0xFF]);
        assert_eq!(pcm16_samples(&[1, 0, 0xFE, 0xFF, 7]), vec![1, -2]);
    }
}
