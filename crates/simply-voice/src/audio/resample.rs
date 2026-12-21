//! Mono resampling between any two fixed rates: a streaming polyphase
//! windowed-sinc filter, for speech that arrives in chunks of any size.
//!
//! The rate change is reduced to a ratio `up / down` (24 kHz → 48 kHz is
//! 2 / 1, 22.05 kHz → 48 kHz is 320 / 147). Output sample `n` sits at input
//! time `n · down / up`; it is the sum of the `2 · half` input samples
//! around that time, weighted by a Kaiser-windowed sinc whose cutoff is
//! 90 % of the lower of the two Nyquist rates. One table of weights per
//! phase (`up` of them) is computed once.
//!
//! The filter is centred on the output time, so the output is not delayed
//! and a whole clip of `n` samples comes out as `ceil(n · up / down)`.
//! Streaming holds back the last `half` input samples' worth of output
//! until the samples after them arrive; [`Resampler::flush`] ends the
//! stream and returns them.

use std::f64::consts::PI;
use std::fmt;

/// Filter taps on each side of the output time, in input samples at the
/// lower rate: 24 gives about 80 dB of stopband.
const HALF_TAPS: usize = 24;
/// The cutoff, as a share of the lower Nyquist rate: the transition band
/// sits around it.
const ROLLOFF: f64 = 0.9;
/// Kaiser window shape: about 80 dB of sidelobe suppression.
const KAISER_BETA: f64 = 8.0;

/// A streaming mono resampler from one fixed rate to another. The same
/// rate passes samples through untouched.
#[derive(Clone)]
pub struct Resampler {
    up: u64,
    down: u64,
    /// Taps on each side of the output time, in input samples.
    half: usize,
    /// `up` phases × `2 · half` weights; phase `p` weighs input samples
    /// `i + 1 - half ..= i + half` for an output at input time `i + p / up`.
    table: Vec<f32>,
    /// Input samples from index `start` on.
    buf: Vec<f32>,
    start: u64,
    /// Input samples received.
    taken: u64,
    /// The next output sample's index.
    next: u64,
}

impl Resampler {
    /// From `from` Hz to `to` Hz. Panics on a zero rate.
    pub fn new(from: u32, to: u32) -> Self {
        assert!(from > 0 && to > 0, "sample rates must be positive");
        let g = gcd(from as u64, to as u64);
        let (up, down) = (to as u64 / g, from as u64 / g);
        // Relative to the input's Nyquist rate: below it when going down.
        let cutoff = ROLLOFF * (up as f64 / down as f64).min(1.0);
        let half = if up == down { 0 } else { (HALF_TAPS as f64 / (up as f64 / down as f64).min(1.0)).ceil() as usize };
        let taps = 2 * half;
        let mut table = Vec::with_capacity(up as usize * taps);
        for p in 0..up {
            let frac = p as f64 / up as f64;
            let phase: Vec<f64> = (0..taps)
                .map(|k| {
                    // How far input sample `i + 1 - half + k` is from the output time.
                    let d = (half as f64 - 1.0 - k as f64) + frac;
                    cutoff * sinc(cutoff * d) * kaiser(d / half as f64)
                })
                .collect();
            // Unity gain at DC in every phase: no ripple from phase to phase.
            let sum: f64 = phase.iter().sum();
            table.extend(phase.iter().map(|w| (w / sum) as f32));
        }
        Self { up, down, half, table, buf: Vec::new(), start: 0, taken: 0, next: 0 }
    }

    /// Resample a whole clip.
    pub fn clip(from: u32, to: u32, samples: &[f32]) -> Vec<f32> {
        let mut r = Self::new(from, to);
        let mut out = r.process(samples);
        out.extend(r.flush());
        out
    }

    /// Take the next input samples; returns the output they complete.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.up == self.down {
            self.taken += input.len() as u64;
            self.next = self.taken;
            return input.to_vec();
        }
        self.buf.extend_from_slice(input);
        self.taken += input.len() as u64;
        let mut out = Vec::with_capacity((input.len() as u64 * self.up / self.down + 1) as usize);
        // Output `n` needs input up to `i + half`, `i` its input time's floor.
        while (self.next * self.down / self.up) + (self.half as u64) < self.taken {
            out.push(self.output(self.next));
            self.next += 1;
        }
        self.trim();
        out
    }

    /// End the stream: the output still held back, the input after the
    /// last sample read as silence. The resampler starts afresh after it.
    pub fn flush(&mut self) -> Vec<f32> {
        let mut out = Vec::new();
        if self.up != self.down {
            let total = (self.taken * self.up).div_ceil(self.down);
            while self.next < total {
                out.push(self.output(self.next));
                self.next += 1;
            }
        }
        self.reset();
        out
    }

    /// Drop what is held back and start afresh.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.start = 0;
        self.taken = 0;
        self.next = 0;
    }

    fn output(&self, n: u64) -> f32 {
        let t = n * self.down;
        let (i, p) = (t / self.up, (t % self.up) as usize);
        let taps = 2 * self.half;
        let weights = &self.table[p * taps..(p + 1) * taps];
        let first = i as i64 + 1 - self.half as i64;
        let mut acc = 0f32;
        for (k, w) in weights.iter().enumerate() {
            let j = first + k as i64;
            if j < self.start as i64 {
                continue; // before the stream: silence
            }
            if let Some(x) = self.buf.get((j - self.start as i64) as usize) {
                acc += w * x;
            }
        }
        acc
    }

    /// Forget input no output from `next` on needs.
    fn trim(&mut self) {
        let needed = (self.next * self.down / self.up + 1).saturating_sub(self.half as u64);
        if needed > self.start + 4096 {
            let drop = (needed - self.start) as usize;
            self.buf.drain(..drop.min(self.buf.len()));
            self.start += drop as u64;
        }
    }
}

impl fmt::Debug for Resampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Resampler").field("up", &self.up).field("down", &self.down).field("half", &self.half).finish()
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 { 1.0 } else { (PI * x).sin() / (PI * x) }
}

/// The Kaiser window at `x` in -1..=1 (0 outside).
fn kaiser(x: f64) -> f64 {
    if x.abs() > 1.0 {
        return 0.0;
    }
    bessel_i0(KAISER_BETA * (1.0 - x * x).sqrt()) / bessel_i0(KAISER_BETA)
}

/// The modified Bessel function of the first kind, order 0, by its series.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..64 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, rate: u32, len: usize) -> Vec<f32> {
        (0..len).map(|n| (2.0 * PI * freq * n as f64 / rate as f64).sin() as f32 * 0.5).collect()
    }

    /// The level of `freq` in `x` (sampled at `rate`), by one DFT bin.
    fn level(x: &[f32], freq: f64, rate: u32) -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (n, s) in x.iter().enumerate() {
            let w = 2.0 * PI * freq * n as f64 / rate as f64;
            re += *s as f64 * w.cos();
            im -= *s as f64 * w.sin();
        }
        (re * re + im * im).sqrt() * 2.0 / x.len() as f64
    }

    fn db(ratio: f64) -> f64 {
        20.0 * ratio.log10()
    }

    #[test]
    fn a_clip_comes_out_at_the_new_length() {
        assert_eq!(Resampler::clip(24_000, 48_000, &vec![0.1; 24_000]).len(), 48_000);
        assert_eq!(Resampler::clip(24_000, 48_000, &vec![0.1; 101]).len(), 202);
        assert_eq!(Resampler::clip(22_050, 48_000, &vec![0.1; 22_050]).len(), 48_000);
        assert_eq!(Resampler::clip(16_000, 48_000, &[0.1; 7]).len(), 21);
        assert_eq!(Resampler::clip(44_100, 48_000, &vec![0.1; 441]).len(), 480);
        assert_eq!(Resampler::clip(44_100, 16_000, &vec![0.1; 44_100]).len(), 16_000);
        assert_eq!(Resampler::clip(48_000, 48_000, &[0.1, 0.2]), [0.1, 0.2], "the same rate passes through");
        assert!(Resampler::clip(24_000, 48_000, &[]).is_empty());
    }

    /// A 24 kHz sine doubled to 48 kHz keeps its level, and the mirror
    /// image upsampling makes at `24 kHz - f` (above 12 kHz) is at least
    /// 70 dB down. Nearest-sample picking leaves it 3.5 dB down at 9 kHz.
    #[test]
    fn upsampling_leaves_no_image_above_12_khz() {
        for freq in [1_000.0, 5_000.0, 9_000.0] {
            let out = Resampler::clip(24_000, 48_000, &sine(freq, 24_000, 36_000));
            // One second from the middle: whole periods, away from the edges.
            let mid = &out[12_000..60_000];
            let tone = level(mid, freq, 48_000);
            let image = level(mid, 24_000.0 - freq, 48_000);
            assert!((db(tone / 0.5)).abs() < 0.1, "{freq} Hz keeps its level: {:.2} dB", db(tone / 0.5));
            assert!(db(image / tone) < -70.0, "{freq} Hz image at {} Hz: {:.1} dB", 24_000.0 - freq, db(image / tone));
        }
    }

    /// Through the filter, the output tracks the ideal 48 kHz sine to
    /// within -60 dB: no delay, no distortion.
    #[test]
    fn the_output_matches_the_ideal_signal() {
        let out = Resampler::clip(24_000, 48_000, &sine(440.0, 24_000, 24_000));
        let ideal = sine(440.0, 48_000, 48_000);
        let err: f64 = out[2_000..46_000].iter().zip(&ideal[2_000..46_000]).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let sig: f64 = ideal[2_000..46_000].iter().map(|b| (*b as f64).powi(2)).sum();
        assert!(db((err / sig).sqrt()) < -60.0, "{:.1} dB", db((err / sig).sqrt()));
    }

    /// Chunks of any size give the same samples as the whole clip at once.
    #[test]
    fn chunk_boundaries_leave_no_seam() {
        let input = sine(3_000.0, 24_000, 5_000);
        let whole = Resampler::clip(24_000, 48_000, &input);
        for sizes in [[1usize, 7, 480], [960, 3, 64], [5_000, 1, 1]] {
            let mut r = Resampler::new(24_000, 48_000);
            let (mut out, mut at, mut i) = (Vec::new(), 0, 0);
            while at < input.len() {
                let end = (at + sizes[i % 3]).min(input.len());
                out.extend(r.process(&input[at..end]));
                at = end;
                i += 1;
            }
            out.extend(r.flush());
            assert_eq!(out.len(), whole.len());
            assert!(out.iter().zip(&whole).all(|(a, b)| (a - b).abs() < 1e-6), "chunks {sizes:?}");
        }
    }

    /// Going down a rate keeps the passband and drops what is above the
    /// new Nyquist rate instead of folding it back.
    #[test]
    fn downsampling_filters_what_would_alias() {
        let out = Resampler::clip(48_000, 16_000, &sine(1_000.0, 48_000, 48_000));
        assert!(db(level(&out[4_000..12_000], 1_000.0, 16_000) / 0.5).abs() < 0.1);
        // 14 kHz would fold to 2 kHz at 16 kHz.
        let out = Resampler::clip(48_000, 16_000, &sine(14_000.0, 48_000, 48_000));
        assert!(db(level(&out[4_000..12_000], 2_000.0, 16_000) / 0.5) < -70.0);
    }

    /// A stream in odd-sized pieces keeps the rate: one second of 44.1 kHz
    /// is one second at 16 kHz, less only what the filter holds back.
    #[test]
    fn a_stream_keeps_the_rate_across_buffers() {
        let mut r = Resampler::new(44_100, 16_000);
        let mut out = Vec::new();
        for chunk in vec![0.25f32; 44_100].chunks(441 + 7) {
            out.extend(r.process(chunk));
        }
        let held = out.len();
        assert!((15_950..16_000).contains(&held), "{held}");
        // Away from the stream's start the level is the input's.
        assert!(out[100..].iter().all(|&s| (s - 0.25).abs() < 1e-3));
        out.extend(r.flush());
        assert_eq!(out.len(), 16_000);
    }
}
