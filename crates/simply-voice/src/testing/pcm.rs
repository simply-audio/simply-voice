//! Synthetic PCM16 audio for tests.
//!
//! [`LOUD`] and silence sit far on either side of every threshold in this
//! crate ([`VoiceActivityDetector`](crate::VoiceActivityDetector)'s 0.01,
//! [`ScriptedStt`](super::ScriptedStt)'s 0.05), so a test reads as "speech
//! here, quiet there".

use std::f64::consts::PI;
use std::time::Duration;

use crate::audio::{samples_in, Frame, FRAME};

/// The level of [`loud`] frames and of [`speech_with_gap`]'s words: about
/// 0.24 RMS.
pub const LOUD: i16 = 8_000;

/// One [`FRAME`] at `rate` of the constant [`LOUD`].
pub fn loud(rate: u32) -> Frame {
    vec![LOUD; samples_in(FRAME, rate)]
}

/// One [`FRAME`] of zeros at `rate`.
pub fn quiet(rate: u32) -> Frame {
    vec![0; samples_in(FRAME, rate)]
}

/// `d` of zeros at `rate`.
pub fn silence(rate: u32, d: Duration) -> Vec<i16> {
    vec![0; samples_in(d, rate)]
}

/// `d` of a sine at `freq` Hz and peak `amplitude` (0..1) at `rate`.
pub fn tone(rate: u32, freq: f64, d: Duration, amplitude: f32) -> Vec<i16> {
    let peak = amplitude.clamp(0.0, 1.0) as f64 * 32767.0;
    (0..samples_in(d, rate))
        .map(|n| ((2.0 * PI * freq * n as f64 / rate as f64).sin() * peak) as i16)
        .collect()
}

/// `d` of white noise of peak `amplitude` (0..1) at `rate`: a cough or a
/// door. The same `seed` gives the same samples.
pub fn noise_burst(rate: u32, d: Duration, amplitude: f32, seed: u64) -> Vec<i16> {
    let peak = amplitude.clamp(0.0, 1.0) * 32767.0;
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..samples_in(d, rate))
        .map(|_| {
            // xorshift64*: enough randomness for a test, and no dependency.
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40; // 24 bits
            ((r as f32 / (1u64 << 23) as f32 - 1.0) * peak) as i16
        })
        .collect()
}

/// Two words with a pause between them: `word` of loud 220 Hz tone, `gap`
/// of silence, `word` again. A gap shorter than a detector's end silence
/// keeps them one utterance.
pub fn speech_with_gap(rate: u32, word: Duration, gap: Duration) -> Vec<i16> {
    let w = tone(rate, 220.0, word, LOUD as f32 * std::f32::consts::SQRT_2 / 32767.0);
    let mut out = w.clone();
    out.extend(silence(rate, gap));
    out.extend(w);
    out
}

/// `samples` cut into [`FRAME`]s at `rate`; a short last frame is padded
/// with zeros.
pub fn frames(rate: u32, samples: &[i16]) -> Vec<Frame> {
    let len = samples_in(FRAME, rate).max(1);
    samples
        .chunks(len)
        .map(|c| {
            let mut f = c.to_vec();
            f.resize(len, 0);
            f
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::rms;

    #[test]
    fn levels_and_lengths() {
        assert_eq!(loud(16_000).len(), 320);
        assert_eq!(quiet(24_000), vec![0; 480]);
        assert!((rms(&loud(16_000)) - 0.244).abs() < 0.01);
        let t = tone(16_000, 440.0, Duration::from_millis(100), 0.5);
        assert_eq!(t.len(), 1_600);
        assert!((rms(&t) - 0.5 / 2f32.sqrt()).abs() < 0.01);
        assert_eq!(silence(16_000, Duration::from_millis(30)).len(), 480);
    }

    #[test]
    fn noise_is_repeatable_and_bounded() {
        let a = noise_burst(16_000, Duration::from_millis(50), 0.3, 7);
        assert_eq!(a, noise_burst(16_000, Duration::from_millis(50), 0.3, 7));
        assert_ne!(a, noise_burst(16_000, Duration::from_millis(50), 0.3, 8));
        assert!(a.iter().all(|s| s.unsigned_abs() <= 9_831));
        assert!(rms(&a) > 0.1, "{}", rms(&a));
    }

    #[test]
    fn speech_with_a_gap_is_loud_quiet_loud() {
        let s = speech_with_gap(16_000, Duration::from_millis(200), Duration::from_millis(100));
        let f = frames(16_000, &s);
        assert_eq!(f.len(), 25);
        let levels: Vec<bool> = f.iter().map(|f| rms(f) > 0.05).collect();
        assert!(levels[..10].iter().all(|&l| l));
        assert!(levels[10..15].iter().all(|&l| !l));
        assert!(levels[15..].iter().all(|&l| l));
        assert!((rms(&s[..3_200]) - rms(&loud(16_000))).abs() < 0.01, "words are as loud as `loud`");
        assert_eq!(frames(16_000, &[1; 330])[1].len(), 320, "padded");
    }
}
