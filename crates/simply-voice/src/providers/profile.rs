//! How a hearing pipeline drives each streaming STT provider: the timing
//! that is not in [`SttCaps`] but was measured against the provider.
//!
//! [`profile`] is the one table. Each row is a provider whose timing differs
//! from what its caps imply; every other provider gets the row its caps
//! choose ([`ENDS_TURNS`] or [`BATCH`]). A change to a provider (Voxtral's
//! turn detection, say) changes its module and at most its row here, so no
//! caller changes. [`load_stt`](super::load_stt) returns the profile with the
//! provider, so a provider swapped in mid-session brings its own.

use std::time::Duration;

use crate::SttCaps;

/// The timing a hearing pipeline uses around one STT provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SttProfile {
    /// Hold-to-talk opens a fresh session for every hold and closes it after
    /// the release, instead of keeping one session open across holds.
    pub session_per_utterance: bool,
    /// Silence sent after a hold-to-talk release, before the end of turn, so
    /// the words the provider's ASR delay still holds come out.
    pub flush: Duration,
    /// How long to keep listening after the provider ends a turn before the
    /// utterance is final, for words that trail the end of turn.
    pub hold: Duration,
    /// Close a turn this long after both the caller's own detector heard the
    /// speech end and the provider predicted it (`SttEvent::EagerEnd`),
    /// without waiting for the provider's own end. `None`: wait for it.
    pub early_grace: Option<Duration>,
    /// Silent frames still sent after the last heard audio while no turn is
    /// open, so a provider that ends turns hears the silence that ends one.
    pub silence_tail: Duration,
}

/// Silence after the last audio for a provider that ends turns: long enough
/// for any of them to hear the end of a turn (each needs well under a
/// second of it).
const SILENCE_TAIL: Duration = Duration::from_secs(1);

/// Kyutai: its ASR delay is 0.5 s, so the text trails the audio and its
/// end-of-turn head. A release pushes the delay plus margin of silence
/// (1000 ms) through it, and a turn it ends is held 500 ms for the last
/// word, which otherwise routinely came out as a turn of its own. Measured
/// with this crate's `sv`. Its session restarts per hold.
pub const KYUTAI: SttProfile = SttProfile {
    session_per_utterance: true,
    flush: Duration::from_millis(1000),
    hold: Duration::from_millis(500),
    early_grace: None,
    silence_tail: SILENCE_TAIL,
};

/// Voxtral's realtime transcription: its text trails the audio by the
/// streaming delay (240 ms), so a turn closes 250 ms after both the
/// caller's detector and Voxtral's `turn.eager_end` heard it end, sooner
/// than Voxtral's own `turn.end`.
pub const VOXTRAL: SttProfile = SttProfile {
    session_per_utterance: false,
    flush: Duration::ZERO,
    hold: Duration::ZERO,
    early_grace: Some(Duration::from_millis(250)),
    silence_tail: SILENCE_TAIL,
};

/// Any other provider that ends turns itself (Gemini's Live API): it hears
/// the silence and ends the turn, with nothing to wait for after.
pub const ENDS_TURNS: SttProfile = SttProfile {
    session_per_utterance: false,
    flush: Duration::ZERO,
    hold: Duration::ZERO,
    early_grace: None,
    silence_tail: SILENCE_TAIL,
};

/// A batch provider behind [`BatchStreamingStt`](crate::BatchStreamingStt)
/// (Whisper, ElevenLabs, a local Voxtral server): the caller's detector cuts
/// each turn and sends `EndOfTurn`, so the provider needs no silence.
pub const BATCH: SttProfile = SttProfile {
    session_per_utterance: false,
    flush: Duration::ZERO,
    hold: Duration::ZERO,
    early_grace: None,
    silence_tail: Duration::ZERO,
};

/// The profile for the provider `provider` (an id of
/// [`stt_ids`](super::stt_ids)) with capabilities `caps`.
pub fn profile(provider: &str, caps: SttCaps) -> SttProfile {
    if !caps.ends_turns {
        return BATCH;
    }
    match provider {
        "kyutai" => KYUTAI,
        "voxtral" if caps.eager_end => VOXTRAL,
        _ => ENDS_TURNS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(ends_turns: bool, eager_end: bool) -> SttCaps {
        SttCaps { ends_turns, eager_end, on_demand_flush: false, sample_rate: 16_000 }
    }

    #[test]
    fn kyutai_flushes_a_second_and_holds_half_a_second_per_hold() {
        let p = profile("kyutai", caps(true, false));
        assert_eq!(p, KYUTAI);
        assert!(p.session_per_utterance);
        assert_eq!(p.flush, Duration::from_millis(1000));
        assert_eq!(p.hold, Duration::from_millis(500));
        assert_eq!(p.early_grace, None);
    }

    #[test]
    fn realtime_voxtral_closes_250_ms_after_its_eager_end() {
        let p = profile("voxtral", caps(true, true));
        assert_eq!(p, VOXTRAL);
        assert_eq!(p.early_grace, Some(Duration::from_millis(250)));
        assert_eq!(p.silence_tail, Duration::from_secs(1));
        assert_eq!((p.flush, p.hold), (Duration::ZERO, Duration::ZERO));
        assert!(!p.session_per_utterance);
    }

    #[test]
    fn gemini_and_unknown_turn_enders_wait_for_the_provider() {
        assert_eq!(profile("gemini", caps(true, false)), ENDS_TURNS);
        assert_eq!(profile("someone-else", caps(true, true)), ENDS_TURNS);
        assert_eq!(ENDS_TURNS.silence_tail, Duration::from_secs(1));
        assert_eq!(ENDS_TURNS.early_grace, None);
    }

    #[test]
    fn a_batch_provider_gets_no_provider_timing_whatever_its_id() {
        for id in ["whisper", "elevenlabs", "voxtral", "kyutai"] {
            assert_eq!(profile(id, caps(false, false)), BATCH, "{id}");
        }
        assert_eq!(BATCH.silence_tail, Duration::ZERO);
    }
}
