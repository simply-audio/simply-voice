//! One utterance's text, and what counts as a word.

use crate::SttEvent;

/// Sounds STT writes down that are a listener's backchannel, not a request
/// to stop: they never count as words for [`BargeInTrigger::Words`](super::BargeInTrigger).
pub const FILLERS: &[&str] = &["mhm", "mm", "mmm", "hm", "hmm", "uh", "uhm", "um", "umm", "ah", "er", "erm", "huh"];

/// `text` has a real word in it: something alphanumeric that isn't one of
/// the [`FILLERS`].
pub fn has_words(text: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .any(|w| !FILLERS.contains(&w.to_lowercase().as_str()))
}

/// One utterance's text, from a session's events.
#[derive(Debug, Default, Clone)]
pub(crate) struct Text {
    finals: String,
    partial: String,
    /// The provider ended a turn since the last `Final`: the next one starts
    /// a new sentence and needs a space.
    boundary: bool,
}

impl Text {
    /// Take one event; true when the text shown changed.
    pub fn absorb(&mut self, ev: &SttEvent) -> bool {
        match ev {
            SttEvent::Partial(p) => {
                self.partial = p.clone();
                true
            }
            SttEvent::Final(t) => {
                let needs_space = self.boundary
                    && !self.finals.is_empty()
                    && !self.finals.ends_with(char::is_whitespace)
                    && !t.starts_with(char::is_whitespace);
                if needs_space {
                    self.finals.push(' ');
                }
                self.finals.push_str(t);
                self.partial.clear();
                self.boundary = false;
                true
            }
            SttEvent::TurnEnded { .. } => {
                self.boundary = true;
                !std::mem::take(&mut self.partial).is_empty()
            }
            SttEvent::Error(e) => {
                tracing::warn!("speech recognition: {e}");
                false
            }
            _ => false,
        }
    }

    /// What has been heard so far, trimmed.
    pub fn shown(&self) -> String {
        let finals = self.finals.trim();
        match self.partial.trim() {
            "" => finals.to_string(),
            p if finals.is_empty() => p.to_string(),
            p => format!("{finals} {p}"),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.finals.trim().is_empty() && self.partial.trim().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TurnEnd;

    /// Only real words barge in: a filler sound alone isn't one.
    #[test]
    fn fillers_are_not_words() {
        for text in ["", " ", "mhm", "Mhm.", "Hmm, uh…", "...", "UM"] {
            assert!(!has_words(text), "{text:?}");
        }
        for text in ["stop", "Wait.", "mhm, no", "Hé", "42"] {
            assert!(has_words(text), "{text:?}");
        }
    }

    #[test]
    fn a_new_turn_starts_a_new_word() {
        let mut t = Text::default();
        t.absorb(&SttEvent::Final("w1".into()));
        t.absorb(&SttEvent::Partial("w".into()));
        assert_eq!(t.shown(), "w1 w");
        t.absorb(&SttEvent::TurnEnded { reason: TurnEnd::Silence });
        t.absorb(&SttEvent::Final("w2".into()));
        t.absorb(&SttEvent::Final(", w3.".into()));
        assert_eq!(t.shown(), "w1 w2, w3.");
    }
}
