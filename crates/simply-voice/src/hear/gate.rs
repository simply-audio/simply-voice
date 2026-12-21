//! The echo gate.

use std::fmt;
use std::sync::Arc;

use crate::audio::Busy;

/// Closed while any of its [`Busy`] sources holds: the host's own speech is
/// playing, or an agent is acting where the microphone can hear it. Hear
/// consults it under [`EchoPolicy::WhileBusy`](super::EchoPolicy). Clones
/// share their sources.
#[derive(Clone, Default)]
pub struct EchoGate {
    sources: Vec<Arc<dyn Busy>>,
}

impl EchoGate {
    /// A gate with no sources: never closed.
    pub fn new() -> Self {
        Self::default()
    }

    /// Also closed while `busy` holds.
    pub fn with(mut self, busy: Arc<dyn Busy>) -> Self {
        self.sources.push(busy);
        self
    }

    pub fn is_closed(&self) -> bool {
        self.sources.iter().any(|b| b.is_busy())
    }
}

impl fmt::Debug for EchoGate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EchoGate")
            .field("sources", &self.sources.len())
            .field("closed", &self.is_closed())
            .finish()
    }
}
