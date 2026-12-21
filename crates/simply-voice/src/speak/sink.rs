//! [`AudioSink`]: where speech goes. The host implements it over its own
//! output (a `rodio` sink, a Discord track through [`super::Feed`], a test
//! recorder); this crate opens no device.

/// A queue of mono audio being played.
///
/// Every method is called from async code, sometimes while [`super::Speak`]
/// holds its own lock, so none may block: queue and return.
pub trait AudioSink: Send + Sync {
    /// The rate the sink wants, or `None` to take any rate as it comes
    /// (`rodio` resamples itself). Read once per TTS session.
    fn rate(&self) -> Option<u32>;

    /// Queue `samples` (mono, at `rate`) to play after what is queued.
    fn play(&self, samples: Vec<f32>, rate: u32);

    /// [`AudioSink::play`], and call `playing` once the first of these
    /// samples starts playing; never, if they are cleared first.
    /// [`super::Speak`] uses it for the first audio a
    /// [`super::SpeakHandle::on_first_audio`] watches. The default plays
    /// and calls `playing` at once, which is right for a sink that starts
    /// what it is given; a sink that is read later ([`super::Feed`]) calls
    /// it when its reader reaches them.
    fn play_marked(&self, samples: Vec<f32>, rate: u32, playing: Box<dyn FnOnce() + Send>) {
        self.play(samples, rate);
        playing();
    }

    /// Silence now and drop what is queued; later `play`s are heard.
    /// Never blocks.
    fn clear(&self);

    /// Nothing is queued or playing.
    fn is_idle(&self) -> bool;

    /// Whether more speech is on its way: `true` while utterances are
    /// waiting for audio, `false` once every one is answered (or stopped).
    /// A sink that pulls audio ([`super::Feed`]) pads a late chunk with
    /// silence while more is coming and ends its track otherwise. Sinks
    /// that push ignore it.
    fn more_coming(&self, more: bool) {
        let _ = more;
    }
}
