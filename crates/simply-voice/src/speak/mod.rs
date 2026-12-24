//! Speaking a model's text: what of it a voice says, and saying it.
//!
//! [`SpokenText`] turns text written for a screen (markdown, code, links,
//! JSON, emoji) into plain sentences a voice can say, delta by delta as a
//! model streams it, and caps how much of it is said.
//!
//! [`Speak`] says it: a text stream in, through that cleanup and a
//! sentence chunker, into one [`StreamingTts`](crate::StreamingTts) session
//! kept open, resampled and played on an [`AudioSink`] the host provides.
//! [`SpeakHandle::stop`] silences it at once. [`Feed`] is a ready
//! [`AudioSink`] for a host that pulls audio a tick at a time.

mod feed;
mod pipeline;
mod sink;
mod spoken;
mod wav;

pub use feed::{Feed, FeedReader, FEED_MAX_STARVED, FEED_TICK};
pub use pipeline::{FirstAudio, SayStop, Saying, Speak, SpeakHandle, SpeakOptions, Spoken};
pub use sink::AudioSink;
pub use spoken::{already_said, SpokenStream, SpokenText};

#[cfg(test)]
mod tests;
