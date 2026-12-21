//! Speaking a model's text: what of it a voice says.
//!
//! [`SpokenText`] turns text written for a screen (markdown, code, links,
//! JSON, emoji) into plain sentences a voice can say, delta by delta as a
//! model streams it, and caps how much of it is said.

mod spoken;

pub use spoken::{already_said, SpokenStream, SpokenText};
