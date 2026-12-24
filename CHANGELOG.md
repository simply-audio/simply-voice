# Changelog

What got added, per landing — dated with a clock and the jj change id. The entry
format is stated once in AGENTS.md §2. Lanes write `changelog.d/<LANE>.md`;
it is folded in here on landing.

## Unreleased

## 0.6.1 · 2026-12-24

#### Stop one spoken line without cutting off the rest, and give one answer longer to finish · 2026-12-24 08:42 · tnqwwtsn yprnurnr lxllxlnt nkyxmqpw

`SpeakHandle::saying(text)` speaks a line as `say` does and hands back a
`Saying` you can stop on its own (`stop()`, or a cloneable `SayStop` from
`stopper()`). Only that line goes quiet: the epoch does not move, the reply
in progress and anything queued after it still play, and nothing queued
before it is cut off. A voice host can now stop a question it is still
asking when you start answering, and still say the rest of its reply
("Sent."). The stop also silences the line once it is fully synthesized
and still playing, as long as nothing later is queued behind its audio;
when later speech's audio is already behind it, that speech plays on and the
line's wait ends stopped. `say` and `stop()` behave as before.

`Hear::set_next_utterance_timing(UtteranceTiming { end_silence, hold })`
gives the next utterance its own end silence and hold, then goes back to the
configured ones; `clear_next_utterance_timing()` forgets it. A long, paused
answer to a question is no longer cut at the normal silence on Whisper (the
energy detector's end silence now follows it), the hold covers Kyutai and
Gemini and starts over each time you go on after a pause, so an answer with
several pauses still arrives whole, and no second STT session is opened for
it. Custom speech detectors can honour it through the new defaulted
`SpeechDetector::set_end_silence`.

## 0.6.0 · 2026-12-23

#### Voxtral 3.1 models, on-demand flush, and Hear/Speak options · 2026-12-23 13:38 · vluwultk

Hosted Voxtral now defaults to `voxtral-mini-transcribe-realtime-3-1` and
`voxtral-mini-tts-3-1` (local vLLM stays on the open-weight models, streaming
delay stays at 240 ms, and the default English voice stays Sheila,
`voice_478`). `StreamingStt` gains provider-agnostic on-demand flush
(`SttCaps::on_demand_flush`, `SttInput::Flush`, `SttEvent::Flushed`), wired
to Voxtral 3.1's `input_audio.flush_now` / `transcription.flush_done` while
keeping `SttInput::EndOfTurn` ignored so local energy VAD never overrides
semantic turn ends. `Hear` uses `SttInput::Flush` both in hands-free mode
(closing immediately on `SttEvent::Flushed` with zero dropped words once both
`SpeechEnd` and `EagerEnd` fire, with `Resumed` cancelling and `early_grace`
as fallback) and on hold-to-talk release (`Wait::Provider`). `HearConfig` /
`StreamingSttConfig` pass `languages` (1–5) and `context_bias`;
`SpeakOptions::tts`, `Speak::rebind_config`, and `StreamingTtsConfig` expose
`language`, `voice_locale`, `expressiveness` (1.0–4.0), `phoneme_hints`, and
`ref_audio` (voice cloning, capped at 30 s for WAV clips) on both realtime
and REST Voxtral TTS. `SpokenText` strips inline TTS cues (`[pause]`,
`[pause=long]`, `[laugh]`, `[sigh]`) cleanly by default instead of reading
the tag name aloud, or preserves them intact when `preserve_cues` is enabled.

#### Built with Rust 1.97.1 · 2026-12-23 12:59 · wrkrxmsq

Nothing changes for you; the toolchain moves so agent-core can use current jj-lib.

## 0.5.0 · 2026-12-21

#### Speech starts sooner, reports its first audio, and lines can be queued · 2026-12-21 11:49 · ovpotlqr

- A sentence that has ended goes to the voice at once. "Hi Chris, good to hear you! " no longer waits for the model's next words, so a model that pauses after its first sentence is heard without the pause. The words spoken are unchanged, however the text arrives.
- `SpeakHandle::on_first_audio` tells a host when the speech it watches first has audio and when that audio starts playing (`FirstAudio::Synthesized` and `FirstAudio::Playable`), so a voice agent can time each turn's speech. `Feed` reports it playable when its track reads it. A sink can do the same through the new defaulted `AudioSink::play_marked`.
- `SpeakHandle::queue(text)` queues a whole line after what is already queued and returns at once, without waiting for it to be heard.

#### A model's reply, spoken as it streams, and silenced at once · 2026-12-21 11:14 · kznzuzzv

simply-voice can now speak a reply itself. Hand `Speak` the reply's text as it streams in. It cleans the text for speech, cuts it into sentences and speaks each one through a single text-to-speech session that stays open. The first sentence plays while the next is still being made. You bring the output: implement `AudioSink` over your speaker or call track, or use `Feed` if your output pulls audio a tick at a time, as a voice call's mixer does. The audio is resampled to whatever rate your output wants.

- `stop()` silences speech at once and never blocks. Nothing of what was stopped plays afterwards, including audio the provider had already sent.
- If one sentence fails, it is reported and the rest still play. If the session drops, it reopens at the next sentence.
- You can switch the voice or provider mid-session. The new voice takes over at the next pause, so nothing is cut off.
- `say()` speaks a whole text and resolves once it has been heard or stopped.
- `speaking()` reports when speech is playing, so a listener can ignore its own voice.
- Each finished utterance can be written to a WAV file, for checking speech you can't hear.
- With the `testing` feature you get `RecordingSink`, a hand-driven `ManualTts`, and `check_sink`, which checks that your own sink behaves as Speak needs.

#### One listening pipeline for push-to-talk and hands-free · 2026-12-21 10:59 · tkwtwyxr

`simply_voice::hear` turns microphone or call frames and push-to-talk presses into finished utterances, with no device code of its own. Feed it through `input_channel()` (`InputTx::offer` never blocks: a full queue drops the frame and counts it), start it with `Hear::spawn`, and read `HearEvent`s: `Listening`, `Partial`, `BargeIn`, `Transcribing`, `Utterance` (with who spoke and when), `Discarded`, `SttReopened` and `SttSwapped`.

- **Hold-to-talk or hands-free**, set by `HearConfig::policy`. Hold-to-talk opens a fresh session per hold only where the provider's profile asks for it (Kyutai), and otherwise keeps one session open.
- **Hands-free** ends a turn on the speech detector, on the provider's own end of turn, or early. Kyutai's trailing last word is kept, and Voxtral's predicted end closes the turn 250 ms sooner. Each provider's timing comes from its `hear::profile` row, so a provider update needs no host change.
- **Barge-in triggers are a setting.** The default is the push-to-talk key only. A host whose own voice can't reach its microphone can add sustained speech and real words ("mhm" doesn't count).
- **An echo gate** (`EchoGate` over any `Busy` signal) keeps the host's own speech or actions from being heard. An utterance cut off by it ends as `Interrupted`.
- **A lost session is reopened** with backoff from 1 s to 30 s. Audio heard meanwhile reaches the new session, and the turns the old one owed end with what was heard. `Hear::swap_stt` changes provider between turns, never mid-turn.

#### A model's reply, said as plain sentences · 2026-12-21 10:38 · vnytswsy

`simply_voice::speak::SpokenText` turns text written for a screen into what a voice should say, delta by delta as a model streams it. Markdown, code blocks, JSON, screen coordinates, emoji and mentions are not read out. A URL is dropped or said as its host, and a file path can be said as its file name. Each line, list item and table row becomes a sentence, and the text ends with a full stop. Optional caps limit how many sentences, or about how many characters, are spoken. Any split of a reply into deltas gives the same spoken text as the whole reply.

#### Load a voice provider by its name · 2026-12-21 10:31 · wmxrkyyo

- `simply_voice::providers::load_stt("kyutai", &env)` builds a streaming speech-to-text provider from its id and returns it with its timing profile. `load_tts` does the same for text-to-speech. The STT ids are `kyutai`, `voxtral`, `gemini`, `elevenlabs` and `whisper`; the TTS ids are `pocket-tts`, `voxtral`, `gemini` and `elevenlabs`. Each stays behind its crate feature, and `stt_ids()` and `tts_ids()` list the ones your build has.
- Keys and settings come through a lookup you pass in, for example `providers::env` for environment variables, or your own per-tenant keys. A missing key is an error that names the variable: `MISTRAL_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), or `ELEVENLABS_API_KEY`. `VOXTRAL_BASE_URL` selects a local Voxtral server, `WHISPER_MODEL` is Whisper's model file, `KYUTAI_REPO` and `KYUTAI_EOT_*` tune Kyutai, and `POCKET_TTS_VOICE` is pocket-tts's default voice.
- `providers::profile` holds the timing each STT provider was measured to need. Kyutai gets a 1000 ms flush, a 500 ms hold and a session per utterance. Realtime Voxtral closes a turn 250 ms after its early end. Gemini and the batch providers get the rows their capabilities imply.

#### Shared audio pieces, a speech-detector trait and test fakes · 2026-12-21 10:32 · lwvqylru

- `simply_voice::audio` gains what a voice pipeline needs around a provider: `Frame` and `FRAME` (20 ms of mono PCM16), `Framer` (any device's interleaved samples into frames at the STT's rate), `Resampler` (a streaming polyphase windowed-sinc filter between any two rates, with no image or alias above about 80 dB), and `rms`, `pcm16_bytes`, `pcm16_samples` and `samples_in`. `Busy` is the one signal an echo gate needs: anything that is speaking or acting for the user.
- `simply_voice::vad::SpeechDetector` is the seam for speech detection, on a clock you pass, so a pipeline is testable on explicit `Instant`s. `VoiceActivityDetector` implements it and gains `process_at`, `process_silence_at`, `with_pre_roll` and `reset`; `process` and `process_silence` work as before. `default_detector(&DetectorConfig)` builds the detector every pipeline uses, with your end silence and pre-roll.
- The new `testing` feature has fakes for code built on simply-voice: synthetic PCM (`testing::pcm`), `ScriptedStt` (ends turns with an ASR delay, eager or batch, or driven by hand; counts opens), `FakeTts` (sentences that fail or stall on cue) and `ScriptedDetector`. None opens a device, loads a model or touches the network.

## 0.4.0 · 2026-12-21

#### Builds on Rust 1.95 · 2026-12-21 07:08 · pkutvwtv

The repo now pins Rust 1.95.0 with clippy and rustfmt in `rust-toolchain.toml`, the same compiler as the other simply.audio repos. Nothing changes for you; this is what keeps a gate from passing on one machine and failing on another over lints.

#### Pocket TTS streams audio frame by frame behind StreamingTts · 2026-11-24 08:22 · pqvmvprm

- `PocketTtsProvider` now implements `StreamingTts` natively (over `SentenceStreamingTts`): sentences start as soon as they complete, each Mimi frame is emitted as float32 mono at `PocketTtsProvider::sample_rate()` as it is produced instead of waiting for the whole sentence to finish, and `StreamingTtsConfig::voice` is honoured (stock voices, custom voices from `with_voice_dir`, paths, or the default when empty).
- Cancelling a session or dropping its event receiver stops generation within one frame and frees the model mutex for the next utterance. The existing `TtsProvider` methods are unchanged.

#### Full Voxtral voice list with language and gender, and a fixed English default · 2026-11-24 08:21 · qmpllunp

- `Voice` now carries optional `language` (BCP 47 tag) and `gender` fields (with `#[serde(default)]` and `Voice::new(id, name)`).
- `VoxtralProvider::voices()` now reads every page of Mistral's cursor-paginated `/v2/audio/voices` endpoint (falling back to offset-paginated `/v1/audio/voices` for older or local servers) and populates each voice's `language` and `gender` instead of stopping at the first 10 voices.
- Voxtral TTS (`synthesize`, REST `stream`, and `VoxtralRealtimeTts::open`) now defaults to Mistral's documented US English voice (`voice_478`, Sheila) whenever no voice is given, instead of picking a random voice or the first voice on the list.

#### Multi-channel audio routing in `sv` and `voice-say` · 2026-11-25 21:14 · vlulozlo

- `sv` now accepts `--output-channels` and `--input-channels` (1-based specs: `3`, `3,4`, `3-4`, `1,3-4`, or `all`) and the matching `[audio]` config keys `output_channels` and `input_channels` (array of 1-based integers or spec string).
- `sv say` routes mono speech onto the chosen output channels and leaves all other channels silent; `sv listen` mixes only the chosen input channels instead of averaging every channel on the device. Out-of-range channel specs fail immediately before loading the speech models.
- `sv devices` displays each device's channel count, and `sv devices --pick` prompts for channels when selecting a device with more than 2 channels. `skills/voice-say/SKILL.md` documents the new flags.

#### reqwest 0.13 for the HTTP providers · 2026-11-20 19:52 · klqmsuqs

- Voxtral, Gemini and ElevenLabs now use reqwest 0.13 and still connect over native-tls, as they did before. An app that already uses reqwest 0.13 with native-tls (Lumina, through rmcp) gets no new packages in its lock, and no longer has the dependency tree that made `cargo update -p simply-voice` fail its resolve. reqwest 0.12 is still in the tree through hf-hub (kyutai, pocket-tts).

#### Gemini behind the streaming traits · 2026-11-20 19:38 · kmkkmxyq

- **Gemini live transcription** (`GeminiRealtimeStt`, `GeminiProvider::realtime_stt()`): one Live API connection to `gemini-3.5-transcribe-live` per session, with interim text as `Partial` and a final per segment as `Final`. The server hears speech start, and an `EndOfTurn` from your own detector makes it finalize at once (hybrid detection). Connections are replaced between turns before Google's 10-minute limit, and a dropped connection keeps the open turn and sends its unfinalized audio again.
- **Gemini streaming speech** (`GeminiRealtimeTts`, `GeminiProvider::realtime_tts()`): `gemini-3.8-flash-lite-tts`, one streamed request per sentence. Speech starts at the first complete sentence, before the flush, and a cancel drops the request in flight.
- **`SentenceStreamingTts`** puts any provider that speaks one text per request with streamed audio (`SentenceTts`) behind `StreamingTts`. `SentenceChunker` cuts text into sentences as it arrives. `BatchStreamingTts` now runs on the same worker and behaves as before.
- The batch Gemini paths (`generateContent`) and their models are unchanged.

#### Streaming speech in, and Voxtral's realtime transcription with turn detection · 2026-11-20 18:44 · prznsspq

- New: `StreamingStt`, a transcription session kept open while people speak. Send audio, plus `EndOfTurn` when your own voice detector hears the end. You get back speech starts, text (`Final` is appended and never revised, `Partial` replaces itself), eager ends and resumes, and exactly one `TurnEnded { reason }` per turn. `caps().ends_turns` says whether the provider ends turns itself.
- New: `VoxtralRealtimeStt` (feature `voxtral`, also `VoxtralProvider::realtime_stt()`) keeps one WebSocket to Mistral's realtime transcription open, with Mistral's turn detection.
  - By default a turn can end 300 ms into a pause (Mistral's "Aggressive" values), and the text runs 240 ms behind the audio.
  - Each turn's last words still reach it after the provider's end of turn.
  - A dropped connection reconnects without the caller doing anything, and the audio sent meanwhile is kept.
- New: `BatchStreamingStt` puts any existing STT provider behind the same trait. Audio that arrives while a turn is being transcribed is kept for the next turn, so speech during a transcription is no longer dropped.
- New: `KyutaiSttProvider` implements `StreamingStt`, its end-of-turn detection ending the turns.
- New: `VoiceActivityDetector::with_end_silence(duration)` sets how much silence ends speech; the default stays 500 ms. `process_silence()` ends speech when no audio arrives at all.
- Changed: Voxtral speech-to-text now defaults to Voxtral Mini Transcribe Realtime 3 (`voxtral-mini-transcribe-realtime-3`), for the per-utterance `transcribe` too. `VoxtralProvider::local` keeps its own model.

#### Streaming speech out, and Voxtral's realtime TTS · 2026-11-20 18:24 · snsytkrx

- New: `StreamingTts`, speech that starts while the text is still being written. Open a session with a voice and get its audio format, a sender for text deltas (`Flush` ends an utterance, `Cancel` drops everything queued or playing) and a receiver for audio, one `UtteranceDone` or `Error` per utterance, and `Cancelled`. The session stays usable after a cancel or an error.
- New: `VoxtralRealtimeTts` (feature `voxtral`, also `VoxtralProvider::realtime_tts()`) speaks over Mistral's realtime WebSocket: audio can start before the utterance is complete, a cancel takes effect at once by swapping in a spare connection opened in advance, and a failed generation reconnects without the caller noticing. Audio is float32 mono 24 kHz.
- New: `BatchStreamingTts` puts any existing TTS provider (pocket-tts, Gemini, ElevenLabs, Voxtral REST) behind the same trait, synthesizing sentence by sentence after each flush; a cancel drops the synthesis in flight.
- Changed: Voxtral TTS now defaults to Voxtral TTS 3 (`voxtral-mini-tts-3-0`), for the REST path too. It accepts the old voices as well as its own. Speech-to-text is unchanged.

#### Gemini TTS audio behind a text part; voxtral builds on its own · 2026-11-20 18:22 · luwkloyn

- Gemini TTS no longer fails when its response puts a text part before the audio: it takes the first part that carries audio.
- The `voxtral` feature now builds without the caller's tokio turning on `macros` (the library turns it on itself).

#### Barge-in stops a local pocket-tts synth · 2026-11-20 18:18 · zoztopnk

- Dropping a `PocketTtsProvider::synthesize()` future (aborting the task that awaits it) now stops the synth within one frame and frees the model, so the next reply starts at once instead of waiting for the old one to finish. Dropping a `stream()`'s audio receiver does the same, mid-synth or while it waits for text. No API change.

#### Speak and listen from the command line (`sv`) · 2026-11-07 07:58 · rurmptyr

- New: `sv`, a small command line in this repo for people and agents. `sv say "…"` speaks in the configured voice (the Aurora voice by default) and returns when playback ends. `sv listen` waits for one spoken turn and prints it as one line of text. It exits 0 when it heard something, 1 when nobody spoke within `--timeout` (30 s by default), and 2 on an error. `sv devices [--pick]` lists the audio devices, or lets you choose them and saves the choice. `--input` / `--output` take a device number or part of its name.
- `sv` replaces voice-agent's `va` for saying, listening and picking devices. Its config is `~/.config/simply-voice/config.toml`. On the first run, if only `~/.config/voice-agent/config.toml` exists, it is copied across and the old file is left in place. Sections `sv` doesn't use are ignored.
- `sv listen --events` prints the old `va listen` timing stream (`--wav`, `--ptt`, `--tail`, `--backend`).
- The `voice-say` agent skill now lives here. It gained `scripts/listen`, so an agent can ask out loud and read the answer back.
- The library is unchanged for its users. It now sits at `crates/simply-voice` in a cargo workspace, and the git dependency `simply-voice = { git = "https://github.com/poucet/simply-voice" }` still finds it by name.
