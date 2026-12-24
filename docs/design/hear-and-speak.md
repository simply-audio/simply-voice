# Hear and Speak: the listening and speaking pipelines

simply-voice's providers (`StreamingStt`, `StreamingTts`) stream text and
audio. On top of them the library has two pipelines every voice host needs,
written once so hosts don't each rebuild them:

- **Hear** (`simply_voice::hear`): audio frames and push-to-talk presses in,
  utterances and barge-in out.
- **Speak** (`simply_voice::speak`): a model's streaming text in, stoppable
  speech out.

Both are voice only. They open no audio device (the host feeds frames and
provides the output) and know nothing of agents: what an utterance means, and
what a barge-in should stop, is the host's call. Around them sit the pieces
they share: provider loading by id (`providers::load`), the per-provider
timing table (`providers::profile`), spoken-text cleanup (`SpokenText`), and
audio helpers (`audio`: `Frame`, `Framer`, `Resampler`, `Busy`; `vad`:
`SpeechDetector`).

```mermaid
flowchart LR
    Dev["host: mic frames, key presses"] --> In["input_channel"] --> Hear
    Hear -->|"Utterance, BargeIn, …"| Host
    Host -->|"text deltas, say"| Speak
    Speak -->|samples| Sink["host's AudioSink"]
    Speak -.->|"speaking()"| Gate["EchoGate"] -.-> Hear
```

## Hear

A host feeds one input channel (`input_channel()`, 256 inputs) with
`HearInput`s in the order they happened: `Audio { frame, speakers }`, a 20 ms
frame of mono PCM16 at the STT provider's rate with who was loud in it, and
`Press` / `Release` of the push-to-talk key. `InputTx::offer` never blocks, so
an audio device callback can call it; a full queue drops the input and counts
it. `Hear::spawn(config, stt, profile, gate, input)` runs one task over that
channel and the provider, and sends `HearEvent`s on an unbounded channel.

**Hearing never stops.** The task only moves audio and events between
channels and never waits on whoever reads its events. Transcription runs
inside the provider's session, beside the intake, so speech heard while one
turn is being transcribed is kept for the next.

### Turn policies

`Policy` says who decides when an utterance starts and ends.

- **Hold-to-talk** (the default): a press starts listening and the release
  ends it. Frames go to the provider while the key is held, with 300 ms of
  audio from just before the press. The release sends the provider's flush
  silence and an end of turn, and the whole hold is one `Utterance`. When a
  kept turn-ending provider supports on-demand flush (`SttCaps::on_demand_flush`,
  e.g. Voxtral 3.1), the release also sends `SttInput::Flush` and finishes as
  soon as `SttEvent::Flushed` arrives instead of waiting for silence or
  `TurnEnded`. A hold under 250 ms is `Discard::ShortTap`. Where the profile
  says so, every hold gets a fresh session that the release closes and drains
  (within 10 s); other providers keep one session open.
- **Hands-free**: one session hears everything.
  - A provider that **ends turns itself** gets every audible frame, plus
    silence while a turn may be open and for the profile's `silence_tail`
    after the last audible frame, because it measures silence in what it
    hears. Its turn ends at the provider's end of turn, held `hold` longer for
    a provider whose last word trails it; or, where the profile has an
    `early_grace`, at Hear's own call: the speech detector heard the speech
    end, the provider predicted it (`EagerEnd`), and either:
    - for a provider with `SttCaps::on_demand_flush` (Voxtral 3.1), Hear
      immediately sends `SttInput::Flush` once both `SpeechEnd` and `EagerEnd`
      are present, and closes the turn as soon as `SttEvent::Flushed` arrives
      (collecting all trailing `Final`s with zero dropped words; `Resumed` or
      new speech cancels the flush, and `early_grace` remains the fallback
      timeout if `Flushed` does not arrive); or
    - otherwise, `early_grace` has passed since the later of the two. Words
      the provider still sends for that turn are dropped.
  - For a provider that **doesn't end turns** (a batch one), the speech
    detector cuts each utterance: its audio, pre-roll included, goes with an
    end of turn, and the answers come back in order.
  - Should the frames stop altogether, a timer counts the time as silence
    after 100 ms.

### One utterance's timing

`Hear::set_next_utterance_timing(UtteranceTiming { end_silence, hold })`
gives the next utterance (the one in progress, if one is) its own timing,
for a question whose answer may be long and paused; a `None` field keeps
the configured value. `end_silence` replaces the speech detector's end
silence (`SpeechDetector::set_end_silence`), which cuts a batch provider's
utterance (Whisper) and ends the speech Hear closes a turn on; `hold`
replaces the profile's hold after a provider's own end of turn (Kyutai,
Gemini). Unlike the profile's hold, which runs out whatever follows (it
only waits for a trailing word), this one restarts: a provider
`SpeechStarted` during it clears it, the utterance goes on, and the next
end of turn is held again, so a speaker may pause more than once and the
utterance ends once a hold runs out. The timing is used up once that utterance's speech is over (the
detector cut it, or its turn ended), whatever its words turn out to be;
an utterance the echo gate interrupts leaves it set. Then the configured
values apply again. `clear_next_utterance_timing` forgets one not yet used,
and a later set replaces it. The same session hears it, so nothing is
reopened, and it is carried across a provider swap. A setting reaches the
task ahead of anything heard after it. In hold-to-talk the release ends
the utterance, so the next hold uses it up unchanged.

Every `Listening` is closed by exactly one `Utterance` or `Discarded`
(`ShortTap`, `NoAudio`, `Empty`, `Interrupted`, `Failed`). The other events
are `Partial` (the utterance so far), `BargeIn`, `Transcribing`,
`SttReopened` and `SttSwapped`.

### Barge-in

`BargeIn` says someone is talking to the host now, so it can stop its own
speech. It fires at most once per turn, on the `BargeInTrigger`s the host
chose: `Press` (the default), `SustainedSpeech(d)` (the detector heard one
speech go on that long; it costs no network, so it usually comes first), or
`Words` (the turn's first real word: a filler such as "mhm" is not one).

### The echo gate

With `EchoPolicy::WhileBusy` (the default), the `EchoGate` closes while any of
its `Busy` sources holds: the host's speech playing (Speak's `speaking()`),
an agent acting on the screen, anything the host adds. While it is closed in
hands-free mode the provider hears zeros, so its clock keeps running; no
events go out; and an utterance in progress becomes `Discard::Interrupted`.
Hold-to-talk is never gated, except that audio from before a press is not sent
while the gate is closed. A host with echo cancellation of its own uses
`EchoPolicy::None`.

### The provider's session

`HearConfig::languages` (1 to pin a language, 2–5 for candidate language
forcing) and `HearConfig::context_bias` (terms/names to help spelling) are
forwarded into `StreamingSttConfig` on every open, reopen, and provider swap.

A session that closes ends the turns it owed with what was heard, and is
opened again after 1 s at first, doubling up to 30 s between failed attempts.
Up to 10 s of audio meant for it meanwhile is kept and sent to the new session
first. A hold whose session closed is `Discard::Failed`. `Hear::swap_stt`
hands Hear another provider, with its own profile: its session opens beside
the current one and takes over once no turn is open or owed, so a turn is
never split across two providers. `Hear::stats()` counts dropped inputs,
frames sent, backlog dropped, utterances in flight and reopens.

## Speak

`Speak::open(tts, voice, sink, SpeakOptions)` opens one `StreamingTts`
session in `voice` (merged with `SpeakOptions::tts`: `language`,
`voice_locale`, `expressiveness`, `phoneme_hints`, `ref_audio`) and keeps it
for every utterance. A `SpeakHandle` (cheap to clone) says things:

| Method | What it does |
| -- | -- |
| `text(delta)` | More of a reply, cleaned; each sentence goes to the TTS as soon as the whitespace after its end arrives. |
| `flush()` | Speak the rest now (a tool call follows, or the text paused). The reply goes on, and its caps keep counting. |
| `end_reply()` | The reply is complete; the next `text` starts a new one. |
| `say(text)` | Speak a whole line after what is queued, cleaned like a reply but without its caps; resolves once heard or stopped, with how it went (`Spoken`). |
| `saying(text)` | `say` with a stop of its own: queues now and returns a `Saying`; `finished()` waits as `say` does, `stop()` (or a `SayStop` from `stopper()`, cheap to clone) stops this text alone. |
| `queue(text)` | `say`'s ordering without waiting. |
| `stop()` | Silence now: clear the sink, cancel the synthesis in flight, drop everything queued, end every waiting `say`. Never blocks; idempotent. |
| `epoch()` | Bumped by every `stop`, never by a `SayStop`: a change tells a speaker it was cut off. |
| `speaking()` | A `Busy` from the first audio queued until the sink is idle: what an echo gate must not hear. |
| `on_first_audio(f)` | Called once when the first watched speech is synthesized, and once when it starts playing: for timing a turn. |

- **Stop is immediate.** Under the lock the pump holds while it queues a
  chunk, `stop` bumps the epoch, forgets every utterance and clears the sink,
  so nothing of what was stopped reaches the sink after `stop()` returns. It
  then cancels the TTS session's work and drops whatever arrives before the
  provider confirms; the session stays open.
- **A say's own stop** (`SayStop::stop`) silences that text alone and
  leaves the epoch, the reply in progress and all other speech alone; its
  `finished()` resolves stopped. When the say is what is being synthesized
  or played, the sink is cleared (earlier audio still buffered goes with
  it), the session's work is cancelled, and every sentence queued after it
  is sent again, in order; none of those had audio, so none is heard twice.
  That holds once its sentences are synthesized and their audio still
  plays, as long as its audio is the last the sink was given. When later
  speech's audio is already behind it, the sink is left alone and its audio
  may play out (the sink does not say how far it has played, so a clear
  could cut off or repeat speech already heard); its `finished()` still
  resolves stopped. When speech before it is still playing, nothing is cut off: its sentences
  not yet sent are forgotten, and those the session already has are
  answered as usual and never played. Never blocks; idempotent; a no-op
  once the say is over. A host asking a question aloud stops only the
  question on a barge-in, so the reply that asked it still reads an
  unmoved epoch and goes on.
- **The session** is reopened at the next sentence if it closes (the
  utterances it owed are reported failed), preserving its `StreamingTtsConfig`.
  `Speak::rebind` opens one with another provider or voice (keeping the other
  config fields), and `Speak::rebind_config` replaces the full
  `StreamingTtsConfig`; both take over once the current one is quiet, never
  mid-utterance.
- **Audio out.** The audio is resampled to the sink's rate and queued on the
  host's `AudioSink` (`rate`, `play`, `clear`, `is_idle`, and two defaulted
  methods for hosts that need them: `more_coming`, `play_marked`). Every
  method may be called under Speak's lock, so none may block. `Feed` is a
  ready sink for a host that pulls audio a tick at a time (a call's mixer):
  speech starts a track, a `FeedReader` padded with silence while more is
  coming, ending when nothing more is coming. With
  `SpeakOptions::last_utterance_wav`, each finished utterance is also written
  as a WAV, for inspecting speech that measures fine but is not heard.

## Spoken text

A model writes for a screen; a voice can't say markdown. `SpokenText` turns
the text into plain sentences, delta by delta as the model streams it
(`stream()` gives a `SpokenStream`, one per reply), or a whole text at once
(`clean`). Any split of a text into deltas gives the same spoken text as the
whole.

- **Dropped**: markdown markers (emphasis, headings, bullets, quotes, rules,
  a link's target; its text is kept), fenced code and inline code spans of
  more than one word (a one-word span is said without its backticks), JSON
  objects, coordinate points such as `(512, 300)`, URLs, emoji,
  `:shortcodes:`, `<…>` mentions, and inline TTS cues like `[pause]`,
  `[pause=long]`, `[laugh]`, `[sigh]` (unless `preserve_cues` is set).
- **Changed**: a table row is read as its cells joined by commas; each line
  becomes a sentence; the text ends with a sentence end.
- **Options**: `urls_to_host` (say a URL as its host instead of dropping it),
  `paths_to_file_names` (say `/Users/ann/report.pdf` as `report.pdf`),
  `preserve_cues` (keep inline TTS cues intact for providers that interpret
  them, such as Voxtral 3.1), and the caps `max_sentences` and `max_chars`
  (cut after the last sentence that fits, or at a word with an ellipsis). The
  default drops URLs, strips cues, keeps paths and has no cap.
- A construct can arrive in pieces, so the last unfinished word is held until
  the whitespace after it arrives, and a bracket that may turn out to be a
  point or JSON holds what follows until it closes.

## Provider loading

`providers::load_stt(id, keys)` returns the provider with its `SttProfile`;
`load_tts(id, keys)` returns the provider, whose voice is chosen per session.
`keys` is a lookup for named values (`Keys`, a `&dyn Fn(&str) ->
Option<String>`): `providers::env` reads the process environment; a server
can pass its own.

| Provider | STT | TTS | Feature | Values read through `keys` |
| -- | -- | -- | -- | -- |
| `kyutai` | yes | | `kyutai` | `KYUTAI_REPO`, `KYUTAI_EOT_HORIZON`, `KYUTAI_EOT_THRESHOLD`, `KYUTAI_EOT_CONSECUTIVE`, all optional |
| `whisper` | yes | | `whisper` | `WHISPER_MODEL` |
| `voxtral` | yes | yes | `voxtral` | `VOXTRAL_BASE_URL` (a local server), else `MISTRAL_API_KEY` |
| `gemini` | yes | yes | `gemini` | `GEMINI_API_KEY`, else `GOOGLE_API_KEY` |
| `elevenlabs` | yes | yes | `elevenlabs` | `ELEVENLABS_API_KEY` |
| `pocket-tts` | | yes | `pocket-tts` | `POCKET_TTS_VOICE`, optional |

Each provider is behind its crate feature: `stt_ids()` and `tts_ids()` list
the ones this build has, and an id the build left out is an error naming the
feature that adds it. The local models (`kyutai`, `pocket-tts`, `whisper`)
load their weights inside `load_*`, downloading them on first use, so call
those from a blocking thread. The hosted ones only build a client; nothing
touches the network until a session opens. A batch provider is wrapped as a
streaming one (`BatchStreamingStt`).

## The profile table

`SttCaps` says what a provider can do; `SttProfile` is the timing Hear needs
that the caps don't say, measured against each provider. `profile(id, caps)`
is the one table: a row per provider whose timing differs from what its caps
imply, and every other provider gets the row its caps choose. A change to a
provider changes its module and at most its row, so no caller changes.

| Row | Who gets it | Session per hold | Flush after release | Hold after its end of turn | Early grace | Silence tail |
| -- | -- | -- | -- | -- | -- | -- |
| `KYUTAI` | `kyutai` | yes | 1000 ms | 500 ms | none | 1 s |
| `VOXTRAL` | `voxtral`, when it predicts turn ends | no | 0 | 0 | 250 ms | 1 s |
| `ENDS_TURNS` | any other provider that ends turns | no | 0 | 0 | none | 1 s |
| `BATCH` | a provider that doesn't end turns | no | 0 | 0 | none | 0 |

Kyutai's text trails its audio by its 0.5 s ASR delay, so a release pushes
the delay plus margin through it as silence, and a turn it ends is held for
the last word, which otherwise came out as a turn of its own.

## The speech detector

`vad::SpeechDetector` is the seam for "is someone speaking": PCM16 frames in,
speech start and end out, on a clock the caller passes, so a pipeline is
tested on explicit instants. `VoiceActivityDetector`, an energy-based state
machine, is the one implementation today; `default_detector(&DetectorConfig)`
picks it unless the config pins another (`end_silence` 500 ms, `pre_roll`
300 ms by default). `set_end_silence(Some(d))` changes the end silence
from now on, speech in progress included, and `None` restores the built
one; a detector with nothing to change ignores it (the trait's default).
Hear takes a detector factory
(`Hear::spawn_with_detector`), so a host can bring its own.

## Testing

Feature `testing` has the fakes Hear's and Speak's own tests use, for hosts to
reuse: synthetic PCM, a scripted STT, a fake TTS and a hand-driven one, a
scripted detector, and a recording sink with a conformance check for a host's
`AudioSink`. Every Hear and Speak test runs on them: no device, no model, no
network.
