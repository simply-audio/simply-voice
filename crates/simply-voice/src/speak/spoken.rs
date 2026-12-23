//! What of a model's text is spoken: [`SpokenText`] and its rules.

use crate::provider::streaming_tts::SENTENCE_ENDS;

/// How a model's text is said: the words, as plain sentences, without what
/// a screen shows and a voice can't say. The default drops URLs, keeps paths
/// as they are, and has no cap.
///
/// [`SpokenText::stream`] gives a [`SpokenStream`] that takes the text delta
/// by delta, as a model streams it, and gives back what can be said now. [`SpokenText::clean`] does a
/// whole text at once. Any split of a text into deltas gives the same
/// spoken text as the whole.
///
/// What goes:
///
/// - markdown: emphasis and strike markers, headings, list bullets and
///   numbers, quotes, rules, a link's target (its text is kept);
/// - code: fenced blocks (`` ``` `` or `~~~`) and inline spans of more than
///   one word. A one-word span (`` `cmd+return` ``) is said without its
///   backticks, and a text that is nothing but a fenced block says the block;
/// - JSON objects (`{…}`, across lines too) and points such as `(512, 300)`
///   or `[x=100, y=900]`, with an `at` or `to` left dangling before one;
/// - URLs, or each said as its host ([`SpokenText::urls_to_host`]);
/// - emoji, `:shortcodes:`, and `<…>` mentions and custom emoji;
/// - inline TTS cues like `[pause]`, `[pause=long]`, `[laugh]`, `[sigh]`,
///   unless [`SpokenText::preserve_cues`] is set.
///
/// What changes: a file path may be said as its file name
/// ([`SpokenText::paths_to_file_names`]); a table row is read as its cells,
/// joined by commas; each line becomes a sentence; and the text ends with a
/// sentence end, a dangling `:`, `;` or `,` becoming a full stop.
///
/// A construct can arrive in pieces (a URL, a fence, `**`, a JSON object),
/// so the last, unfinished word is held until the whitespace after it
/// arrives, and a bracket that may still turn out to be a point or JSON
/// holds what follows until it closes or the text ends.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpokenText {
    /// The most sentences said; the rest of the text is not.
    pub max_sentences: Option<usize>,
    /// About the most characters said: the text is cut after the last
    /// sentence that fits, or, when that would leave less than a third of
    /// this, at a word with an ellipsis.
    pub max_chars: Option<usize>,
    /// Say a file path (`/…`, `~/…`, `./…`, `../…`) as its file name:
    /// `/Users/ann/report.pdf` as `report.pdf`.
    pub paths_to_file_names: bool,
    /// Say a URL as its host (`https://www.example.com/a?b` as
    /// `example.com`) rather than not at all.
    pub urls_to_host: bool,
    /// Preserve inline TTS cues such as `[pause]`, `[pause=long]`, `[laugh]`,
    /// or `[sigh]` intact for providers that interpret them (e.g. Voxtral 3.1).
    /// When `false` (the default), recognized cues are stripped cleanly.
    pub preserve_cues: bool,
}

impl SpokenText {
    /// A stream for one reply. Its caps count across every
    /// [`SpokenStream::finish`]; a new reply takes a new stream.
    pub fn stream(&self) -> SpokenStream {
        SpokenStream {
            clean: Cleaner::new(self),
            cap: Cap { max_sentences: self.max_sentences, max_chars: self.max_chars, ..Cap::default() },
        }
    }

    /// `text` as it is said, whole.
    pub fn clean(&self, text: &str) -> String {
        let mut stream = self.stream();
        let mut out = stream.push(text);
        out.push_str(&stream.finish());
        out
    }
}

/// One reply's text on its way to speech: see [`SpokenText`].
#[derive(Clone, Debug)]
pub struct SpokenStream {
    clean: Cleaner,
    cap: Cap,
}

impl SpokenStream {
    /// More of the text; what of it can be said now. It gives whole words
    /// only, so a sentence end at the end of what it gives has ended: what
    /// is said next starts with whitespace.
    pub fn push(&mut self, delta: &str) -> String {
        if self.cap.done {
            return String::new();
        }
        let text = self.clean.push(delta);
        self.cap.push(&text)
    }

    /// The text is complete (it ended, or a tool call follows): what is
    /// left to say. The next text starts afresh, with no space before it;
    /// the caps go on counting.
    pub fn finish(&mut self) -> String {
        let text = self.clean.finish();
        self.cap.finish(&text)
    }

    /// The caps are reached: nothing more of this reply is said.
    pub fn is_capped(&self) -> bool {
        self.cap.done
    }
}

/// Whether `said` already says all of `line`'s words, in order: a line
/// that repeats what was spoken need not be spoken again.
pub fn already_said(said: &str, line: &str) -> bool {
    let line = words(line);
    !line.is_empty() && format!(" {} ", words(said)).contains(&format!(" {line} "))
}

/// `text`'s words, lowercased, for telling whether two texts say the same.
fn words(text: &str) -> String {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect::<Vec<_>>().join(" ")
}

/// Held until something follows: at the text's end they become a full stop.
const SOFT: [char; 3] = [',', ';', ':'];
/// Said after a sentence's end without ending it again.
const CLOSERS: [char; 7] = [')', ']', '"', '\'', '’', '”', '»'];

/// Where in the text's code the text is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Code {
    None,
    /// Inside a fence of this character (`` ` `` or `~`), until the next one.
    Fence(char),
    /// Inside an inline span opened by this many backticks.
    Inline(usize),
}

/// What goes between the last character said and the next one; the later
/// kind wins when two meet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Gap {
    None,
    Space,
    /// Between a table row's cells.
    Cell,
    /// Between lines.
    Break,
}

/// A span being dropped: JSON, a point, until its bracket closes.
#[derive(Clone, Copy, Debug)]
struct Skip {
    open: char,
    close: char,
    depth: usize,
}

/// The text's cleanup, before the caps.
#[derive(Clone, Debug)]
struct Cleaner {
    paths: bool,
    hosts: bool,
    preserve_cues: bool,
    /// Text not yet processed: the unfinished word, or a span still open.
    raw: String,
    code: Code,
    skip: Option<Skip>,
    /// The next word starts a line.
    line_start: bool,
    /// The line is a table row, and something of it was said.
    table_row: bool,
    row_said: bool,
    gap: Gap,
    /// Something was said since the start or the last finish.
    started: bool,
    /// The last character said, closers aside.
    last: char,
    /// A `,`, `;` or `:` said but not yet written.
    pending: Option<char>,
    /// Fenced code, kept while nothing else was said, for a text that is
    /// only code.
    fenced: String,
}

impl Cleaner {
    fn new(opts: &SpokenText) -> Self {
        Self {
            paths: opts.paths_to_file_names,
            hosts: opts.urls_to_host,
            preserve_cues: opts.preserve_cues,
            raw: String::new(),
            code: Code::None,
            skip: None,
            line_start: true,
            table_row: false,
            row_said: false,
            gap: Gap::None,
            started: false,
            last: ' ',
            pending: None,
            fenced: String::new(),
        }
    }

    fn push(&mut self, delta: &str) -> String {
        self.raw.push_str(delta);
        let ready = ready_len(&self.raw);
        let mut out = String::new();
        if ready > 0 {
            let rest = self.raw.split_off(ready);
            let done = std::mem::replace(&mut self.raw, rest);
            self.process(&done, &mut out);
        }
        out
    }

    fn finish(&mut self) -> String {
        let done = std::mem::take(&mut self.raw);
        let mut out = String::new();
        self.process(&done, &mut out);
        if !self.started && !self.fenced.is_empty() {
            // Nothing but code: say the code rather than nothing.
            let code = std::mem::take(&mut self.fenced);
            *self = self.fresh();
            self.process(&code, &mut out);
        }
        if self.started && (self.pending.take().is_some() || !SENTENCE_ENDS.contains(&self.last)) {
            out.push('.');
        }
        *self = self.fresh();
        out
    }

    /// The state a text starts in, with the same options.
    fn fresh(&self) -> Self {
        Self::new(&SpokenText {
            paths_to_file_names: self.paths,
            urls_to_host: self.hosts,
            preserve_cues: self.preserve_cues,
            ..SpokenText::default()
        })
    }

    fn process(&mut self, text: &str, out: &mut String) {
        let mut rest = text;
        while !rest.is_empty() {
            let ws = rest.find(|c: char| !c.is_whitespace()).unwrap_or(rest.len());
            if ws > 0 {
                if rest[..ws].contains('\n') {
                    self.line_start = true;
                    self.gap = Gap::Break;
                } else {
                    self.gap = self.gap.max(Gap::Space);
                }
                rest = &rest[ws..];
                continue;
            }
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            let (w, after) = rest.split_at(end);
            self.word(w, after, out);
            rest = after;
        }
    }

    /// One whitespace-delimited word; `after` is the text after it that is
    /// already here.
    fn word(&mut self, w: &str, after: &str, out: &mut String) {
        let line_start = std::mem::replace(&mut self.line_start, false);
        if line_start {
            self.table_row = false;
            self.row_said = false;
        }
        if self.skip.is_none() {
            match self.code {
                Code::Fence(mark) => return self.fenced_word(w, after, mark, line_start, out),
                Code::None => {
                    if line_start {
                        if w.starts_with('|') {
                            self.table_row = true;
                        } else if is_line_marker(w) {
                            // A quote can open a list item or heading: `> - item`.
                            self.line_start = true;
                            return;
                        }
                    }
                    if self.table_row && w.chars().all(|c| matches!(c, '|' | '-' | ':')) {
                        // A cell border, or a separator row.
                        if w.contains('|') {
                            self.cell();
                        }
                        return;
                    }
                    if let Some(mark) = fence_open(w) {
                        self.code = Code::Fence(mark);
                        return;
                    }
                    if matches!(w, "at" | "to") {
                        let next = after.trim_start();
                        let between = &after[..after.len() - next.len()];
                        if !between.contains('\n') && dropped_span(&next.chars().collect::<Vec<_>>()).is_some() {
                            return;
                        }
                    }
                    if let Some(word) = self.url_or_path(w, out) {
                        if let Some(word) = word {
                            self.chars(&word.chars().collect::<Vec<_>>(), after, out);
                        }
                        return;
                    }
                }
                Code::Inline(_) => {}
            }
        }
        self.chars(&w.chars().collect::<Vec<_>>(), after, out);
    }

    /// A word inside a fence: kept for a text that is only code, until the
    /// fence closes.
    fn fenced_word(&mut self, w: &str, after: &str, mark: char, line_start: bool, out: &mut String) {
        let fence: String = [mark; 3].iter().collect();
        match w.find(&fence) {
            Some(at) => {
                self.keep_code(&w[..at], line_start);
                self.code = Code::None;
                let rest = w[at..].trim_start_matches(mark);
                if !rest.is_empty() {
                    self.word(rest, after, out);
                }
            }
            None => self.keep_code(w, line_start),
        }
    }

    fn keep_code(&mut self, text: &str, line_start: bool) {
        if self.started || text.is_empty() {
            return;
        }
        if !self.fenced.is_empty() {
            self.fenced.push(if line_start { '\n' } else { ' ' });
        }
        self.fenced.push_str(text);
    }

    /// A URL is said (as its host, or not at all) here: `Some(None)`. A
    /// path to say as its file name: `Some(Some(word))`. Anything else:
    /// `None`.
    fn url_or_path(&mut self, w: &str, out: &mut String) -> Option<Option<String>> {
        let lead = w.len() - w.trim_start_matches(['(', '"', '\'', '<', '*', '_', '`']).len();
        let end = w.trim_end_matches(['.', ',', ';', ':', '!', '?', ')', '"', '\'', '>', '*', '_', '`']).len();
        if end <= lead {
            return None;
        }
        let (head, core, tail) = (&w[..lead], &w[lead..end], &w[end..]);
        if is_url(core) {
            if self.hosts {
                for c in host(core).chars() {
                    self.say(c, out);
                }
            }
            // Keep the sentence's end: "see https://x.com."
            if let Some(p) = tail.chars().last().filter(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':')) {
                self.say(p, out);
            }
            return Some(None);
        }
        if self.paths && ["/", "~/", "./", "../"].iter().any(|p| core.starts_with(p)) {
            let name = core.rsplit('/').find(|part| !part.is_empty()).unwrap_or("");
            return Some((!name.is_empty()).then(|| format!("{head}{name}{tail}")));
        }
        None
    }

    /// A word's characters, markup dropped.
    fn chars(&mut self, chars: &[char], after: &str, out: &mut String) {
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if let Some(skip) = &mut self.skip {
                if c == skip.open {
                    skip.depth += 1;
                } else if c == skip.close {
                    skip.depth -= 1;
                    if skip.depth == 0 {
                        self.skip = None;
                    }
                }
                i += 1;
                continue;
            }
            if c == '`' {
                let n = chars[i..].iter().take_while(|&&c| c == '`').count();
                match self.code {
                    Code::Inline(m) if m == n => self.code = Code::None,
                    Code::None if n >= 3 => {
                        self.code = Code::Fence('`');
                        return;
                    }
                    Code::None => match closing_run(&chars[i + n..], n) {
                        // A one-word span: a name, a key, a file. Said as it is.
                        Some(len) => {
                            for &c in &chars[i + n..i + n + len] {
                                self.say(c, out);
                            }
                            i += len + n;
                        }
                        None => self.code = Code::Inline(n),
                    },
                    _ => {}
                }
                i += n;
                continue;
            }
            if self.code != Code::None {
                i += 1;
                continue;
            }
            if matches!(c, '{' | '(' | '[') {
                let ahead: Vec<char> = chars[i..].iter().copied().chain(after.chars()).collect();
                if dropped_span(&ahead).is_some() {
                    self.skip = Some(Skip { open: c, close: closer(c), depth: 1 });
                    i += 1;
                    continue;
                }
            }
            if c == '[' {
                if let Some(len) = cue_len(&chars[i..]) {
                    if self.preserve_cues {
                        for &ch in &chars[i..i + len] {
                            self.say(ch, out);
                        }
                    }
                    i += len;
                    continue;
                }
            }
            match c {
                // A link's target: `[text](url)`.
                ']' if chars.get(i + 1) == Some(&'(') => {
                    let mut depth = 0;
                    i += 1;
                    while i < chars.len() {
                        match chars[i] {
                            '(' => depth += 1,
                            ')' => {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            _ => {}
                        }
                        i += 1;
                    }
                }
                // Mentions, custom emoji, autolinks: `<@123>`, `<:wave:1>`, `<https://…>`.
                '<' if chars[i..].contains(&'>') => {
                    while chars[i] != '>' {
                        i += 1;
                    }
                }
                ':' if shortcode_len(&chars[i..]).is_some() => {
                    i += shortcode_len(&chars[i..]).unwrap_or(1) - 1;
                }
                '|' => {
                    if self.table_row {
                        self.cell();
                    }
                }
                '[' | ']' | '{' | '}' | '*' | '\\' => {}
                '~' if chars.get(i + 1) != Some(&'/') => {}
                '_' if !(i > 0 && chars[i - 1].is_alphanumeric() && chars.get(i + 1).is_some_and(|c| c.is_alphanumeric())) => {}
                c if is_emoji(c) => {}
                c => self.say(c, out),
            }
            i += 1;
        }
    }

    /// A table cell ends: the next one is said after a comma.
    fn cell(&mut self) {
        if self.row_said {
            self.gap = self.gap.max(Gap::Cell);
        }
    }

    /// Say one character, after the gap before it.
    fn say(&mut self, c: char, out: &mut String) {
        if self.started && self.gap == Gap::Space && matches!(c, '.' | ',' | '!' | '?' | ';' | ':') {
            // Punctuation left behind by a dropped word stays on the last
            // one said, and one stop is enough.
            self.gap = Gap::None;
            if self.pending.is_some() {
                if SENTENCE_ENDS.contains(&c) {
                    self.pending = None;
                    self.put(c, out);
                }
            } else if !SENTENCE_ENDS.contains(&self.last) {
                self.put(c, out);
            }
            return;
        }
        if let Some(p) = self.pending.take() {
            out.push(p);
        }
        if self.started {
            let punctuated = SENTENCE_ENDS.contains(&self.last) || SOFT.contains(&self.last);
            match self.gap {
                Gap::None => {}
                Gap::Space => out.push(' '),
                Gap::Cell => out.push_str(if punctuated { " " } else { ", " }),
                Gap::Break => out.push_str(if punctuated { " " } else { ". " }),
            }
        }
        self.gap = Gap::None;
        self.put(c, out);
    }

    fn put(&mut self, c: char, out: &mut String) {
        self.started = true;
        if self.table_row {
            self.row_said = true;
        }
        if !CLOSERS.contains(&c) {
            self.last = c;
        }
        if SOFT.contains(&c) {
            self.pending = Some(c);
        } else {
            out.push(c);
        }
    }
}

/// How much of `raw` can be processed now: up to its last whitespace, but
/// not a span that may still be dropped, nor an `at` or `to` that such a
/// span may follow.
fn ready_len(raw: &str) -> usize {
    let Some((i, c)) = raw.char_indices().rev().find(|(_, c)| c.is_whitespace()) else { return 0 };
    let mut cut = i + c.len_utf8();
    if let Some(open) = open_span(&raw[..cut]) {
        cut = word_start(raw, open);
    }
    let next = &raw[cut..];
    if next.is_empty() || next.starts_with(['{', '(', '[']) {
        let head = raw[..cut].trim_end();
        let start = word_start(head, head.len());
        if matches!(&head[start..], "at" | "to") {
            cut = start;
        }
    }
    cut
}

/// The byte index just after the last whitespace before `at`, or 0.
fn word_start(s: &str, at: usize) -> usize {
    s[..at].char_indices().rev().find(|(_, c)| c.is_whitespace()).map_or(0, |(i, c)| i + c.len_utf8())
}

/// The first bracket in `text` that may still open a dropped span: a `{`
/// not yet closed, or a `(` or `[` holding only what a point holds so far.
fn open_span(text: &str) -> Option<usize> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut braces = Vec::new();
    let mut first = None;
    for (k, &(at, c)) in chars.iter().enumerate() {
        match c {
            '{' => braces.push(at),
            '}' => {
                braces.pop();
            }
            '(' | '[' if first.is_none() => {
                let close = closer(c);
                let unresolved = chars[k + 1..].iter().find(|&&(_, d)| d == close || !is_point_char(d)).is_none();
                if unresolved {
                    first = Some(at);
                }
            }
            _ => {}
        }
    }
    match (braces.first(), first) {
        (Some(&a), Some(b)) => Some(a.min(b)),
        (a, b) => a.copied().or(b),
    }
}

/// The index of the bracket closing the span `chars` starts with, when the
/// span is dropped: any `{…}` (JSON), and a `(…)` or `[…]` that is a point.
fn dropped_span(chars: &[char]) -> Option<usize> {
    let open = *chars.first()?;
    if !matches!(open, '{' | '(' | '[') {
        return None;
    }
    let close = closer(open);
    let mut depth = 0usize;
    let end = chars.iter().position(|&c| {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
        }
        depth == 0
    })?;
    (open == '{' || is_point(&chars[1..end])).then_some(end)
}

fn closer(open: char) -> char {
    match open {
        '{' => '}',
        '(' => ')',
        _ => ']',
    }
}

/// `512, 300` or `x=100, y=900`.
fn is_point(inner: &[char]) -> bool {
    inner.contains(&',') && inner.iter().any(char::is_ascii_digit) && inner.iter().all(|&c| is_point_char(c))
}

fn is_point_char(c: char) -> bool {
    c.is_ascii_digit() || " ,.-xy=:".contains(c)
}

/// The length of what precedes a run of exactly `n` backticks in `chars`,
/// when there is one.
fn closing_run(chars: &[char], n: usize) -> Option<usize> {
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '`' {
            let run = chars[i..].iter().take_while(|&&c| c == '`').count();
            if run == n {
                return Some(i);
            }
            i += run;
        } else {
            i += 1;
        }
    }
    None
}

fn fence_open(w: &str) -> Option<char> {
    ['`', '~'].into_iter().find(|&m| w.starts_with(&[m; 3].iter().collect::<String>()))
}

/// A word that only marks up the line it starts: a heading, bullet, list
/// number, quote or rule.
fn is_line_marker(w: &str) -> bool {
    let number = w.strip_suffix(['.', ')']).is_some_and(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()));
    number
        || matches!(w, "-" | "*" | "+" | "•" | ">")
        || (w.len() <= 6 && w.chars().all(|c| c == '#'))
        || (w.len() >= 3 && (w.chars().all(|c| c == '-') || w.chars().all(|c| c == '*') || w.chars().all(|c| c == '_')))
}

fn is_url(core: &str) -> bool {
    if core.contains("](") {
        return false; // a markdown link, whose text is kept
    }
    core.starts_with("http://") || core.starts_with("https://") || core.starts_with("www.") || core.contains("://")
}

/// A URL's host, without `www.`; empty when it has none (`file:///…`).
fn host(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let host = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    host.strip_prefix("www.").unwrap_or(host)
}

/// The length of a `:shortcode:` emoji at the start of `chars`.
fn shortcode_len(chars: &[char]) -> Option<usize> {
    let end = chars.iter().skip(1).position(|&c| c == ':')? + 1;
    let name = &chars[1..end];
    let ok = !name.is_empty()
        && name.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '+' | '-'))
        && name.iter().any(|c| c.is_ascii_lowercase());
    ok.then_some(end + 1)
}

/// The length of an inline TTS cue (`[tag]` or `[tag=value]`) at the start of
/// `chars`. Not matched when followed by `(` (a markdown link `[text](url)`).
fn cue_len(chars: &[char]) -> Option<usize> {
    if chars.first() != Some(&'[') {
        return None;
    }
    let end = chars.iter().skip(1).position(|&c| c == ']')? + 1;
    if chars.get(end + 1) == Some(&'(') {
        return None;
    }
    let inner = &chars[1..end];
    if inner.is_empty() {
        return None;
    }
    let (tag, val) = match inner.iter().position(|&c| c == '=') {
        Some(eq) => (&inner[..eq], Some(&inner[eq + 1..])),
        None => (inner, None),
    };
    let is_cue_char = |c: &char| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-' | '.');
    let tag_ok = !tag.is_empty() && tag.iter().all(is_cue_char) && tag.iter().any(|c| c.is_ascii_lowercase());
    let val_ok = val.is_none_or(|v| !v.is_empty() && v.iter().all(is_cue_char));
    (tag_ok && val_ok).then_some(end + 1)
}

/// Pictographs, symbols and the joiners and selectors that build emoji.
fn is_emoji(c: char) -> bool {
    matches!(c as u32,
        0x1F000..=0x1FAFF   // emoji, flags, skin tones
        | 0x2190..=0x21FF   // arrows
        | 0x2300..=0x23FF   // technical: ⌛ ⏱
        | 0x2500..=0x27BF   // boxes, shapes, dingbats: ☀ ✅ ✨
        | 0x2900..=0x297F
        | 0x2B00..=0x2BFF   // ⭐ ⬆
        | 0x3030 | 0x303D | 0x3297 | 0x3299
        | 0x200D | 0x20E3   // joiner, keycap
        | 0xFE00..=0xFE0F   // variation selectors
        | 0xE0020..=0xE007F // tags
    )
}

/// The caps, over the cleaned text.
#[derive(Clone, Debug, Default)]
struct Cap {
    max_sentences: Option<usize>,
    max_chars: Option<usize>,
    sentences: usize,
    /// Characters said.
    chars: usize,
    /// The sentence in progress, held while it may not fit.
    held: String,
    held_chars: usize,
    /// The last character ended a sentence if whitespace follows.
    after_end: bool,
    done: bool,
}

impl Cap {
    fn push(&mut self, text: &str) -> String {
        let mut out = String::new();
        if self.max_sentences == Some(0) || self.max_chars == Some(0) {
            self.done = true;
        }
        for c in text.chars() {
            if self.done {
                break;
            }
            self.take(c, &mut out);
        }
        // The cleaner gives whole words only: a sentence end it gives last
        // is followed by whitespace, or by nothing said.
        if std::mem::take(&mut self.after_end) && !self.done {
            self.end_sentence(&mut out);
        }
        out
    }

    fn finish(&mut self, text: &str) -> String {
        let mut out = self.push(text);
        if !self.done && !self.held.is_empty() {
            self.end_sentence(&mut out);
        }
        out
    }

    fn take(&mut self, c: char, out: &mut String) {
        if std::mem::take(&mut self.after_end) && c.is_whitespace() {
            self.end_sentence(out);
            if self.done {
                return;
            }
        }
        self.held.push(c);
        self.held_chars += 1;
        if SENTENCE_ENDS.contains(&c) {
            self.after_end = true;
        }
        match self.max_chars {
            None => self.release(out),
            Some(max) if self.chars + self.held_chars > max => self.overflow(max, out),
            Some(_) => {}
        }
    }

    fn release(&mut self, out: &mut String) {
        out.push_str(&self.held);
        self.chars += self.held_chars;
        self.held.clear();
        self.held_chars = 0;
    }

    fn end_sentence(&mut self, out: &mut String) {
        self.release(out);
        self.sentences += 1;
        if self.max_sentences.is_some_and(|n| self.sentences >= n) {
            self.done = true;
        }
    }

    /// The sentence in progress doesn't fit: stop after the last one said,
    /// or, when that is early, cut this one at a word.
    fn overflow(&mut self, max: usize, out: &mut String) {
        self.done = true;
        let held = std::mem::take(&mut self.held);
        if self.chars > 0 && self.chars >= max / 3 {
            return;
        }
        let head: String = held.chars().take(max - self.chars).collect();
        let cut = head.char_indices().rev().find(|(_, c)| c.is_whitespace()).map_or(head.len(), |(i, _)| i);
        let piece = head[..cut].trim_end().trim_end_matches(SOFT);
        if !piece.trim().is_empty() {
            out.push_str(piece);
            out.push('…');
        }
    }
}

#[cfg(test)]
mod tests;
