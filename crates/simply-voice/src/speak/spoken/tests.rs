use super::*;

/// A voice chat bot's options: two sentences, about 200 characters, URLs
/// dropped, paths as written.
fn chat() -> SpokenText {
    SpokenText { max_sentences: Some(2), max_chars: Some(200), ..SpokenText::default() }
}

/// The chat bot's options without the caps: a line said whole.
fn chat_line() -> SpokenText {
    SpokenText::default()
}

/// A desktop agent's options: no sentence cap, about 300 characters, URLs
/// as their host, paths as their file name.
fn desktop() -> SpokenText {
    SpokenText {
        max_sentences: None,
        max_chars: Some(300),
        paths_to_file_names: true,
        urls_to_host: true,
        ..SpokenText::default()
    }
}

fn line(text: &str) -> String {
    chat_line().clean(text)
}

fn spoken(text: &str) -> String {
    desktop().clean(text)
}

/// `deltas` streamed, then finished.
fn stream(opts: &SpokenText, deltas: &[&str]) -> String {
    let mut s = opts.stream();
    let mut out: String = deltas.iter().map(|d| s.push(d)).collect();
    out.push_str(&s.finish());
    out
}

// Cleanup, as a chat bot says a reply.

#[test]
fn words_pass_through() {
    assert_eq!(line("Sure, it's five o'clock."), "Sure, it's five o'clock.");
    assert_eq!(stream(&chat_line(), &["Su", "re, it", "'s ", "five."]), "Sure, it's five.");
}

#[test]
fn markdown_is_not_spoken() {
    assert_eq!(line("This is **really** _quite_ ~~bad~~ good."), "This is really quite bad good.");
    let plan = "## Plan\n- one\n- two\n\n> quoted\n---\nend";
    assert_eq!(line(plan), "Plan. one. two. quoted. end.");
    assert_eq!(chat().clean(plan), "Plan. one.", "two sentences at most");
    assert_eq!(line("1. first\n2. second"), "first. second.");
    assert_eq!(line("| a | b |"), "a, b.");
    assert_eq!(line("snake_case stays"), "snake_case stays.");
}

#[test]
fn links_keep_their_text_and_urls_go() {
    assert_eq!(line("Read [the docs](https://example.com/a_(b)) first."), "Read the docs first.");
    assert_eq!(line("It's at https://example.com/x?y=1."), "It's at.");
    assert_eq!(line("See <https://example.com> or www.example.com now"), "See or now.");
}

/// A URL split across deltas is held until it is whole, so none of it is
/// spoken.
#[test]
fn a_url_split_across_deltas_is_dropped() {
    let mut s = chat_line().stream();
    assert_eq!(s.push("Look at htt"), "Look at");
    assert_eq!(s.push("ps://exa"), "");
    assert_eq!(s.push("mple.com/page and"), "");
    assert_eq!(s.push(" more"), " and");
    assert_eq!(s.finish(), " more.");
}

#[test]
fn code_is_not_spoken() {
    assert_eq!(line("Run `cargo build --release` now."), "Run now.");
    assert_eq!(line("Like this:\n```rust\nfn main() {}\n```\nDone."), "Like this: Done.");
    assert_eq!(stream(&chat_line(), &["Like this:\n`", "``", "rust\nlet x = 1;\n``", "`\nDone."]), "Like this: Done.");
    assert_eq!(stream(&chat_line(), &["Use ", "`a b", " c` here"]), "Use here.");
    assert_eq!(line("Use ``a ` b`` here"), "Use here.");
}

/// A fence the text never closes ends with the text: the next text (after
/// a tool call, say) is spoken. The colon before it waits for what follows,
/// and becomes a full stop when nothing does.
#[test]
fn an_unclosed_fence_ends_with_the_text() {
    let mut s = chat_line().stream();
    assert_eq!(s.push("Here:\n```\ncode "), "Here");
    assert_eq!(s.finish(), ".");
    assert_eq!(s.push("Back again"), "Back");
    assert_eq!(s.finish(), " again.");
}

#[test]
fn emoji_are_not_spoken() {
    assert_eq!(line("Done ✅ 🎉 nice 👍🏽 ❤️ :tada: <:wave:123> <a:dance:4>"), "Done nice.");
    assert_eq!(line("Hi <@123> and <#456>!"), "Hi and!");
    assert_eq!(line("At 10:30:45 sharp"), "At 10:30:45 sharp.");
    assert_eq!(stream(&chat_line(), &["Great :ta", "da: job"]), "Great job.");
}

#[test]
fn repeats_are_found_by_their_words() {
    assert!(already_said("Sure! It's five o'clock.", "it's five o'clock"));
    assert!(already_said("Sure, it's five.", "Sure, it's five."));
    assert!(!already_said("Sure, it's five.", "It's six."));
    assert!(!already_said("Sure, it's five.", "five o"));
    assert!(!already_said("Sure.", "  "));
}

// Cleanup, as a desktop agent says its summary.

#[test]
fn plain_sentences_pass_unchanged() {
    for s in ["I sent the email to Ann.", "Done! The file is open.", "Your snake_case name stays."] {
        assert_eq!(spoken(s), s);
    }
    assert_eq!(spoken("Mail is open"), "Mail is open.");
    assert_eq!(spoken("  \n "), "");
}

#[test]
fn emphasis_and_inline_code_lose_their_markup() {
    assert_eq!(spoken("I **sent** the _draft_ with `cmd+return`."), "I sent the draft with cmd+return.");
    assert_eq!(spoken("It is ~~gone~~ archived."), "It is gone archived.");
}

#[test]
fn headings_lists_and_quotes_become_sentences() {
    let text = "## Result\n\n- Opened Safari\n- Loaded the page\n1. Saved it\n> All good";
    assert_eq!(spoken(text), "Result. Opened Safari. Loaded the page. Saved it. All good.");
    assert_eq!(spoken("Done.\n\n---\n\nNothing else."), "Done. Nothing else.");
}

#[test]
fn a_table_is_read_row_by_row() {
    let text = "Here are the files:\n| Name | Size |\n|------|-----:|\n| a.txt | 2 KB |";
    assert_eq!(spoken(text), "Here are the files: Name, Size. a.txt, 2 KB.");
}

#[test]
fn code_blocks_are_not_read_unless_they_are_all_there_is() {
    let text = "I ran the command:\n```sh\nls -la ~/Documents\n```\nIt listed 12 files.";
    assert_eq!(spoken(text), "I ran the command: It listed 12 files.");
    assert_eq!(spoken("```\nhello world\n```"), "hello world.");
    assert_eq!(spoken("Here is the output:\n```\nok\n```"), "Here is the output.");
}

#[test]
fn links_urls_and_paths_are_said_short() {
    assert_eq!(spoken("See [the docs](https://example.com/a/b)."), "See the docs.");
    assert_eq!(spoken("I opened https://www.example.com/path?q=1."), "I opened example.com.");
    assert_eq!(spoken("Saved to /Users/chris/Documents/report.pdf, as asked."), "Saved to report.pdf, as asked.");
    assert_eq!(spoken("Wrote `~/notes/todo.md`."), "Wrote todo.md.");
    assert_eq!(spoken("Visit <https://www.example.com/a> or www.example.org today"), "Visit example.com or example.org today.");
    assert_eq!(line("Wrote ~/notes/todo.md."), "Wrote ~/notes/todo.md.", "paths as written");
}

#[test]
fn a_word_before_a_kept_bracket_stays() {
    assert_eq!(spoken("Go to (milk, eggs) now"), "Go to (milk, eggs) now.");
}

#[test]
fn coordinates_and_json_are_dropped() {
    assert_eq!(spoken("I clicked Send at (512, 300)."), "I clicked Send.");
    assert_eq!(spoken("Dragged it to [x=100, y=900] and let go."), "Dragged it and let go.");
    assert_eq!(spoken(r#"Called scroll {"x": 500, "dy": 3} twice."#), "Called scroll twice.");
    let multi_line = "Request failed with status 402:\n{\n  \"error\": {\n    \"code\": 402\n  }\n}\n";
    assert_eq!(spoken(multi_line), "Request failed with status 402.");
    assert_eq!(spoken("Two items (milk, eggs) are left."), "Two items (milk, eggs) are left.");
    let failed = r#"Something went wrong: status 500: {"error": "overloaded"}"#;
    assert_eq!(spoken(failed), "Something went wrong: status 500.");
}

#[test]
fn a_long_summary_is_cut_at_a_sentence() {
    let sentence = "I checked one more folder and found nothing new there. ";
    let text = sentence.repeat(10);
    let said = spoken(&text);
    assert!(said.chars().count() <= 300, "{said}");
    assert!(said.ends_with("there."), "{said}");
    let one_word = "word ".repeat(100);
    let said = spoken(&one_word);
    assert!(said.ends_with('…') && said.chars().count() <= 301, "{said}");
}

#[test]
fn non_ascii_text_is_cut_safely() {
    let text = "Größe überprüft, alles in Ordnung — ".repeat(20);
    let said = spoken(&text);
    assert!(said.chars().count() <= 301);
}

// The caps.

/// A long reply is spoken only up to its first sentences.
#[test]
fn a_long_reply_speaks_its_first_sentences() {
    let reply = "Three things changed. First, the bot is faster. Second, it talks less. Third, it posts more.";
    let deltas: Vec<&str> = reply.split_inclusive(' ').collect();
    assert_eq!(stream(&chat(), &deltas), "Three things changed. First, the bot is faster.");
}

/// The sentence that would pass the character limit is not spoken; when
/// that would leave too little, the sentence is cut at a word.
#[test]
fn speech_stops_at_the_character_limit() {
    let short = "Short one. ";
    let long = format!("{}end.", "word ".repeat(60));
    let opts = SpokenText { max_sentences: None, ..chat() };
    let said = opts.clean(&format!("{}{long}", short.repeat(10)));
    assert!(said.ends_with("Short one.") && said.chars().count() <= 200, "{said}");
    let said = opts.clean(&long);
    assert!(said.ends_with("word…") && said.chars().count() <= 201, "cut at a word: {said}");
}

#[test]
fn the_caps_count_across_texts_and_end_the_stream() {
    let mut s = chat().stream();
    assert_eq!(s.push("One. Tw"), "One.", "a sentence is said once the next begins");
    assert_eq!(s.finish(), " Tw.");
    assert!(s.is_capped(), "two sentences said");
    assert_eq!(s.push("Three. "), "");
    assert_eq!(s.finish(), "");
    let mut s = chat().stream();
    assert_eq!(s.push("One"), "");
    assert_eq!(s.finish(), "One.");
    assert_eq!(s.push("Two. Three."), "Two.", "the second text's first sentence is the second");
    assert!(s.is_capped());
    assert_eq!(s.finish(), "");
}

#[test]
fn zero_caps_say_nothing() {
    let none = SpokenText { max_sentences: Some(0), ..SpokenText::default() };
    assert_eq!(none.clean("Hello there."), "");
    let none = SpokenText { max_chars: Some(0), ..SpokenText::default() };
    assert_eq!(none.clean("Hello there."), "");
}

#[test]
fn inline_tts_cues_are_stripped_by_default_and_preserved_when_enabled() {
    let text = "Hello [pause] world [pause=long] [laugh] and [sigh], read [docs](https://example.com) now.";
    assert_eq!(line(text), "Hello world and, read docs now.");
    assert_eq!(line("Wait [pause=short], really?"), "Wait, really?");
    assert_eq!(line("[pause] Hello."), "Hello.");

    let keep = SpokenText { preserve_cues: true, ..SpokenText::default() };
    assert_eq!(
        keep.clean(text),
        "Hello [pause] world [pause=long] [laugh] and [sigh], read docs now."
    );
    assert_eq!(keep.clean("Hold on [pause=1.5] okay."), "Hold on [pause=1.5] okay.");
    // Streaming across delta boundaries preserves cues identically.
    assert_eq!(
        stream(&keep, &["Hello [pau", "se] [pau", "se=long] world."]),
        "Hello [pause] [pause=long] world."
    );
    assert_eq!(
        stream(&chat_line(), &["Hello [pau", "se] [pau", "se=long] world."]),
        "Hello world."
    );
}

// Any split.

const TEXTS: &[&str] = &[
    "Sure, **it's** at https://example.com/x. Bye 👋",
    "## Plan\n- one\n- two\n\n> quoted\n---\nend",
    "1. first\n2. second",
    "Read [the docs](https://example.com/a_(b)) first. It's at https://example.com/x?y=1.",
    "Like this:\n```rust\nfn main() { let x = (1, 2); }\n```\nDone. Use ``a ` b`` here, and `cmd+return`.",
    "Done ✅ 🎉 nice 👍🏽 ❤️ :tada: <:wave:123> <a:dance:4> Hi <@123> and <#456>! At 10:30:45 sharp",
    "Here are the files:\n| Name | Size |\n|------|-----:|\n| a.txt | 2 KB |",
    "I clicked Send at (512, 300). Dragged it to [x=100, y=900] and let go.",
    "Called scroll {\"x\": 500, \"dy\": 3} twice. Request failed with status 402:\n{\n  \"error\": {\n    \"code\": 402\n  }\n}\n",
    "Saved to /Users/chris/Documents/report.pdf, as asked. Wrote `~/notes/todo.md`. Two items (milk, eggs) are left.",
    "```\nhello world\n```",
    "Here is the output:\n```\nok\n```",
    "Three things changed. First, the bot is faster. Second, it talks less. Third, it posts more.",
    "I checked one more folder and found nothing new there. I checked one more folder and found nothing new there. I checked one more folder and found nothing new there. I checked one more folder and found nothing new there. I checked one more folder and found nothing new there. I checked one more folder and found nothing new there.",
    "Größe überprüft, alles in Ordnung — Größe überprüft, alles in Ordnung — Größe überprüft, alles in Ordnung — Größe überprüft, alles in Ordnung — Größe überprüft, alles in Ordnung — Größe überprüft, alles in Ordnung — ",
    "An open { brace and an open (1, 2 point at the end to",
    "Moved it to\n(1, 2) and then at {\"a\": 1}.",
    "Go to (milk, eggs) now. Visit <https://www.example.com/a> or www.example.org today",
    "| a | b |\n|---|---|\n|1|2|\n\n~~~\ntilde fence\n~~~\nafter",
];

fn split_at_chars<'a>(text: &'a str, cuts: &[usize]) -> Vec<&'a str> {
    let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
    let mut pieces = Vec::new();
    let mut from = 0;
    for &c in cuts {
        let at = bounds[c.min(bounds.len() - 1)];
        if at >= from {
            pieces.push(&text[from..at]);
            from = at;
        }
    }
    pieces.push(&text[from..]);
    pieces
}

/// The sentences Speak sends for `deltas`, ended as a reply ends.
fn sentences(opts: &SpokenText, deltas: &[&str]) -> Vec<String> {
    let (mut reply, mut chunker) = (opts.stream(), crate::provider::SentenceChunker::new());
    let mut out: Vec<String> = deltas.iter().flat_map(|d| super::super::pipeline::reply_sentences(&mut reply, &mut chunker, d)).collect();
    out.extend(chunker.push(&reply.finish()));
    out.extend(chunker.finish());
    out
}

/// Any split of a text into deltas gives Speak the same sentences as the
/// whole, though each goes as soon as it has ended.
#[test]
fn any_split_gives_the_same_sentences() {
    for opts in [chat(), chat_line(), desktop()] {
        for text in TEXTS {
            let whole = crate::provider::split_sentences(&opts.clean(text));
            assert_eq!(sentences(&opts, &[text]), whole, "{text:?} whole");
            for cut in 0..=text.chars().count() {
                assert_eq!(sentences(&opts, &split_at_chars(text, &[cut])), whole, "{text:?} cut at {cut}");
            }
            let chars: Vec<String> = text.chars().map(String::from).collect();
            let one_by_one: Vec<&str> = chars.iter().map(String::as_str).collect();
            assert_eq!(sentences(&opts, &one_by_one), whole, "{text:?} char by char");
        }
    }
}

/// Any split of a text into deltas gives the same spoken text as the whole.
#[test]
fn any_split_gives_the_same_spoken_text() {
    for opts in [chat(), chat_line(), desktop()] {
        for text in TEXTS {
            let whole = opts.clean(text);
            let n = text.chars().count();
            for cut in 0..=n {
                assert_eq!(stream(&opts, &split_at_chars(text, &[cut])), whole, "{text:?} cut at {cut}");
            }
            let chars: Vec<String> = text.chars().map(String::from).collect();
            let one_by_one: Vec<&str> = chars.iter().map(String::as_str).collect();
            assert_eq!(stream(&opts, &one_by_one), whole, "{text:?} char by char");
            // Random splits, from a fixed seed.
            let mut seed = 0x9E37_79B9_u32;
            for _ in 0..200 {
                let mut cuts: Vec<usize> = (0..4)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 8) as usize % (n + 1)
                    })
                    .collect();
                cuts.sort_unstable();
                assert_eq!(stream(&opts, &split_at_chars(text, &cuts)), whole, "{text:?} cut at {cuts:?}");
            }
        }
    }
}
