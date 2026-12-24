//! Bit for bit against golden.py, the Verilog, and the board (tests/fixtures, see tools/).

use serde::{Deserialize, de::DeserializeOwned};
use std::{path::PathBuf, sync::OnceLock, thread};
use tiny_ternary_core::*;

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(path)
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| Model::from_bytes(&std::fs::read(repo("model/model.bin")).unwrap()).unwrap())
}

fn fixture<T: DeserializeOwned>(name: &str) -> Vec<T> {
    let rows: Vec<T> = serde_json::from_slice(&std::fs::read(repo("tests/fixtures").join(name)).unwrap()).unwrap();
    assert!(!rows.is_empty());
    rows
}

/// FNV-1a 64 over little-endian int64 values, as in tools/make_fixtures.py.
fn fnv(values: impl IntoIterator<Item = i64>) -> String {
    let bytes = values.into_iter().flat_map(i64::to_le_bytes);
    let hash = bytes.fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    format!("{hash:016x}")
}

fn generate(prompt: &str, seed: u32, temp_k: u8, max_tokens: usize) -> Vec<u16> {
    let ids = if prompt.is_empty() { vec![] } else { model().encode(prompt) };
    let mut generator = Generator::new(model(), &ids, seed, temp_k, max_tokens);
    std::iter::from_fn(|| generator.next(model())).collect()
}

fn write(typed: &str, seed: u32) -> String {
    let mut story = Story::new(model(), typed, seed);
    std::iter::from_fn(|| story.next(model())).collect()
}

/// Run `check` on every row, spread over the machine's cores.
fn in_parallel<T: Sync>(rows: &[T], check: impl Fn(&T) + Sync) {
    let cores = thread::available_parallelism().map_or(4, |n| n.get());
    thread::scope(|s| {
        for part in rows.chunks(rows.len().div_ceil(cores)) {
            s.spawn(|| part.iter().for_each(&check));
        }
    });
}

#[test]
fn tokenizer_matches_golden() {
    #[derive(Deserialize)]
    struct Row {
        text: String,
        ids: Vec<u16>,
    }
    for row in fixture::<Row>("tokenizer.json") {
        assert_eq!(model().encode(&row.text), row.ids, "{:?}", row.text);
    }
}

#[test]
fn logits_and_cache_match_golden() {
    #[derive(Deserialize)]
    struct Row {
        start: bool,
        token: u16,
        mu: i64,
        logits_fnv: String,
        scaled_fnv: String,
        cache_fnv: String,
        logits: Option<Vec<i64>>,
    }
    let mut state = State::new(model());
    for (i, row) in fixture::<Row>("steps.json").into_iter().enumerate() {
        if row.start {
            state.reset();
        }
        let logits = state.step(model(), row.token);
        assert_eq!(logits.mu, row.mu, "mu, step {i}");
        if let Some(want) = row.logits {
            assert_eq!(logits.raw, want, "logits, step {i}");
        }
        assert_eq!(fnv(logits.raw.iter().copied()), row.logits_fnv, "logits, step {i}");
        assert_eq!(fnv(model().scaled_logits(&logits)), row.scaled_fnv, "scaled logits, step {i}");
        assert_eq!(fnv(state.cache(model())), row.cache_fnv, "KV cache, step {i}");
    }
}

#[test]
fn stories_match_golden() {
    #[derive(Deserialize)]
    struct Row {
        prompt: String,
        seed: u32,
        temp_k: u8,
        max_tokens: usize,
        tokens: usize,
        ids_fnv: String,
        text: String,
    }
    in_parallel(&fixture::<Row>("stories.json"), |row| {
        let ids = generate(&row.prompt, row.seed, row.temp_k, row.max_tokens);
        let name = format!("{:?} seed {} temp_k {}", row.prompt, row.seed, row.temp_k);
        assert_eq!(ids.len(), row.tokens, "{name}");
        assert_eq!(fnv(ids.iter().map(|&t| t as i64)), row.ids_fnv, "{name}");
        if (row.temp_k, row.max_tokens) == (TEMP_K, MAX_TOKENS) {
            assert_eq!(write(&row.prompt, row.seed), row.text, "{name}");
        }
    });
}

#[test]
fn stories_match_the_simulated_chip() {
    #[derive(Deserialize)]
    #[serde(tag = "kind", rename_all = "lowercase")]
    enum Row {
        Engine { prompt: String, seed: u32, ids: Vec<u16> },
        Chip { typed: String, seeds: Vec<u32>, serial: String },
    }
    in_parallel(&fixture::<Row>("rtl.json"), |row| match row {
        Row::Engine { prompt, seed, ids } => {
            assert_eq!(&generate(prompt, *seed, TEMP_K, MAX_TOKENS), ids, "{prompt:?}")
        }
        Row::Chip { typed, seeds, serial } => {
            // power-up story, prompt, echo of what was typed (Backspace echoes as BS space BS), continuation
            let echo = echo(typed);
            let want = format!("{}\r\n\r\n> {echo}{}\r\n\r\n> ", write("", seeds[0]), write(typed, seeds[1]));
            assert_eq!(serial, &want, "{typed:?}");
        }
    });
}

fn echo(typed: &str) -> String {
    let (mut echo, mut len) = (String::new(), 0);
    for c in typed.chars() {
        if c == '\x08' && len > 0 {
            len -= 1;
            echo.push_str("\x08 \x08");
        } else if (' '..='~').contains(&c) && len < LINE_MAX - 1 {
            len += 1;
            echo.push(c);
        }
    }
    echo
}

#[test]
fn stories_match_the_board() {
    #[derive(Deserialize)]
    struct Row {
        typed: String,
        seed: u32,
        text: String,
        complete: bool,
    }
    for row in fixture::<Row>("board.json") {
        let story = write(&row.typed, row.seed);
        assert!(story.starts_with(&row.text), "{:?}: {story:?}", row.typed);
        assert!(!row.complete || story == row.text, "{:?}: {story:?}", row.typed);
    }
}

#[test]
fn typed_lines_become_what_the_board_keeps() {
    for (typed, line) in [
        ("", ""),
        ("caf\u{e9} \u{1f600}!", "caf !"),
        ("one\ntwo", "one"),
        ("one\r\ntwo", "one"),
        ("\nTim", ""),
        ("a\tb\0", "ab"),
        ("\x08ab\x08c\x7f", "a"),
        (&"x".repeat(60), &"x".repeat(47)),
    ] {
        assert_eq!(board_line(typed), line, "{typed:?}");
    }
    // unusable input still writes a story
    assert_eq!(write("\u{e9}\u{e9}", 1), write("", 1));
    assert!(!write("~~~", 1).is_empty());
}

#[test]
fn broken_model_files_are_refused() {
    let good = std::fs::read(repo("model/model.bin")).unwrap();
    for n in [0, 3, 4, 20, 24, 1000, good.len() - 1] {
        assert!(Model::from_bytes(&good[..n]).is_err(), "{n} bytes");
    }
    assert!(Model::from_bytes(&[&good[..], &[0]].concat()).is_err());
    for i in 0..24 {
        let mut bad = good.clone();
        bad[i] ^= 0xff;
        let _ = Model::from_bytes(&bad); // may load (seed values), must not panic
    }
}
