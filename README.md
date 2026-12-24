# Tiny ternary LM in the browser

The language model of [tiny-ternary-lm](https://github.com/tzianale/tiny-ternary-lm), which runs inside a
small chip, as a web page. Type the start of a story and it writes the rest, exactly as the chip would.
Rust compiled to WebAssembly, whole numbers only, no server.

**[Try it](https://tzialexis.ch/projects/tiny-ternary-lm/)** ("Now you try")

![The page after writing a story](docs/screenshot.png)

## Run

Needs Rust and `wasm-bindgen`:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
./build.sh                                  # writes dist/
python3 -m http.server -d dist 8000         # open http://localhost:8000
```

To use the model in another page, copy `dist/` and import `storyteller.js` (usage at the top of the file).

## Test

```sh
cargo test                                  # the Rust library
./build.sh && node tests/wasm.mjs           # the built WebAssembly
```

What the text is compared with (`tests/fixtures/`):

| Reference | Compared |
|---|---|
| `golden.py`, the integer reference | 71 tokenizer cases; logits and KV cache of 128 steps; 397 stories |
| the FPGA's Verilog, simulated with the shipped weights | 14 stories from the engine, 4 sessions of the whole chip over its serial line |
| the board itself | 2 recordings: the power-up story, and the start of a typed one |

Rebuild the fixtures with `tools/make_fixtures.py` and `tools/make_rtl_fixtures.py`.

## Limits

- **The board picks its own seed** from a clock counter, so you cannot ask it for one; only its power-up
  story has a fixed seed (1).
- **Typed text** is handled as in `top.v`: printable ASCII, 47 characters. `golden.py` alone would turn
  other characters into `?`. The page first replaces curly quotes and accents with plain ones.
- **"Chip" speed** is an average, 23 tokens/s: clock cycles of the 14 simulated stories at 50 MHz. The one
  long board recording agrees (314 tokens in 14 s).
  The real board also pauses every 32 tokens or so to re-read its context; the page does not.
- It is a toy that only knows children's stories, with a 64-token memory.

## Licence

Code: [MIT](LICENSE). Model: see [`model/README.md`](model/README.md). The font is a renamed subset of
[Andika](https://software.sil.org/andika/), SIL Open Font License 1.1
([`web/story-primer-OFL.txt`](web/story-primer-OFL.txt)).
