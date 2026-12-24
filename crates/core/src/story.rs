//! Picking tokens and writing whole stories: `Golden.pick` / `generate`, and the board around them.

use crate::{Logits, Model, State, board_line};

/// When the context is full, start over from the last 32 tokens.
pub const KEEP: usize = 32;
/// The board stops a story after 400 tokens (`top.v`).
pub const MAX_TOKENS: usize = 400;
/// The board's temperature, 0.5, as 16 / temperature (`top.v`).
pub const TEMP_K: u8 = 32;

/// The chip's random number generator (Marsaglia xorshift32, 13/17/5). Seed 0 counts as 1.
pub struct XorShift32(u32);

impl XorShift32 {
    pub fn new(seed: u32) -> XorShift32 {
        XorShift32(seed.max(1))
    }

    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

impl Model {
    /// The next token. `temp_k` = 0 takes the most likely one, otherwise sample at temperature 16 / `temp_k`.
    pub fn pick(&self, logits: &Logits, temp_k: u8, rng: &mut XorShift32) -> u16 {
        let z = self.scaled_logits(logits);
        let top = *z.iter().max().expect("vocabulary is not empty");
        if temp_k == 0 {
            return z.iter().position(|&v| v == top).expect("top is in the list") as u16;
        }
        let weights = z.iter().map(|v| self.exp_of(((top - v) * temp_k as i64) >> 8));
        let total: i64 = weights.clone().sum();
        let threshold = ((rng.next_u32() as u64 * total as u64) >> 32) as i64;
        let mut sum = 0;
        weights
            .map(|w| {
                sum += w;
                sum
            })
            .position(|sum| sum > threshold)
            .expect("the threshold is below the total") as u16
    }
}

/// `Golden.generate`, one token per call.
pub struct Generator {
    state: State,
    rng: XorShift32,
    temp_k: u8,
    left: usize,
    logits: Logits,
    /// The tokens in the context, and the one picked last but not fed yet.
    context: Vec<u16>,
    pending: Option<u16>,
}

impl Generator {
    /// Feed the start token and `prompt`. Panics if they do not fit in the context.
    pub fn new(model: &Model, prompt: &[u16], seed: u32, temp_k: u8, max_tokens: usize) -> Generator {
        let mut state = State::new(model);
        let mut logits = state.step(model, model.bos);
        for &token in prompt {
            logits = state.step(model, token);
        }
        let context = std::iter::once(model.bos).chain(prompt.iter().copied()).collect();
        Generator { state, rng: XorShift32::new(seed), temp_k, left: max_tokens, logits, context, pending: None }
    }

    /// The next token, or `None` once the story has ended or `max_tokens` were written.
    pub fn next(&mut self, model: &Model) -> Option<u16> {
        if self.left == 0 {
            return None;
        }
        if let Some(token) = self.pending.take() {
            if self.state.pos() >= model.context {
                self.context.drain(..self.context.len() - KEEP);
                self.state.reset();
                for &old in &self.context[..KEEP - 1] {
                    self.state.feed(model, old);
                }
            }
            self.logits = self.state.step(model, token);
        }
        let token = model.pick(&self.logits, self.temp_k, &mut self.rng);
        if token == model.bos {
            self.left = 0;
            return None;
        }
        self.left -= 1;
        self.context.push(token);
        self.pending = Some(token);
        Some(token)
    }
}

/// What the board writes after a typed line.
pub struct Story {
    generator: Generator,
    /// A story from nothing loses its leading space (`printer.v`).
    drop_space: bool,
}

impl Story {
    /// `typed` as it would arrive on the serial port. An empty line starts a new story.
    pub fn new(model: &Model, typed: &str, seed: u32) -> Story {
        let line = board_line(typed);
        let prompt = if line.is_empty() { Vec::new() } else { model.encode(&line) };
        Story { generator: Generator::new(model, &prompt, seed, TEMP_K, MAX_TOKENS), drop_space: line.is_empty() }
    }

    /// The text of the next token, or `None` at the end.
    pub fn next<'m>(&mut self, model: &'m Model) -> Option<&'m str> {
        let piece = model.piece(self.generator.next(model)?);
        if self.drop_space && !piece.is_empty() {
            self.drop_space = false;
            return Some(piece.strip_prefix(' ').unwrap_or(piece));
        }
        Some(piece)
    }
}
