//! The tiny-ternary-lm FPGA language model, in integers only.
//!
//! A port of `fpga/golden.py`, the reference the Verilog is checked against, plus the parts
//! of `top.v` and `printer.v` that decide what the board does with a typed line.
//! There is no floating point here: every rounding is a shift, as on the chip.
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]

mod model;
mod state;
mod story;
mod tokenizer;

pub use model::{LoadError, Model};
pub use state::{Logits, State};
pub use story::{Generator, KEEP, MAX_TOKENS, Story, TEMP_K, XorShift32};
pub use tokenizer::{LINE_MAX, board_line};
