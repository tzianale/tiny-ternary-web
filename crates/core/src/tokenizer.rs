//! From typed text to tokens, as `golden.encode` and the board do it.

use crate::Model;

/// The board's line buffer: a space + up to 47 typed characters.
pub const LINE_MAX: usize = 48;

/// What the board's line buffer holds after `typed` arrives on the serial port (`top.v`):
/// it keeps printable ASCII and the first 47 characters, obeys Backspace, and ends at Enter.
/// Everything else is ignored.
pub fn board_line(typed: &str) -> String {
    let mut line = String::new();
    for c in typed.chars() {
        match c {
            '\r' | '\n' => break,
            '\x08' | '\x7f' => {
                line.pop();
            }
            ' '..='~' if line.len() < LINE_MAX - 1 => line.push(c),
            _ => {}
        }
    }
    line
}

impl Model {
    /// `golden.encode`: a space + `text`, cut to 48 characters, split greedily into the longest
    /// vocabulary piece (lowest id on ties). Characters that no piece starts with are skipped.
    /// Like golden.py this turns non-ASCII characters into `?`; the board never sees them,
    /// so pass typed text through [`board_line`] first.
    pub fn encode(&self, text: &str) -> Vec<u16> {
        let line: String = std::iter::once(' ')
            .chain(text.chars())
            .map(|c| if c.is_ascii() { c } else { '?' })
            .take(LINE_MAX)
            .collect();
        let (mut tokens, mut rest) = (Vec::new(), line.as_str());
        while !rest.is_empty() {
            let (mut best_len, mut best) = (0, 0);
            for token in 0..self.vocab as u16 {
                let piece = self.piece(token);
                if piece.len() > best_len && rest.starts_with(piece) {
                    (best_len, best) = (piece.len(), token);
                }
            }
            if best_len > 0 {
                tokens.push(best);
            }
            rest = &rest[best_len.max(1)..];
        }
        tokens
    }
}
