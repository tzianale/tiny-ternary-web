//! JavaScript bindings: load the model file, then write stories token by token.

use tiny_ternary_core as core;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Writer {
    model: core::Model,
    story: Option<core::Story>,
}

#[wasm_bindgen]
impl Writer {
    /// `model`: the bytes of model.bin.
    #[wasm_bindgen(constructor)]
    pub fn new(model: &[u8]) -> Result<Writer, JsError> {
        Ok(Writer { model: core::Model::from_bytes(model)?, story: None })
    }

    /// Start a story from a typed line, as if it were sent to the board.
    pub fn start(&mut self, typed: &str, seed: u32) {
        self.story = Some(core::Story::new(&self.model, typed, seed));
    }

    /// The next piece of text (one token), or `undefined` when the story is over.
    #[wasm_bindgen(js_name = nextText)]
    pub fn next_text(&mut self) -> Option<String> {
        let text = self.story.as_mut()?.next(&self.model).map(str::to_owned);
        if text.is_none() {
            self.story = None;
        }
        text
    }

    /// Every -1/0/+1 weight of the model as int8, matrix after matrix.
    pub fn weights(&self) -> Vec<i8> {
        self.model.weights().collect()
    }
}

/// The part of `typed` the board would keep: printable ASCII, at most 47 characters, one line.
#[wasm_bindgen(js_name = boardLine)]
pub fn board_line(typed: &str) -> String {
    core::board_line(typed)
}
