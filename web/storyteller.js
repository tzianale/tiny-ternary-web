// The model as a small module, for any page:
//
//   import { Storyteller, BOARD_SPEED } from "./storyteller.js";
//   const teller = new Storyteller();
//   const { end } = await teller.write("Once upon a time", { seed: 1, tokensPerSecond: BOARD_SPEED,
//                                                            onText: (text) => { ... } });
//
// Keep it next to worker.js, tiny_ternary.js, tiny_ternary_bg.wasm and model.bin.

/** Tokens per second on the FPGA at 50 MHz, averaged over the stories in tests/fixtures/rtl.json. */
export const BOARD_SPEED = 23;
/** The board keeps 47 typed characters and stops after 400 tokens. */
export const MAX_CHARS = 47;
export const MAX_TOKENS = 400;

const LOOKALIKES = [
  [/[\u2018\u2019\u201a\u2032]/g, "'"],
  [/[\u201c\u201d\u201e\u2033]/g, '"'],
  [/[\u2010-\u2015\u2212]/g, "-"],
  [/\u2026/g, "..."],
  [/\s/g, " "],
];

/** Text the board can take: curly quotes and accents become plain ones, the rest is left out. */
export function plainText(text) {
  for (const [from, to] of LOOKALIKES) text = text.replace(from, to);
  return text.normalize("NFD").replace(/[^ -~]/g, "").slice(0, MAX_CHARS);
}

export class Storyteller {
  #worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  #id = 0;
  #current = null;

  constructor() {
    /** Resolves to { weights: Int8Array } once the model is loaded. */
    this.ready = new Promise((resolve, reject) => {
      this.#worker.onerror = (event) => {
        event.preventDefault();
        reject(new Error(event.message || "the worker did not start"));
        this.#finish("error");
      };
      this.#worker.onmessage = ({ data }) => {
        if (data.ready) resolve({ weights: data.weights });
        else if (data.error) reject(new Error(data.error));
        else this.#receive(data);
      };
    });
    this.ready.catch(() => {});
  }

  /**
   * Continue `opening` as the board would; an empty opening starts a new story.
   * Resolves to { end: "story" | "limit" | "stopped" | "error", tokens, seconds }.
   */
  async write(opening, { seed = 1, tokensPerSecond = Infinity, onText = () => {} } = {}) {
    this.stop();
    const id = ++this.#id;
    return new Promise((resolve) => {
      this.#current = { id, onText, resolve, tokens: 0, seconds: 0 };
      this.#worker.postMessage({ id, typed: opening, seed: seed >>> 0, tokensPerSecond });
    });
  }

  stop() {
    this.#worker.postMessage({ stop: true });
    this.#finish("stopped");
  }

  #receive({ id, text, tokens, seconds, over }) {
    const story = this.#current;
    if (story?.id !== id) return;
    Object.assign(story, { tokens, seconds });
    if (text) story.onText(text, { tokens, seconds });
    if (over) this.#finish(tokens >= MAX_TOKENS ? "limit" : "story");
  }

  #finish(end) {
    const story = this.#current;
    this.#current = null;
    story?.resolve({ end, tokens: story.tokens, seconds: story.seconds });
  }
}
