// The built site's own WebAssembly against the fixtures:  ./build.sh && node tests/wasm.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const { initSync, Writer, boardLine } = await import("../dist/tiny_ternary.js");
initSync({ module: read("../dist/tiny_ternary_bg.wasm") });
const writer = new Writer(read("../dist/model.bin"));

function write(typed, seed) {
  writer.start(typed, seed);
  let text = "";
  for (let piece; (piece = writer.nextText()) !== undefined; ) text += piece;
  return text;
}

const stories = JSON.parse(read("fixtures/stories.json")).filter((s) => s.temp_k === 32 && s.max_tokens === 400);
for (const { prompt, seed, text } of stories) assert.equal(write(prompt, seed), text, `${prompt} / ${seed}`);

const board = JSON.parse(read("fixtures/board.json"));
for (const { typed, seed, text } of board) assert.ok(write(typed, seed).startsWith(text), typed);

assert.equal(boardLine("caf\u00e9\nx"), "caf");
assert.throws(() => new Writer(new Uint8Array(10)), /bad model file/);

const start = performance.now();
let tokens = 0;
for (let seed = 1; seed <= 20; seed++) {
  writer.start("Once upon a time", seed);
  while (writer.nextText() !== undefined) tokens++;
}
console.log(`${stories.length} golden stories and ${board.length} board recordings match, ` +
  `${Math.round((tokens / (performance.now() - start)) * 1000)} tokens/s`);
