// Runs the model off the main thread, so the page stays responsive.
import init, { Writer } from "./tiny_ternary.js";

const SLICE_MS = 12; // send text about once per frame
let writer;
let job = 0;

// setTimeout(0) is clamped to 4 ms after a few calls; a message is not
const { port1, port2 } = new MessageChannel();
const yieldNow = () => new Promise((resolve) => {
  port1.onmessage = resolve;
  port2.postMessage(null);
});
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function write({ id, typed, seed, tokensPerSecond }) {
  job = id;
  const start = performance.now();
  const seconds = () => (performance.now() - start) / 1000;
  let tokens = 0;
  writer.start(typed, seed);
  for (;;) {
    let text = "";
    let over = false;
    const sliceEnd = performance.now() + SLICE_MS;
    while (performance.now() < sliceEnd && tokens <= seconds() * tokensPerSecond) {
      const piece = writer.nextText();
      if (piece === undefined) {
        over = true;
        break;
      }
      text += piece;
      tokens++;
    }
    postMessage({ id, text, tokens, seconds: seconds(), over });
    if (over) return;
    const wait = (tokens / tokensPerSecond - seconds()) * 1000;
    await (wait > 1 ? sleep(wait) : yieldNow());
    if (job !== id) return; // stopped, or replaced by a new story
  }
}

const ready = (async () => {
  const [response] = await Promise.all([fetch(new URL("./model.bin", import.meta.url)), init()]);
  if (!response.ok) throw new Error(`model.bin: HTTP ${response.status}`);
  writer = new Writer(new Uint8Array(await response.arrayBuffer()));
})();

ready.then(
  () => postMessage({ ready: true, weights: writer.weights() }),
  (error) => postMessage({ error: String(error) }),
);

onmessage = async ({ data }) => {
  if (data.stop) {
    job = 0;
    return;
  }
  await ready;
  write(data);
};

