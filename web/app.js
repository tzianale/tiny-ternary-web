import { BOARD_SPEED, MAX_CHARS, Storyteller, plainText } from "./storyteller.js";

const $ = (id) => document.getElementById(id);
const [form, opening, note, seed, go, given, written, caret, status] =
  ["form", "opening", "note", "seed", "go", "given", "written", "caret", "status"].map($);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const teller = new Storyteller();
let writing = false;

if (reducedMotion) form.elements.speed.value = "full";

// ---- the opening: only what the board can take, shown as the start of the story
function cleanOpening() {
  const raw = opening.value;
  const clean = plainText(raw);
  if (clean !== raw) {
    const end = plainText(raw.slice(0, opening.selectionStart)).length;
    opening.value = clean;
    opening.setSelectionRange(end, end);
  }
  const dropped = raw.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[\u2010-\u2026\u2032\u2033\u2212]/g, "");
  if (/[^\s!-~]/.test(dropped)) note.textContent = "The chip only knows plain English characters.";
  else if (clean.length >= MAX_CHARS) note.textContent = `The chip takes ${MAX_CHARS} characters.`;
  else note.textContent = "";
}

function preview() {
  if (writing) return;
  given.textContent = opening.value;
  written.textContent = "";
  caret.hidden = false;
  status.textContent = opening.value ? "" : "No opening: the chip starts its own story.";
}

opening.addEventListener("input", (event) => {
  if (event.isComposing) return;
  cleanOpening();
  preview();
});
opening.addEventListener("compositionend", () => {
  cleanOpening();
  preview();
});
opening.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.isComposing) return;
  event.preventDefault();
  if (!writing) form.requestSubmit(go);
});

// ---- the seed: a 32-bit number, as on the board
function cleanSeed() {
  seed.value = Math.min(Number(seed.value.replace(/\D/g, "")) || 1, 0xffffffff);
}
seed.addEventListener("change", cleanSeed);
$("shuffle").addEventListener("click", () => {
  seed.value = 1 + Math.floor(Math.random() * 999999);
});

// ---- writing
const seconds = (s) => (s < 1 ? `${Math.max(1, Math.round(s * 1000))} ms` : `${s.toFixed(1)} s`);
const ENDINGS = {
  story: "The end.",
  limit: "Cut at 400 tokens, like on the chip.",
  stopped: "Stopped.",
  error: "The model stopped working. Reload the page.",
};

async function write() {
  cleanOpening();
  cleanSeed();
  preview();
  writing = true;
  document.body.classList.add("writing");
  go.textContent = "Stop";
  status.textContent = "Writing…";
  if ($("story").getBoundingClientRect().top > innerHeight * 0.7) {
    $("story").scrollIntoView({ block: "start", behavior: reducedMotion ? "auto" : "smooth" });
  }
  const follow = () => {
    // keep the last line in view, unless the reader scrolled away from it
    const below = caret.getBoundingClientRect().bottom - (innerHeight - 150);
    if (below > 0 && below < 200) scrollBy(0, below);
  };
  const result = await teller.write(opening.value, {
    seed: Number(seed.value),
    tokensPerSecond: form.elements.speed.value === "board" ? BOARD_SPEED : Infinity,
    onText(text) {
      written.append(text);
      follow();
    },
  });
  writing = false;
  document.body.classList.remove("writing");
  caret.hidden = true;
  go.textContent = "Write";
  status.textContent = result.end === "error" ? ENDINGS.error
    : `${ENDINGS[result.end]} ${result.tokens} tokens in ${seconds(result.seconds)}.`;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (writing) teller.stop();
  else write();
});

// ---- every weight as one pixel
function drawWeights(weights) {
  const canvas = $("weights");
  const colours = { "-1": [23, 70, 199], 0: [255, 208, 46], 1: [27, 26, 23] };
  const draw = () => {
    const box = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.round(Math.sqrt(weights.length * box.width / box.height)));
    const height = Math.ceil(weights.length / width);
    if (canvas.width === width) return;
    canvas.width = width;
    canvas.height = height;
    const image = new ImageData(width, height);
    for (let i = 0; i < width * height; i++) image.data.set([...colours[weights[i] ?? 0], 255], 4 * i);
    canvas.getContext("2d").putImageData(image, 0, 0);
  };
  draw();
  addEventListener("resize", draw);
}

cleanOpening();
preview();
status.textContent = "Loading the model…";
try {
  const { weights } = await teller.ready;
  status.textContent = "";
  go.disabled = false;
  drawWeights(weights);
} catch {
  status.textContent = "The model did not load. Reload the page to try again.";
}
