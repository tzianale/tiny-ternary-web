"""Write tests/fixtures/{tokenizer,steps,stories}.json with golden.py, the FPGA's integer reference.

Usage:  python tools/make_fixtures.py SOURCE      (needs NumPy)
SOURCE: a checkout of tiny-ternary-lm that has golden.encode (commit 97e1562 or later). Only read.
"""
import json, multiprocessing, pathlib, sys

import numpy as np

sys.dont_write_bytecode = True
SOURCE = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(SOURCE / "fpga"))
import export_hex, golden  # noqa: E402

EXPORT = SOURCE / "exports/2026-12-21-tern-L6-int4"
OUT = pathlib.Path(__file__).parents[1] / "tests/fixtures"
MAX_TOKENS = 400           # top.v
TEMP_K = 32                # top.v: temperature 0.5

PROMPTS = [
    "", "Once upon a time, a little dog", "Once upon a time", "hello", "Hi! What is your name?", "x",
    "The cat said \"meow\" and ran away.", "Lily and Tom went to the park to play", "One day,", "Tim was sad because",
    "The big red ball", "\"I am hungry,\" said the bear.", "It was a dark night and", "Mom gave Sue a cake.",
    "A bird sat on the tree", "Ben had 3 toys & 10 cars", "the", "T", " ", "  two  spaces", "~`|{}^", "a" * 47,
    "The dragon was not mean. He was", "Sara's friend didn't like the", "WHY?", "zzz qqq xxx", "1 2 3 4 5 6 7 8 9",
    "There was a boy named Max who loved to", "Can you help me?", "She found a shiny key under the",
    "Once there was a very very very old tree that c", "They were best friends", "!!!", "...", "The sun was hot and the",
    "He opened the box and saw", "Grandma said:", "A frog and a fish", "In the garden there was a", "Bob",
]
ODD = [
    "", " ", "   ", "~", "~~~", "%<=>@[]^_{|}", "caf\u00e9", "\u00fcber", "\U0001f600 hi", "\u201cHi\u201d it\u2019s",
    "a\tb", "a\nb", "\r\n", "\x00", "\x7f", "a\x08b", "Tim\u00a0ran", "x" * 100, "Once upon a time " * 5, "<s>",
    "<unk>", "</s>", "word " * 9 + "ab\u00e9cd", "#$&+]", "\\", "  leading", "trailing  ", "0123456789",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
]


def fnv(values, h=0xcbf29ce484222325):
    """FNV-1a 64 over the values as little-endian int64."""
    for b in np.asarray(values, dtype="<i8").tobytes():
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def write(name, value):
    rows = ",\n".join(json.dumps(v, separators=(",", ":")) for v in value)
    (OUT / name).write_text(f"[\n{rows}\n]\n")
    print(f"{name}: {len(value)}")


g = golden.Golden(str(EXPORT / "model.npz"))
data, offs = export_hex.vocab_tables(EXPORT / "vocab.txt", 512)
pieces = [data[offs[i]:offs[i + 1]].decode() for i in range(512)]

write("tokenizer.json", [{"text": t, "ids": golden.encode(t, data, offs)} for t in PROMPTS + ODD])

# every step of two fed sequences: the 512 logits (all of them, or a hash) and the KV cache so far
steps = []
for prompt in ("Once upon a time, a little dog", "a" * 47):
    g.reset()
    ids = [1] + golden.encode(prompt, data, offs)
    ids += g.generate(ids, 64 - len(ids), TEMP_K, 7)
    g.reset()
    for i, t in enumerate(ids[:64]):
        logits, mu = g.step(t)
        n = g.pos
        row = {"start": i == 0, "token": t, "mu": mu, "logits_fnv": f"{fnv(logits):016x}",
               "scaled_fnv": f"{fnv(g.scaled_logits(logits, mu)):016x}",
               "cache_fnv": f"{fnv(np.concatenate([a[:, :n].reshape(-1) for a in (g.K, g.V, g.Ks, g.Vs)])):016x}"}
        if i in (0, 1, 7, 40):
            row["logits"] = logits.tolist()
        steps.append(row)
write("steps.json", steps)


def story(prompt, seed, temp_k=TEMP_K, max_tokens=MAX_TOKENS):
    ids = g.generate([1] + (golden.encode(prompt, data, offs) if prompt else []), max_tokens, temp_k, seed)
    text = "".join(pieces[i] for i in ids)
    if not prompt and text.startswith(" "):      # printer.v drops one space at the start of a story
        text = text[1:]
    return {"prompt": prompt, "seed": seed, "temp_k": temp_k, "max_tokens": max_tokens, "tokens": len(ids),
            "ids_fnv": f"{fnv(ids):016x}", "text": text}


SEEDS = [1, 2, 3, 42, 1337, 0, 2 ** 31, 2 ** 32 - 1]
jobs = [(p, s) for p in PROMPTS for s in SEEDS]
jobs += [("", s) for s in range(100, 140)]
jobs += [(p, 5, k) for p in PROMPTS[:6] for k in (0, 8, 16, 20, 255)]
jobs += [("Once upon a time", 9, TEMP_K, n) for n in (1, 2, 50, 51, 60, 61, 100)]
with multiprocessing.get_context("fork").Pool() as pool:
    stories = pool.starmap(story, jobs, chunksize=1)
write("stories.json", stories)
print("stories that hit the 64-token context:", sum(s["tokens"] > 64 for s in stories),
      "| ended by the model:", sum(s["tokens"] < s["max_tokens"] for s in stories))
