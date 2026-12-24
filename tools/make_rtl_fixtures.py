"""Run the FPGA's own Verilog with the shipped weights and write what it says to tests/fixtures/rtl.json.

Usage:  python tools/make_rtl_fixtures.py SOURCE WORK_DIR      (needs Verilator 5, a C++20 compiler, NumPy)
SOURCE: a checkout of tiny-ternary-lm (97e1562 or later), only read. CXX picks the compiler.
A 400-token story is about 900 million clock cycles: a few minutes each, run in parallel.
"""
import concurrent.futures as cf, json, os, pathlib, subprocess, sys

sys.dont_write_bytecode = True
SOURCE, WORK = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(SOURCE / "fpga"))
import export_hex, golden  # noqa: E402

EXPORT, FPGA = SOURCE / "exports/2026-12-21-tern-L6-int4", SOURCE / "fpga"
ENGINE = [("", 1), ("", 2), ("", 2 ** 32 - 1), ("Once upon a time, a little dog", 1), ("Once upon a time, a little dog", 42),
          ("hello", 3), ("Hi! What is your name?", 7), ("The cat said \"meow\" and ran away.", 11), ("a" * 47, 5),
          ("Lily and Tom went to the park to play", 1337), ("~", 4), ("The dragon was not mean. He was", 2 ** 31),
          ("1 2 3 4 5 6 7 8 9", 0), ("WHY?", 99)]
# the whole chip (typed over the simulated serial line; the seed is the board's clock counter)
TOP = ["Once upon a time, a little dog", "\"I am hungry,\" said the bear.", "x~y\x08\x08z caf\u00e9",
       "This line is much longer than the board can keep, so it is cut"]


def build(name, bench):
    rtl = ["engine.v", "arith.v"] + (["top.v", "printer.v", "uart_rx.v", "uart_tx.v"] if name == "top" else [])
    make = "OPT_FAST=-O2" + "".join(f" {v}={os.environ[v]}" for v in ("CXX", "LINK", "AR") if v in os.environ)
    subprocess.run(["verilator", "--binary", "--timing", "-O3", "-Wno-fatal", "-Wno-lint", "-Wno-style", "-I.",
                    "--top-module", "tb", "-Mdir", name, str(bench)] + [str(FPGA / "rtl" / f) for f in rtl]
                   + ["-MAKEFLAGS", make], cwd=WORK, check=True, capture_output=True)


def run(name, i, args=(), files={}):
    d = WORK / f"run_{name}{i}"; d.mkdir(exist_ok=True)
    for f in WORK.glob("*.hex"):
        (d / f.name).write_bytes(f.read_bytes())
    for f, content in files.items():
        (d / f).write_bytes(content)
    subprocess.run([str(WORK / name / "Vtb"), *args], cwd=d, check=True, capture_output=True)
    return d


def engine(i):
    prompt, seed = ENGINE[i]
    ids = golden.encode(prompt, data, offs) if prompt else []
    files = {"prompt.txt": "".join(f"{t}\n" for t in ids).encode()} if ids else {}
    d = run("engine", i, [f"+seed={seed}", "+temp=32", "+max=400"], files)
    *toks, end = (d / "tokens.txt").read_text().split("\n")[:-1]
    print("engine", i, end, flush=True)
    return {"kind": "engine", "prompt": prompt, "seed": seed, "ids": [int(t) for t in toks], "cycles": int(end.split()[1])}


def top(i):
    d = run("top", i, files={"typed.txt": TOP[i].encode() + b"\r"})
    print("top", i, flush=True)
    return {"kind": "chip", "typed": TOP[i], "seeds": [int(s) for s in (d / "seed.txt").read_text().split()],
            "serial": (d / "uart.txt").read_bytes().decode("ascii")}


WORK.mkdir(parents=True, exist_ok=True)
export_hex.export(EXPORT / "model.npz", WORK, EXPORT / "vocab.txt")
data, offs = export_hex.vocab_tables(EXPORT / "vocab.txt", 512)
bench = (FPGA / "sim/tb_top.v").read_text()
assert ".MAX_TOKENS(8)" in bench
(WORK / "tb_top400.v").write_text(bench.replace(".MAX_TOKENS(8)", ".MAX_TOKENS(400)"))
build("engine", FPGA / "sim/tb_engine.v")
build("top", WORK / "tb_top400.v")
with cf.ThreadPoolExecutor() as pool:
    jobs = [pool.submit(engine, i) for i in range(len(ENGINE))] + [pool.submit(top, i) for i in range(len(TOP))]
    rows = [j.result() for j in jobs]
out = pathlib.Path(__file__).parents[1] / "tests/fixtures/rtl.json"
out.write_text("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n")
print("wrote", out.name)
