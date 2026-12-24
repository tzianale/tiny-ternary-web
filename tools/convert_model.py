"""Pack the FPGA export (model.npz + vocab.txt) into one file for the browser: model/model.bin.

Usage:  python tools/convert_model.py EXPORT_DIR [OUT]
EXPORT_DIR: exports/2026-12-21-tern-L6-int4 in a checkout of tiny-ternary-lm.

Nothing is re-quantized: the arrays are the ones golden.py and export_hex.py read. All numbers
are little-endian. Layout:
  "TTLM", u8 version = 1, u8 layers, u8 heads, u8 kv_heads, u16 dim, u16 hidden, u16 vocab,
  u16 context, u8 emb_shift, u8 bos, u16 text length, u32 C0 (attention scale constant)
  u8  scale_shift[layers * 7]          wq wk wv wo w1 w3 w2 of each layer
  u8  weights[]                        base 3, 5 values per byte, rows padded to a byte
  u16 row_scales[]
  u8  embedding[vocab * dim / 2]       int4, even index in the low nibble
  u16 emb_mult[vocab]
  i16 norm_gains[(2 * layers + 1) * dim]
  i16 rope[context * head_dim]
  u16 exp_table[256], u8 sigmoid_table[256]
  u16 text_offsets[vocab + 1], u8 text[]
"""
import json, math, pathlib, struct, sys

import numpy as np

MATS = ["wq", "wk", "wv", "wo", "w1", "w3", "w2"]


def convert(export):
    z = np.load(export / "model.npz")
    m = json.loads(str(z["meta"]))
    assert (m["frac"], m["gain_frac"], m["mu_frac"], m["score_frac"]) == (12, 10, 8, 8)
    assert m["packing"] == "base3" and m["emb_bits"] == 4 and m["head_dim"] == 8 and m["dim"] == 64
    V, L, D, H, KVD = m["vocab_size"], m["n_layers"], m["dim"], m["hidden_dim"], m["n_kv_heads"] * 8

    shifts, woff, soff = [], 0, 0
    shape = dict(wq=(D, D), wk=(KVD, D), wv=(KVD, D), wo=(D, D), w1=(H, D), w3=(H, D), w2=(D, H))
    table = {e["name"]: e for e in m["memory_map"]}
    for layer in range(L):                       # the reader assumes this order, without gaps
        for name in MATS:
            e = table[f"L{layer}.{name}"]
            rows, cols = shape[name]
            assert (e["rows"], e["cols"], e["bytes_per_row"]) == (rows, cols, (cols + 4) // 5)
            assert (e["weight_offset"], e["scale_offset"]) == (woff, soff)
            woff += rows * e["bytes_per_row"]; soff += rows
            shifts.append(e["scale_shift"])
    assert woff == len(z["weights_trit"]) and soff == len(z["scales"])

    text, offs = bytearray(), [0]                # control tokens print nothing (export_hex.vocab_tables)
    for i, line in enumerate(open(export / "vocab.txt", encoding="utf-8")):
        n, piece = line.rstrip("\n").split("\t", 1)
        piece = json.loads(piece)
        assert int(n) == i
        text += b"" if piece.startswith("<") and piece.endswith(">") else piece.encode("ascii")
        offs.append(len(text))
    assert len(offs) == V + 1

    e = z["embedding"].astype(np.int64).reshape(-1) & 0xF
    c0 = round(2 ** 40 / (127 * 127 * math.sqrt(m["head_dim"])))
    out = b"TTLM" + struct.pack("<4B4H2BHI", 1, L, m["n_heads"], m["n_kv_heads"], D, H, V, m["max_seq"],
                                m["emb_shift"], m["bos_id"], len(text), c0)
    out += bytes(shifts) + z["weights_trit"].astype("u1").tobytes() + z["scales"].astype("<u2").tobytes()
    out += (e[0::2] | (e[1::2] << 4)).astype("u1").tobytes() + z["emb_mult"].astype("<u2").tobytes()
    out += z["norms"].astype("<i2").tobytes() + z["rope_lut"].astype("<i2").tobytes()
    out += z["exp_lut"].astype("<u2").tobytes() + z["sigmoid_lut"].astype("u1").tobytes()
    return out + np.array(offs, dtype="<u2").tobytes() + bytes(text)


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).parents[1] / "model/model.bin"
    data = convert(pathlib.Path(sys.argv[1]))
    out.write_bytes(data)
    print(f"{out.name}: {len(data)} bytes")
