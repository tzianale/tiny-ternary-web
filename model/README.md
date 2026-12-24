# model.bin

The model shipped on the board: `exports/2026-12-21-tern-L6-int4` of
[tiny-ternary-lm](https://github.com/tzianale/tiny-ternary-lm) (`model.npz` + `vocab.txt`), repacked
by `tools/convert_model.py` without changing a value. The file layout is described there.

Weights and the 512-token vocabulary were trained by the author on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan & Li 2023, licence
CDLA-Sharing-1.0) and are MIT licensed, like the repo they come from. The network shape follows *stories260K* of
[llama2.c](https://github.com/karpathy/llama2.c); no weights, vocabulary or code come from there.
