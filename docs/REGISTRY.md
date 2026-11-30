# Model registry

One engine, three families. Each layer holds one row per family: the engine in
`src/hyper/engine.cpp`, the server in `serve/archs.py`, the lab in `launcher/legacy/lab/archs.ps1`.
The structure around those rows is in [ARCHITECTURE.md](ARCHITECTURE.md).

| | Qwen3.6 | Flint | Inkling 2 |
| --- | --- | --- | --- |
| GGUF arch string | `qwen35moe` | `flint` | `inkling2` |
| other accepted strings | `clover_moe` | - | - |
| family names (server, lab) | `qwen36`; `tiel36` as a preset alias | `flint` | `inkling2` |
| unit files | `qwen35.cpp`, `qwen35.hpp` | `flint.cpp`, `flint.hpp` | `inkling2.cpp`, `inkling2.hpp`, `inkling2.cu`, `inkling2_kernels.hpp` |
| KV formats | `q4_0` default, `q8_0` and `fp16` opt-in | `q4_0` default, `q8_0` and `fp16` opt-in | `q4_0` default, `q8_0` and `fp16` opt-in |
| pictures | yes, Qwen3VL projector (`mmproj-Q8_0`) | no, text only | yes, `inkling2v` projector (`mmproj-BF16`) |
| MTP source | the file's own nextn block, in the same GGUF | none | DSpark drafter present, not shipped |

Notes:

- `clover_moe` is a Qwen3.5/3.6 file that runs through the Qwen unit. Its `ssm_a` tensor is A_log
  itself, not a decay. A Clover file reads text only: it has no picture path.
- `qwen36` and `tiel36` are family and preset names. The GGUF arch for both is `qwen35moe`.
- `inkling2_loop`, the 24-layer file, is a different model. No layer registers it: the engine and
  the server do not accept it and the lab refuses it.
- There is no separate draft file. The nextn block is part of the model file.
- Cyber-Tiel Coder is a `qwen35moe` distill with its own nextn block. Other distills use the same
  row.
