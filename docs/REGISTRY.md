# Model registry

One engine, four families. Each layer holds one row per family. The C++ rows live in the family's
container: the engine row in `src/hyper/arch/<arch>/engine.cpp`, the picture row in
`src/hyper/arch/<arch>/vision_registry.hpp`. The shell adds one dispatch table in
`src/hyper/shell/dispatch.hpp`. The server rows are in `serve/archs.py`; the new lab rows are in
`launcher/newlab/hyperlab/services/archs.py`; the legacy lab rows are in
`launcher/legacy/lab/archs.ps1`; the presets are in `launcher/presets.json`.

The structure around those rows is in [ARCHITECTURE.md](ARCHITECTURE.md).

| | Qwen3.6 | Flint | Inkling 2 | Qwen4 |
| --- | --- | --- | --- | --- |
| container | `arch/qwen35/` | `arch/flint/` | `arch/inkling2/` | `arch/qwen4/` |
| GGUF arch string | `qwen35moe` | `flint` | `inkling2` | `qwen4exp` |
| other accepted strings | `clover_moe` | - | `inkling2_loop` | - |
| family names (server, lab) | `qwen36`; `tiel36` as a preset alias | `flint` | `inkling2` | `qwen4` |
| unit files | `qwen35.cpp`, `qwen35.hpp` | `flint.cpp`, `flint.hpp` | `inkling2.cpp`, `inkling2.hpp`, `inkling2.cu`, `inkling2_kernels.hpp` | `qwen4.cpp`, `qwen4.hpp`, `qwen4_layout.hpp` |
| KV formats | `q4_0` default, `q8_0` and `fp16` opt-in | `q4_0` default, `q8_0` and `fp16` opt-in | `q4_0` default, `q8_0` and `fp16` opt-in | `q4_0` default, `q8_0` and `fp16` opt-in |
| pictures | yes, Qwen3VL projector (`mmproj-Q8_0`) | no, text only | yes, `inkling2v` projector (`mmproj-BF16`) | yes, Qwen3VL merger (`mmproj-BF16`) |
| MTP source | the file's own nextn block, in the same GGUF | none | DSpark drafter present, not shipped | the file's own nextn block (block 40), not ported yet |

Notes:

- Qwen4 (`qwen4exp`, Qwen4-35B-A3B) runs through the Qwen4 container. Its unit reads and validates
  the real header, loads the real weights, and runs read and decode. The MTP drafter (block 40) is
  not ported yet. The 10.73 GiB PLE n-gram table is model weights and is streamed, never held whole
  in RAM or VRAM.
- `clover_moe` is a Qwen3.5/3.6 file that runs through the Qwen3.6 container. Its `ssm_a` tensor is
  A_log itself, not a decay. A Clover file reads text only: it has no picture path.
- `qwen36` and `tiel36` are family and preset names. The GGUF arch for both is `qwen35moe`.
- `inkling2_loop`, the 24-layer file, is the Inkling 2 family in its loop layout. The engine,
  server, new lab and legacy lab all accept it in the `inkling2` row.
- There is no separate draft file. The nextn block is part of the model file.
- Cyber-Tiel Coder is a `qwen35moe` distill with its own nextn block. Other distills use the same
  row.
- The Qwen4 picture row is `true` in the engine's `vision_registry.hpp` and in `serve/archs.py`.
  The legacy lab's `archs.ps1` row still says `Vision = $false`; that row is out of step with the
  engine and server.
