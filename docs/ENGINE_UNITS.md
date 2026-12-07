# Engine units

The engine units are the four arch directories under `src/hyper/arch/`. The former flat tree is
retired: there is no shared `engine.cpp` or `main.cpp` in `src/hyper/`, and no `hyper_multi` target.
`hyper.exe` is the shell in `src/hyper/shell/` plus one container per family.

## Units

| container | GGUF arch strings | unit files | kernels and tests |
| --- | --- | --- | --- |
| `arch/qwen35/` | `qwen35moe`, `clover_moe` | `qwen35.cpp`, `qwen35.hpp`, `q35_scratch_arena.hpp` | its own tests; the shared GDN and attention kernels it calls |
| `arch/flint/` | `flint` | `flint.cpp`, `flint.hpp` | its own tests; the shared attention kernels it calls |
| `arch/inkling2/` | `inkling2`, `inkling2_loop` | `inkling2.cpp`, `inkling2.hpp`, `inkling2.cu`, `inkling2_kernels.hpp` | its own kernels and tests |
| `arch/qwen4/` | `qwen4exp` | `qwen4.cpp`, `qwen4.hpp`, `qwen4_layout.hpp`, `qwen4_math.hpp`, `qwen4_hc*`, `qwen4_ple*`, `qwen4_qsa*`, `qwen4_attend*`, `qwen4_gdn*`, `qwen4_mtp*`, `qwen4_shexp*`, `qwen4_profile*` | its own kernels and tests |

`qwen36`, `tiel36` and `qwen4` are family or preset names; the GGUF strings above are what the
files declare. A fine-tune joins its family's container and does not get a directory of its own.

## What a container holds

Each container is a complete engine copy trimmed to one family. It holds:

- its unit and its kernels;
- its own `engine.cpp` and `engine.hpp`: load, expert cache, KV, staging, decode;
- its own `main.cpp`: CLI, config and the serve loop;
- its own `cpu_experts.cpp`, `spill.cpp`, `stage_copy.hpp`, `dev_*` and `vision.*`;
- its own registry rows and policy headers;
- its own tests.

No container includes another container's header or calls another's internals.

## How it is built

`CMakeLists.txt` creates one static library per family: `hyper_qwen35`, `hyper_flint`, `hyper_inkling2`
and `hyper_qwen4`. The `hyper` target links those four and the shell.

Each library compiles the generated wrappers in `src/hyper/shell/gen/<arch>/`, not the arch sources
directly. `tools/make_unity.py` writes one wrapper per source file. One wrapper per file is
deliberate: the CUDA sources keep anonymous-namespace helpers with the same names, and a larger
unity file would make those names collide. A wrapper includes `shell/prelude.hpp` at global scope,
then includes `arch/<arch>/<file>` inside `namespace hyper_<arch>`. The `main.cpp` wrapper renames
`main` to `engine_main` and exports `hyper_<arch>_entry`.

Each `hyper_<arch>` compiles that engine's whole implementation: host, model, `kernels.cu`, `fwht.cu`,
`mmq*.cu`, `native_mmvq.cu`, `fused_gr.cu`, `device.cu`, `gpu_lane.cpp`, `memory.cpp` and the
drafter policy. Qwen3.6 alone also builds `fattn.cu`. The kernel symbols therefore exist once per
engine, in that engine's namespace.

The shell maps a model or `--arch` to one container in `shell/dispatch.hpp` and calls its entry
point from `shell/main.cpp`. The four names appear nowhere else in shared code.

## The interface

Inside a container, the unit implements the `Engine` virtuals declared in its `engine.hpp`:

| group | what it covers |
| --- | --- |
| identity | geometry, accepted arch strings, KV formats, capability answers |
| load | `load_geometry`, `load_layer`, `load_drafter`, cache and scratch allocation |
| read | the prefill entry point and the block read steps |
| decode | the per-token entry point, routing, expert work, attention |
| drafter | the drafter step and the guess policy |

The container's host reads the GGUF and builds its unit. Kernels, buffers, scratch layouts, flags
and tuning constants are private to the container.

## Shared surface

What stays shared is third-party, or shell-owned:

- llama.cpp's CUDA adapter, built once: `quantize.cu`, the 20 MMQ template instances,
  `ggml_cuda_host.cu`; and the GDN MMA adapter (`src/kernels/cuda/gdn_mma.*`). These are
  unmodified or minimally adapted upstream code with global symbols; an engine's `mmq.cu` calls
  them through declarations that keep their upstream names.
- the conversation store (`src/core/conversation_*.cpp`), compiled into the shell;
- the GGUF reader, platform path helpers and the serve protocol.

Nothing else in the root kernel surface is compiled into `hyper`. The root `kernels.cu`, `fwht.cu`,
`mmq*`, `fattn*` and `gdn_mma*` files remain only as inputs to the kernel tests until those tests
point at an engine copy; they are not part of the engine binary.

A change to an adapter is shared risk and is measured on all four arches. A change inside one
container is measured on that container only.

## Registries

Each container owns its rows:

| layer | file |
| --- | --- |
| engine | `src/hyper/arch/<arch>/engine.cpp`: `Family`, `kFamilies[]`, `kArchNames[]`, `find_arch` |
| vision | `src/hyper/arch/<arch>/vision_registry.hpp`: `kVisionArchs[]` |
| shell | `src/hyper/shell/dispatch.hpp`: `family_for()` |
| server | `serve/archs.py` |
| new lab | `launcher/newlab/hyperlab/services/archs.py` |
| legacy lab | `launcher/legacy/lab/archs.ps1` |
| presets | `launcher/presets.json` |

Adding an arch touches its container, those rows, the shell dispatch, `tools/make_unity.py` and
`CMakeLists.txt`. It does not touch another container.
