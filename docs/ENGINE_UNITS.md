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

`dev/CMakeLists.txt` creates one static library per family: `hs_qwen35`, `hs_flint`, `hs_inkling2`
and `hs_qwen4`. The `hyper` target links those four and the shell.

Each library compiles the generated wrappers in `src/hyper/shell/gen/<arch>/`, not the arch sources
directly. `tools/make_unity.py` writes one wrapper per source file. One wrapper per file is
deliberate: the CUDA sources keep anonymous-namespace helpers with the same names, and a larger
unity file would make those names collide. A wrapper includes `shell/prelude.hpp` at global scope,
then includes `arch/<arch>/<file>` inside `namespace hs_<arch>`. The `main.cpp` wrapper renames
`main` to `engine_main` and exports `hs_<arch>_entry`.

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

Only the kernel surface in the root of `src/hyper/` is shared by all four containers:

- `kernels.cu`, `fwht.cu`: compiled once into `strata_poly_engine`;
- `mmq.cu`, `mmq.hpp`, `mmq_nvfp4.cu`, `mmq_nvfp4_halves.cu`, `fattn.cu`, `fattn.hpp`,
  `fattn_mma.cuh`, `third_party/records/llama.cpp/patches/fattn-mma.patch`: compiled once into `strata_poly_mmq`;
- `gdn_mma.hpp`, `gdn_mma_control.hpp`: declarations for the GDN MMA path;
- the tests for those files.

The upstream primitives remain shared in `src/kernels`, `src/core`, `src/spec`, `src/platform`,
`include` and the serve protocol. A change in the root kernel surface or an upstream primitive is
shared risk and is measured on all four arches. A change inside one container is measured on that
container only.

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
`dev/CMakeLists.txt`. It does not touch another container.
