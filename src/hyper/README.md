# The engine tree

`src/hyper` holds the shell of `hyper.exe`, the four family containers it runs, and the small
kernel surface that is still compiled once for all four. The rules an agent must follow are in
`AGENTS.md` beside this file.

## The binary: one shell, four containers

`hyper.exe` is one process, one CLI, one serve protocol and one binary. The shell picks the
container; the container then runs its own full copy of the engine, including its own `main.cpp`,
`engine.cpp`, loader, kernels, constants and tests.

    src/hyper/
      shell/            main.cpp, dispatch.hpp, entries.hpp, prelude.hpp
      shell/gen/<arch>/ generated wrappers, one translation unit per container source file
      arch/qwen35/      Qwen3.6 and its fine-tunes
      arch/flint/       Flint 40B-A2.5B
      arch/inkling2/    Inkling-2-Mini, including the loop layout
      arch/qwen4/       Qwen4 35B-A3B
      kernels.cu, fwht.cu, mmq*, fattn*, gdn_mma*   shared kernel surface, compiled once

The build in `dev/CMakeLists.txt` makes one static library per family, `hs_qwen35`, `hs_flint`,
`hs_inkling2` and `hs_qwen4`, and links them into the `hyper` target. Each library compiles the
generated wrappers in `shell/gen/<arch>/`, not the arch sources directly. `tools/make_unity.py`
emits the wrappers: one per source file, because the CUDA files keep anonymous-namespace helpers
with the same names and a larger unity file would collide. A wrapper includes `shell/prelude.hpp`
at global scope, then includes `arch/<arch>/<file>` inside `namespace hs_<arch>`. The `main.cpp`
wrapper renames `main` to `engine_main` and exports `hs_<arch>_entry`.

The shell itself is small. `shell/main.cpp` reads `--arch`, else the model's
`general.architecture`; `shell/dispatch.hpp` maps the GGUF string or the short name to one family;
`shell/entries.hpp` declares the four entry points. The shell includes no engine header and sees
no container internals. Everything after that call runs inside the container's own namespace.

## What remains in the root, and why

Only files that are genuinely shared by all four containers, and their tests, stay in this folder.

| file | why it is here |
| --- | --- |
| `kernels.cu`, `fwht.cu` | the shared engine kernels, compiled once into `strata_poly_engine` |
| `mmq.cu`, `mmq.hpp` | the MMQ matrix path, compiled into `strata_poly_mmq` |
| `mmq_nvfp4.cu`, `mmq_nvfp4_halves.cu` | the NVFP4 MMQ variants, same target |
| `fattn.cu`, `fattn.hpp` | flash attention, same target |
| `fattn_mma.cuh`, `third_party/records/llama.cpp/patches/fattn-mma.patch` | the MMA form of the same attention path and its patch |
| `gdn_mma.hpp`, `gdn_mma_control.hpp` | the GDN MMA declarations and control |
| `*_test.cu`, `*_test.cpp` | tests for the files above, registered by the parent build |
| `README.md`, `AGENTS.md` | the documents for this folder |

Each container carries its own copies of the files that were once flat here: `engine.cpp`,
`engine.hpp`, `main.cpp`, `dev_*`, `cpu_experts`, `spill`, `vision`, the policy headers, its unit
(`qwen35.cpp`, `flint.cpp`, `inkling2.cpp`, `qwen4.cpp` and their helpers) and its kernels. Those
copies are compiled inside that container's namespace and are not shared.

## Shared files are a blast radius

Duplication is allowed and often preferred. Two containers may hold near-identical copies of a
file, and they may diverge the moment their models need different shapes, tiles, quants or
precision. A shared file is a blast radius: a change there lands in four engines at once, including
the one nobody was testing.

So the shared layer is deliberately thin. The kernel surface above is shared because the first
milestone compiles it once; forking it into each container is the next step, and until then it is
shared risk. Upstream primitives stay shared in `src/kernels`, `src/core`, `src/spec`,
`src/platform`, `include` and the serve protocol. Everything else belongs to one container.

The test is simple: if a change for one arch could slow another, the file is too shared.

## Freeze and guard

A container is finished when it hits its target, and finished means guarded, not forgotten. Each
container keeps a `BENCH.md` with its pinned numbers, the binary and date, the prompt and the config.
A pinned bench fails if the number moves. Then tuning moves to the next container.

The rule that makes this safe: a change inside one container runs only that container's tests and
bench. A change in a shared file runs the bench of every container that links it - which is exactly
why the shared layer stays small, and why copying a file into a container is the normal answer
rather than a last resort.

## Why

- **Performance isolation.** Each arch is tuned for one model. A change made to make Qwen4 faster
  must not be able to slow Qwen3.6. If the files can touch each other, that guarantee is only a
  promise; if they cannot, it is a property.
- **Free parallel work.** With hard boundaries, four people or four agents can work at once, add a
  fifth arch, or rewrite a kernel, without a merge that makes one arch slower by accident.
- **Honest tuning.** "Cached", "batched" and "fused" mean different things per arch. A shared path
  that serves two arches by slowing one is a defect, and directories make that visible.
- **Devices and OS.** A container may carry its own device lanes, quant paths and timing constants,
  so an arch can be the fastest path for its model on the cards it supports, on Windows and Linux,
  without negotiating with the other three.

## The interface

Inside a container, the arch unit implements the `Engine` virtuals declared in that container's
`engine.hpp`: geometry and refusal, `load_layer`, `load_drafter`, the prefill and decode entry
points, the block read and attend steps, the drafter step, and the capability answers the host
asks for. Everything else - kernels, buffers, scratch layouts, flags, tuning constants - is private
to the container.

The container's host does not know a model name. It reads the GGUF, looks the architecture string
up in its own one-row registry, constructs the unit, and calls the interface.

## Adding an arch

1. A directory under `arch/`, a unit, a copy of the engine frame it needs, and its own tests.
2. Add its sources to `ENGINE_CPP`, `ENGINE_CU` and `ARCH_PREFIXES` in `tools/make_unity.py`, then
   run `python tools/make_unity.py --all`.
3. Add `hs_<arch>` to `_hs_arches` in `dev/CMakeLists.txt`.
4. Add the name to `shell/dispatch.hpp` and its entry to `shell/entries.hpp` and
   `shell/main.cpp`.
5. One row in each registry: `arch/<arch>/engine.cpp`, `arch/<arch>/vision_registry.hpp`,
   `serve/archs.py`, and the lab tables.
6. A page under `docs/models/`.
7. No edit to another arch's files. If it needs one, the design is wrong.
