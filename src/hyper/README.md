# The engine tree

`src/hyper` holds the shell of `hyper.exe` and the four family containers it runs. There is no
shared engine code here: each container compiles its own. The rules an agent must follow are in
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
      *.cu, *.cpp       kernel tests' input; not compiled into hyper.exe

The build in `CMakeLists.txt` makes one static library per family, `hyper_qwen35`, `hyper_flint`,
`hyper_inkling2` and `hyper_qwen4`, and links them into the `hyper` target. Each library compiles the
generated wrappers in `shell/gen/<arch>/`, not the arch sources directly. `tools/make_unity.py`
emits the wrappers: one per source file, because the CUDA files keep anonymous-namespace helpers
with the same names and a larger unity file would collide. A wrapper includes `shell/prelude.hpp`
at global scope, then includes `arch/<arch>/<file>` inside `namespace hyper_<arch>`. The `main.cpp`
wrapper renames `main` to `engine_main` and exports `hyper_<arch>_entry`.

The shell itself is small. `shell/main.cpp` reads `--arch`, else the model's
`general.architecture`; `shell/dispatch.hpp` maps the GGUF string or the short name to one family;
`shell/entries.hpp` declares the four entry points. The shell includes no engine header and sees
no container internals. Everything after that call runs inside the container's own namespace.

## What remains in the root, and why

| file | why it is here |
| --- | --- |
| `kernels.cu`, `fwht.cu`, `mmq*`, `fattn*` | test inputs only; each container has its own compiled copy |
| `gdn_mma.hpp`, `gdn_mma_control.hpp` | the GDN MMA declarations and control |
| `*_test.cu`, `*_test.cpp` | tests for the files above, registered by the parent build |
| `README.md`, `AGENTS.md` | the documents for this folder |

Every container carries its own copies of the files that were once flat here: `engine.cpp`,
`engine.hpp`, `main.cpp`, `dev_*`, `cpu_experts`, `spill`, `vision`, the policy headers, its unit
(`qwen35.cpp`, `flint.cpp`, `inkling2.cpp`, `qwen4.cpp` and their helpers), its kernels, its
quantized products, its device and memory layer and its drafter policy. Those copies are compiled
inside that container's namespace and are not shared.

The only shared compiled code is third-party: llama.cpp's `quantize.cu`, its MMQ template
instances and `ggml_cuda_host.cu`, and the GDN MMA adapter. The shell compiles the conversation
store.

## The container skeleton

Every container uses the same skeleton, so a new family is a copy of it with its own model
files, not a new layout. A module that means the same thing is always spelled the same way.

    arch/<arch>/
      <arch>.hpp        the unit's public face; the only source at the folder root
      AGENTS.md ARCHITECTURE.md BENCH.md FILES.md GAP.md ISOLATION.md
      PROVENANCE.md README.md TODO.md
      BUILD.txt         the sources this engine compiles
      CMakeLists.txt    the folder's own build description (inert to the parent)
      runtime/          process entry, Engine frame, CLI, policy headers, telemetry
      model/            the family unit: loader, geometry, trunk, family rules
      kernels/          the CUDA primitives this engine compiles
      platform/         device, GPU lane, host/device memory

The modules a model actually has keep fixed names too:

      attention/        its own attention kernel, when it has one
      experts/          routed experts, hints and staging
      cache/            conversation store, spill, cache policy
      drafter/          draft policy, drafter, guess rule
      vision/           image encoder and its registry row

Anything else is an engine-specific subsystem and gets one directory named after that
subsystem (`hyper_connections/`, `ple/`, `gdn/`). There are no synonyms: `host/`, `frame/`,
`matmul/`, `devlog/`, `conversation/` and `speculation/` do not name a place in this tree.
Something that means runtime lives in `runtime/`.

Everything that proves an engine, from a host gate to a hardware parity test, lives in
`tests/engines/<arch>/` in the test tree, in the same module names as the engine. A container
holds no test and no bench.

A new arch copies the skeleton, fills `model/`, adds the optional modules its model needs, and
lists its sources in `BUILD.txt`. The parent build needs no new structure.
`tests/prod/arch_container_test.py` enforces the skeleton.

## Shared files are a blast radius

Duplication is allowed and often preferred. Two containers may hold near-identical copies of a
file, and they may diverge the moment their models need different shapes, tiles, quants or
precision. A shared file is a blast radius: a change there lands in four engines at once, including
the one nobody was testing.

So the shared layer is deliberately thin. Each container compiles its own kernels, products,
device layer and policy; the only shared compiled code is the upstream adapter, which is not ours
to specialise. Third-party headers, the GGUF reader and the serve protocol stay common because
they are not engine behaviour.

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
2. Write its source list to `arch/<arch>/BUILD.txt` (one path per line, relative to the folder),
   then run `python tools/make_unity.py --all`.
3. Add `hyper_<arch>` to `_hyper_arches` in `CMakeLists.txt`.
4. Add the name to `shell/dispatch.hpp` and its entry to `shell/entries.hpp` and
   `shell/main.cpp`.
5. One row in each registry: `arch/<arch>/engine.cpp`, `arch/<arch>/vision_registry.hpp`,
   `serve/archs.py`, and the lab tables.
6. A page under `docs/models/`.
7. No edit to another arch's files. If it needs one, the design is wrong.
