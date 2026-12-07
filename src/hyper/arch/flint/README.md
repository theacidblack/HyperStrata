# Flint container

## What this is

This folder is the Flint engine container, trimmed to one family. It owns Flint
40B-A2.5B: the GGUF arch string `flint`. It is one unit of the one `hyper.exe`;
the other families live in their own folders and their files are not here.

It is not a separate repository
and not a separate binary. The parent `CMakeLists.txt` builds this folder
through the generated wrappers in `src\hyper\shell\gen\flint\`.

Status: there is no `CMakeLists.txt` in this folder. The parent's wrapper loop
(`hyper_flint`) is the build entry, and it compiles the 23 sources `BUILD.txt`
names.

## What it owns

One model family and everything its path touches: the unit (`class Flint` in
`flint.hpp`, its `Block` per layer, every override), the loader and its shape
checks, attention with its per-layer flags and window ring, the dense and routed
expert paths, the KV rules, its flags and defaults. It does not own the
conversation store (`hyper/host/`) or the serve protocol; the CLI is the frame in
`runtime/main.cpp`, carried with the folder because every engine needs one.

## How a run goes

1. The shell opens the GGUF and picks the `flint` row; `Flint::load_geometry()`
   reads the shape, checks it, and applies the metadata rules in
   `runtime/meta_policy.hpp`.
2. `load_layer()` runs twice per layer: pass 0 sizes the arena, pass 1 uploads the
   weights. Nothing allocates or launches on pass 0.
3. `alloc_caches()` lays out the KV (q4_0 by default), `assign_scratch()` sizes the
   per-token and prompt-batch scratch.
4. Decode and prefill each run the same layer order; the difference is `attend`
   for one row against `attend_batch` for many.
5. `ARCHITECTURE.md` has the buffers, the byte counts and the kernel inventory.

## Why this shape

Each engine is a sealed folder so one engine's tuning cannot move another's speed,
and so an engine can be read without the other three. Duplication is deliberate:
a shared kernel is a blast radius, and a copy can be changed for this model alone.
The only things outside the folder are the shell's conversation store, the pinned
llama.cpp import and the CUDA toolkit; `ISOLATION.md` says exactly which.

## Layout

| path | what |
| --- | --- |
| `runtime/` | the host frame: `main.cpp`, `engine.cpp`/`.hpp`, `runtime.hpp`, the CLI and environment helpers, `dev_*` |
| `model/` | `flint.cpp`, this unit's layers |
| `kernels/` | the CUDA primitives: `kernels.cu`, `fwht.cu`, `mmq*`, `native_mmvq.cu`, `iq_kernels.cu`, `verify_kernels.cu`, `gdn_mma.cu`, the `.cuh` helpers and the `gdn_mma*` headers |
| `artifact/` | the GGUF reader, the split reader and the family table |
| `core/` | the host policy headers the frame reads |
| `experts/`, `cache/`, `drafter/`, `platform/`, `vision/`, `spec/` | the expert, conversation-store, drafter, device/memory, vision and spec modules |
| `shell/` | `prelude.hpp`, the one header every generated wrapper includes first |
| `tests/host/`, `tests/kernels/`, `tests/bench/`, `tests/manual/` | 8 files: 5 named by a root target, 3 manual tools |
| `flint.hpp` | the unit's header, at the folder root |
| `BUILD.txt` | the 23 sources the parent compiles |
| `AGENTS.md` | container rules |
| `ARCHITECTURE.md` | load order, buffers, layer path |
| `BENCH.md` | bench pin; all PENDING |
| `FILES.md` | what every file here is |
| `GAP.md` | open gaps with ids |
| `ISOLATION.md` | what leaves the folder, and what still names another engine |
| `PROVENANCE.md` | what came from where |
| `README.md` | this file |
| `SUPPORT.md` | quant, asset and lane coverage |
| `TODO.md` | open work with owner tags |

The unit's own files are `model/flint.cpp` and `flint.hpp`. There is no dedicated Flint
unit test; `tests/host/meta_policy_test.cpp` pins this unit's four metadata rules and
needs no card, and `tests/kernels/iq1s_parity_test.cpp` needs a card.

## The docs

| doc | it answers |
| --- | --- |
| `README.md` | what this engine is, what it owns, how it loads and runs, and why |
| `ARCHITECTURE.md` | module boundaries and data flow |
| `FILES.md` | the inventory: every file, what it is, what was cut |
| `ISOLATION.md` | exactly what this engine may include, and what still names another engine |
| `PROVENANCE.md` | what came from where, and why it was adapted |
| `AGENTS.md` | the rules and the traps that break silently |
| `GAP.md` | open gaps with ids |
| `SUPPORT.md` | quant, asset and lane coverage, PENDING where unmeasured |
| `BENCH.md` | numbers only from a real run, PENDING otherwise |
| `TODO.md` | open work with owner tags |

A doc that names a deleted file, or a number no run produced, is a defect.

## Removed

Every file for the other three engines was deleted, along with the shared copies
that used to sit at this folder's root. The per-family list is in `FILES.md`
section 2; the names are kept there because a file inventory has to say what is
no longer on disk.

Cut 2026-12-07: 22 files no build and no test reached. Three headers
(`core/progress.hpp`, `kernels/bf16_bits.hpp`, `kernels/gdn_mma_control.hpp`), six
host-test copies, and the thirteen kernel-test copies. Each one duplicated a file
that a root target already compiles, or was included by nothing. The list and the
evidence are in `FILES.md` section 2. The folder keeps 107 files, 96 of them
source or header, 93 of those reachable from the build.

## What remains shared

- `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq*.cu`,
  `kernels/iq_kernels.cu`, `kernels/verify_kernels.cu` and the
  `kernels/gdn_mma*` kernels: copies of the shared CUDA primitives, compiled here
  per engine through the wrappers.
- The engine frame: `runtime/engine.cpp`/`.hpp`, `runtime/main.cpp`, `runtime/dev_*`,
  `vision/vision*`, `cache/spill.*`, `experts/cpu_experts.*`, the conversation store
  and the policy headers.

## Pending

- Several shared comments still name other engines; `ISOLATION.md` section 4 lists
  them. The `--help` text no longer does.
- No bench number exists; `BENCH.md` is PENDING.

## Isolation rule

Editing a file here must not change another family. No file here may include
another family's unit header. The only shared entries are the CUDA toolkit and the pinned llama.cpp tree.
