# The engine tree

`src/hyper` is the engine host and the four arch units that `hyper.exe` carries. This page explains
the architecture we are building toward, why, and what is true today. The rules an agent must
follow are in `AGENTS.md` beside this file.

## The model: one binary, four containers

There is one process, one CLI, one serve protocol, and one binary. Inside it, each arch is treated
as its own container: it owns a directory, its own code, its own kernels, its own constants, its own
tests, and its own build target. Nothing in one container may reach into another, and nothing done
inside one may change how another performs.

    src/hyper/
      arch/qwen35/      Qwen3.6 and its fine-tunes
      arch/flint/       Flint 40B-A2.5B
      arch/inkling2/    Inkling-2-Mini, including the loop layout
      arch/qwen4/       Qwen4 35B-A3B
      core/             host, registry, shared kernels, platform, vision, protocol

The containers meet at exactly two places: the `Engine` virtual interface, and one registry row per
layer. There is no third door.

## Shared files are a blast radius

Duplication is allowed and often preferred. Two containers may hold near-identical copies of a
kernel, and they may diverge the moment their models need different shapes, tiles, quants or
precision. A shared file is a blast radius: a change there lands in four engines at once, including
the one nobody was testing.

So the shared layer is deliberately thin, and every file in it earns its place by being invariant:
the GGUF reader, the platform shims, the conversation store, the serve protocol, the host and the
registry. Everything else - kernels, expert cache, staging, loss scaling, vision glue - starts
shared only because it happens to be used twice today, and moves into a container the first time one
arch needs it to behave differently. When that happens, copy it, do not parameterise it.

The test is simple: if a change for one arch could slow another, the file is too shared.

## Freeze and guard

A container is finished when it hits its target, and finished means guarded, not forgotten. Each
container keeps a `BENCH.md` with its pinned numbers, the binary and date, the prompt and the config.
A pinned bench fails if the number moves. Then tuning moves to the next container.

The rule that makes this safe: a change inside one container runs only that container's tests and
bench. A change in a shared file runs the bench of every container that links it - which is exactly
why the shared layer stays small, and why copying a file into a container is the normal answer
rather than a last resort. The target set is a handful of engines, each at its best, each guarded;
not a fleet that has to be re-tuned together.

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

## What is true today

The units are not yet in per-arch directories. All 81 files sit flat in `src/hyper`, with a
per-arch prefix instead of a directory:

| family | files |
| --- | --- |
| Qwen3.6 | `qwen35.cpp`, `qwen35.hpp` |
| Flint | `flint.cpp`, `flint.hpp` |
| Inkling 2 | `inkling2.cpp`, `inkling2.hpp`, `inkling2.cu`, `inkling2_kernels.hpp` |
| Qwen4 | `qwen4.cpp`, `qwen4.hpp`, and its helper files: `qwen4_hc`, `qwen4_ple`, `qwen4_ple_block`, `qwen4_qsa`, `qwen4_attend_mask`, `qwen4_gdn`, `qwen4_mtp`, `qwen4_layout`, `qwen4_math` |

Shared today: `engine.cpp/.hpp`, `main.cpp`, `kernels.cu`, `mmq*`, `fattn*`, `cpu_experts.*`,
`spill.*`, `vision.*`, `conversations.*`, `runtime.hpp`, and the host tests.

So isolation is enforced by ownership and by `tools/check_boundary.py`, not by the filesystem. That
is the gap the move closes. It is planned in `RAW/plan/qwen4-2026-12-04/MODULARIZE.md` and it lands
as a move-only commit, verified by per-file blob hashes plus a clean build and the full test suite.

## The interface

An arch unit implements the `Engine` virtuals declared in `engine.hpp`: geometry and refusal,
`load_layer`, `load_drafter`, the prefill and decode entry points, the block read and attend steps,
the drafter step, and the capability answers the host asks for. Everything else - kernels, buffers,
scratch layouts, flags, tuning constants - is private to the unit.

The host does not know a model name. It reads the GGUF, looks the architecture string up in the
one registry, constructs the unit, and calls the interface.

## Adding an arch

1. A directory under `arch/`, a unit, and its own tests.
2. One row in each registry: `engine.cpp`, `serve/archs.py`, the legacy lab table, the new lab
   table.
3. A page under `docs/models/`.
4. No edit to another arch's files. If it needs one, the design is wrong.
