# Qwen4 engine unit

This folder is a trimmed copy of the HyperStrata engine that carries one family:
Qwen4, with the GGUF arch string `qwen4exp`. The full engine serves four families
in one binary; this copy was cut to one so the unit can be read, audited and
later built on its own.

Qwen4-35B-A3B is the primary model of the project (owner order, 2026-12-04).

The parent build compiles this folder through the generated wrappers in
`src/hyper/shell/gen/qwen4/`, as the `hyper_qwen4` library that `hyper` links.
`BUILD.txt` is the authoritative source list. This folder carries no
`CMakeLists.txt` of its own, and one is not needed.

## Counts, from a listing on 2026-12-09 after the T4 runtime split

| item | count |
| --- | ---: |
| files total | 238 |
| source and document files (excluding `BUILD.txt`) | 237 |
| compiled sources | 101 |
| headers | 125 |
| Markdown documents | 11 |
| `BUILD.txt` | 1 |

The 101 compiled sources are 78 C++ and 23 CUDA; every code file is compiled.
The QSA device bodies live in `attention/qsa/` (`pool.cu`, `score.cu`,
`select.cu`, `cache.cu`). The 23 test and bench files, which live
under `tests/engines/qwen4/`, are 21 registered against this folder, one manual
tool with no target and one hand-run harness with no target. `FILES.md` carries
the per-file listing and the line counts.

## Layout

| path | what |
| --- | --- |
| `qwen4.hpp` | the unit's interface; stays at the engine root |
| `runtime/` | host: the engine, runtime state, dev metrics and policy headers |
| `runtime/cli/` | the entry point, the serve loop, the session, argv and the environment twins |
| `runtime/engine/` | the split of the engine host (load, prompt, decode, experts, stage, kv, graphs), with `experts/` and `load/` split again |
| `runtime/net_load/` | the AUTO memory policy, class table, balancer, batch sizes, transfer scheduler, arbiter, fit/solver and traffic arithmetic |
| `model/` | the unit: loader, geometry, trunk, attention, block, MTP, layout, math, metadata, replay, profiler |
| `hyper_connections/` | the two hyper-connection passes |
| `ple/` | the PLE n-gram table's public surface and batched block |
| `ple/reader/`, `ple/block/`, `ple/prefetch/` | the streaming reader, the row maths and the prefetch ring |
| `attention/` | the QSA indexer host, the sparse mask and tiled attention |
| `attention/qsa/` | the QSA device bodies: pool, score, select, cache and the cache-split plan |
| `gdn/` | the fused GDN step |
| `experts/` | the CPU expert path, staging, the shared expert, the row table, the MoE group |
| `experts/policy/` | the adaptive expert-cache policy: value, admission, eviction, predictors |
| `experts/brain/` | the tiered residency brain, the preload planner, the conductor, the heat map |
| `drafter/` | MTP packing, guesses, the draft and suffix drafter |
| `kernels/misc/`, `kernels/gdn/`, `kernels/mmq/`, `kernels/native/`, `kernels/iq/`, `kernels/verify/` | the kernel groups: general kernels and FWHT, GDN MMA, MMQ and NVFP4, native MMVQ, i-quants, the verify window |
| `cache/` | the conversation store, spill and cache policy |
| `cache/kv_host/` | the host KV tier: page table, arena, prefix index, LRU, draft ring, park store |
| `cache/disk/` | the cold stores: expert file, parked KV pages, NVMe queue, bounce buffer |
| `platform/` | device, GPU lane and its tier table, emulation switch, memory, UTF-8 paths, spin pause |
| `vision/` | the image encoder, its registry and the mRoPE row map |
| `artifact/` | the GGUF reader, split shards and the family tag |
| `spec/` | the draft policy and the suffix drafter |
| `shell/` | the shared prelude the generated wrappers include |
| `tests/engines/qwen4/model/`, `tests/engines/qwen4/kernels/`, `tests/engines/qwen4/host/`, `tests/engines/qwen4/tools/` | the 23 test, bench and parity files |
| `BUILD.txt` | the 101 compiled sources, in wrapper order |

## What the unit owns

- the loader, geometry, trunk loop and output rows (`model/`, `qwen4.hpp`);
- shape refusals (`model/qwen4_layout.hpp`), the GDN host rule
  (`model/qwen4_math.hpp`) and the metadata refusals (`model/qwen4_meta.hpp`);
- hyper-connections, PLE reader and block, QSA indexer, sparse and tiled
  attention, the fused GDN step, MTP packaging, the shared-expert kernel, the
  GDN MMA kernel and the profiler;
- block 40, the MTP block, which is not a trunk layer;
- the four Qwen4 device tests (`tests/engines/qwen4/model/qwen4_gdn_test.cu`,
  `tests/engines/qwen4/model/qwen4_attend_mask_test.cu`,
  `tests/engines/qwen4/model/qwen4_attend_flash_test.cu`,
  `tests/engines/qwen4/model/qwen4_kv_fmt_test.cu`), the header-only host tests, and the three
  per-engine quant tests.

## What was removed

Before this sweep, 11 other-arch unit files: `PROVENANCE.md` lists them with the
reason each belonged to another engine. Their registry rows, vision rows and CLI
wiring went with them: `engine.cpp` now has one `Family` value (`kQwen4`) and one
family row, `vision_registry.hpp` holds only the `qwen4exp` row, and
`runtime/cli/main.cpp` opens as a Qwen4 engine.

Wave 2 removed 18 more files that nothing could reach: 14 dead copies of tests
the parent registers from flat `src/hyper/`, and 4 headers with no includer.
`FILES.md` names them and gives the byte counts.

## What stays shared

The engine host and the shared helpers were copied from `src/hyper/` into this
container, one responsibility per file: `runtime/engine.*`, `runtime/cli/*`,
`kernels/misc/kernels.cu`, `kernels/misc/fwht.cu`, the `kernels/mmq/*` files, the
`kernels/iq/iq_kernels*` and `kernels/verify/verify_kernels*` pair,
`experts/cpu_experts.*`, `cache/spill.*`, `vision/*`, `runtime/dev_*`, the policy
headers, `runtime/runtime.hpp`, `cache/conversations.hpp`, `experts/stage_*`,
`kernels/gdn/gdn_mma*`, the `artifact/`, `spec/` and `shell/` copies, and the
shared test and bench files.

There is no `fattn*` file in this folder. `kernels/mmq/mmq.hpp` is the full MMQ
facade, not a forwarding stub.

## How it loads and runs

1. `Engine::load` opens the split-GGUF shards through `artifact/`; the 10.73 GiB
   PLE table is located, not read.
2. `Qwen4::load_geometry()` reads the `qwen4exp` shape through
   `model/qwen4_layout.hpp` and refuses the first wrong or missing key by name.
3. Block 40 resolves as an optional MTP head (`plan_nextn`): absent loads
   trunk-only with the drafter off, one printed line saying so.
4. The PLE table opens read-only, `HYPER_PLE_MMAP=0` selects the unbuffered
   positioned reader, and the table is never held whole in RAM or VRAM.
5. Two load passes size then fill the arena; `alloc_caches()` sizes the KV, GDN
   and indexer caches, and `assign_scratch()` lays the scratch over one arena.
6. `runtime/cli/main.cpp` prints `READY <context> stop`. Decode then runs, per block,
   the hyper-connection read, GDN or QSA attention, the second hyper-connection
   pass and the MoE; block 40 runs only when the drafter is on.

The KV cache is q4_0 by default and the shipped context is 131072. Speed is read
from the engine's own line, `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`.

## Why the design is this way

One family per folder, and duplication over sharing. The engine keeps its own
loader, attention, experts, KV and drafter so that a change for Qwen4 cannot move
another engine, and so that no generic path has to serve two models' shapes. The
only things it takes from outside its own folder are the pinned llama.cpp import
and the host conversation store, both named in `ISOLATION.md`.

## The doc set

| file | what it answers |
| --- | --- |
| `README.md` | what this engine is, what it owns, how it loads and runs, why the design is this way |
| `MODEL.md` | the model: every shape, tensor, quant, graph, and byte total this engine runs |
| `ARCHITECTURE.md` | module boundaries and the load, decode and prefill data flow |
| `FILES.md` | the inventory: every file, its size and its role |
| `ISOLATION.md` | exactly what this engine may include, and what proves it |
| `PROVENANCE.md` | what came from upstream, which commit, and what we changed |
| `AGENTS.md` | the rules and the traps that produce fluent wrong text if copied |
| `GAP.md` | open gaps, with ids and states |
| `SUPPORT.md` | quant and lane coverage; PENDING where unmeasured |
| `BENCH.md` | measured numbers only, each from a real run |
| engine-local task notes | the open work queue, with an owner tag per item; not part of the shipped tree |

A doc that names a deleted file, or a number no run produced, is a defect.

## Pending

- The conversation store's sources, `src/hyper/host/conversation_file.cpp` and
  `conversation_memory.cpp`, are compiled by the shell, not by this unit
  (`PROVENANCE.md` records the call as debt).
- The family row grants q8_0 and fp16 KV while the workspace record says Qwen4
  runs q4_0 only; unresolved without a run.
- `vision/vision.cpp` no longer carries another family's projector branch, and
  `runtime/engine.hpp` names `HYPER_STAGE_INFO` rather than an arch-specific
  stage variable. The build links `mtmd`/`llama` when vision is on, but no
  picture run is recorded.
- The two untargeted test files (`tests/engines/qwen4/tools/gdn_mma_state_test.cpp`,
  `tests/engines/qwen4/manual/draft_race_test.cpp`) still wait on an owner decision (W4).
- `BENCH.md` has no binary or commit for this unit yet.
