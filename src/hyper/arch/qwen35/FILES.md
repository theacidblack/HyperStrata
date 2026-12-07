# qwen35 file inventory

Derived by listing this folder. Nothing here is inferred from names alone.

At the root: 74 files. 66 are engine sources (20 `.cpp`, 18 `.cu`, 1 `.cuh`,
27 `.hpp`), 7 are docs and 1 is `CMakeLists.txt`. `deps\` holds 359 files.

## 1. Unit files (Qwen3.6)

| file | class | pulled in by |
| --- | --- | --- |
| `qwen35.cpp` | unit source | the unit target |
| `qwen35.hpp` | unit header | `qwen35.cpp:3` |
| `q35_scratch_arena.hpp` | per-token scratch arena | `qwen35.cpp:5`, `q35_scratch_arena_test.cpp` |
| `q35_scratch_arena_test.cpp` | unit test | parent target `poly_q35_scratch_arena_test` |
| `gdn_mma_control.hpp` | GDN MMA opt-in control | `qwen35.hpp:11` |
| `gdn_mma.hpp` | alias over `strata/kernels/gdn_mma.hpp` | `qwen35.cpp` under `STRATA_POLY_GDN_MMA`, `kernels.cu` |

`gdn_mma_test.cu`, `gdn_mma_control_test.cpp` and `gdn_mma_state_test.cpp` are
this unit's GDN tests. `sink_attend_test.cu` is a shared attention check written
for Flint's sink logits; it pins no Qwen3.6 trait.

## 2. Removed from this folder

Every file for the other three families was deleted. None remains:

| family | deleted |
| --- | --- |
| Flint | `flint.cpp`, `flint.hpp` |
| Inkling 2 | `inkling2.cpp`, `inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp`, `ink_kv_fmt_test.cu` |
| Qwen4 | the 35 `qwen4*` files, including `qwen4_ple.*` and the four `qwen4_*_test.cu` |

The code that named those files was trimmed in this copy as well: `engine.cpp`
now has `enum class Family { kQwen36 }` and one registry row, `main.cpp` no
longer includes or calls the Qwen4 PLE table. This trim is local to the copy;
the parent builds the copy through `src/hyper/shell/gen/qwen35/`.

## 3. Shared engine sources present

`main.cpp`, `engine.cpp`/`.hpp`, `dev_env.*`, `dev_log.*`, `dev_steps.*`,
`cpu_experts.*`, `cpu_pin_list.hpp`, `kernels.cu`, `fwht.cu`, `spill.*`,
`vision.cpp`/`.hpp`, `vision_registry.hpp`, `conversations.hpp`, `guesses.hpp`,
`stage_copy.hpp`, `stage_plan.hpp`, `runtime.hpp`, `cache_policy.hpp`,
`read_policy.hpp`, `env_policy.hpp`, `expert_hint.hpp`, `main_cli_env.hpp`,
`subsystem_log.hpp`, `halves_policy.hpp`, `fattn.cu`/`.hpp`, `fattn_mma.cuh`,
`mmq.cu`/`.hpp`, `mmq_nvfp4.cu`, `mmq_nvfp4_halves.cu`.

`kernels.cu`, `fwht.cu`, `mmq*.cu` and `fattn.cu` are copies of the shared CUDA
primitives. In the current milestone the parent compiles each once, in
`strata_poly_engine` and `strata_poly_mmq`; this folder's `CMakeLists.txt`
excludes them for that reason.

## 4. Tests and benches present

23 files: a name ending `_test.*` or `_bench.*`, plus `expert_parity.cpp`.

| file | owner |
| --- | --- |
| `q35_scratch_arena_test.cpp` | this unit |
| `gdn_mma_control_test.cpp` | this unit |
| `gdn_mma_state_test.cpp` | this unit |
| `gdn_mma_test.cu` | this unit |
| `sink_attend_test.cu` | shared check of Flint's sink attention |
| `attend_test.cu`, `fattn_test.cu`, `fdec128_test.cu` | shared attention |
| `fwht_test.cu`, `gemm_small_test.cu`, `mmq_tiles_test.cu`, `mxfp4_test.cu` | shared kernels |
| `kv_q8_test.cpp`, `store_rot_test.cu`, `norm_q8_test.cu` | shared KV and norm |
| `route_test.cu`, `expert_parity.cpp` | shared MoE routing |
| `conversations_test.cpp`, `guesses_test.cpp` | shared store and drafter |
| `stage_copy_test.cpp`, `workers_test.cpp`, `draft_race_test.cpp` | shared host helpers |
| `draft_cpu_bench.cpp` | shared bench |

## 5. Deps inventory

`deps\` is a copied snapshot of the shared headers and sources. It is inert in
the milestone build: not compiled, and not on any include path. 359 files,
4,949,772 bytes.

| subtree | files | bytes |
| --- | ---: | ---: |
| `deps\include\strata` | 163 | 1,177,152 |
| `deps\src\core` | 25 | 374,146 |
| `deps\src\kernels` | 156 | 3,262,174 |
| `deps\src\ngram` | 2 | 53,176 |
| `deps\src\platform` | 5 | 41,512 |
| `deps\src\prefill` | 1 | 5,874 |
| `deps\src\spec` | 7 | 35,738 |
| **total** | **359** | **4,949,772** |

`deps\src\ngram` is present here. Earlier audits reported it missing.

## 6. Notes

- `gdn_mma*` carries no family prefix. It is the shared GDN MMA path, called
  from `qwen35.cpp` and `kernels.cu`, and is kept in this folder.
- Shared files still name other families in comments: `engine.cpp`,
  `engine.hpp`, `kernels.cu`, `fattn.cu`, `main.cpp`, and a few tests. They are
  prose, not code paths.
- The staging switches that still run are read by `engine.cpp` under the
  family-neutral names `STRATA_STAGE_INFO` at 8057, `STRATA_STAGE_LOG` at 8105
  and `STRATA_STAGE_GROUP_MAX` at 8179 and 8183. They are inert for a
  one-family build but still read the environment.
- `vision.cpp` no longer dispatches an Inkling projector type; the Qwen MLP/VL
  cases remain.
- `deps\` is an inert snapshot: it is not compiled, and it is not on any include
  path in the milestone build.
