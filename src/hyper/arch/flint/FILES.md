# Flint file inventory

Derived by listing this folder. Nothing here is guessed.

At the root: 72 files. 64 are engine sources (19 `.cpp`, 18 `.cu`, 1 `.cuh`,
26 `.hpp`), 7 are docs and 1 is `CMakeLists.txt`. `deps\` holds 359 files.

## 1. Unit files (Flint)

| file | class | pulled in by |
| --- | --- | --- |
| `flint.cpp` | unit source | `hs_flint_unit` in `CMakeLists.txt` |
| `flint.hpp` | unit header | `flint.cpp:3`, `engine.cpp` |

There is no dedicated Flint unit test in this folder. `sink_attend_test.cu` is
the closest: a manual hardware check of the attention shape (heads, sinks,
window ring).

## 2. Removed from this folder

Every file for the other three families was deleted. None remains:

| family | deleted |
| --- | --- |
| Qwen3.6 | `qwen35.cpp`, `qwen35.hpp`, `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp` |
| Inkling 2 | `inkling2.cpp`, `inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp`, `ink_kv_fmt_test.cu` |
| Qwen4 | the 35 `qwen4*` files, including `qwen4_ple.*` and the four `qwen4_*_test.cu` |

The code that named those files was trimmed in this copy as well: `engine.cpp`
now has `enum class Family { kFlint }` and one registry row; `vision_registry.hpp`
holds the `flint` row only; `main.cpp` no longer includes or calls the Qwen4 PLE
table. This trim is local to the copy; the parent builds the copy through
`src/hyper/shell/gen/flint/`.

The five `gdn_mma*` files stayed: they carry no family prefix and are part of the
shared GDN MMA kernel path compiled from `kernels.cu` under
`STRATA_POLY_GDN_MMA`. Flint's own model does not use GDN.

## 3. Shared engine sources present

`main.cpp`, `engine.cpp`/`.hpp`, `dev_env.*`, `dev_log.*`, `dev_steps.*`,
`cpu_experts.*`, `cpu_pin_list.hpp`, `kernels.cu`, `fwht.cu`, `spill.*`,
`vision.cpp`/`.hpp`, `vision_registry.hpp`, `conversations.hpp`, `guesses.hpp`,
`stage_copy.hpp`, `stage_plan.hpp`, `runtime.hpp`, `cache_policy.hpp`,
`read_policy.hpp`, `env_policy.hpp`, `expert_hint.hpp`, `main_cli_env.hpp`,
`subsystem_log.hpp`, `halves_policy.hpp`, `fattn.cu`/`.hpp`, `fattn_mma.cuh`,
`mmq.cu`/`.hpp`, `mmq_nvfp4.cu`, `mmq_nvfp4_halves.cu`, and the `gdn_mma*`
files.

`kernels.cu`, `fwht.cu`, `mmq*.cu` and `fattn.cu` are copies of the shared CUDA
primitives. In the current milestone the parent compiles each once, in
`strata_poly_engine` and `strata_poly_mmq`; `CMakeLists.txt` here compiles no
`.cu` file at all.

## 4. Tests and benches present

22 files: a name ending `_test.*` or `_bench.*`, plus `expert_parity.cpp`.

| file | notes |
| --- | --- |
| `sink_attend_test.cu` | the closest to a Flint test; manual, needs a card |
| `attend_test.cu`, `fattn_test.cu`, `fdec128_test.cu`, `fwht_test.cu` | shared attention and Hadamard |
| `gemm_small_test.cu`, `mmq_tiles_test.cu`, `mxfp4_test.cu`, `norm_q8_test.cu` | shared kernels |
| `kv_q8_test.cpp`, `store_rot_test.cu` | shared KV and rotation |
| `route_test.cu`, `expert_parity.cpp` | shared routing and expert parity |
| `gdn_mma_control_test.cpp`, `gdn_mma_state_test.cpp`, `gdn_mma_test.cu` | shared GDN MMA path |
| `conversations_test.cpp`, `guesses_test.cpp`, `stage_copy_test.cpp`, `workers_test.cpp`, `draft_race_test.cpp` | shared host helpers |
| `draft_cpu_bench.cpp` | shared bench |

## 5. Deps inventory

`deps\` is a copied snapshot of the shared headers and sources. 359 files,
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

`deps\src\ngram` is present. Earlier audits reported it missing.

`deps\` is an inert snapshot: nothing here compiles it and it is not on any
include path in the milestone build. The live `strata/...` headers resolve in the
parent's `dev/include` tree, and the container is compiled through the generated
`src/hyper/shell/gen/flint` wrappers, not through this folder's `CMakeLists.txt`.

## 6. Notes

- Shared files still name other families in comments: `engine.cpp`, `engine.hpp`,
  `mmq_nvfp4_halves.cu`, `fattn_test.cu`, `main.cpp`, `fattn.cu`,
  `halves_policy.hpp`, `fdec128_test.cu`, `kernels.cu`, `mmq.cu`,
  `subsystem_log.hpp`, `vision_registry.hpp`.
- `main.cpp:1` still says the binary is "Qwen3.6, Flint and Inkling 2".
- `vision_registry.hpp:50` still says the help joins "qwen35moe and Inkling 2",
  although the table now holds the `flint` row only.
- The stage switches are family-neutral now: `STRATA_STAGE_INFO`,
  `STRATA_STAGE_LOG`, `STRATA_STAGE_GROUP_MAX` in the shared staging code
  (`engine.cpp:8056`, `8104`, `8178`, `8182`) and `STRATA_NVFP4_HALVES` in
  `mmq_nvfp4_halves.cu`. The Inkling 2V projector case is gone from
  `vision.cpp`.
