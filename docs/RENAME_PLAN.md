# Rename record: `strata` / `poly` -> `hyper`

Status: applied in the tree. This page replaces the earlier planning table; that plan was written
before the work and its old/new columns were the same name, so it is kept only as history.

## What changed

| old | new |
| --- | --- |
| `include/strata/` | `include/hyper/` |
| `#include "strata/..."` | `#include "hyper/..."` |
| `namespace strata` / `namespace strata::poly` | `namespace hyper` |
| `strata::poly::<arch>` | `hyper::<arch>` |
| `hs_<arch>` (wrapper namespace) | `hyper_<arch>` |
| `strata_*` / `strata_poly_*` (targets, helpers) | `hyper_*` |
| `STRATA_*` (environment and compile definitions) | `HYPER_*` |
| `HYPER_POLY_*` (kernel-family switches) | `HYPER_*_KINDS` / `HYPER_*_KERNELS` (uniquely named) |
| `strata_tokenizer.py`, `strata_bench.py`, `strata_mcp.py`, `strata_pack.py` | `hyper_tokenizer.py`, `hyper_bench.py`, `hyper_mcp.py`, `hyper_pack.py` |
| `strata_vision.cpp` | `hyper_vision.cpp` |
| `--engine poly` | `--engine hyper` |
| `"strata_mcp"` request field | `"hyper_mcp"` |

## What deliberately did not change

- The product name `HyperStrata`.
- External repository ids: `strata-engine/...` (Hugging Face), `eddoursul/Strata`, `Niko1221/Strata`,
  `VecSzn/PolyStrata`. They are other people's names and appear in attribution or file ids.
- The historical `Strata` / `PolyStrata` paragraph in `README.md`'s Third parties section.
- The `.strata` pack extension and the `Qwen4-35B-A3B-Strata` repo id in a survey table; both name
  external artefacts.

## Build settings

Every build path passes `-DHYPER_ENABLE_CUDA=ON` (and `-DHYPER_ENABLE_VISION=ON` where pictures are
wanted). The retired `-DSTRATA_ENABLE_CUDA` is not read any more: a build tree configured with it is a
CPU-only tree. When a build tree predates this rename, delete it; CMake will otherwise replay its old
project files.

## Enforcement

- `tests/prod/third_party_provenance_test.py`: every adapted llama.cpp/ggml file is on the record.
- The static suites plus `ctest` are the gate for the rename; no engine's tests were edited to pass.

## Files removed

- `tools/polystrata_names.py` and its test: a tool that rewrote the old project name into this tree,
  meaningless now that the tree is Hyper.
- `tools/test_benchmark_prompt.py`, `tools/test_hyper_prebuilt.py`: they imported retired installer
  modules that no longer exist.
