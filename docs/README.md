# Documentation

Start with the front page: [../README.md](../README.md).

## Guides

| file | load it when |
| --- | --- |
| [INSTALL.md](INSTALL.md) | you want the click-by-click path on Windows for a PC that never built anything |
| [INSTALL-LINUX.md](INSTALL-LINUX.md) | you want the click-by-click path on Linux: driver, CUDA apt repo, packages, first run |
| [QUICKSTART.md](QUICKSTART.md) | you want the one-page path from a bare PC to a running model |
| [BUILD-WAYS.md](BUILD-WAYS.md) | you need the three build routes, each with a Windows and a Linux page |
| [GPU_LANES.md](GPU_LANES.md) | you need the card lanes, the status of each, or the one CUDA toolkit table |
| [ENGINE.md](ENGINE.md) | you need the engine's options, memory rules or KV format |
| [REGISTRY.md](REGISTRY.md) | you need the GGUF arch strings, family names or unit files |
| [MODELS.md](MODELS.md) | you need the model list, the file sizes or the support status |
| [BENCH.md](BENCH.md) | you need a recorded run or the test rules |
| [BUILD.md](BUILD.md) | you build the engine by hand |
| [LAUNCHERS.md](LAUNCHERS.md) | you write a launcher, a tokenizer pack or a server config |
| [MAINTENANCE.md](MAINTENANCE.md) | you update the engine, move the install, run two copies, or uninstall |
| [SUPPORT.md](SUPPORT.md) | you need to report a bug, with the right diagnostics |

## For developers

These pages are for people changing the engine; a user does not need them.

| file | what it is |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | how the tree is organised and where a change belongs |
| [PORTING.md](PORTING.md) | how to add a model family: the container, the registries, the tests, the verification matrix |
| [ENGINE_UNITS.md](ENGINE_UNITS.md) | the four arch containers, the shell and the shared kernel surface |
| [RENAME_PLAN.md](RENAME_PLAN.md) | the planned one-name migration |

## Model pages

One page per model name in [MODELS.md](MODELS.md). They are English only.

| file | model |
| --- | --- |
| [models/qwen36.md](models/qwen36.md) | Qwen3.6-35B-A3B |
| [models/tiel.md](models/tiel.md) | Cyber-Tiel Coder 35B-A3B |
| [models/flint.md](models/flint.md) | Flint 40B-A2.5B |
| [models/inkling2.md](models/inkling2.md) | Inkling-2-Mini |
| [models/qwen4.md](models/qwen4.md) | Qwen4-35B-A3B |

## Engine internals

These pages describe opt-in engine paths. They are design notes, not setup steps. Start with
[internals/README.md](internals/README.md).

| file | what it covers |
| --- | --- |
| [internals/BATCHED_DMA.md](internals/BATCHED_DMA.md) | batched expert uploads |
| [internals/EXCHANGE_ROTATION.md](internals/EXCHANGE_ROTATION.md) | resident expert exchange |
| [internals/EXPERTDEC.md](internals/EXPERTDEC.md) | the verify window's expert decode |
| [internals/KV_PREFETCH.md](internals/KV_PREFETCH.md) | KV upload overlap during prefill |
| [internals/LOGIT_BIAS.md](internals/LOGIT_BIAS.md) | per-request token biases |
| [internals/MESSAGE_BOUNDARY_CACHE.md](internals/MESSAGE_BOUNDARY_CACHE.md) | long chat reuse after an edit |
| [internals/MMVQ_IL_TABLE.md](internals/MMVQ_IL_TABLE.md) | the small-batch matvec table |
| [internals/PREFILL_HEAD_ALIAS.md](internals/PREFILL_HEAD_ALIAS.md) | output head VRAM during prefill |
| [internals/PROMPT_CACHE_TAIL.md](internals/PROMPT_CACHE_TAIL.md) | a checkpoint near the prompt end |
| [internals/QSAROWS.md](internals/QSAROWS.md) | QSA block scores in registers |

## Other

| file | what it is |
| --- | --- |
| [RELEASE-v0.2.0.md](RELEASE-v0.2.0.md) | the current release note |
| [RELEASE-v0.1.0.md](RELEASE-v0.1.0.md) | the first release note, kept as history |
| [monitoring/prometheus.yml](monitoring/prometheus.yml) | a scrape example for `/metrics` |
| [monitoring/grafana-strata.json](monitoring/grafana-strata.json) | a Grafana dashboard for the metrics |

## Rules for these pages

- One fact per sentence.
- A number carries a date and a file.
- An unmeasured item says PENDING.
- A page does not repeat a number from another page. It links to it.
