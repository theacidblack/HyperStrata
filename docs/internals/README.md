# Engine internals

These pages describe opt-in engine paths. They are design notes for people who work on the
kernel code. They are not setup steps, and they do not change a normal run.

Read [../ENGINE.md](../ENGINE.md) first for the options and the memory rules.

| page | path | switch |
| --- | --- | --- |
| [BATCHED_DMA.md](BATCHED_DMA.md) | batched expert uploads | `--pcie-mode dma`, `STRATA_DMA_BATCH=1` |
| [EXCHANGE_ROTATION.md](EXCHANGE_ROTATION.md) | resident expert exchange | `STRATA_EXCHANGE_ROTATE=1` |
| [EXPERTDEC.md](EXPERTDEC.md) | the verify window's expert decode | `STRATA_EXPDEC=1` |
| [KV_PREFETCH.md](KV_PREFETCH.md) | KV upload overlap during prefill | `STRATA_KV_PREFETCH=1` |
| [LOGIT_BIAS.md](LOGIT_BIAS.md) | per-request token biases | `logit_bias` in the request |
| [MESSAGE_BOUNDARY_CACHE.md](MESSAGE_BOUNDARY_CACHE.md) | long chat reuse after an edit | `STRATA_CACHE_MESSAGE_BOUNDARY=1` |
| [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) | the small-batch matvec table | `STRATA_MMVQ_IL=0` turns it off |
| [PREFILL_HEAD_ALIAS.md](PREFILL_HEAD_ALIAS.md) | output head VRAM during prefill | `--prefill-head-alias` |
| [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md) | a checkpoint near the prompt end | `--prompt-cache-tail` |
| [QSAROWS.md](QSAROWS.md) | QSA block scores in registers | `STRATA_QSA_ROWS=1` |

## Ground rules for these paths

- A switch is off by default unless the page says otherwise.
- An opt-in path must produce the same bits as the default path, unless the page states that the
  answer can move.
- A switch lands only when two runs of the same binary, one with the switch and one without,
  show that the switch costs nothing when off.
- A speed change is a measurement on this PC. It is not a promise.

Some pages compare against AMD, HIP or Metal. This tree is CUDA only. Treat those passages as
history from the parent project, not as a supported path.
