# Qwen4 engine internals

Container document only. The code named here is not in this directory yet; the modularization
commit moves it here (the workspace modularisation plan, section 4). Until then the same
files sit flat in `src/hyper/`.

The model dossier - file layout, tensor inventory, per-block table, features - is
[`dev/docs/models/qwen4.md`](../../../../docs/models/qwen4.md). It is not repeated here. This page
is the engine side: what loads, in what order, what sits where, which kernel runs when, and what
the engine refuses. Every number is from the real file (`FACTS.md`), a repo path, or a measured
record named inline.

## 1. Entry points and load order

The engine has one family row and one unit constructor:

- `engine.cpp` 1922: family row `kQwen4` -> arch string `qwen4exp`, `q4_0` default, `q8_0` and
  `fp16` opt-in, expert cache on, no cache bias.
- `engine.cpp` 1941: name table `qwen4exp -> Family::kQwen4 -> "Qwen4"`.
- `engine.cpp` 2044: `std::make_unique<Qwen4>()`.

From GGUF open to READY, in order:

1. `Engine::load` opens the file set through the split-GGUF reader. Both shards are opened; the
   10.73 GiB table is located, not read.
2. `Qwen4::load_geometry()` (`qwen4.cpp` 62) runs `load_shape()` and `read_qwen4_shape()` from
   `qwen4_layout.hpp`. Shape and every literal the port expects are checked here; the first bad
   key throws with its name and value.
3. `load_geometry` resolves the draft state: block 40 is on when it carries its `nextn.*`
   tensors (`--no-draft` turns it off), then logs the three drafter states.
4. `STRATA_QWEN4_QSA` is read here (mode 0-3, default 1) and logged.
5. The PLE table is opened here through `PleTable::open` with `kPleDefaultCacheBytes`. The shard is
   mapped read-only, so the rows come from the OS file cache and stay evictable, while the bounded
   row cache keeps what the block needs; `STRATA_PLE_MMAP=0` selects the unbuffered positioned
   reader instead. A mapped gather queues its pages with one `PrefetchVirtualMemory` (Windows) or
   `MADV_WILLNEED` (Linux) before the copy, so a cold gather waits on a batch of reads instead of
   one fault a page; `STRATA_PLE_PREFETCH=0` is the control arm. The open prints one "PLE table
   streamed from ..." line.
   `STRATA_QWEN4_PLE=0` disables block 1's PLE after the open.
6. Two load passes (`engine.cpp` 3840). `begin_pass()` sizes `blocks_`; `load_layer(il)` uploads
   each block's tensors, splitting `attn_qkv_gate` into `q|k|v` and `z`, and `ssm_beta_alpha`
   into beta and alpha. Pass 0 sizes the arena, pass 1 fills it and prints the 10 percent lines.
7. The final mixer is loaded from block 0's visit (`output_hc_up`, `output_hc_down`); the output
   norm is `output_hc_norm.weight`, four streams wide, and the LM head is `output.weight`.
8. `load_drafter()` runs after each pass (the second pass checks it): block 40's nextn tensors
   were loaded by `load_layer`; `check_draft_block()` refuses a block 40 that cannot draft.
9. `alloc_caches()` (`qwen4.cpp` 285) sizes the per-attention KV cache, the GDN state, and the
   indexer cache. The KV format refusal lives here.
10. `assign_scratch()` (`qwen4.cpp` 344) lays the GDN and attention scratch over one arena, then
    the PLE block scratch and the indexer scratch. `shared_scratch()`/`assign_scratch()` are run
    twice, count then fill (`engine.cpp` 4284-4289).
11. `main.cpp` prints `READY <context> stop` (line 1160) after the engine reports its one profile
    line. The server may now send requests.

## 2. Buffers and workspace

Weights and caches, at the shipped 131072 context. Bytes are derived from the shapes; the
sources are the model page memory section and `qwen4.cpp`.

| item | size | where | source |
| --- | ---: | --- | --- |
| attention KV, q4_0 | 6,336 B a token; 792.0 MiB at 131072 | card, `kv_alloc` | `qwen4.cpp` 289-293; model page memory section |
| indexer cache | 40.0 MiB a layer; 440.0 MiB for 11 | card, `seq_alloc` | `qwen4.cpp` 327-338; `P07.md` 33 |
| delta-net state | 60 MiB for 30 layers, plus 2.8 MiB conv history | card, `state_` | model page memory section |
| PLE row cache | 608 MiB default (`kPleDefaultCacheBytes`), 2^20 eight-way sets; the measured run used 152 MiB | RAM, bounded | `qwen4_ple.hpp` 52-58; `P07.md` 9-10 |
| PLE block scratch | 256 rows a chunk (`kPleChunkRows`), not the table | card | `qwen4.hpp` 201; `qwen4_ple.hpp` 52-62 |
| trunk and hyper-connection weights | about 3.46 GiB for everything that is not experts or PLE | card, dense arena | model page memory section |
| resident expert slots | 2086 of 10240 after load | card | `STATUS.md` 19 |
| expert store | 18.58 GiB | file / RAM, staged by the expert cache | `STATUS.md` 68 |
| n-gram table | 10.73 GiB | NVMe only, read-only mapping of the shard (evictable, never resident, never in VRAM) | `FACTS.md` 150-162 |
| shard 1 resident | 22.04 GiB | RAM, mapped by the GGUF reader | model page memory section |

The one-row KV figure is `2 * ((2*256)/2 + 2*(256/32)*2) = 576` bytes a layer a token, times 11
attention layers: `6336`. At 131072 that is `830,472,192` bytes, 792.0 MiB. A 1M context would
need about 11 GiB of KV plus indexer and is not a target on this card.

The indexer cache is separate from the KV cache: 128 raw values a token plus one pooled 128-value
key per 4 tokens, f16, `320` bytes a token a layer, `41,943,040` bytes = 40.0 MiB a layer at
131072, 440 MiB across the 11 QSA layers.

The n-gram table is the only 10.73 GiB object. Its presence in RAM or VRAM is a defect; see
`AGENTS.md` section 3.

## 3. Kernel inventory

Where a cost has not been measured it says PENDING. Accuracy figures are parity results, not
timings.

| file | function | what it fuses | measured cost |
| --- | --- | --- | --- |
| `qwen4_attend_mask.cu` | `attend_mask_q4`, `attend_mask_q8` | dense attention restricted to the selected complete blocks plus the trailing block, reading q4_0 or q8_0 KV in place; per-row mask. The walk visits each selected block's 4 tokens as an ascending range with a watermark, instead of scanning every position and binary-searching it; a dense or unsorted selection falls back to the exact old scan | walk 2.0 ms a row at 131072, 13.5x at 32768 and 2.5x at 4096 versus the prefix scan, bit-identical over 149 218 host checks; parity with dense `attend()` better than 1.2e-7 (`P07.md` 52-53) |
| `qwen4_qsa.cu` | `qsa_store_raw_f16`, `qsa_query_f16`, `qsa_pool_f16`, `qsa_score_f16`, `qsa_select_device` | raw key store, query norm+RoPE, 4-token mean pool then norm+RoPE, rectified head score, top-512 MSD radix select on the card | select 81 us at 32768 blocks (Q6 device-select run reported 2026-12-04; no written log in this folder). `STATUS.md` 25 records the earlier 323 us at 32768 blocks |
| `qwen4_ple_block.cu` | `ple_norm`, `ple_gate`, `ple_conv`, `ple_add`, and the fused `ple_postops` / `ple_postops_normgate` | grouped RMS, `sigmoid(sign(s)*sqrt(max(\|s\|,1e-6)))` gate, 4-tap dilation-3 conv, `hidden + gated + silu(conv)`; the fused entry does both norms, the gate, the conv's ring read, the conv, the add and the ring write in two launches, so the host issues no per-row ring copy | PENDING; the block is on the card, the page read is 197 us cold (host budget) |
| `qwen4_shexp.cu` | `shexp_fused` (pending wiring into `moe_shared`) | the shared expert in one launch at a decode window: gate and up Q8_0 GEMVs into shared, swiglu with the layer's clamp, down Q8_0 GEMV into `fo`, then the `ffn_gate_inp_shexp` dot and its sigmoid, which is six launches today (`lin` x4, `swiglu_clamp`, `mul_sigmoid`) | PENDING |
| `qwen4_hc.cu` | `hc_norm`, `hc_pre`, `hc_mean`, `hc_combine`, and the fused `hc_read_fused` / `hc_combine_norm` | four-stream RMS with folded gamma, SiLU of `u/4`, `2*sigmoid(z/4)` inject, the mean, `X + b*h`; the fused read does the norm, both Q8_0 GEMVs, the two epilogues and the gated mean in one launch at a decode window (`n <= 8`), and `hc_mix` selects it there | PENDING |
| `qwen4_gdn.cu` | `gdn_fused` | conv4+SiLU, delta rule, `sigmoid(z)` output gate in one launch, replacing four shared calls | adopted for n = 1..8; fused/chain 2.41 / 2.56 / 1.66 / 1.18 / 1.16 / 0.80 / 0.66x at n = 1, 2, 4, 8, 16, 32, 64; +3.0% decode at ctx 4096, identical ids |
| `qwen4_mtp.cu` | `mtp_pack` | interleaves the normed token embedding and one normed HC stream into `eh_proj`'s rows | PENDING |

`qwen4_gdn.cu` is live for n = 1..8 and the chain runs above that. The rule is
`gdn_use_fused(n) = n <= 8`, chosen from the measured table above: the fused launch wins at every
row count a decode window uses and loses by n = 32, where the chain's larger tiles pay. The test
pins both the table and bitwise equality at n = 8 and n = 16.

The indexer has a host oracle (`qsa_select` in `qwen4_qsa.cpp`) and a device path
(`qsa_select_device` in `qwen4_qsa.cu`). `qwen4_qsa_gpu_test` asserts they return the same set in
the same ascending order. Scoring is already batched: one `qsa_score_f16` launch covers a group of
up to `idx_score_rows_` rows (`qwen4.cpp` 772-775). Only the selection is per row, because the
causal tail differs by position. The indexer query and pooled key rotate with the NEOX pairing
(value `p` with `p + rotary/2`), pinned value by value at rotary 64.

## 4. Decode and prefill paths

### Decode, one token

1. `input()` reads the token embedding row from the file; `layer_head` for block 1 runs
   `ple_apply(n)` first. PLE gathers 16 n-gram rows, decodes them, projects with `ple_key` and
   `ple_value`, gates, convolves over its 9-row history, and adds to all four streams.
2. Per trunk block `il` (0..39):
   - `hc_mix` reads the four streams: `hc_norm`, the down `lin`, `hc_pre`, the up `lin`,
     `hc_mean`. It produces the branch input `h0` and the inject `b`.
   - GDN block: `gdn()` runs `conv4_silu`, `gdn_step`, the axpy that removes `silu(1)`,
     `mul_sigmoid` with `z`, then `lin(wo)`.
   - Attention block: `attn_store` writes the KV rows; `idx_run` stores raw indexer keys, pools
     the just-completed block, scores every complete block and selects top 512 plus tail; then
     `attend_mask_q4` runs above 2048 tokens, else dense `attend`. `mul_sigmoid` applies the
     interleaved query gate, then `lin(attn_output)`.
   - `hc_combine` writes `r_ += b*h` for the attention branch.
   - The second `hc_mix` feeds the MoE: router on the card, 8 of 256 experts, shared expert,
     SwiGLU; `moe_shared` applies its own `sigmoid` gate; `layer_tail` combines the FFN branch.
3. `output_rows` keeps the pre-mixer four-stream residual in `mtp_h_` for the drafter, then runs
   the final `hc_mix` with no inject and no write-back, reading `output_hc_norm`.
4. The LM head (`output.weight`) produces logits; the sampler picks the token.
5. If the drafter is on, `draft_rows`/`draft_step` run block 40 over its own KV cache. Block 40
   is not in the trunk loop. Its attention is a QSA layer like the trunk's, and `block_attend(pos,
   n)` runs the four-stream read, the dense-or-sparse attention and the write-back for n rows in
   one pass; `draft_step` runs its one row through the same call. The MoE, the `nextn.hc_head`
   mixer and the logits still run a row at a time, because the engine's batch draft hook still
   feeds the single-stream nextn input and the GDN trunk has no per-row recurrent snapshot.
   Open defect: enabling the drafter changes the trunk answer even when no guess joins the
   window, so the draft path is writing state the trunk owns. Until that is fixed, a run with the
   drafter is a diagnostic arm, not the shipped path. Acceptance is already 70 of 90 for one
   guess; the answer must not change.

### Prefill, batch by batch

The engine uses `--prompt-batch`, shipped at 1024. A prompt pass has `n` rows; the same kernels
run with `n` rows instead of 1:

- PLE gathers rows for every position, then dedupes pages; prefill is IOPS-bound, not row-bound.
- GDN runs its chunked path over the batch. Attention stores the batch's KV rows, and the
  indexer pools only the blocks that complete inside the call.
- Above 2048 positions the sparse mask is used per query row; below it, dense attention is
  exact because every block would be selected. The mask walks the selected blocks as ascending
  4-token ranges instead of scanning the prefix: 2.0 ms a row at 131072 against 101.6 ms.
- The barrier is not the batch: prefill is already batched at 1024 rows. At 2000 t/s a token must
  cost 0.5 ms. The remaining costs are the host-side indexer selection (one copy and one sync a
  row, 152-610 t/s ceiling at 131072) and PLE rows (630 us a token when serialised).
- The expert cache stages and routes per layer; the shared expert runs beside the routed ones.
- `n` is capped by `rows_`, the window and the prompt batch; the engine keeps one bound sequence.

## 5. Flags and environment

| knob | values | default | effect |
| --- | --- | --- | --- |
| `--kv` | `q4_0`, `q8_0`, `fp16` | `q4_0` | attention cache format. Any other value is refused in `alloc_caches` |
| `STRATA_QWEN4_QSA` | 0, 1, 2, 3 | 1 | 0: indexer off, dense. 1: sparse mask above 2048 tokens. 2: force the mask at any length (short-context A/B). 3: mask kernel with an empty selection (numeric A/B). Out of range falls back to 1 |
| `STRATA_QWEN4_QSA_SPLIT` | 0, 1, unset | unset | Score-kernel arm. Unset: key-stationary tiles for a multi-row call (each block's pooled key loaded once and reused across an 8-row tile), the old split grid for a single row. 0: the old one-CTA-a-row kernel. 1: the old split grid |
| `--qsa` | not implemented | - | There is no `--qsa` CLI flag today. The indexer mode is the environment variable only (`qwen4.cpp` 105-112) |
| `STRATA_QWEN4_PLE` | `0` disables | on | runs block 1 without the per-layer embedding, for a same-binary A/B; any other value keeps it on |
| `STRATA_QWEN4_PLE_BATCH` | `0` is the control | on | `0` runs the PLE block one token a call again (the pre-batching path) for a same-binary A/B; any other value batches a chunk. It says so at load when off |
| `STRATA_GDN_MMA` | `0` is the control | on | chunked GDN MMA for a prompt call that asks for no snapshot (rows >= 64). Decode, snapshot and recording calls stay on the chain. It says so at load |
| `--mtp` | `on`/`off`, `1`/`0`, `yes`/`no` | on | runs block 40 when the file carries it |
| `--no-draft` | flag | - | turns both the MTP block and a separate draft head off |
| `--mtp-guesses` | 0..7 | from the window | number of guesses a round; out of range is refused on the command line |
| `--window` | 1..8, or 0 for the model's own | 4 for this recurrent model | tokens a window takes, including the known one; 1 disables guessing |
| `--batch-mtp` | flag | off | accepted: block 40's attention takes n rows (`block_attend()`), but the engine's batch draft hook is not wired for this unit yet, so the flag adds no batched guess |
| `STRATA_QWEN4_PROFILE` | unset, `1`, `all` | unset (off) | prints one prefill frame per prompt read; `all` also arms a decode call. `0` and empty are off |
| `STRATA_QWEN4_PROFILE_OUT` | a path | unset | appends the frame to that file as well as stderr |

Two engine-wide rules apply: `--kv` is honoured only when the family row allows the format
(`engine.cpp` 1920-1922, 2018-2034), and a window is 1 to 8 tokens or 0 (`engine.cpp` 3706-3707).

## 6. Failure modes and refusals

Each message is the literal prefix plus the variable part. Tests assert the same refusals.

| condition | message |
| --- | --- |
| a shape key is wrong | `qwen4exp: <key> is <got>, this port expects <want>` |
| a shape key is absent or not numeric | `qwen4exp: <key> is missing` / `is not a number` |
| the conv is not 8192 wide | `qwen4exp: ssm.conv_kernel shape is not the 8192-wide GDN convolution this port expects` |
| the trunk is not 40 blocks | `qwen4exp: block_count - nextn_predict_layers is not 40, this port expects 40 trunk blocks` |
| the PLE tensor is absent | `qwen4exp: per_layer_token_embd.weight is missing; this architecture needs its PLE n-gram table` |
| the PLE tensor is in no shard | `qwen4exp: per_layer_token_embd.weight is in none of the model's files` |
| the PLE head count is outside the reader | `qwen4exp: ple.ngram_size * ple.heads_per_ngram declares <n> heads; this reader keeps 1 to 64` |
| the PLE row type is ternary | `qwen4 ple: tensor type <id> (TQ1_0|TQ2_0) is a ternary block type; the engine refuses ternary rows and cannot serve this table` |
| a PLE row does not fit one page | `qwen4 ple: a row is <n> bytes in <type>, past the 4096-byte page this reader serves` |
| a PLE head range passes the table | `qwen4 ple: head <h> ends at row <n>, past the table's <rows> rows` |
| the KV format is unknown | `Qwen4's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only other formats, and this run asked for neither` |
| block 40 cannot draft | `qwen4exp: this file's block 40 cannot be the MTP drafter: <why>; --no-draft loads the model without it` |
| the indexer selection fails | `qwen4exp: the indexer refused to select for position <n>` |
| the drafter runs without its scratch | `qwen4exp: draft_step was called without the drafter's scratch (--no-draft?)` |
| block 40's batched attention runs without its scratch | `qwen4exp: block_attend was called without the drafter's scratch (--no-draft?)` |
| a state row is out of range | `load_rows: the rows are outside what was saved` / `save_rows: the rows are outside the context` |

`--mmproj` and a picture request are refused by the vision layer, not by this unit; the two
shards carry no vision tower (`dev/docs/models/qwen4.md`, Features).

## 7. Measured numbers

Same rig: 8 GB NVIDIA card, 32 GB RAM, Windows, 2026-12-04. These are our numbers, not the
publisher's. The full benchmark and memory tables are on the model page; this is the short list a
kernel worker needs.

| what | value | date | source |
| --- | --- | --- | --- |
| load, both shards, 40 trunk blocks | 7.9 s | 2026-12-04 | `STATUS.md` 19 |
| load at the 131072 config, short prompt | 9.5-13.8 s | 2026-12-04 | `P07.md` 24 |
| expert slots resident | 2086 of 10240 | 2026-12-04 | `STATUS.md` 19 |
| PLE read at decode | 43.2-45.1 KiB a token, flat | 2026-12-04 | `STATUS.md` 20; `P07.md` 28 |
| private bytes over 400 decode steps | flat at 8100 MB | 2026-12-04 | `STATUS.md` 21; `P07.md` 26 |
| sparse vs dense, short context | same top-5 ids, max prob delta 0.0140 | 2026-12-04 | `STATUS.md` 22; `P07.md` 49-53 |
| mask kernel vs reference | 1.2e-7 | 2026-12-04 | `STATUS.md` 23; `P07.md` 52-53 |
| decode, short context, untuned | 27.9 t/s first 64; 29.2-30.1 over 400 | 2026-12-04 | `P07.md` 32 |
| 4012-token run | prefill 6742 ms, 10.4 t/s | 2026-12-04 | `P07.md` 55-56 |
| 16,012-token run | prefill 40.9 s, 5.4 t/s | 2026-12-04 | `STATUS.md` 24; `P07.md` 57-58 |
| device block selection | 323 us at 32768 blocks, about 3.6 ms a token over 11 layers | 2026-12-04 | `STATUS.md` 25 |
| device select, later MSD path | 81 us at 32768 blocks (reported; no log in this folder) | 2026-12-04 | Q6 device-select report |
| CPU expert, IQ4_XS/Q5_K band | 24.1 / 24.8 / 26.9 GFLOP/s at 4 / 11 / 16 threads | 2026-12-04 | `PERF-HOST-BUDGET.md` 18-24 |
| CPU expert, Q4_K/Q6_K band | 40.5 / 35.9 / 36.2 GFLOP/s; 41.5 / 46.8 / 46.4 ms | 2026-12-04 | `PERF-EXPERT-CEILING.md` 10-16 |
| 267 expert misses, one step | 63-70 ms, about 16 t/s with everything else free | 2026-12-04 | `PERF-HOST-BUDGET.md` 74-80 |
| RAM stream, 506.5 MB expert-shaped | 23.2 GB/s read, 12.9 GB/s copy at 8 threads | 2026-12-04 | `PERF-HOST-BUDGET.md` 40-44 |
| cold PLE 4 KiB page | median 197.3 us, p95 244.3 us | 2026-12-04 | `PERF-HOST-BUDGET.md` 60 |
| mask kernel walk | 131072: 101.6 -> 2.0 ms (50.6x); 32768 13.5x; 4096 2.5x; bit-identical | 2026-12-04 | walk test, 149 218 checks |
| run reproducibility | two repeats byte-identical with `STRATA_SPEC_FIXED=1 STRATA_FREEZE_EXPERTS=1`; without both, the same arm diverged at token 34 | 2026-12-04 | spec-freeze job |
| fused GDN | +3.0% decode at ctx 4096, identical ids; fused wins at n = 1..8 | 2026-12-04 | GDN A/B |
| MTP acceptance | 70 of 90 guesses right with one guess (78%); default window 78 of 150 (52%) | 2026-12-04 | unit job |
| decode, frozen, ctx 1024 | no-draft 36.89 t/s; one guess 38.02 t/s; default drafter 28.12 t/s | 2026-12-04 | unit job |
| prefill, 12 270 tokens, warm file cache | 16.07 s, 763 t/s, 1.31 ms a token | 2026-12-04 | `PREFILL-PROFILE.md` |
| prefill, 12 273 tokens, first read after load | 25.27 s, 486 t/s; 8.43 s of PLE page faults | 2026-12-04 | `PREFILL-PROFILE.md` |
| expert staging, one 12 270-token read | 16.64 GiB, 1.46 MiB a token, 4.0 GB/s, 0.346 ms a token | 2026-12-04 | `PREFILL-PROFILE.md` |
| routed rows found in VRAM | 474 058 cached, 3 287 463 staged: 12.6 percent | 2026-12-04 | `PREFILL-PROFILE.md` |
| profile instrument cost | on 716.4 vs off 711.4 t/s warm, same binary, inside the 5 percent band | 2026-12-04 | `PREFILL-PROFILE.md` |
| prefill after PLE batching | 919-932 t/s, 13.2 s; PLE kernels 4 386 -> 362 ms | 2026-12-04 | `RAW/perf/qwen4-prefill-p21-batched` |
| prefill after QSA score | 1 048-1 056 t/s, 11.6 s; idx_score 1 927 -> 580 ms | 2026-12-04 | `RAW/perf/qwen4-prefill-p23-qsa` |

### Prefill profile, one warm read

`STRATA_QWEN4_PROFILE=1`, 12 270 tokens, 16.07 s, 12,270-row read in 12 calls of 1024 rows.
Shares are of the device span; the budget at 2000 t/s is 0.5 ms a token.

| bucket | time | share | ms/token |
| --- | ---: | ---: | ---: |
| PLE per-token kernels | 4 386 ms | 27.2% | 0.358 |
| expert gap (routing, staging, experts) | 4 238 ms | 26.4% | 0.346 |
| QSA indexer (score 1 944 ms of it) | 2 296 ms | 14.3% | 0.187 |
| GDN | 1 986 ms | 12.3% | 0.162 |
| sparse attention | 1 540 ms | 9.6% | 0.126 |
| hyper-connections | 890 ms | 5.5% | 0.073 |
| card idle | 499 ms | 3.1% | 0.041 |
| tail | 89 ms | 0.6% | 0.007 |


PENDING, with no number to quote:

- A run at 131072 tokens: configured and sized, never run (`STATUS.md` 31-32).
- Prefill at 131072. The 12 270-token read is measured; the 131072 read is not.
- True kernel-busy time inside the PLE per-token loop without host stall (CUPTI or Nsight).
- Per-kernel cost for `qwen4_hc`, `qwen4_ple_block`, `qwen4_mtp`, and the indexer inside a verify
  window. `attend_mask` and `qwen4_gdn` are measured above.
- MTP identity: the drafter still changes the trunk answer when enabled. Tokens a step and
  acceptance are measured; the answer-equality gate is open.
- PCIe upload, and the engine's gap to the 23.4 ms DRAM floor (`PERF-EXPERT-CEILING.md` 82-86).
- The archived-prompt official test and the expert dispatcher.

## 8. Pointers

| file | what it answers |
| --- | --- |
| [`dev/docs/models/qwen4.md`](../../../../docs/models/qwen4.md) | the model dossier: file, tensors, per-block table, features, memory arithmetic |
| the model fact table | the real GGUF header and tensor table; the only source of this file's numbers |
| the workspace roadmap | phases Q0-Q9, the dispatcher contract, owner target |
| the workspace status page | what is true now, what is built, what is missing |
| the PLE and QSA wiring record | the PLE and QSA wiring run and its output |
| the host budget record | measured CPU, RAM and NVMe budget |
| the expert ceiling record | the expert-path ceiling and the t/s matrix |
| `AGENTS.md` in this directory | the rule sheet: scope, traps, streaming invariant, performance protocol |
