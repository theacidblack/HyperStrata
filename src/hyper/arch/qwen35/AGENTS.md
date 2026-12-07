# qwen35 container rules

This folder is the trimmed Qwen3.6 container. Read [ARCHITECTURE.md](ARCHITECTURE.md)
for the internals, [FILES.md](FILES.md) for what each file is, and
[the model page](../../../../docs/models/qwen36.md) for the model itself.

## 1. Scope

This container owns the Qwen3.6 engine:

- `qwen35.cpp` and `qwen35.hpp`: the `Qwen35` unit, its loader, its layer path,
  its routing.
- The gated delta net path: convolution state, delta-rule state, the decay
  convention.
- The full-attention path: partial rotary, the quantized KV caches, the output
  gate.
- The nextn block and its drafter policy (`guess_vocab`, `block_mask`,
  `route_block`).
- The per-token scratch arena (`q35_scratch_arena.hpp`) and the GDN opt-in
  control (`gdn_mma_control.hpp`), with their tests.

It covers Qwen3.6-35B-A3B and every fine-tune of it. Two arch strings select this
family: `qwen35moe` and `clover_moe`. Cyber-Tiel is a `qwen35moe` distill and
ships on the `tiel36` preset; a preset is not an arch string. `clover_moe` is a
text-only sibling that runs through the same unit.

A fine-tune is not an arch. It joins this container and gets a preset name,
never a new directory. Kernels, `fattn`, `gdn_mma`, the GGUF reader and the host
stay shared primitives; this container chooses which of them to call and with
which shape.

## 2. Traits that break silently if copied from another family

1. **Partial rotary, 64 of 256 values, sections 11/11/10/0.** `load_geometry()`
   reads `rope.dimension_count` into `n_rot_` and `rope.dimension_sections` into
   `sections_`, then refuses a pair the sections leave to the spare axis.
2. **`ssm_a` sign.** This arch stores the decay rate, already `-exp(A_log)`;
   `clover_moe` stores `A_log` itself and the loader negates and exponentiates
   it. `HYPER_SSM_A_SIGN=normal|flipped` overrides it, because no metadata key
   names the convention.
3. **Two different gates.** The GDN output gate is `z * sigmoid(z)` (SiLU,
   inside `gdn_step`). The attention output gate is plain `sigmoid(z)`
   (`mul_sigmoid`).
4. **The nextn block is layer `n_layer_`.** It is block 40 of a 41-block file,
   after the 40 trunk layers, and it is a full-attention block. It shares
   `blocks_`, `layers_` and the cache indexing. A Q6_K file ships without it.
5. **The decode kernel takes head width 128 or 256 only.** Attention here is 256
   wide, GDN is 128 wide. Another width must take the fallback.
6. **A q4_0 multi-row window must take `fdec_q4`.** `fdec_q8` and `fdec_f16`
   read different row layouts.
7. **`guess_vocab()` is 131072**, half the tokenizer's 248320 slots. Raising it
   to `n_vocab_` costs decode speed for no answer.
8. **Clover adds two hooks.** `block_mask()` returns the mask token and
   `route_block()` applies the `moe_block_coreset_top_p` coreset. Both are -1 /
   no-op for a stock Qwen file.

## 3. Performance protocol

- The engine's own clock is the only source: the per-request line, and
  `sum(dec_tok)/sum(dec_ms)` from `TEL reqend` when the build prints it.
- Same binary, same run config, same prompt, one variable per run. A number from
  another family is never quoted for this one.
- An unmeasured number stays PENDING.
- An instrument lands only behind an environment flag, off by default, proven
  free by two runs of the same binary.
- KV is q4_0 by default and the tested lane. q8_0 and fp16 are selectable by
  owner order 2026-11-26; neither has a speed number here.
- Max context stays 131072. Never measure or ship a lower value.

## 4. Tests that pin the traits

C++ (`ctest`), in this folder or in the shared suite:

| test | pins |
| --- | --- |
| `hyper_fdec128_test` | the 128-wide decode shape the GDN side depends on |
| `hyper_guesses_test` | the 131072 guess vocabulary |
| `hyper_q35_scratch_arena_test` | the arena plan: alignment, aliasing, overflow |
| `hyper_gdn_mma_control_test` | the `HYPER_GDN_MMA` capture, one-shot init, fallback |
| `hyper_gdn_mma_state_test` | the GDN state and snapshot contract |
| `hyper_gdn_mma_policy_test` | when the GDN MMA path may be offered |
| `hyper_store_rot_test` | the `--kv-rotate` store path |
| `hyper_fattn_test` | the prompt-batch flash-attention path |
| `hyper_kv_q8_test` | the q8_0 KV cache layout |
| `hyper_route_test` | the router scores and top-k weights |
| `hyper_norm_q8_test` | the fused add-rms-norm-q8_1 launch |

Python:

| test | pins |
| --- | --- |
| `tests/arch/registry_parity_test.py` | the two arch strings, in all registry rows |
| `serve/test_archs.py` | the server's row for this family |
| `serve/test_q36_config.py` | the Qwen and Cyber-Tiel pad token differ |

Known gaps: no test pins the `ssm_a` sign convention or this family's rope
sections. Both break silently; the first change to either owes the test.

## 5. Forbidden

- Adding a file for another family here, or editing another family's folder,
  defaults or tests to make this one pass. A fix for this arch lands in this
  folder.
- Weakening the q4_0 default, or letting an unknown `--kv` value fall through to
  an fp16 allocation.
- Lowering the shipped context, in a run config, a lab preset or a test.
- Adding an `if (arch == "...")` to shared code. The arch string is read in the
  loader and the registry row, nowhere else.
- Copying a trait from another family because the code looks the same.

## 6. Definition of done

1. It builds clean and `ctest` passes, including the tests above.
2. The fast lane passes inside its 180 s budget; the full lane inside 480 s.
3. The other families pass their tests without an edit to those tests.
4. A speed claim has a same-binary A/B on the archived prompt.
5. The test that fails on revert is in the same change.
6. The model page and this folder's documents are updated in the same session.

Measured numbers, dates and PENDING items live on
[the model page](../../../../docs/models/qwen36.md#status). Options and memory
rules live in [ENGINE.md](../../../../docs/ENGINE.md). Nothing here repeats a
number those pages own.
## 8. Ecosystem coverage (owner order 2026-12-07)

This engine is the engine for Qwen3.6-35B-A3B-MTP, https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF.
Users download that model's published files, not our reference quant, so the
engine must run every GGUF published for it, on every supported lane.

- Quant types are never removed and never narrowed. A type another arch keeps is
  compiled here too; NVFP4 stays on every arch.
- Before claiming coverage, list the model's published files (the Unsloth repo plus
  the third-party authors users actually pick) and mark each NATIVE, CONVERTED or
  REFUSED. A 35B file converted at load does not fit the rig, so for the user it is
  REFUSED; say so rather than calling it supported.
- The same survey covers the non-weight assets: chat template, tokenizer, mmproj,
  draft/MTP head, generation config. Each one is read correctly or refused by name.
  Silently ignoring one is a defect.
- A gap goes into `TODO.md` under W11, ranked by how many published files hit it.
- The GGUF is the source of truth. The tokenizer, merges, special tokens, chat
  template, generation hints, heads and projector are read from the file at load,
  once, and run natively. No per-model template in code, no required side file.
  A missing key falls back to a named default printed once, or refuses by name
  with the missing key; never another model's template.
- Memory is the user's, not the rig's. Never refuse a file because it does not fit
  this 8 GB / 32 GB machine: print the resident estimate and let the machine
  decide. A 24 GB card with 96 GB RAM running a Q8_0 or BF16 set at full size is a
  normal case, and a full-precision file must load when it fits.
- Coverage is not claimed from a dispatch table. It needs a load record per type on
  a real lane, and a parity check before the type is called working.

## 9. Model profile

The geometry this engine is cut for. One source per fact; do not restate a number a
source already owns.

| fact | value | source |
| --- | --- | --- |
| blocks in the file | 41, index 0-40 | `docs/models/qwen36.md:43-48`; header `block_count`, read at `engine.cpp:1845` |
| trunk layers | 40 | `docs/models/qwen36.md:49`; `engine.cpp:1845` |
| nextn block | 40, the MTP head, full attention | `docs/models/qwen36.md:50`; probe `engine.cpp:1847`, `draft_` at `:1854` |
| block kinds | 30 GDN, 11 attention (3, 7, ..., 39, 40) | `docs/models/qwen36.md:51-52` |
| hidden | 2048 | `docs/models/qwen36.md:54` |
| experts | 256 routed, top 8, plus 1 shared | `docs/models/qwen36.md:53`; `engine.cpp:1864`, checked `:1874` |
| expert FFN | 512, shared 512 | `docs/models/qwen36.md:55-56` |
| attention | 16 Q heads, 2 KV heads, width 256 | `docs/models/qwen36.md:57-58` |
| GDN | 32 V heads, 16 QK heads, width 128, state 128, conv 4 | `docs/models/qwen36.md:59-63` |
| rope | 64 of 256 dims, sections 11/11/10/0, base 1e7 | `docs/models/qwen36.md:67` |
| context | file 262144; shipped 131072, never lower | `docs/models/qwen36.md:70`; workspace AGENTS, "KV and context" |
| KV | q4_0 default, q8_0 and fp16 opt-in | `engine.hpp:53-58`, `engine.hpp:144` |
| vocabulary | 248320 slots, guess vocab 131072 | `engine.cpp:1860`; section 2.7 here |

Do not break, in one line each: partial rotary and its sections (2.1), the `ssm_a`
sign (2.2), the two different gates (2.3), the nextn block being layer `n_layer_`
and a full attention block (2.4), head width 128 or 256 only (2.5), `guess_vocab`
131072 (2.7), `--mtp` on by default where the file carries a block
(`ARCHITECTURE.md:139`).

## 10. Quant support

`SUPPORT.md` in this folder is the claim of record: which types are native, which
are requantized and which are refused, with the evidence for each (`SUPPORT.md:6-14`).
A change that adds, removes or narrows a type updates that file in the same change;
a type is supported only when the row and its evidence exist there. Never narrow a
type to make a strip job easier: every type another arch keeps is compiled here
(`SUPPORT.md:11`, `SUPPORT.md:19`), and NVFP4 stays on every arch because RTX 50
users run it. The dispatch surfaces that must agree are listed in `TODO.md` W9;
a type that reaches them without a row is a defect, not a strip item. A type that
can only reach the model by converting to BF16 is REFUSED for a 35B file, because
the result does not fit the rig (`SUPPORT.md:12-13`). Current count from the last
survey: 24 native files, 0 converted, 0 refused in the model repository
(`TODO.md` W11 A).

## 11. Docs duty

Update these in the same change, never later:

| file | when |
| --- | --- |
| `SUPPORT.md` | a type, a published-file verdict, a lane or a gap moves |
| `TODO.md` W9 / W10 / W11 | a quant-surface, lane or ecosystem task is accepted, changed or finished. A task not written there is lost |
| `BENCH.md` | a number is measured: commit, binary, date, prompt, config, and the best three at the top |
| `ARCHITECTURE.md` | a load stage, a flag default or the block layout changes |
| `docs/models/qwen36.md` | geometry, presets, status or a measured number changes |

A promise a document makes and the code does not keep is a defect: fix the code or
the document in the same change. Unmeasured stays PENDING. Numbers live on the
model page and `BENCH.md`; this folder's pages point at them rather than repeating
them (`AGENTS.md:116-122`).

## 12. Compatibility

- Windows and Linux from one source. Entry points are `dev/hyper_lab.bat` and
  `dev/hyper_lab.sh`; build steps are in `dev/docs/BUILD-WAYS.md`. A platform
  difference is fixed in `platform/`, never with an `#ifdef _WIN32` in the model or
  kernel path, and an OS fact gets a line in `docs/os/EVIDENCE.md`.
- Twelve GPU lanes: 60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120, 121
  (`docs/os/MATRIX.md`; the per-lane table is `TODO.md` W10). 60/61/70 need
  `-DHYPER_EXPERIMENTAL_SM60=ON` and are refused in a release build
  (`dev/CMakeLists.txt:208-213`, `platform/device.cu:381-392`). A lane is upgraded
  only by a recorded run on that lane; a dispatch table is not a run, and a skip
  without a printed reason is a defect.
- CPU fallback: the experts can run on ggml-cpu (`experts/cpu_experts.cpp:198-213`)
  and the picture encoder always runs on the CPU in RAM (`vision/vision.hpp:4`).
  There is no CPU-only inference lane; this is a CUDA engine.
- An unsupported lane or architecture is refused by name and exits, it never
  crashes and never falls through to another path (`platform/device.cu:381-392`,
  `vision/vision_registry.hpp:37-42`).
- A change here must not cost another engine a lane or a number. A shared edit is
  measured on all four engines, one variable per run (workspace AGENTS,
  "Isolation").

## 13. Code quality and structure

- Module names are fixed by `../README.md`: `attention/`, `cache/`, `drafter/`,
  `experts/`, `kernels/`, `model/`, `platform/`, `runtime/`, `tests/`, `vision/`.
  A new file goes in one of them; an engine-specific subsystem gets its own
  directory named after it, never a synonym.
- One responsibility per file. The three god files are a recorded exception with a
  plan, not a licence: `runtime/engine.cpp`, `runtime/engine.hpp` and
  `runtime/main.cpp` shrink, they never grow (`TODO.md` W4). A file that gains a
  second responsibility is split in the change that adds it.
- No include, no link and no call from this folder into another engine. The only
  doors are the `Engine` interface and this engine's registry row.
- Duplication over sharing: if a shared file needs a change for this model, copy it
  into this folder and let the copies diverge (`../AGENTS.md` 17-19).
- A comment explains why, not what. The trap that costs a day is written into this
  page or the file header, in the same change that found it.
- Every fix ships a test that fails on revert, inside `tests/`, wired into a lane.
  A test no lane runs is a defect.
- Dead code is deleted in the change that makes it dead, never left behind a flag.

## 14. Performance protocol, this engine's own clock

- The bar for this family: 1500-2000 t/s prefill and 100 t/s decode at 131072
  (workspace AGENTS, "Bars"; restated as a gate in `TODO.md` W3). A number below a
  bar is reported as a failure to reach it, not as a result.
- Same binary, same prompt, same config, one variable per run. Judge decode on
  `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`, else the engine's own per-request
  line (section 3 here).
- Order is fixed: wired (W2, W3), stripped (W6), baseline recorded in `BENCH.md`,
  then optimize (W8). No tuning before a baseline exists.
- Where a number is recorded: `BENCH.md`, with commit, binary against newest source
  mtime, date, prompt, config. The best three are pinned as tags by the
  orchestrator; the history is append-only (`../AGENTS.md` 23a-23b).
- An instrument lands behind an environment flag, off by default, proven free by
  two runs of the same binary. A timing that is always on is not free.
- Unmeasured is PENDING. A number from another engine, another family or another
  binary is never quoted for this one.

## Work list

`TODO.md` beside this file is this engine's open work and is not committed. Read it
before starting, and update it when a task is accepted or finished. This folder uses
the container skeleton in `../README.md`: keep the module names.
