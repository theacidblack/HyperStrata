# Qwen4 - the model this engine is built for

Read this page before any change in this folder. `MODEL.md` is the full specification
(every tensor, byte and formula); this page is the digest a worker reads first. If a
number here disagrees with `MODEL.md`, `MODEL.md` wins and this page is the bug.

## One line

Qwen4-35B-A3B is a 35B mixture-of-experts model, ~3B active, read on one 8 GB card and
32 GB RAM at 131072 context. Decode is byte-bound on expert GEMV and the CPU miss path,
not FLOP-bound. Every optimisation on this rig is a bytes-saved or a latency-hidden win.

## Shapes (compile-time; a shape change is a new port, not a flag)

| piece | fact |
| --- | --- |
| trunk | 40 blocks + block 40 (MTP), never in the trunk loop |
| hidden | 2048 |
| attention | 16 Q heads, head/value 256, rotary 64, rope base 1e7, sections 11/11/10/0 |
| QSA indexer | MQA 128-wide, top-k 2048 tokens = 512 blocks at ratio 4 |
| MoE | 256 experts, 8 routed + 1 shared, n_ff 512 |
| GDN | 32 V heads, 16 QK heads, head 128; 11 QSA layers carry attention |
| hyper-connections | 4 streams, width 8192, low rank 256 |
| PLE table | 160,003,584 rows x 128, IQ4_NL, 72 B a row = 10.73 GiB (shard 2), streamed, never resident |
| vocab | ~151K |
| context | 1,048,576 in the file; 131072 shipped; 256k is a target for 2-3 runners |

## Bytes that decide speed

- KV q4_0 = 6,336 B a token (576 B x 11 QSA layers). 128k = 0.79 GiB a runner,
  256k = 1.55 GiB, 512k = 3.09 GiB. q8_0 and fp16 are opt-in only.
- Expert gate/up: IQ4_XS (GGUF type 23), 136 B a 256-value block. Down: Q5_K (type 13),
  176 B. One expert ~1.83 MB; 256 experts a layer; 40 MoE layers.
- Attention reads only the top-512 selected blocks (~13 MB a row), so KV gather traffic
  is bounded; the KV *capacity* problem is VRAM, not bandwidth.
- PLE read is 43.2-45.1 KiB a decode token, flat; 16 rows a token, 1,152 useful bytes.

## Arithmetic traps (wrong text, not a crash, if copied)

1. GDN output gate is `sigmoid(z)`, never `z*sigmoid(z)` or SiLU. `z` is the last 4096
   columns of `attn_qkv_gate`.
2. `ssm_a` is already `-exp(A_log)`. Multiply, exponentiate once. Never negate again.
3. `attn_q.weight` is `[q(256) | gate(256)]` interleaved per head, 16 heads, 8192 wide;
   the output gate `sigmoid` applies at stride 512.
4. Hyper-connection gamma is stored folded as `1 + w`; the stored F32 value IS the
   multiplier. `blk.0.hc_attn_norm` mean 0.9396, `output_hc_norm` mean 3.3672.
5. HC collapse `h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]`; write-back `X + b*h` with
   `b = 2*sigmoid(z/4)` a stream. Identity carry, no cross-stream matrix.
6. QSA block key = mean of its 4 raw keys BEFORE RMSNorm and BEFORE RoPE, rotated at the
   block's first position `4b`.
7. QSA score is an unweighted rectified sum: `(1/sqrt(128)) * sum_h ReLU(q_idx . kbar_b)`.
   No learned head weight, no softmax, no output projection.
8. QSA selection: top 512 complete blocks plus the trailing incomplete block, always.
   Below 2049 positions every block is selected.
9. Compression ratio 4 pools indexer keys only; attention KV stays one K+V row a token.
10. Block 40 is the MTP block: own attention, MoE, HC and six `nextn.*` tensors.
11. Indexer RoPE pairs `p` with `p + rotary/2`; an interleaved rotation hides the error
    below 2049 positions and then answers wrongly.
12. Indexer cache tracks the attention cache cell for cell and is part of a saved
    conversation.
13. Every KV format keeps both arms: tiled flash (sm_80+) and portable mask (all lanes).
    q4_0, q8_0, fp16 all take the QSA selection. No format has "no sparse kernel".
14. There is no `attn_norm`, `post_attention_norm` or `output_norm` tensor; the final norm
    is the four-stream `output_hc_norm`.
15. The MTP input is the trunk's pre-final-mixer four-stream residual, not the mixer output.

## Where the time goes (owner rig: sm_86, 46 SMs, 448 GB/s, 8 GB, 32 GB)

Recorded 4-row call, 54.3 ms: experts 29.8 (55%), hc_attn 5.35, gdn 4.79, attn 3.57,
ffn_hc 3.59. Decode 41-43 t/s median, 69-79 t/s steady in the newest log; prefill
950-1179 t/s. Bars: decode 100 now / 200 next, prefill 2000 mandatory (owner order).

- Expert GEMV runs at ~87 of 448 GB/s: the wall is occupancy and per-row work, not cache
  hit rate (Qwen3.6 clears 100 t/s at ~50% hits; the reference 202 t/s at 1420 cached experts).
- CPU miss path: 24.1-26.9 GFLOP/s at 4-16 threads; 267 misses cost 63-70 ms a step.
- Concurrency ladder (owner order 2026-12-10): 1 to 4 runners on the 8 GB card, up to 8 on a
  card with the VRAM to hold them. The budget decides admission, never a fixed count: the
  table holds up to 8 rows and refuses the ninth by name. Per-sequence fixed state is
  64.1 MiB, so on 8 GB the cap is set by KV and indexer - two runners at 256k fit, three at
  128k fit, three at 256k need the KV tier. Bigger cards walk the same ladder further.
- Per-sequence state lives in `runtime/multi/seq_state.{hpp,cpp}` (arm `HYPER_QWEN4_SEQ_STATE`,
  off) and sizes itself from the shape: `seq_state_sizes(n_seq, context)`.

## Lanes, operating systems, and CPU instruction sets

A change here must run on every supported lane and both operating systems. The
resolver in `platform/` is the only place that names a lane or an OS; a subsystem asks it.

| lane | cards | state |
| --- | --- | --- |
| 60, 61 | P100, GTX 10 | compile-only, experimental, CUDA 12.x only |
| 70, 75 | V100, GTX16/RTX20/T4 | compile-only |
| 80, 89, 90 | A100/A30, RTX40/L4, H100 | compile-only |
| 86 | RTX 30, A10, A40 | the owner's rig, the only lane with run records |
| 100, 103, 120 | B100/B200, B300, RTX 50 | compile-only |
| 121 | GB10, Jetson Thor | REFUSED by name |

- Every fast path ships three things in the same change: its lane/OS gate, a correct
  fallback for every lane that cannot run it, and its evidence. A lane without the fast
  path gets the fallback - never a crash, never a silent zero, never a wrong answer.
- The OS split is compile time (`_WIN32` against `__linux__`) and lives in `platform/`.
  No absolute path, no drive letter, no backslash, no `_putenv_s` outside a `_WIN32` guard.
- A WDDM-only behaviour (paging, pinned-host tax) is gated on Windows and must not be
  assumed on Linux.
- Build-time: the tree compiles for every lane; a path guarded by a missing API falls back
  at compile time as well as run time.

### CPU instruction sets (the host expert path and the samplers)

| tier | requirement | used for |
| --- | --- | --- |
| baseline | x86-64 SSE2, or ARM64 NEON | correct answers on any supported CPU |
| fast x86 | AVX2 + FMA + F16C | the 8-row K-quant expert kernels (`cpu_iq8`, `cpu_q5k`) |
| wide x86 | AVX-512 | optional, same arithmetic, its own guard |
| ARM64 | NEON | Linux aarch64 builds; never a silently scalar fallback where NEON exists |

- A kernel that needs an ISA is compiled with that ISA in its own translation unit and
  checks the CPU at run time (`supported()`); when the check fails it returns false and the
  caller keeps ggml's portable `vec_dot`, byte for byte.
- Never gate correctness on an ISA: the scalar reference must agree with every SIMD form,
  and the parity test runs on the scalar path too.
- Runtime variant dispatch (`GGML_CPU_ALL_VARIANTS`) is wanted and stays: the build is
  native, and the machine's own instruction set is picked at run time.


## VRAM budget: 8 GB is the target, not a limit we hope for

Measured on the owner's card after a load (sm_86, 8 GB): dense 2,650 MiB, experts 2,228 MiB,
scratch 1,113 MiB, leaving ~149 MiB free. That is the budget every change is judged against.

Rules for any new allocation:
- State its bytes in the header and in the review, in MiB, and say which term it comes out of
  (dense, experts, scratch, KV, or host). A change that does not name its cost is not done.
- The default must be the fast point on a 7.5-GB-usable card. An optimisation that only pays
  with 16 GB of headroom is not a default; it is an arm the owner can enable.
- Prefer bytes that are not VRAM: pinned host RAM, the mmap'd PLE table, the page cache, and
  streams that overlap instead of buffers that grow.
- Shared memory is the cheap resource: 100 KiB of opt-in smem a block beats a new global
  buffer. The ports already use it - GDN wide-64 56 KiB, prefill down 18.9 KiB (5 blocks an
  SM at 46 SMs), attention two-cell 12.5 KiB a CTA.
- A per-sequence state row costs 64.1 MiB (GDN recurrent 60 + conv 2.8 + PLE 1.3). Two runners
  at 128k fit; three at 256k are 5.96 GB of KV and indexer alone and do not fit with weights -
  that case needs the KV tier, never a bigger state table.
- An arm that trades VRAM for cache hit rate must show the hit-rate gain, not the allocation.


## Build shapes

The build a user runs is **native**: `-DCMAKE_CUDA_ARCHITECTURES=<their lane>` with
`GGML_NATIVE=ON`, a binary tuned for their own CPU and their own card. That stays the
default and the shipped shape, because a portable binary costs real speed.

A **fat** build is a supported shape the tree must not block, for a precompiled artifact
later (signing, a release zip). It carries every GPU lane and every CPU instruction set,
and picks both at run time:

| artifact | CUDA lanes | toolkit |
| --- | --- | --- |
| fat, CUDA 12 | 60, 61, 70, 75, 80, 86, 89, 90 | CUDA 12.x (13 has no sm_60, sm_61 or sm_70) |
| fat, CUDA 13 | 75, 80, 86, 89, 90, 100, 103, 120 | CUDA 13.x (12 has no code for 100/103/120) |

Two artifacts, not one, because the toolkit splits the matrix: a single binary cannot hold
sm_60 and sm_120 today. The CPU side is `GGML_CPU_ALL_VARIANTS=ON` over the instruction
sets above, chosen at run time.

What that means for code written here, today:
- Nothing may assume the built lane is sm_86, or that one lane is compiled at all. Every
  kernel keeps its compile-time fallback and its run-time refusal by name.
- No `-real`-only assumption: a fat build compiles each lane's SASS, so a guard that only
  works under `-real` is a defect.
- No host code reads a lane, an OS or a CPU feature except through the resolver in
  `platform/`.
- A fast path that cannot exist on some lane still compiles there and falls back.

Pinned by `tests/engines/qwen4/host/fat_build_lanes_test.cpp`: the lane table carries exactly
these eleven lanes, the two refused modules (72, 110) never appear, and this page names the
same two fat lists.

## What must never happen

- A loop: a repeated generation is a defect, not a sampling choice. Guard with the
  existing repeat guards, never by lowering context or trimming the prompt.
- A silent fallback that changes the model: a missing tensor fails the load, a KV format
  without its sparse arm is refused by name.
- A resident copy of the PLE table, in RAM or VRAM. A read-only mapping is not residency.
- A new arm shipped on by default. Every optimisation lands off, and only a same-binary
  A/B on the owner's prompt turns it on. Unmeasured stays PENDING.
- A number quoted from another arch or another model. Speed belongs to one binary, one
  arch, one prompt.

## Reading order for a worker

1. `AGENTS.md` (rules and traps) and this page.
2. `MODEL.md` for the exact tensors and maths of the subsystem you touch.
3. The engine-local task notes for the open work and the ranked port queue.
4. The code you are changing, and the sibling engine's copy of it when the port comes
   from `qwen35`, `flint` or `inkling2`.
