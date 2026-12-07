# Graphics cards

The engine builds for one compute capability at a time, and a lane is one compute capability.
A build carries the code for the lane it was made for. It runs on a higher minor of the same major
only where NVIDIA allows it and the engine lists the pair: 70 runs on 75, 80 on 86 and 89, 100 on
103. 60 and 61 are different chips and do not cross. Any other card gets a sentence
naming both.

The lab picks the lane from the card. The cards below are the ones a lane covers. This is the one
table for the CUDA toolkit; every other page points here.

| lane | compute | cards | CUDA toolkit |
| --- | --- | --- | --- |
| 60 | 6.0 | Tesla P100, Quadro GP100 | 12.x, 12.9 or older; 12.4 proven |
| 61 | 6.1 | GTX 10-series, Titan Xp, P40/P4/P6, Quadro P* | 12.x, 12.9 or older; 12.4 proven |
| 70 | 7.0 | V100, Titan V, Quadro GV100 | 12.x, 12.9 or older |
| 75 | 7.5 | RTX 20-series, GTX 16-series, T4, Quadro RTX | 12.x or 13.x |
| 80 | 8.0 | A100, A30, A800 | 12.x or 13.x |
| 86 | 8.6 | RTX 30-series, A10/A40, RTX A*, RTX 2050 | 12.x or 13.x |
| 89 | 8.9 | RTX 40-series, L4/L40, RTX 4000-6000 Ada | 12.x or 13.x; 12.4 lists compute_89 |
| 90 | 9.0 | H100, H200, GH200 | 12.x or 13.x |
| 100 | 10.0 | B100, B200, GB200 | 13.0 or newer |
| 103 | 10.3 | B300, GB300 | 13.0 or newer |
| 120 | 12.0 | RTX 50-series, RTX PRO Blackwell | 13.0 or newer; 12.8 crashed on long prompts |
| 121 | 12.1 | DGX Spark, GB10 | REFUSED: custom kernels needed; not supported |

The engine's own lane table records the first toolkit that compiles each lane, from CUDA 8.0 for
`60` and `61` and 11.8 for `89` and `90`. That is the first toolkit that compiles the lane, not
the supported build floor. The supported build floor is the one in the table above: CUDA 13.0 for
every lane `100` and up.

## Kernel tier by lane

Every attention path has two implementations: the tensor-core one (flash attention for a prompt
batch, tensor-core decode) and a portable one (dequantize and cuBLAS, split decode). The tier is
resolved from the lane, one row per GPU, in `include/hyper/core/gpu_tier.hpp`:

| lane | flash attention | fp16 tensor cores | int8 tensor cores |
| --- | --- | --- | --- |
| 60, 61, 70 | portable | portable | portable |
| 75 | portable | on | portable |
| 80, 86, 89, 90, 100, 103, 120 | on | on | on |

The portable tier implements all three KV formats, q4_0, q8_0 and fp16, on every lane; a lane
below a floor is never asked for a kernel it cannot run, and the engine never fails for lack of
one. `HYPER_KERNEL_TIER=off` pins the portable tier on every lane for an A/B or a rollback.
`tests/core/gpu_tier_test.cpp` walks every lane and every option combination and fails if one is
left without an implementation; it needs no GPU, so it runs on Windows and Linux alike.


CUDA 13 dropped the three lanes below 7.5. A Pascal or Volta build needs a CUDA 12.x toolkit and
`-DHYPER_EXPERIMENTAL_SM60=ON`; the lab does this for you. An RTX 50 card needs CUDA 13.0 or newer:
a 12.8 build crashed on long prompts on those cards.

The two Jetson modules (Xavier, Thor) are not offered. They are aarch64 and have no lane row, and
this tree has no NEON CPU kernels, so a card that reports one is refused.

## What each lane runs

The kernels a binary contains are fixed when it is built, by the lane it was built for; at run time
the engine dispatches among those kernels by what the card reports. The same prompt is expected to
give the same answer on every card, but only lane 86 has a run record, so that agreement is
unproven elsewhere. The speed and the fast path differ.

- **6.0 (P100).** No int8 dot product and no tensor cores. Attention and the int8 cache run the
  portable fallback. Half arithmetic is full rate here.
- **6.1 (GTX 10).** No tensor cores, and half arithmetic runs at 1/64 of fp32. The int8 dot product
  is the fast unit, so **q8_0 is expected to be the faster KV cache on this lane**, not q4_0. The
  lab says this when it starts. It is a hardware argument, not measured on any rig here (PENDING),
  and `fp16` is correct on this lane but slow.
- **7.0 (V100).** The int8 dot product is there, but no `ldmatrix`, no `cp.async` and no int8 tensor
  cores: attention runs the same fallback as Pascal.
- **7.5 (RTX 20, GTX 16).** First lane with a tensor-core attention path. No `cp.async` and no
  `m16n8k16`/`k32` int8 tensor instruction; it does have IMMA `m8n8k16`, which this engine does not
  use, so the q8_0 cache takes the int8 dot-product tier. A GTX 16 card has no tensor cores at all,
  but it is the same lane. The card holds **16 resident blocks an SM**.
- **8.0 (A100).** Holds 2048 threads an SM and 163 KiB of shared memory. A build that assumes 8.6's
  1536 threads or 99 KiB is wrong here.
- **8.6 (RTX 30).** Holds 1536 threads an SM and 99 KiB of shared memory. This is the lane every
  measured number in this tree comes from.
- **8.9 (RTX 40).** Same occupancy as 8.6. GeForce Ada runs FP32-accumulate tensor math at half
  rate; the professional Ada cards do not.
- **9.0 (H100).** 227 KiB of shared memory, but the engine uses `mma.sync` and not `wgmma`, so a long
  prompt is slower here than the card can be. The answer is expected to be the same; no run on this
  lane records it.
- **10.0 (B200).** `mma.sync` is native, so nothing is emulated. FP4 weights need a build with the
  `a` target suffix. The build writes that target for `12.0`; `121` is REFUSED, so only
  `120` gets an image. An MXFP4 file on 10.0 takes the int8 tiles instead.
- **10.3 (B300).** The int8 tensor path runs at a fraction of 10.0's rate. q8_0 and the quantized
  matmul are correct here but not the fast arm. With no FP4 image for this lane, an MXFP4 file on
  10.3 also takes the int8 tiles.
- **12.0 (RTX 50).** 1536 threads and 99 KiB. The 227 KiB figure in some older documents is a
  copy of Hopper's and does not apply. This lane is built with the FP4 `a` target, so an MXFP4
  prompt can use the FP4 tensor cores there.
- **12.1 (GB10).** REFUSED: the engine needs custom kernels for this card's architecture.
  The owner will not write them now or later. No build and no run is recorded.

## FP4 weights

MXFP4 and NVFP4 are weight formats, not cache formats. The `a` target that the FP4 tensor
instructions need is written for 12.0; 121 is REFUSED, so only 12.0 can be built. 10.0
and 10.3 are not in this build, so an MXFP4 file there takes the int8 tiles. Decode from an FP4
file is integer math on every lane, RTX 50 included: the FP4 tensor cores are used only while a
prompt is read, never while tokens are written. No FP4 speed on 10.0, 10.3 or 12.0 is measured
here (PENDING).

## What runs, and what is refused

This is what the engine ships for the ten x86 lanes. "Runs" means the code path exists. It does
not mean the lane was proven: **only lane 86 has a run record** (a build on Windows and on Linux, a
boot, one prompt, and the engine's own log line naming the lane and the paths it chose). Every
other x86 lane is buildable and unproven, and this page never says it "works". Lane 121 is
REFUSED: custom kernels are needed for this card; the owner will not write them now or later.

| need | lanes | state |
| --- | --- | --- |
| q4_0 cache, native read | all eleven x86 lanes | must be recorded on each lane; only 86 has a record |
| q8_0 cache on the int8 dot-product tier | 61, 75 | paths exist; no per-lane record |
| fp16 cache | all eleven x86 lanes | accepted everywhere, expected to agree; slow on 60 and 61 (6.1 runs half arithmetic at 1/64 rate) |
| tensor-core attention | 75, 80, 86, 89, 90, 100, 103, 120 | exists; only 86 recorded |
| portable attention | 60, 61, 70 | exists; no per-lane record |
| FP4 weights, prompt only | 120 has the `a` image; 100 and 103 take the int8 tiles | decode is integer math on every lane |
| card | 121 | REFUSED: custom kernels needed; not supported |

The engine refuses, with one sentence each:

- a card whose compute capability has no lane row;
- a card whose major version is newer than every machine code version in the binary;
- a driver older than the CUDA version the binary was built against;
- a start that needs more memory than the card has free.

## Memory

The target is 8 GB of VRAM and 32 GB of RAM. The dense weights and the attention cache must fit in
VRAM; the routed experts do not have to, because they are paged from system RAM.

| context, q4_0 | V cache and K cache | what it costs |
| --- | --- | --- |
| 32768 | 576 B a row | about 198 MiB |
| 131072 | 576 B a row | about 792 MiB |
| 131072, q8_0 | 1088 B a row | about 1.5 GiB |
| 131072, fp16 | 3136 B a row | about 4.3 GiB |

The lab refuses a start below 5 GiB of VRAM and warns below 8 GiB. It never lowers the context to
make a card fit. The table gives the attention cache only. The total VRAM one family needs at
131072 is PENDING: no measured total is recorded here.

## Windows

Windows puts a watchdog on every kernel: a single launch that runs longer than about two seconds
resets the driver and the context dies. A very long prompt on a slow lane is the one case where
that can happen. If a start is interrupted this way, raise `TdrDelay` to 60 in the registry, or run
the engine on Linux or in TCC mode on a Tesla card.

## Checking a card

```bat
build-hyper\Release\hyper-device --list-devices
```

On Linux the same program is `build-hyper/hyper-device`. The lab builds it beside the engine, not
on PATH.

It prints the card, its compute capability, the lane it falls in and the toolkit window that
compiles it. A card with no lane row is one the engine has no code for.
