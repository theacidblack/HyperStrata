# HyperStrata v0.2.0

**2026-11-26**

HyperStrata is a fork of PolyStrata `0.1.45-poly.10` for one machine: an NVIDIA card with 8 GB
of VRAM and 32 GB of system RAM. A PC with 16 GB runs it more slowly; the lab says so before a
model starts. This release serves Qwen3.6 and its distills, Flint and
Inkling 2 from one CUDA engine, makes the q4_0 KV cache the default, moves pictures to the CPU,
and makes the lab the entry point.

## How this release is delivered

This release is source only. No prebuilt engine is included. Read the source first if you want,
then build the engine on this PC with the lab. The only downloaded build input is the pinned
llama.cpp source archive, and its SHA-256 is checked at configure time. A signed prebuilt engine
may be offered in a later release if the project earns a reputation. It is not in this release.

## What changed

### Engine

- One engine, `hyper`, reads the family from the GGUF header.
- The KV cache defaults to q4_0. A run with no `--kv` selects q4_0; Inkling 2 accepts only q4_0.
- q8_0 and fp16 are opt-in for Qwen3.6 and Flint.
- A q4_0 row is 576 bytes for K and V together. A q8_0 row is 1,088 bytes.
- A q4_0 flash-attention path serves the prompt read.

### Pictures

- The encoder runs on the CPU, in RAM, never on the GPU, for every family.
- It loads only the mmproj file, so a family llama.cpp does not know can still encode pictures.
- Inkling 2 pictures use their own projector, applied at build time.
- No encoder means a short text note in place of the picture. The request does not fail.

### Lab and launchers

- `hyper_lab.bat` is the entry point. It builds, scans a model folder and starts a model.
- The scan keeps only the families this engine runs.
- The lab turns a folder into complete launchers: one text row and, where a projector exists,
  one picture row per file, with every accepted flag written out.
- One preset per family, all at 131072 tokens and q4_0.

### Builds and cards

- Builds target RTX 20, 30, 40 and 50 cards. A build with no architecture value targets RTX 50
  only, so name your card's value.
- A GTX 10 card (compute 6.1) uses a separate experimental lane: CUDA 12.x, Ninja, the value
  `61` and the Pascal option.

### Supported models

- Qwen3.6-35B-A3B in Q4, Q5 and Q6, and Cyber-Tiel Coder.
- Flint 40B-A2.5B, text only; it has no mmproj file here.
- Inkling-2-Mini, the 48-layer file, in Q4 only. The 24-layer file is not offered.

## Upgrade from 0.1.0

- The KV default is q4_0. A saved config with no `--kv` runs q4_0.
- A q4_0 row is 576 bytes for K and V together, not 288 bytes, which counted K alone.
- Older prefill numbers used a different cache unless the run passed `--kv`. Do not compare.
- The 24-layer Inkling Mainline file is not offered. One 48-layer Inkling file is offered.
- Complete launchers replace hand-written flags. An explicit value does not follow a later
  default; reset to the family template to pick up a new default.
- Pictures never use the GPU. A `"gpu"` key in an old vision section is ignored.

## Trust, scope and safety

- This is an experimental fork with a tight scope: one 8 GB NVIDIA consumer card, 16 to 32 GB of
  RAM, 131072 context and q4_0 KV. A larger card works; 16 GB of RAM runs the smaller files only.
- It is a fork, not an official NVIDIA or Microsoft product.
- A locally built engine is unsigned, so Windows SmartScreen may warn. That is expected.
- The trust model is unsigned source you can inspect and build, not a binary you must trust.
- It is not a sandbox. It binds to 127.0.0.1 by default, and no API key is needed locally.
- A non-loopback bind without an API key is refused.

## Verification

Measured on an RTX 3070 Ti Laptop, 8 GB VRAM, 32 GB RAM, Windows, CUDA 13.3, 131072 context.

- Tests after the HIP targets were removed: 62 of 63 pass; `poly_fattn_test` and
  `poly_sink_attend_test` pass.
- q4 flash prompt read: 1,964.5 t/s against 1,889.0 t/s. The 3.9 percent difference is inside
  the 8.2 percent noise band.
- Inkling 2 picture: `OK 256 16 16`, 2,359,316-byte record, 10.65 s on 8 threads; a text turn
  after ran at 38.6 tok/s.
- Smoke load: 9.1 s, `q4_0 KV cache: 576 bytes a row`.
- Recorded: Qwen3.6 98-102 tok/s decode, 1,519-1,769 read; Flint 56-63 decode, about 1,500 read
  at 11,437; Inkling 2 41.5 decode, 932.9 read at 13,699.

## Known limits

- Pascal runtime is PENDING. The build compiles with only sm_61 code.
- Runs on RTX 20, RTX 40 and RTX 50 cards are PENDING.
- The standard workloads in `BENCH.md` are PENDING for every file. Qwen3.6, Cyber-Tiel and
  Flint need one current-build run.
- `ple_parity` is red by design. The all-CPU variant build is not supported by the current link.
- Vision costs about 11 s per 640x640 picture on 8 threads, and about 21 s on two free cores.
- The Inkling 2 flash default needs an A/B. The Flint lab preset uses 1024 and the automatic RAM
  budget, where the bat launchers used 2048 and -1.
