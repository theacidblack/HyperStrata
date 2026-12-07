# llama.cpp and ggml, pinned

## Version

- Repository: https://github.com/ggml-org/llama.cpp
- Commit: `3cf03257f219afbe7334045ff7c6a06ac68c627d`
- Archive: `https://github.com/ggml-org/llama.cpp/archive/3cf03257f219afbe7334045ff7c6a06ac68c627d.tar.gz`
- Archive SHA256: `c076d7534afa0e5d0ec2a0d425b11e791c16f3de0d727221aea071cef156a280`
- Licence: MIT, Copyright (c) 2023-2026 The ggml authors. Text in `licenses/llama.cpp-MIT.txt`.

The GDN MMA code was adapted from a second commit:
`7182ef71e6d5dd0c8ea76486fac134fcd25025d4`.

## How the build gets it

`CMakeLists.txt` declares it with `FetchContent` (search for `strata_llamacpp`).
With nothing set, the configure downloads the archive above into
`build-hyper/_deps/strata_llamacpp-src/`. To use a local checkout instead, pass
`-DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP=<path>`. The lab keeps its checkout under
`hyper-lab/src/llama.cpp/`.

Nothing in this folder is compiled. It records what the build uses.

## What we take from it

- `ggml` headers and `ggml-base`: tensor types, block layouts, row sizes.
- `ggml-cpu`: the CPU expert dot products and `ggml_quantize_chunk`.
- `mtmd`, `llama`, `clip`: the in-process image encoder (`STRATA_ENABLE_VISION`).
- `ggml/src/ggml-cuda/quantize.cu` and the `mmq-instance-*.cu` template
  instantiations: the prompt matrix-product kernels.
- `ggml/src/ggml-cuda/fattn-mma-f16.cuh`: the base of our flash-attention kernel,
  with the changes in `patches/fattn-mma.patch`.
- `ggml/src/ggml-cuda/gated_delta_net.cu` family: the base of the GDN MMA code.
- `gguf-py` for the Python tools, when a checkout is present.

The arithmetic of `src/kernels/cuda/*` follows the same ggml graphs; those files are
ours and carry the reference commit in their banner.

## Patches we apply

| file | target | what it does |
| --- | --- | --- |
| `patches/fattn-mma.patch` | `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | three marked HyperStrata changes: a computed causal mask, per-tile softmax max/sum output, and the tile receiving that output. Checked by `tools/test_fattn_sync.py`. |
| `patches/inkling2v/` | `tools/mtmd` | adds the Inkling 2 vision projector (`models/inkling2v.cpp` plus text hunks), applied by `tools/vision/Add-Inkling2v.ps1`. |

The upstream `fattn-mma-f16.cuh` this patch applies to has SHA256
`39f766ffc260595f1483adbf4c5b3741c43a84691edba703d2cac6fa80a97a32`.

## Updating

1. Change the commit and the archive hash in `CMakeLists.txt`.
2. Re-apply `patches/fattn-mma.patch`; if upstream moved, regenerate it and update the
   upstream SHA256 above. Run `python tools/test_fattn_sync.py`.
3. Re-apply the Inkling 2 vision delta with `tools/vision/Add-Inkling2v.ps1`, or
   refresh `patches/inkling2v/` from the new checkout.
4. Record the new commit here and in `NOTICE` if the licence text changed.
