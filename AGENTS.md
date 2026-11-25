# AGENTS.md

HyperStrata is one engine, `hyper`, for three model families on an 8 GB NVIDIA card with 32 GB of RAM:
Qwen3.6-35B-A3B (and its distills, such as Cyber-Tiel), Flint 40B-A2.5B, and Inkling-2-Mini.

## What this tree is

- Engine: `src/hyper/` (target `hyper`, binary `build\hyper.exe`, built in `build-hyper\`).
- Server: `serve/server.py`, OpenAI- and Anthropic-compatible, tag `[hyper]`.
- Lab: `hyper_lab.bat` -> `launcher/hyper_lab.ps1`. It is the only entry point to build and run.
- KV is `q4_0` for all three families. Context is 131072.

## What this tree is not

- No second engine. No GLM, DeepSeek, Gemma, LFM, Kolibri or Ornith code.
- No Metal, SYCL or HIP backend. CUDA only.
- No portable build. `STRATA_PORTABLE` stays OFF.
- No IQ quants. Use Unsloth GGUF files.

## Build

```
cmake -S . -B build-hyper -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON ^
  -DGGML_NATIVE=ON -DSTRATA_PORTABLE=OFF -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build build-hyper --config Release --target hyper --parallel 6
```

Copy `build-hyper\Release\hyper.exe` to `build\hyper.exe`. Clear a stray `CL` variable before building.

## Tests

- Engine: `ctest --test-dir build-hyper -C Release`
- Server: `python -m pytest serve -q`
- A speed claim needs a same-binary A/B on the same prompt. Do not claim an unmeasured number.

## Style

- Plain words. One fact per sentence.
- Stage files by name. Never `git add -A`.
- Keep local paths, model files, logs and builds out of the tree.
