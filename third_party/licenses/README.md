# Licence texts

| file | component | licence | redistributable |
| --- | --- | --- | --- |
| `llama.cpp-MIT.txt` | llama.cpp and ggml | MIT, Copyright (c) 2023-2026 The ggml authors | yes, text included |
| `stable-diffusion.cpp-MIT.txt` | stable-diffusion.cpp | MIT, Copyright (c) 2023 leejet | yes, text included |
| - | NVIDIA CUDA toolkit | NVIDIA CUDA Toolkit EULA | no; see below |
| - | Python packages | each package's own | not copied; see `requirements.txt` |

## llama.cpp and ggml

One MIT text covers both: llama.cpp ships ggml in the same repository under the same
licence. The file here is the one from the pinned checkout
(`LICENSE` at commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`).

## NVIDIA CUDA toolkit

The EULA does not allow redistributing the toolkit. The build does not: it links
against the toolkit the user installed, and on Windows the install step copies only
`cublas64_*.dll` and `cublasLt64_*.dll` beside the engine so it starts without the
toolkit on `PATH` (CMakeLists.txt: the `cublas` copy rules). The EULA is at
https://docs.nvidia.com/cuda/eula/.

## Python packages

The server, lab and tools use the packages named in `requirements.txt`. Each keeps
its own licence and is installed by the user, not redistributed here.
