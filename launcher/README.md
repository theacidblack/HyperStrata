# hyper_lab

`..\hyper_lab.bat` is the only entry point. This folder holds its data.

| file | what it is |
| --- | --- |
| `models.json` | the supported models and your settings for them. The lab edits it. |
| `build.json` | the build choice the lab remembers (arch, jobs, folder, vision) |
| `run\<id>.json` | the run config written before a start; regenerated every time |
| `hyper_lab.ps1` | the TUI itself |

`models.json` is the list. Each entry carries the GGUF path, the mmproj path, context, KV, sampling,
MTP and the engine flags. A model with no GGUF path shows `needs a GGUF`.

The lab builds with:

```
cmake -S <root> -B <root>\build -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DSTRATA_PORTABLE=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=<arch>
cmake --build <root>\build --config Release --target strata-poly --parallel <jobs>
```

and then copies the result to `build\hyper.exe`. There is no portable build and no second build
script.

Non-interactive checks:

```
powershell -File launcher\hyper_lab.ps1 -SelfTest
set LAB_MODEL=<a .gguf>
powershell -File launcher\hyper_lab.ps1 -ConfigTest
```
