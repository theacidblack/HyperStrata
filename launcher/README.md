# hyper_lab

`..\hyper_lab.bat` is the only entry point. This folder holds its data.

| file | what it is |
| --- | --- |
| `models.json` | the supported models and your settings for them. The lab edits it. |
| `models.json` | also the only file the lab writes inside the source tree |
| `hyper_lab.ps1` | the TUI itself |

Everything the lab writes at run time lives beside the source, not in it:

```
<parent of the source>\hyper-lab\
  logs\      engine and server logs, one per model
  run\       the run config written before a start
  packs\     tokenizer packs and expert profiles
  backup\    hyper-<timestamp>.exe rollback copies
  build.json the build choice (arch, jobs, folder, vision)
```

Set `LAB_HOME` to move that folder somewhere else. The build itself stays in the source tree's
`build\` folder, which git ignores.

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
