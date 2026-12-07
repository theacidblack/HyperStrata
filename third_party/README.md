# Third-party records

HyperStrata is its own project. This folder is the single place for every third-party
component: one record, one licence, one pinned version, one import point. Nothing
third-party is copied into `src/`, an engine folder or a tool folder.

## Rule (owner order 2026-12-07)

- A third-party component is imported by the build from its pinned source; it is never
  pasted into our tree.
- When we adapt part of one (a kernel, a block layout, a decoder), the adapted file stays
  our code in the engine that owns it, and it is listed in that component's `DERIVED.md`
  with its upstream path. The list is enforced by
  `tests/prod/third_party_provenance_test.py`, so a new adaptation cannot stay unrecorded.
- A change to a third-party source is a patch in `records/<component>/patches/`. A patch
  that is not here does not exist.

## What belongs here

- `licenses/` - the verbatim licence text of each component we redistribute or derive
  from, or a pointer when the licence forbids redistribution.
- `records/<component>/PINNED.md` - the exact version, where it comes from, what we
  compile or copy from it, and how to update it.
- `records/<component>/DERIVED.md` - every file of ours adapted from it, by path.
- `records/<component>/patches/` - every change we apply to third-party source, as a
  patch or a delta pack.

## What does not belong here

- The dependency source itself. The build imports the pinned llama.cpp archive into the
  build tree (`_deps/hyper_llamacpp-src/`), or reads a checkout the user names with
  `FETCHCONTENT_SOURCE_DIR_HYPER_LLAMACPP`. The lab keeps its own checkout.
  `.gitignore` already excludes `third_party/llama.cpp*/`, `third_party/*.zip` and
  `third_party/metal-cpp/`.
- Our own code. That lives in `src/`, in the engine that owns it, and only the derived
  list names its upstream origin.


## Components

| component | version | licence | why we use it |
| --- | --- | --- | --- |
| llama.cpp / ggml | commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` | MIT | ggml ABI, `ggml-base`, `ggml-cpu`, GGUF, mtmd/clip vision, CUDA MMQ and attention sources |
| llama.cpp GDN MMA | commit `7182ef71e6d5dd0c8ea76486fac134fcd25025d4` | MIT | gated-delta-net MMA arithmetic, adapted |
| NVIDIA CUDA toolkit | the toolkit the build names | NVIDIA CUDA Toolkit EULA | runtime, cuBLAS, cuBLASLt |
| Python packages | `requirements.txt` | each package's own | server, lab, tools |

Details in `records/llama.cpp/PINNED.md` and `licenses/README.md`.

## Attribution rule

The project README ends with a **Third parties** section naming PolyStrata, Strata,
GGML/llama.cpp, the CUDA toolkit and the Python packages. That section is permanent.
This folder is where the licence texts and the exact versions live.
