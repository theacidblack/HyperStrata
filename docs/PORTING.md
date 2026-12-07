# Porting a new arch

This page is the procedure for adding a model family to the engine. It is written so that most of
the work is copying a row and filling fields, not designing. Read
[ARCHITECTURE.md](ARCHITECTURE.md) first; this page assumes its rules.

A new arch is a new **unit**. It gets its own files, its own row in each registry, and its own
tests. It does not get a branch inside another arch's unit, and it does not get a special case in
shared code. If the port needs either, stop: the design is wrong.

Do one arch per change. A port is finished when the verification matrix at the end passes for
that arch and the other arches' tests pass without edits.

## 1. Before you touch a file

The engine runs four arches today: Qwen3.6, Flint, Inkling 2 and Qwen4. Adding a fifth is an owner
decision, not an agent's. Confirm:

- The GGUF files exist and their `general.architecture` string is known:
  `python -c "import sys; sys.path.insert(0, 'tools'); from gguf_reader import GGUFFile; print(GGUFFile(r'FILE.gguf').metadata.get('general.architecture'))"`.
- The arch has a real workload on the target hardware: 8 GB VRAM and 32 GB RAM. If it cannot run
  at 131072 context on that machine, it is not a supported arch.
- The name is settled. The GGUF arch string is the canonical name everywhere; a family name is a
  second string only when one family owns several GGUF arch strings.

## 2. The engine container

Create the container under `src/hyper/arch/<name>/`. It is a copy of the closest existing
container, trimmed to the new family, not just a unit file:

| file | holds |
| --- | --- |
| `<name>.hpp` | the class, its geometry, its load/read/decode interface |
| `<name>.cpp` | the loader, the layer map, the read and decode path, this arch's tuning |
| `<name>.cu` and `<name>_kernels.hpp` | only if this arch needs kernels no other arch uses |
| `<name>.cuh` | only for kernels that live beside the unit |
| `engine.cpp`, `engine.hpp` | the container's host: load, expert cache, KV, staging, decode |
| `main.cpp` | the container's CLI, config and serve loop |
| `cpu_experts.cpp`, `spill.cpp`, `stage_copy.hpp`, `dev_*`, `vision.*` | the frame files this family calls |

The class derives from the engine's unit interface and implements what the host calls: load,
read (prefill), decode (one token), KV format rules and drafter policy. Copy the closest existing
container (`arch/qwen35/` for a Qwen-family MoE, `arch/flint/` for a plain MoE, `arch/inkling2/`
for a repeated core) and delete what does not apply. Do not leave unused fields.

Rules that are checked, not advice:

- The unit includes no other container's header.
- The unit names no other arch in a branch.
- Shared code learns this arch only through the registries in step 3.

### Build the container

The engine sources are not compiled directly into `hyper`. They are compiled inside
`namespace hyper_<arch>` by one generated wrapper per file:

1. Write the container's source list to `src/hyper/arch/<name>/BUILD.txt`, one path per line,
   relative to the container folder. That file is the only list; the generator reads nothing else.
2. Run `python tools/make_unity.py --arch <name>` (or `--all`). This writes
   `src/hyper/shell/gen/<name>/w_*.cpp` and `w_*.cu`.
3. Add `<name>` to `_hyper_arches` in the "one binary, four engines" block of `CMakeLists.txt`.
   That loop creates the `hyper_<name>` static library and links it into the `hyper` target.
4. Add the name to `src/hyper/shell/dispatch.hpp`, and its entry to `shell/entries.hpp` and the
   dispatch in `shell/main.cpp`.

Do not add an `add_executable(hyper ...)` line and do not list the container sources there; the
wrapper is what keeps the four copies from colliding.

Kernel ownership: every container compiles its own `kernels.cu`, `fwht.cu`, `mmq*`, `native_mmvq.cu`,
`fused_gr.cu`, `device.cu`, `gpu_lane.cpp`, `memory.cpp` and drafter sources; Qwen3.6 alone compiles
`fattn.cu`. List the new arch's copies in its `BUILD.txt` and regenerate. The root `kernels.cu` and
friends are test inputs, not build inputs. Do not add a shared kernel target for a new arch.

## 3. The registries

There is one registry per layer. A new arch adds exactly one row to each, and no other file in
that layer learns the arch's name.

### Shell dispatch: `src/hyper/shell/dispatch.hpp`

Add the GGUF strings and the short container name to `family_for()`. Add the entry declaration to
`shell/entries.hpp` and the call in `shell/main.cpp`. This is the only shared file that names the
four containers.

### Engine, C++: `src/hyper/arch/<name>/engine.cpp`

The container carries its own single-family registry, copied from the closest container.

1. Add the family to `enum class Family`.
2. Add a row to `kFamilies[]`, in the same order as the enum. The fields, in order:

   | field | meaning |
   | --- | --- |
   | `arch` | canonical name: what the checks and the log call the family |
   | `display` | the name `--help` prints |
   | `kv_q4_0`, `kv_q8_0`, `kv_fp16` | the KV formats this family can read; q4_0 is the default |
   | `cache_bias` | whether `--cache-bias` applies (the router is a softmax of the picks) |
   | `reserve_mib` | least VRAM kept free beside the expert cache; 0: the default decides |
   | `swap_prefill_mib` | `--phase-swap` P when the caller names none; 0: no swap |
   | `swap_decode_mib` | `--phase-swap` D when the caller names none; 0: no fill-back |
   | `moe_pipeline` | the unit posts the layer's CPU experts in `moe()` and joins them in `moe_add()` |

3. Add a row to `kArchNames[]` for every GGUF arch string that maps to the family.
4. Add the case to the `make()` switch that builds the unit. The switch is exhaustive, so the
   compiler stops you if a family has no unit.

Nothing else in `engine.cpp` changes. `find_arch`, `family_desc` and the option checks read the
tables.

### Vision, C++: `src/hyper/arch/<name>/vision_registry.hpp`

Add one `VisionArch` row: the GGUF arch string, whether it reads pictures, the projector type its
mmproj file must declare, and the refusal reason when it does not. Copy the container's row and
trim it; the engine's `--mmproj` check and the server's choice of encoder both read this table.

### Server, Python: `serve/archs.py`

Add the family to `FAMILIES`, then a row or entry in each of:

- `ALIASES` (GGUF arch string to family; a family that is itself a GGUF arch string also needs it),
- `VISION` (the projector, its file name, or `None` and the reason it reads text only),
- `NO_VISION_ARCHS` (a GGUF arch inside the family with no picture path),
- `CALL_FORMATS` (the tool-call syntax `serve/frontend.py` parses),
- `NATIVE_TEMPLATE` (`True` when the family has no Qwen-style fallback template),
- `FAMILY_MODEL_NAMES` (the API's model name when the config names none),
- `MODEL_CARD_SAMPLING` (`{}` until the model card's values are recorded).

Then add the family's name to any server test that lists the known families
(`serve/test_archs.py`, `serve/test_family_name.py`).

### Lab, Python: `launcher/newlab/hyperlab/services/archs.py`

This is the shipped lab. Add one `ArchRow` to `ARCH_TABLE`, and copy the closest row. The fields:
`family`, `name`, `archs`, `scan_names`, `preset_family`, `preset_aliases`, `kv_formats`,
`cache_bias`, `mtp`, `batch`, `draft`, `vision`, `no_vision`, `preserve_thinking`, `gdn_mma`,
`ram_experts`, `tail_skip`, `window`, `lookup`, `attn_requant`, `loop_bf16`, `refused`,
`refused_note`, `guess`, `blurbs`, `match_words`, `flags`, `loop_from`, `loop_to`, `loop_runs`.

`kv_formats` may be a subset of `ARCH_KV_ACCEPTED`, never more; it must match the engine row. A
row with a bad field fails the table checks.

### Lab, PowerShell (old lab only): `launcher/legacy/lab/archs.ps1`

Use this only when you work on the old lab. Add one row to `$script:ArchTable`. Copy the closest
row and set every field; the loader reads them, so a missing field is a start-time failure, not a
default:

`Family`, `Archs`, `ScanNames`, `Name`, `PresetFamily`, `PresetAliases`, `KvFormats`,
`CacheBias`, `Mtp`, `Vision`, `NoVision`, `GdnMma`, `RamExperts`, `TailSkip`, `Window`, `Lookup`,
`AttnRequant`, `LoopBf16`, `Refused`, `RefusedNote`, `Guess`, `Blurbs`, `MatchWords`, `Flags`,
`LoopFrom`, `LoopTo`, `LoopRuns`.

`KvFormats` may be a subset of `$script:ArchKvAccepted`, never more; it must match the engine row.

### Presets: `launcher/presets.json`

Add one preset per family, with the fields the other rows carry. The context is 131072. The KV
is `q4_0`.

## 4. Reader and geometry

The GGUF reader is shared and reads by name (`<arch>.block_count`, `<arch>.attention.head_count`,
...). A new arch whose metadata names do not follow its conventions needs its own accessors in
its unit, not a change to the reader.

Add the refusal for a file this engine does not run (a variant with a different core, a file from
another family) to the lab row's refused list and to `serve/archs.py` when the server must
refuse it too. Every layout of a supported family runs: Inkling 2's 24-layer loop file is accepted
through the Inkling 2 unit.

## 5. Tests

Each unit owns its tests. Add:

- a kernel parity test per new kernel (`tests/` or `src/kernels`), registered with `add_test` in
  `CMakeLists.txt`, named `hyper_<name>_*`;
- a server test that resolves the arch, its tool format, its template rule and its pictures;
- a lab check in the shipped lab's table tests for the new row (a row with a bad field fails them).

Then run the shared gates. None of them may be edited to pass:

```sh
ctest --test-dir build-hyper -C Release
python -m pytest serve -q
python -m pytest launcher/newlab -q
python tools/check_boundary.py
```

The full lane adds `-n 8` to the lab and server runs. The old lab's `-SelfTest` and `-FrameTest`
switches belong to `launcher/legacy/hyper_lab.ps1` and do not cover the shipped lab.

`check_boundary.py` must report no new isolation finding for the new arch: its name may appear
only in its container, in its registry rows, in its tests, and in its docs page.

## 6. Docs

Add the model page under `docs/models/`, a row in `docs/MODELS.md`, and a line in the
per-arch table in `ARCHITECTURE.md`. Leave an unmeasured number as PENDING.

## 7. Verification matrix

A port is done when every row passes on that OS. A row that was not run stays PENDING, not
"works". One run upgrades one OS and one lane. A row reads "supported" only when it is PROVEN on
that OS and lane; other lanes and other systems stay PENDING or REFUSED.

| check | how | pass means | OS and tier |
| --- | --- | --- | --- |
| clean configure | `cmake -S . -B build-<name> -DHYPER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<arch>` | configure and build with no warning from the new unit | PROVEN on the OS and lane you ran; else PENDING |
| engine tests | `ctest --test-dir build-<name> -C Release` | all pass, including the new `hyper_<name>_*` | PROVEN on each OS you ran |
| load | `hyper --model FILE --serve` on the target card | `READY <context> stop` at 131072 | PROVEN for that OS and lane |
| text | one chat request through `serve/server.py` | answer arrives, engine log shows read and decode | PROVEN for that OS and lane |
| tools | one tool-call request | the family's call format parses | PROVEN for that OS and lane |
| pictures | a request with an image, when the family has a projector | answer arrives, or the 400 names the reason | PROVEN for that OS and lane |
| KV | default q4_0 | loads and answers; q8_0 and fp16 only when the engine row allows them | PROVEN for that OS and lane |
| other arches | the same prompts on the other families | unchanged output and speed | PROVEN on each OS you ran |
| speed | same-binary A/B on the archived prompt | a number, or PENDING; never a number from another arch | PROVEN number, or PENDING |
| lab | `python -m pytest launcher/newlab -q` | the new row appears, the model scans, the build plan is right | PROVEN on each OS you ran |

macOS is REFUSED on every row: there is no CUDA and no Metal build.

## 8. What not to do

- Do not add a fifth `if (arch == "...")` to shared code. Add the row.
- Do not make the new arch reuse another unit's decode path "for now". That is the generic path
  the rules forbid.
- Do not lower the context to fit. 131072 stays.
- Do not claim a speed from another card or another build. Unmeasured is PENDING.
- Do not edit another arch's tests to make the new one pass.
