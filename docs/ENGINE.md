# The engine

The engine is one program, `hyper`. It loads one GGUF file, keeps part of it in VRAM and the rest
in system RAM, and writes tokens. The server starts it and speaks HTTP. The lab builds it and
starts the pair.

This page covers the engine's model rules, memory rules and options. For the build, read
[BUILD.md](BUILD.md). For a launcher and the server config, read [LAUNCHERS.md](LAUNCHERS.md).

## One binary, four families

The engine reads the architecture from the GGUF metadata and selects the model code itself.
Cyber-Tiel Coder and other distills share the Qwen3.6 family.

| architecture | family | KV formats |
| --- | --- | --- |
| `qwen35moe` | Qwen3.6-35B-A3B and its distills, including Cyber-Tiel Coder | `q4_0`, `q8_0`, `fp16` |
| `clover_moe` | Clover, through the Qwen3.5/3.6 path | `q4_0`, `q8_0`, `fp16` |
| `flint` | Flint 40B-A2.5B | `q4_0`, `q8_0`, `fp16` |
| `inkling2` | Inkling-2-Mini | `q4_0`, `q8_0`, `fp16` |
| `qwen4exp` | Qwen4-35B-A3B, the primary model | `q4_0`, `q8_0`, `fp16` |

You do not pass a family switch. A second binary is not needed.

`inkling2_loop` is the same Inkling 2 family in its 24-layer loop layout. Every variant
of a family runs, so the engine loads it through the Inkling 2 unit and the lab accepts it
as a launcher like the 48-slot file.

### Load-time warnings

Two checks warn and let the load continue:

- `ssm_a` convention. A Qwen-family file stores `ssm_a` in one of two forms: the Clover form, where
  the tensor is A_log itself, or the Qwen3.6 form, where the engine applies `-exp(a)`. The form is
  chosen from the arch string. A file whose tensor does not match its arch's convention gets a
  warning at load, because the decay rates would be wrong.
- Rope scaling. A file that carries `rope.scaling.*` metadata gets a warning that the engine does
  not apply it. The read uses `rope.freq_base` only, so results at long context can differ from
  what the file was trained for.

## Memory placement

A mixture-of-experts model is larger than an 8 GB card. The engine splits it.

- The dense weights and a cache of routed experts live in VRAM.
- The other routed experts stay in the file mapping. The ones used, or likely to be used,
  are held in RAM; an expert with no use rating (an outsider) is never pinned, so it costs
  no RAM until a token routes to it.
- `--ram-experts-mib N` reserves N MiB of RAM for those experts during answers.
  A negative value is the adaptive hold: the most used experts first, up to the free RAM
  above a 1 GiB floor (the whole outside set is never pinned past the PC's RAM).
- `--expert-swaps N` moves experts that a token keeps using into VRAM, in place of cached ones
  it uses less.
- `--tail-skip N` leaves out an expert that every token of a window ranks below place N. The
  answer can move a little. All four families ship `N = 2` (owner order 2026-11-29): the top two
  are always computed, and the picks below that are dropped only when they would have to come from
  the CPU. Measured at a 12k prompt, same binary: Qwen 46.4 to 61.9-65.3, Flint 41-46 to 65-68,
  Inkling 39.5 to 44.8 t/s, prefill unchanged. Qwen4 ships the same value; no Qwen4 A/B exists
  yet.
- `--cache-bias F` adds F to a Qwen router score for each expert already in VRAM. It changes the
  answer.
- `--no-gpu-experts` keeps every routed expert on the CPU.

The Qwen Q4 preset uses `--ram-experts-mib -1`, and so does Flint: holding the experts in RAM is
the shipped setting that took Flint from 16.3 to about 50-56 t/s. Inkling leaves the budget to the
engine (all of them when they fit). Q5 and Q6 files keep the budget path because their expert set does not fit in 32 GB.

`--vram-reserve-mib N` keeps VRAM free beside the expert cache. The shipped value is `auto`: the
engine takes a sixty-fourth of the card, 128 to 768 MiB, or a thirty-second when the model is close
to the PC's RAM, 128 to 1024 MiB. A bigger card keeps more and swaps less. An explicit value is
raised to 128 MiB at least: that is the safe margin, and the cache takes the rest. An 8 GB card
therefore keeps 128 MiB, which the measured Inkling run holds without paging.

`--phase-swap P,D` sets the floor for every family; each family row carries a default (1024 MiB free
for a read, 512 when the cache fills back), so a run that names nothing still swaps under pressure. A
prompt read takes its staging buffer out of the expert cache only when the card has not the room,
and gives it back when the read ends; the answer then grows the cache into everything that came
free. Nothing is pinned to a card size, and nothing is given up when the card already has P MiB
free. PENDING: P and D are unmeasured defaults, not a tuned pair.

The staging path fills two pinned buffers in turn and copies each to the card while the other one
fills. With `--ram-experts-mib` the pool keeps an expert's gate, up and down back to back, so the
fill takes its gate and up as one copy and its down as another; a mapped expert is three copies.
`HYPER_STAGE_AB=0` is the control arm for a same-binary A/B: it restores three copies an expert
and a four-thread fill. The fill uses the engine's thread count, capped at 8. A prompt batch copies
a whole layer's uncached experts whatever the routing to it, because at a batch of 1024 the routing
selects nearly all of them.

`--vram-pool` claims the card's VRAM once at load and moves it between the expert cache and the
attention caches as the context grows.

## Expert cache policy

The engine keeps the experts it expects to need in VRAM. The rest of the experts stay in RAM.

This is placement only. An expert that is not in VRAM is computed on the CPU, exactly as before.
The cache never drops an expert. It does not change routing or sampling. It can change which experts
the CPU serves, and the CPU and the card add a layer's sums in a different order. Output is therefore
not guaranteed bit-identical. Quality is PENDING; no run was made.

`--expert-policy adaptive` is the self-tuning cache. It is the default. The lab writes it into a
new run config. `classic` keeps the older fixed rule and is still selectable per model.

`--expert-admit v1|v2` chooses the adaptive cache's admission rule. `v1` compares one CPU miss with
one copy and keeps the expert in RAM when the miss is cheaper. `v2` amortizes the copy over the
expert's measured uses, so a hot expert keeps moving in and the resident set keeps following the
workflow instead of freezing. It is capacity-independent: a 24 GB card keeps every expert resident
and swaps nothing, and a 6 GB card keeps the hottest subset it can hold. Qwen4 ships `v2`; the other
families leave the flag empty and keep `v1`. It is placement only and never changes a result.

`--expert-stage-mib N` lets the cache hold up to N MiB of predicted experts on probation.
`0` turns this off. The default is `0`. It needs `adaptive`; with `classic` the engine ignores it
and says so at start. The prediction table holds at most 16384 (layer, expert) slots, 64 layers of 256. A
model with more experts than that across its MoE layers gets a line at start and no prediction term, so
`--expert-stage-mib` has no candidate on that model.

The cache scores an expert by value per byte of VRAM. It follows three time scales: the current
tokens, the current conversation and the model's habit. It also reads the saved profile. A measured
miss cost can veto a move: when the CPU serves an expert more cheaply than a copy, it stays.

An expert that the current token uses is never moved out of VRAM. A resident whose own measured
reuse rhythm says it is due again now is not moved out either: evicting it would turn a hit into a
miss.

The policy learns from written tokens only. A speculative window's rejected guesses are not
counted, an accepted token is counted once, and the policy's token clock moves by the accepted
count. A prompt read feeds it once, at the end of the read. Card-routed work can be reported too,
but only when the whole model is in VRAM, so it is off by default: `HYPER_CARD_ROUTING=1` turns
it on for a measurement.

`HYPER_POLICY_STATS=1` prints one line after each request with the residency hit rate, the
staging precision and confidence, the measured CPU and copy cost, the half-life, the damper and
the cumulative swap count. It is off by default and adds nothing to the decode path.

The self-tuning half-life stays between 128 and 4096 tokens.

Speed on this build is PENDING. Expert dropping is a separate setting, `--tail-skip`, and it does
change results. The lab ships `2` for all four families; it is the one measured decode lever
(Qwen 46 to 62-65 t/s, Flint 41 to 65-68, Inkling 39.5 to 44.8, prefill unchanged; Qwen4 uses the
value but has no A/B yet).

## KV cache

`--kv` selects the format of the K and V attention caches. There are three formats: `q4_0`, `q8_0`
and `fp16`. Nothing else. `--kv int8` and `--kv int8k` stop at load with a sentence naming the
formats that work; those two belong to Gemma 4 and are not this engine's.

| value | bytes a row | families | notes |
| --- | ---: | --- | --- |
| `q4_0` | 576 | all four | the default, and the format this fork tests and ships |
| `q8_0` | 1088 | all four | opt-in, about half the fp16 VRAM |
| `fp16` | - | all four | opt-in, the largest cache |

- The engine default is `q4_0` for `qwen35moe`, `clover_moe`, `flint`, Inkling-2 and `qwen4exp`.
  `--kv fp16` and
  `--kv q8_0` are the opt-in exception. The engine refuses a format a family does not have and
  names the ones it does.
- All three formats are accepted on every lane and are expected to agree; only lane 86 has a run
  record, so agreement on the other lanes is unproven. What differs is the unit the work runs on.
  `fp16` is correct on 6.0 and 6.1 but slow: 6.1 runs half arithmetic at 1/64 of fp32, so a long
  context costs far more there. `q8_0` on 6.1 and 7.5 takes the int8 dot-product (DP4A) tier,
  which is the fast unit on those lanes. The advice that `q8_0` is faster than `q4_0` on 6.1 is a
  hardware argument, not a measured number on this rig (PENDING).
- Inkling-2 accepts `q8_0` and `fp16`, but no speed or quality number is recorded for those two
  lanes here (PENDING); `q4_0` is its tested format, and the lab preset uses it.
- A q4_0 row in the engine log reads `q4_0 KV cache: 576 bytes a row`: K and V for one
  attention layer of one token. Qwen3.6 has 11 attention layers, so one token costs 6,336 bytes.

`--kv-whole` gives the attention caches VRAM for the whole context at load. Without it, the
caches grow with the conversation and the expert cache holds the VRAM until then.

## FP4 weights

MXFP4 and NVFP4 are weight formats, not cache formats. Lanes 12.0 and 12.1 are built with the `a`
target that the FP4 tensor instructions need; 10.0 and 10.3 are not in this build, so an MXFP4 file
there takes the int8 tiles. Decode from an FP4 file is integer math on every lane, RTX 50
included: the FP4 tensor cores are used only while a prompt is read, never while tokens are
written. No FP4 speed on 10.0, 10.3, 12.0 or 12.1 is measured here (PENDING).

## Context

`--max-context N` is the number of tokens the attention caches hold. The engine default is 8192.
Every launcher and every recorded run uses **131072**. The lab offers these presets:

| preset | tokens |
| --- | ---: |
| 128K | 131072 |
| 160K | 163840 |
| 192K | 196608 |
| 256K | 262144 |

128K is the working context and the shipped default. The larger presets are used only when a task
needs them, because the KV cache takes more VRAM and the expert cache gets less.

## MTP and draft blocks

Qwen3.6 and Cyber-Tiel carry their own multi-token prediction head. The engine uses it to guess
the next tokens and checks the guesses in the same pass.

| flag | default | effect |
| --- | ---: | --- |
| `--window N` | 8 | the pass ceiling: the token and up to N-1 guesses |
| `--draft on\|off` | off | a separate draft head from `--draft-model`; never with `--mtp` |
| `--mtp on\|off` | on where the file has one | the model's own block |
| `--mtp-guesses N` | 3 | most tokens the block may guess in a round |
| `--ngram on\|off` | on | the repeat lookup; independent of the block |
| `--ngram-guesses N` | 7 | most tokens the repeat lookup may fill |
| `--ngram-match N` | 3 | the shortest repeat worth proposing from; 0 = never |
| `--draft-model FILE` | none | the draft head's file, when the model has no block of its own |

These are three separate systems. `DRAFT` and `MTP` are two sources for the one block that guesses
ahead, so they are mutually exclusive: the engine refuses both on. The repeat lookup (`NGRAM`) is
independent and runs with either, or with neither; it loads no weights and every proposal is
checked. `--lookup` and `--no-draft` are older names. `--window` is only the ceiling; the depth
flags decide how much of it each source may use.

MTP and a draft head are two different things. MTP is a block inside the model file: Qwen3.6 and
Cyber-Tiel carry it, and it predicts the next tokens from the same weights. A draft head is a
separate small model that proposes tokens; the engine uses one only when the model file has no MTP
block. `--draft-model` names that separate file: for Qwen3.6 the same family and vocabulary, for
Inkling 2 a dflash file, which also needs `--kv q4_0`. Flint has neither.

The lab resolves a drafter the way it resolves a projector: the model's folder first, then a
subfolder, the folder above, then a nearby folder, with a shared name token breaking a tie. A file
pairs only when its name carries a draft marker, it is under 200 MB and under a quarter of the
model, and its family and vocabulary match. The editor's `draft file` row lists the candidates,
marks the one in use with `*`, and says why a candidate is refused. A drafter with a window of one
is inert, so applying one raises the window.

## CPU threads and core pinning

- `--threads N` sets the CPU threads for experts outside VRAM. The default is 70 percent of the
  CPUs the process may use. On Linux a cgroup CPU quota caps the usable count, and inside the
  quota the default takes every CPU it allows.
- `--cpu-cores N|LIST` keeps the process on physical cores. A count takes cores from the highest
  number down. A list takes ranges, as `2-7` or `1,3-5`. Windows and Linux.
- `--cpu-threads LIST` keeps the process on logical processors, SMT siblings included. Windows
  and Linux. Do not use it with `--cpu-cores`.
- `--any-node` lets the threads run on any NUMA node. The default is the node that holds most of
  the experts.

On Windows the pin is limited to one processor group, which holds 64 logical processors. A
process in several groups, or a CPU with more than one group, is left unpinned with a sentence.
On Linux the cores mode folds SMT siblings: each physical core is pinned by its first allowed
logical processor, and a list names cores rather than logical processors.

The worker threads are not pinned unless `--cpu-cores` or `--cpu-threads` is given. On a laptop,
leave 1 or 2 cores for the system. The lab's Settings page writes the list.

## Prompt and conversation cache

| flag | default | effect |
| --- | ---: | --- |
| `--prompt-batch N` | 1024 | prompt tokens read at a time |
| `--prompt-cache N` | 6 | checkpoints kept of a conversation |
| `--prompt-cache-every N` | 2048 | a checkpoint every N prompt tokens |
| `--conversation-cache-mib N` | 0 | RAM for parked conversations |
| `--pinned-session FILE` | none | a session that stays for the whole run |

A checkpoint is about 63 MiB of RAM on Qwen3.6. Raise `--prompt-cache` only when RAM is free.

## Several answers at once

`--batch N` writes N answers together, each with its own sequence and attention rows. The maximum
is 8. `--batch-mtp` also guesses the next token of each answer in that mode. This is useful for
agents that send several short requests.

## Pictures

The picture encoder is a separate program, `hyper-vision`, built from `tools/vision`. The model
file needs an mmproj file.

The encoder always runs on the CPU, in RAM, never on the GPU, for every family. The server pins it
to physical cores the model does not hold, gives it one thread per pinned core, and starts it at
below-normal priority when no core is free. A vision section's `"gpu"` key is ignored.

- Qwen3.6 and Cyber-Tiel use `mmproj-Q8_0`.
- Flint has no mmproj file here.
- Inkling-2 uses `mmproj-BF16`. It needs the `inkling2v` projector, which the pinned llama.cpp
  does not have: the pictures stage applies `third_party/records/llama.cpp/patches/inkling2v/` with
  `tools/vision/Add-Inkling2v.ps1 -LlamaDir <checkout>` before it configures. The script refuses a
  llama.cpp version it was not written for. A 640x640 picture makes 256 rows of width 2304.
- When a server runs without the encoder, it replaces each picture with a short text note. The
  request does not fail.

The lab builds the encoder when the `pictures` setting is on and the model has an mmproj file.

A projector belongs to the folder the model sits in. One projector beside several quants serves
them all; a projector in a sibling model's folder is never used. The editor's `mmproj` field opens
a picker that lists the files near the model, nearest first, as `folder/file.gguf`, so a wrong
pairing can be seen and corrected. A family with no picture path cannot be given one.

## Serving

Start one engine as a server:

```bat
build\hyper.exe --model "path\to\model.gguf" --max-context 131072 --serve
```

The normal path is the Python server, which starts and holds the engine:

```bat
python serve\server.py --engine hyper --config "settings\model.json" --port 8080 --open
```

The server speaks the OpenAI and Anthropic APIs on `127.0.0.1:8080`. It is reachable from this PC
only by default. See [LAUNCHERS.md](LAUNCHERS.md).

## Diagnostics

| flag | output |
| --- | --- |
| `--dump-layers` | a checksum of every layer's stages |
| `--top-probs N` | the N most likely token ids at every step |
| `--tokens ID,ID,...` | run one fixed prompt without the server |

The engine prints one line per request with the read time, the generated time and the drafts:

```
prompt N tokens = R reused + K read in X ms (Y tok/s), M generated in Z ms (T tok/s), drafts accepted A of B
```

That line is the only source for a speed number on this project.

## Limits

- Only CUDA is supported and tested. The build is always native, and the binary holds code for the
  CUDA architectures you name. There is no portable build and no switch for one.
- One card by default. `--layer-split` spreads the layers across the CUDA devices the process
  sees.
- Core pinning works on Windows and Linux. On Linux the engine reads the NUMA node and the
  sibling lists from sysfs and pins the process there.
- The engine loads one model at a time. The server serialises requests or batches them; it does
  not hold two models.

### When it refuses to start

The engine checks the card, the driver and the memory plan before it loads a model. Each answer is
one sentence, printed before the model is touched:

- The card's major version is newer than every machine code version in the binary. Running the
  older code from PTX would take fallback paths the launch was not sized for, so the engine stops
  and names the newest architecture it carries. `HYPER_ALLOW_PTX_JIT=1` overrides this, with a
  warning line.
- The NVIDIA driver supports an older CUDA than the one the engine was built against. The first
  kernel would fail with an error that names no version, so the engine prints both versions and
  stops.
- The card's compute capability is not one of the twelve lanes the engine builds for. The engine
  lists the lanes and stops; rebuild for the card's own lane.
- The start needs more memory than the card has free. The engine prints both figures and stops.
