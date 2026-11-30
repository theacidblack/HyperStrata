# Make a launcher

A launcher starts the server and the engine with your settings. One launcher is two files:

- a **JSON config** with the engine flags and the sampling settings;
- a **batch file** (Windows) or shell script (Linux) that starts the server.

The lab writes both for you on Windows and on Linux. A hand-written launcher is the same pair;
on Linux the script keeps its name and ends in `.sh`. Use this page when you write a launcher by
hand.

## Canonical launcher per arch

Every launcher the lab creates starts from the shipped launcher for its arch. This is the
tuning it carries; the lab's self-test fails if a created launcher drifts off it.

| flag | Qwen3.6 | Flint | Inkling 2 |
| --- | --- | --- | --- |
| `--max-context` | 131072 | 131072 | 131072 |
| `--kv` | q4_0 | q4_0 | q4_0 |
| `--kv-rotate` | on | on | on |
| `--prompt-batch` | 1024 | 1024 | 1024 |
| `--window` | 8 | 1 | 1 |
| `--lookup` | 2 | 0 | 2 |
| `--tail-skip` | 2 | 2 | 2 |
| `--expert-swaps` | 64 | 64 | 64 |
| `--attn-requant` | - | - | q5_0 |
| `--loop-bf16` | - | - | on |
| draft | from the file (MTP) | off | off |
| sampling | 0.6 / 0.95 / 20 / 0 | 0.6 / 0.95 / 20 / 0 | 0.6 / 0.95 / 20 / 0 |

`--tail-skip 2` is the shipped decode lever for all three. On Qwen3.6, `--window 8` lets the pass
write up to eight tokens, `--lookup 2` fills repeats within that window, and `--tail-skip 2` drops
the experts the router ranks lowest. On Inkling 2, `--lookup 2` and
`--loop-bf16` belong to the same arm: without them the same file reads about 450 t/s on prefill
instead of about 1100. The expert profile is not part of the launcher; the engine fills it.


## 1. Make the tokenizer pack

The server needs the model's tokenizer as a small folder. Make it from the GGUF file:

```bat
python tools\strata_tokenizer.py --gguf "path\to\model.gguf" --out "packs\my-model"
```

The result is `packs\my-model\tokenizer`. Point the config at that folder.

## 2. Make the expert profile (optional)

The expert profile is a text file of expert use counts. The engine reads it at the start and
writes it at the stop, so the file becomes better with use.

- Without the flag, the counts last one run.
- With `--expert-profile "path\to\expert-profile.txt"`, the counts survive between runs.
- Start with an empty file. The engine fills it.

## 3. Write the config

Save this as `settings\qwen36-q4.json`. Change every path to your own. On Linux the same file
works: use forward slashes, and write the engine as `build/hyper` with no `.exe`.

```json
{
  "exe": "build/hyper.exe",
  "cwd": ".",
  "tokenizer": "packs/my-model/tokenizer",
  "model_name": "Qwen3.6-35B-A3B-UD-Q4_K_M",
  "log": "logs/qwen36.log",
  "port": 8080,
  "args": [
    "--model", "<models>/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    "--max-context", "131072",
    "--threads", "6",
    "--prompt-batch", "1024",
    "--window", "8",
    "--lookup", "2",
    "--expert-profile", "packs/my-model/expert-profile.txt",
    "--tail-skip", "2",
    "--kv", "q4_0",
    "--expert-swaps", "64",
    "--ram-experts-mib", "-1"
  ],
  "sampling": {
    "temperature": 0.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0
  },
  "reasoning_budget_tokens": 4096,
  "preserve_thinking": true
}
```

### Engine flags

| flag | what it does | Qwen / Tiel | Flint | Inkling |
| --- | --- | --- | --- | --- |
| `--model` | the GGUF file | yes | yes | yes |
| `--max-context` | tokens the attention caches hold | 131072 | 131072 | 131072 |
| `--threads` | CPU threads for the experts outside VRAM | 6 | 6 | 6 |
| `--prompt-batch` | prompt tokens read at a time | 1024 | 1024 | 1024 |
| `--window` | tokens that go through the model at once during an answer | 8 | default | default |
| `--kv` | attention cache format | `q4_0` | `q4_0` | `q4_0` default; `q8_0`/`fp16` opt-in |
| `--expert-profile` | file of expert use counts | yes | yes | yes |
| `--tail-skip` | leave out experts that every token ranks low | 2 | 2 | 2 |
| `--expert-swaps` | experts moved into VRAM during an answer | 64 | default | default |
| `--ram-experts-mib` | RAM held for experts outside VRAM; `-1` holds all | `-1` on Q4 files | off | default |
| `--no-draft` | do not run the guess-ahead block | no | yes | yes |
| `--attn-requant` | Inkling attention matrices quantized again at load | no | no | optional |
| `--loop-bf16` | Inkling loop controllers in BF16 | no | no | optional |

- `--kv q4_0` is the change of this fork. It works for all three families. The engine takes three
  formats: `q4_0`, `q8_0` and `fp16`; `q8_0` and `fp16` are opt-in, and `int8`/`int8k` are refused.
- Sampling lives in the JSON `sampling` block, not in engine flags.
- The CPU core pin is Settings only, on the core map. It is not a launcher field; the lab appends
  it to the run config. The lab reads the CPU topology and defaults to a small set of later cores:
  it leaves the first two cores to the system and takes the last cores, at most eight. The picker
  caps the choice at 80 percent of the physical cores, leaves at least four logical processors in
  threads mode, and reports the pin unavailable on Windows above 64 logical processors.
- The full option list is in [ENGINE.md](ENGINE.md).

### A flag the engine refuses

The engine is the only authority on what it runs. When it stops before `READY` with a message
that names one option and says the option is unknown or not supported, the server:

- removes that option and its value from the run config;
- writes the edited config back and leaves one backup copy;
- writes `<config>.gate.json` beside the config, naming the flags it removed;
- starts the engine again, up to six times in one start.

An error that names no option stops the start as before. The lab reads the sidecar, drops the
same flags from the model's launcher, and deletes the sidecar, so the next start does not repeat
the message.

### Server settings

| key | what it does |
| --- | --- |
| `exe` | full path to the engine program |
| `cwd` | folder the engine starts in |
| `tokenizer` | folder with the tokenizer pack |
| `model_name` | name the API shows |
| `log` | file for the server and engine log |
| `port` | port on `127.0.0.1`; use one port and one server at a time |
| `args` | the engine flags, one string per item |
| `sampling` | default sampling for every request |
| `reasoning_budget_tokens` | most tokens the model may think |
| `preserve_thinking` | keep earlier thinking in the prompt; Qwen3.6 only, and the lab shows the switch on that family's launchers |

### Pictures

For a model with an mmproj file, add a `vision` block. The encoder always runs on the CPU, in RAM,
never on the GPU, for every family, so there is no `"gpu"` key to set.

```json
"vision": {
  "exe": "build/strata-vision.exe",
  "mmproj": "<models>/mmproj-Q8_0.gguf",
  "model": "<models>/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
  "elastic": true
}
```

- The server pins the encoder to physical cores the model does not hold, one thread per core. It
  never takes a core the model computes on.
- If the model holds every core, the encoder runs at below-normal priority so the model's threads
  win.
- `"elastic": true` starts the encoder with the first picture and stops it after a period without
  one; its RAM is free in between.
- An old config with `"gpu": true` is forced to the CPU with one printed line. The encoder adds no
  VRAM reserve and never shrinks the model's expert cache.

## 4. Test the server by hand

```bat
python serve\server.py --engine strata --config "settings\qwen36-q4.json" --port 8080
```

Watch the window. The last lines must say `loaded in ...` and `ready: http://127.0.0.1:8080/v1`.
The model loads and the page is available at http://127.0.0.1:8080/, but it does not open by itself.
Press Ctrl+C to stop.

The name `strata` in `--engine strata` is the server's name for the resident engine. The program
is `hyper`.

## 5. Write the start script

Save this as `Run-Qwen3.6.bat` in the repository folder, next to `serve`. Change the paths.

```bat
@echo off
setlocal
set "GGUF=<models>\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
set "CFG=%~dp0settings\qwen36-q4.json"
if not exist "%GGUF%" echo [FAIL] missing model: "%GGUF%" & pause & exit /b 1
if not exist "%CFG%" echo [FAIL] missing config: "%CFG%" & pause & exit /b 1
cd /d "%~dp0"
echo starting the model on 127.0.0.1:8080
start "HyperStrata" cmd /k python -u serve\server.py --engine strata --config "%CFG%" --port 8080
exit /b 0
```

- Double-click the file to start. One window holds the server and the engine.
- Close that window to stop both.
- If port 8080 is busy, stop the other server first. The server reads `127.0.0.1` only by
  default.

## 6. Use the API

The server speaks the OpenAI and Anthropic APIs:

- `http://127.0.0.1:8080/v1/chat/completions`
- `http://127.0.0.1:8080/v1/messages`
- `http://127.0.0.1:8080/v1/models`
- `http://127.0.0.1:8080/health`

Point your client at `http://127.0.0.1:8080/v1` and use any model name.

## 7. Security

The server listens on `127.0.0.1` only by default. If you open it to your network, set an API
key first. See [../SECURITY.md](../SECURITY.md).
