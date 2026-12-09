# Run contract

One description of what the Lab writes and the server reads, and of the words both
sides use for a run. The Lab validates its half in
`launcher/newlab/tests/test_run_contract.py`; the server validates its half in
`serve/test_run_contract.py`. Neither side imports the other: each test reads this
document and checks its own code against it.

This page is the contract, not a promise that every rule is implemented yet. A
rule that a phase still has to land is marked **Phase 1**. No production code
changes in Phase 0.

Paths here are written as `<lab-home>`, `<dev-root>` and `<models>`: this page
lives in the worktree and names no local path.

---

## 1. Run config

- File: `<lab-home>/run/<model-stem>.json`, one file per model.
  `model-stem` is the model id lowercased, non-alphanumerics to `-`.
- Written by `launcher/newlab/hyperlab/services/runconfig.py` (`build_run_config`
  then `write_run_config`, atomically).
- Read by `serve/config.py` (`read_config`, then `run_config` at the start and at
  every switch to the model).
- JSON object, UTF-8 (a BOM is accepted by the server).

### Version

`schema` is the contract version. Version 1 is the keys below.

- The writer emits `schema: 1` from **Phase 1** on. Until then a config without
  `schema` is version 1.
- A reader must not reinterpret a higher version as if it were 1. It refuses it
  with a sentence naming the version.
- Unknown keys are preserved and ignored, never rejected: a newer Lab may write
  a key an older server does not read.

### Keys the Lab writes

`required` means: every config the Lab writes for a runnable model has it.

| key | type | required | meaning |
| --- | --- | --- | --- |
| `schema` | integer | Phase 1 | contract version, `1` |
| `launcher_id` | string | yes | the model id this run belongs to |
| `args` | array of strings | yes | the engine argv, `--model <gguf>` first; flags and their values are separate entries |
| `cwd` | string | yes | the working directory for the engine (the dev root) |
| `tokenizer` | string | yes | the tokenizer folder for this model |
| `model_name` | string | yes | the model's registry name |
| `display_name` | string | yes | the name a screen shows |
| `log` | string | yes | the engine log for this run |
| `port` | integer | yes | the port the server listens on, 1..65535 |
| `open_browser` | boolean | yes | open a browser when the server is ready |
| `tick` | integer | yes | seconds between live lines, 1..5 (the server clamps it) |
| `sampling` | object | yes | request defaults; see below |
| `exe` | string | when the engine exists | the engine binary |
| `arch` | string | no | the model's architecture id |
| `env` | object of string to string | no | environment for the engine process |
| `preset` | string | no | the preset the config was written from |
| `engine_notes` | array of strings | no | flags the Lab dropped, one sentence each |
| `engine_probed` | boolean | no | whether the engine answered `--help` |
| `preserve_thinking` | boolean | no | keep a reasoning model's thinking in the history |
| `reasoning_loop_recovery` | string | no | `stop` or `recover`; the Lab writes `recover` |
| `vision` | object | no | the separate image encoder (`exe`, `mmproj`, `model`, `elastic`) |
| `vision_in_engine` | boolean | no | the engine itself takes `--mmproj` |

`sampling` holds numbers (the server validates each one):

| key | type | range |
| --- | --- | --- |
| `temperature` | number | >= 0 |
| `top_p` | number | > 0 and <= 1 |
| `top_k` | integer | 0..64 |
| `min_p` | number | 0..1 |
| `presence_penalty` | number | >= 0 |

The server also accepts `frequency_penalty`, `repetition_penalty` (alias
`repeat_penalty`), `penalty_last_n` (alias `repeat_last_n`), `seed` and
`experimental_speed_projection` in `sampling`, and says and ignores an unknown
sampling key.

### Keys the server reads beyond the Lab's writer

The server also reads keys a setup run, a hand edit or a newer Lab may write. They
are not required and the Lab's writer does not write them: `host`, `api_key`,
`gpu`, `gpu_order`, `backend`, `layer_split`, `split_skip_if_fits`,
`vram_elastic`, `vram_segment_mib`, `parallel`, `reasoning_effort`,
`reasoning_budget_tokens`, `repeat_stop_tokens`, `before_load`,
`before_load_timeout_s`, `idle_unload_s`, `min_free_vram_mib`, `fit_max_tokens`,
`drop_oldest`, `truncate_middle`, `aliases`, `anthropic_thinking`,
`expert_profile_save`, `expert_profile_save_every`, `lib_dirs`, `mcp_servers`,
`vision.cuda_device` and the sampling defaults named in section 1. `serve/config.py`
is the list of record for their meaning.

### Run config example

```json
{
  "schema": 1,
  "launcher_id": "qwen4-main",
  "args": ["--model", "<models>/qwen4.gguf", "--threads", "6", "--cpu-threads", "0-5,8-13"],
  "cwd": "<dev-root>",
  "tokenizer": "<lab-home>/packs/qwen4-main/tokenizer",
  "model_name": "Qwen4-35B-A3B",
  "display_name": "Qwen4",
  "log": "<lab-home>/logs/qwen4-main.engine.log",
  "port": 8080,
  "open_browser": false,
  "tick": 1,
  "sampling": {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.0,
    "presence_penalty": 0.0
  },
  "exe": "<dev-root>/build/hyper.exe",
  "arch": "qwen4exp",
  "env": {"HYPER_EXPERT_CACHE": "v2"},
  "reasoning_loop_recovery": "recover"
}
```

---

## 2. Run log line grammar

Two logs feed the Lab: the engine log (`<lab-home>/logs/<stem>.engine.log`) and
the server log (`<lab-home>/logs/<stem>.log`). The Lab's feed parser is
`launcher/newlab/hyperlab/services/server.py::phase_of`; the server writes the
lines. A parser reads the newest line first and returns the first phase it knows.
An unknown line is ignored. A phase is progress, never identity.

### Engine lines the Lab feed parses

Leading spaces are allowed.

| phase | grammar | example |
| --- | --- | --- |
| `prefill` | `read <done> / <total> <seconds> s <rate> tok/s` | `read 1,024 / 24,567 1.2 s 850 tok/s` |
| `prefill` | `reading the prompt: <done> of <total> tokens` | `reading the prompt: 1,024 of 24,567 tokens` |
| `prefill` | `[hyper] prefill ...` | `[hyper] prefill  850t/s  1s  1,024/24,567` |
| `answering` | `(think\|answer) <done> / <total> <seconds> s <rate> tok/s` | `answer 512 / 2,048 9.0 s 56.9 tok/s` |
| `answering` | `write <done> / <total> <seconds> s <rate> tok/s` | `write 12 / 400 0.4 s 30 tok/s` |
| `answering` | `(thinking\|answering): <done> of ` | `answering: 512 of 2048` |
| `answering` | `[hyper] (decode\|thinking\|tool) ...` | `[hyper] decode  56.9t/s  9s  512/2,048` |
| `done` | `done ...` or `[hyper] done:` | `[hyper] done: 512 tokens` |
| `done` | `[hyper] (drafts\|experts\|cache\|graphs) ...` | `[hyper] experts  78%` |
| `ready` | `ready ...` or `ready: http` | `ready: http://127.0.0.1:8080` |
| `loading` | `load ...`, `loading the model`, `reading the model` | `loading the model: 42%` |
| `failed` | `fatal`, `error:`, `out of memory`, `failed to`, `could not load` | `error: out of memory` |

The engine's own stage words stay stages: `prefill` and `answering` are phases
under the `working` state, not states.

### Server lines

| line | grammar | written by |
| --- | --- | --- |
| engine ready | `READY <context> stop` | the engine, read by the server |
| request summary | `prompt <P> tokens = <C> reused + <F> read in <R> ms (<PP> tok/s), <G> generated in <GM> ms (<TG> tok/s)` with an optional `, drafts accepted <A> of <O>` | the engine, parsed by `serve/engine_service.py::ENGINE_REQUEST` |
| request echo | `[hyper] request prompt <P> cached <C> output <G> prompt_read <R> ms total <S> ms prefill <PP> tok/s decode <TG> tok/s` | the server with `HYPER_REQUEST_LINES=1` |
| live row | `[hyper] <label> <rate>t/s <elapsed> <done>/<total>` where label is `prefill`, `decode`, `thinking` or `tool` | the server console |
| turn summary | `[hyper] drafts <A> of <O> <pct>%   experts <pct>%   cache <pct>%   graphs <n>` (only the figures the engine reported) | the server console |
| notes | `[hyper] <sentence>` | the server |

### Log line examples

Machine-readable copies for the two test halves. `engine` lines are checked by
the Lab's `phase_of`; `request_summary` is checked by the server's
`ENGINE_REQUEST`.

```json
{
  "engine": [
    {"phase": "prefill", "line": "read 1,024 / 24,567 1.2 s 850 tok/s"},
    {"phase": "answering", "line": "[hyper] decode  56.9t/s  9s  512/2,048"},
    {"phase": "done", "line": "[hyper] done: 512 tokens"},
    {"phase": "ready", "line": "ready: http://127.0.0.1:8080"},
    {"phase": "loading", "line": "loading the model: 42%"},
    {"phase": "failed", "line": "error: out of memory"}
  ],
  "request_summary": "prompt 24567 tokens = 12288 reused + 12279 read in 812.5 ms (15100.0 tok/s), 512 generated in 9000.0 ms (56.9 tok/s), drafts accepted 100 of 128"
}
```

---

## 3. Runtime record

- Logical path (design.md 16.2): `<lab-home>/run/<id>.runtime.json`.
- Implemented path: `<lab-home>/run/.runtime/<safe-id>.runtime.json`, in a
  subfolder so the newest-run scan does not mistake a record for a run config.
- Written by `launcher/newlab/hyperlab/services/runtime_state.py::write_record`
  on every lifecycle transition, with an atomic replace. Read at boot by
  `read_record` / `latest_record` and reconciled by `reconcile`.
- It is a cache of the last known state, never the authority. The process and
  the port decide (section 4).

### Version

`schema` is an integer and must be `1`. `read_record` treats a missing or other
schema as unreadable. `updated_at` is always written.

### Keys

| key | type | required | meaning |
| --- | --- | --- | --- |
| `schema` | integer | yes | `1` |
| `updated_at` | number | yes | epoch seconds of the last write |
| `launcher_id` | string | yes for a named run | the run id; the file name comes from it |
| `run_config` | string | no | the run config this record belongs to |
| `pid` | integer or null | no | the server process id |
| `port` | integer | no | the server port |
| `state` | string | no | a word from section 5 |
| `phase` | string | no | a phase under the state (`prefill`, `answering`, ...) |
| `model` | string | no | the model's display name |
| `started_at` | number or null | no | epoch seconds the run started |
| `exit_code` | integer or null | no | the server's exit code, when it ended |
| `server_log` | string | no | the server log path |
| `engine_log` | string | no | the engine log path |
| `last_error` | string | no | the last failure, in words |
| `last_task` | object or null | no | `{"name": string, "state": string, "at": number}` |

### Runtime record example

```json
{
  "schema": 1,
  "launcher_id": "qwen4-main",
  "run_config": "<lab-home>/run/qwen4-main.json",
  "pid": 12345,
  "port": 8080,
  "state": "ready",
  "phase": "idle",
  "model": "Qwen4-35B-A3B",
  "started_at": 1765000000.0,
  "updated_at": 1765000060.0,
  "exit_code": null,
  "server_log": "<lab-home>/logs/qwen4-main.log",
  "engine_log": "<lab-home>/logs/qwen4-main.engine.log",
  "last_error": "",
  "last_task": {"name": "start", "state": "done", "at": 1765000060.0}
}
```

---

## 4. Port and process ownership

| process | owner | ends when |
| --- | --- | --- |
| Lab (TUI) | the user | `q`, Ctrl+C, terminal close |
| server (`serve/server.py`) | the Lab if it started it; otherwise the program that did | survives a normal Lab close; "stop and quit" ends it |
| engine (`hyper --serve`) | the server | the server ends (job object/session) |
| vision encoder, sd-cli, MCP servers | the server | the server ends |
| build/compiler tree | the Lab's lane | the build ends or is cancelled |

Rules:

1. One managed server per Lab, one server per port. Port 8080 is the default.
2. A process is never stopped unless this Lab (or its server) started it.
3. A foreign process on the port is named and refused; the Lab offers another
   port and never kills it.
4. Adoption takes a process only when its command is this Lab's
   `serve/server.py` and the pid still holds the port.
5. A stop is confirmed by the process being reaped **and** the port being free,
   or by a timeout that says it is not. A failed stop is never reported as
   stopped.
6. A start never runs while a stop is unfinished.
7. A crash is never reported as a normal stop.
8. A record is written before an action the user can see, so a crash leaves
   evidence.
9. Killing the Lab never kills a server the user asked to keep; closing the Lab
   leaves a healthy server running unless "stop and quit" was chosen.
10. The record is reconciled at boot: a dead pid or a free port marks it
    `stopped` or `failed`; a live pid that holds the port is adopted; a stranger
    on the port is left alone.

---

## 5. Run state vocabulary

One vocabulary for the run bar, every page and the status chip
(`launcher/newlab/hyperlab/services/run_feed.py`), mirrored by the server's
`/status`. A state is a word first and a colour second; the base state picks the
colour. `prefill` and `answering` are phases under `working`, not states. `done`
is not a state: a finished answer returns to `ready`.

| state | base today | meaning | entered when | leaves when |
| --- | --- | --- | --- | --- |
| `idle` | neutral | nothing is selected or running | boot, after stop | a launch is requested |
| `queued` | warn | a job waits in the lane | submit while another runs | the job starts |
| `preparing` | neutral (not yet a word) | tokenizer, template, run config, port and RAM checks | start job begins | server process spawns |
| `loading` | warn | the server process is up; the engine reads weights | spawn succeeded | engine says ready, or fails |
| `ready` | ok | `/health` loaded true and no request | engine ready | a request arrives |
| `working` | warn | a request runs (prefill/answering) | request admitted | request ends |
| `draining` | neutral (not yet a word) | requests are finishing before a stop or switch | stop or restart asked | requests done |
| `stopping` | warn | the process tree is being ended | stop/drain done | the child is reaped |
| `stopped` | neutral | no process, port free, no failure | reaped and port free | a new start |
| `failed` | error | the start or the run ended with an error | crash, refused start, health failure | clear or retry |
| `unresponsive` | neutral | the process lives but no health and no line for the stall window | watchdog | health answers or the process ends |
| `recovering` | neutral | the engine is being restarted after a crash | automatic or `R` | loading or failed |
| `cancelling` | warn | a cancel was asked, not yet confirmed | `x`/`c` during a start | cancelled or failed |
| `cancelled` | warn | the operation ended by request | cancel confirmed | a new start |

Words that are not states: `prefill`, `answering` (phases under `working`), the
engine's stage words (`weights`, `experts`, `kv cache`, ...), and `done` (a
finished answer is `ready`).
