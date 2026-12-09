# serve/ - the HyperStrata inference server

The Python HTTP server that sits between the engine (`dev/src/hyper/`, the C++ `hyper.exe`) and any
client: an agent harness, an SDK, a browser.  It speaks the OpenAI, Anthropic and Responses dialects,
manages the engine process, and streams tokens back as SSE.

    client / harness  --HTTP-->  serve/  <--stdin/stdout lines-->  hyper.exe (the engine)

The server is meant to be the cheapest hop: per-token server work is microseconds against the engine's
milliseconds, so it never becomes the latency bottleneck.  Keep it that way (see AGENTS.md).

## Where things are

| file | what it does |
| --- | --- |
| `server.py` | the process entry and the shared namespace: `Service` (engine lifecycle, slots, status), `Handler` (all HTTP routes and dialects), `Server`, `main`.  The other modules below are imported here and re-exported, so `serve.server.X` keeps working for every caller. |
| `engine_service.py` | `HyperEngine`: starts the engine process, writes requests to its stdin, pumps its stdout lines into a queue, tracks silence/stall, restarts it.  The engine hop lives here. |
| `streaming.py` | turns the engine's events into per-dialect SSE chunks (OpenAI, Anthropic, Responses). |
| `frontend.py` | the output parser: thinking, content, tool calls, stop strings from the raw token stream. |
| `responses.py` | the OpenAI Responses API shapes. |
| `structured.py` | JSON-schema constrained output (the validator and the chunk filter). |
| `tokenizing.py` | `ByteTokenizer` (test stand-in) and `Detokenizer` (constant-time incremental decode). |
| `loops.py` | loop guards: `repeated_cycle` / `reasoning_repeat_coverage` on generated ids, `mcp_calls_in_history` / `stuck_in_a_loop` / `looping_tools` on the transcript. |
| `mcp.py` | MCP server hub: spawns stdio servers, lists tools, runs calls. |
| `config.py`, `runconfig.py` | the run config (`hyper-<model>.json`) read, validated and written. |
| `models.py`, `archs.py` | the model registry and the per-architecture rows. |
| `images.py` | image generation and the decoded-image store. |
| `telemetry.py` | GPU / CPU / RAM readings for `/status` and the lab. |
| `prometheus.py` | the Prometheus text format and latency histograms. |
| `proc.py`, `detach.py`, `keepawake.py`, `winjob.py`, `cpu_affinity.py` | the OS seam: process spawn/pinning, detaching, sleep prevention, job objects, CPU sets.  Windows and Linux differ here and only here. |
| `console.py` | the terminal output (rich or plain), the log lines. |
| `auth.py` | API keys, host checks, CORS origins. |
| `replicas.py` | several engines at once, one per group of cores. |
| `bench_stream.py` | the streaming bench: measures the per-token server cost (no engine, no GPU). |

Tests live in `serve/tests/`, grouped by area (see the table there).

## Running the tests

    python -m pytest serve -q                # everything
    python -m pytest serve/tests/api -q      # one group

Tests are grouped by what they exercise, not by file size.  They import the server as `serve.server`
and each other as `serve.tests.<group>.test_x`.
