# AGENTS.md - rules for working in serve/

The server is dev/serve/.  The engine is dev/src/hyper/ (each arch its own sealed workspace); this file
covers only the server.  These rules protect the server's three jobs: a stable HTTP surface, the cheapest
hop between engine and client, and one code path that runs on Windows and Linux.

## The shape

- One long-lived engine process per server.  `engine_service.HyperEngine` owns it: it writes requests to
  its stdin, pumps its stdout into `self.lines` (a queue) on one thread, and never busy-polls.
- One `Service` owns the model lifecycle, the request FIFO, the slots and the status.
- One `Handler` per connection serves every HTTP route and dialect.  `make_handler(svc)` builds it.
- `server.py` is the shared namespace.  Modules imported here and re-exported keep `serve.server.X`
  working for the ~76 files that depend on it.  Never move a name without leaving the re-export.

## Layout and the test tree

- Code by responsibility, one unit a file (see README.md's table).  A file that gains a second
  responsibility is split in the same change.
- Tests live in `serve/tests/<group>/` - api, core, engine, models, tools, vision - grouped by what they
  exercise.  Every folder is a package (`__init__.py`); a test imports another as
  `serve.tests.<group>.test_x`.  No flat `test_*.py` beside the modules, no test-to-test imports by bare
  module name, no new top-level test file in `serve/`.
- Paths in a test: `serve/tests/<group>/` is two levels under `serve/`, so a resource beside the modules
  (`chat_template.jinja`, `web/`, `fixtures/`) is `Path(__file__).resolve().parents[2] / ...`, and `dev/`
  is `parents[3]`.  Never hardcode an absolute path.

## Latency - the server must never be the bottleneck

- The per-token path is measured (`bench_stream.py`).  A change to it needs a before/after number, and
  the number goes in the commit body.  No claim without a measurement.
- Per token: detokenize, parse, serialize (orjson via `json_bytes`), one write.  Nothing locks, sleeps,
  polls, or reads the disk on that path.  The engine's silence is waited for in `generate`, on the
  queue, with the guard's timeout - never a spin.
- The write path is write-through: one SSE frame is one `send`.  Do not "hold a frame to coalesce" - it
  stalls the last token of a burst when the engine goes quiet.
- Set `TCP_NODELAY` on every accepted connection (Nagle costs up to 40 ms on a small frame).

## The HTTP surface

- Keep-alive is the default (`HTTP/1.1`): a plain answer keeps the connection for the next request; a
  stream (`_sse()`) ends by closing.  Every per-request field is reset in `handle_one_request` -
  `answer_started`, `_streaming`, `record`, `cancel`, `watch_done`, `body_read`, `held`.  A field a
  request sets and a later request reads is a bug.
- One raw-body writer (`_bytes`) and one JSON writer (`_json`), one named-SSE writer (`_sse_event`).
  A new route uses them; it does not hand-roll `send_response` / headers / `wfile.write`.
- A streaming client that leaves is a cancel: `cancel.set()`, then the engine stops.  Never leak a turn.

## Windows and Linux

- The OS differences live in the seam modules (`proc.py`, `detach.py`, `keepawake.py`, `winjob.py`,
  `cpu_affinity.py`, `console.py`), branched there and nowhere else.  `os.name` / `sys.platform` in a
  new file is a smell: put the branch in the seam.
- `allow_reuse_address` is False on Windows on purpose (a second server must fail loudly, not share the
  port).  Do not "fix" it.
- A test that only passes on one OS is marked, with a printed reason - never silently skipped.

## Concurrency

- One owner per shared mutable thing.  `status` is guarded by `status_lock`; a once-only notice
  (`_loose_names`, `hosted_tools_noted`) is guarded by `_said_lock`.  A check-then-act on shared state
  is a race even under the GIL.
- A single attribute assignment (a float, a bool) is atomic; do not add a lock just to write it.
- The watcher thread, the pump thread and the request thread share the handler's flags: set them
  deliberately, read them once.

## Tests

- Every change ships a test that fails on revert.  No test, no commit.
- A test asserts a contract, not an incident: assert the status code and the body, not the HTTP version
  string or an exact banner; drive the real HTTP surface with the mock engine, not a private method.
- Fast lane: units, no GPU, no pack, no real engine.  A test needing the card is marked and kept out.
- A skip prints why.  A test no lane runs is a defect.

## Style

- Comments say what and why, not the issue history alone.  A comment that describes behaviour the code
  no longer has is a bug (# the SSE coalescing that never ran).
- Plain words.  No emojis.  No dead code: delete it in the change that makes it dead.
- `python -m py_compile` before a run; the whole group's tests after.
