# API compatibility

What this server speaks, who may call it, how the dialects differ, and what has actually been tested.
The route list is code: `serve/dialects/routes.py` (`ROUTES`), checked row by row by
`serve/test_api_routes.py`.

## Endpoint matrix

Confirmed surface, one row per route. `auth` is whether the API key is needed **when one is configured**.

| method | path | auth | what it is |
| --- | --- | --- | --- |
| GET | `/` | no | the web app |
| GET | `/api-monitor` | no | the monitor page (only while the monitor is on; 404 otherwise) |
| GET | `/health`, `/api/health` | no | liveness, context, model name, what is on |
| GET | `/web/*`, `/fonts/*` | no | the web app's own files and font |
| GET | `/v1/images/files/*` | no | a generated image; the random file name is the access |
| GET | `/metrics` | yes | the JSON metrics the Monitor tab reads |
| GET | `/metrics/prometheus` | yes | the same numbers in Prometheus text format |
| GET | `/api/requests` | yes | the monitor's records (only while the monitor is on) |
| GET | `/settings`, `/config` | yes | shared Chat settings; the run config's keys |
| GET | `/mcp` | yes | MCP servers, state and tools |
| GET | `/status` | yes | includes the end of the answer being written |
| GET | `/v1/models`, `/models` | yes | the model list (OpenAI fields plus router extras) |
| GET | `/props`, `/slots`, `/v1/status` | yes | llama.cpp-compatible views |
| GET | `/api/models`, `/api/models/current` | yes | the installed models and the current one |
| POST | `/v1/chat/completions` | yes | OpenAI chat, stream or JSON |
| POST | `/v1/messages` | yes | Anthropic Messages, stream or JSON |
| POST | `/v1/messages/count_tokens` | yes | Anthropic token count (no model run) |
| POST | `/v1/responses` | yes | OpenAI Responses, stateless, stream or JSON |
| POST | `/v1/responses/*` | yes | retrieve/delete/cancel/compact: nothing is stored, so 404 |
| POST | `/v1/load`, `/v1/unload`, `/load`, `/unload` | yes | load or unload the model |
| POST | `/v1/vram` | yes | give VRAM back, or take it |
| POST | `/slots/{id}` | yes | llama.cpp slot save/restore |
| POST | `/v1/images/generations` | yes | image generation, when configured |
| POST | `/api/models/load`, `/api/models/unload` | yes | switch the model from the web app |
| POST | `/settings`, `/config` | yes | change shared settings / config keys |
| OPTIONS | any `/v1/*` | no | CORS preflight (it carries no credentials) |

**Not implemented:** `POST /v1/completions` (the legacy OpenAI completions API) and
`POST /v1/embeddings`. No client in this repository needs them; they are added only when a real client does
(V-API-02/03). An unknown path answers 404, never a silent fallback.

## Auth

- **No key configured:** every route is open. Two browser-facing checks still apply: the `Host` header
  must name a host this server answers to (DNS-rebinding protection, `allowed_hosts` /
  `HYPER_ALLOWED_HOSTS`), and a `/v1` POST that carries an `Origin` must come from an allowed page
  (`trusted_origins`, `cors_origins`), with `Content-Type: application/json`.
- **A key configured** (`api_key`, `HYPER_API_KEY`, or `--api-key`): the routes with `auth: yes` above need it.
  Send either `Authorization: Bearer <key>` or `x-api-key: <key>` (Anthropic clients use the latter). Several
  keys may be configured, comma-separated. A wrong or missing key is 401 in the dialect's own shape.
- The key check is one table-driven check in the handler (`do_GET` / `_post`), so a new route must choose a
  row instead of forgetting a check. Unlisted GET paths stay open and answer 404; unlisted POST paths stay
  keyed, as before.

## Dialects

The three adapters share the engine path but keep their own request and response shapes.

### OpenAI chat - `/v1/chat/completions`

- `messages` with `system`/`developer`/`user`/`assistant`/`tool`, `tools` with `function`, `tool_choice`,
  `response_format`, `logit_bias`, sampling fields, `stop` (up to 4 strings), `max_tokens` /
  `max_completion_tokens`, `stream`.
- Streaming: `chat.completion.chunk` deltas, tool calls in pieces, a final chunk with `usage` and
  `timings`, then `data: [DONE]`.
- Usage names: `prompt_tokens`, `completion_tokens`, `total_tokens`,
  `prompt_tokens_details.cached_tokens`.
- Reasoning arrives as `reasoning_content`.

### Anthropic Messages - `/v1/messages`

- `system` (string or text blocks), `messages` with text/image/thinking/tool_use/tool_result blocks,
  `tools` with `input_schema`, `tool_choice`, `thinking`, `output_config.effort`, `stop_sequences`,
  `max_tokens`, `stream`, `?beta=true` (the query is stripped).
- Claude Code is the named client. Its system prompt starts with the billing header
  (`x-anthropic-billing-header: cc_version=...; cch=...;`). `cch` and the version tail are pinned to `f`
  (`frontend.pin_billing_stamp`) so the conversation cache can reuse the prompt; the rest is untouched.
- Streaming: `message_start`, content block events (`content_block_start` / `_delta` / `_stop`),
  `message_delta` with usage, `message_stop`.
- Usage: `input_tokens`, `output_tokens`, `cache_read_input_tokens`. `input_tokens` excludes what the
  conversation cache already held, and is at least 1: `input_tokens + cache_read_input_tokens` is the
  prompt.
- `count_tokens` renders and tokenizes the same prompt the request would read and answers
  `{"input_tokens": N}`; the model does not run.
- Thinking is on when asked (`thinking: {type: enabled, budget_tokens}`), off with
  `{type: disabled}`; the config's `anthropic_thinking` can make it on-request only.

### OpenAI Responses - `/v1/responses`

- `input` (string, or items), `instructions`, `tools`/`function` tools, `text.format`, `include`,
  `reasoning`, `max_output_tokens`, `stream`.
- Stateless: every request carries its whole conversation. Retrieve/delete/cancel answer 404.
- Streaming: typed events (`response.created`, output item and text/reasoning deltas, `response.completed`,
  or `response.failed`), with the terminal event, not a dropped connection.

## Error shapes

The body depends on the route's dialect, the status on the cause. `serve/dialects/errors.py` builds them;
`serve/test_api_errors.py` checks each status for each dialect.

| status | OpenAI | Anthropic | Responses |
| --- | --- | --- | --- |
| 400 | `{"error":{"type":"invalid_request_error","message":...}}` | `{"type":"error","error":{"type":"invalid_request_error","message":...}}` | `{"error":{"message":...,"type":"invalid_request_error","param":...,"code":...}}` |
| 401 | `{"error":{"type":"authentication_error","message":...}}` | `{"type":"error","error":{"type":"authentication_error","message":...}}` | `{"error":{"message":...,"type":"invalid_request_error","param":null,"code":null}}` |
| 404 | `{"error":{"type":"invalid_request_error","message":...}}` | `{"type":"error","error":{"type":"not_found_error","message":...}}` | `{"error":{"message":...,"type":"invalid_request_error","param":...,"code":"not_found"}}` |
| 409 | `{"error":{"type":"model_busy","message":...}}` | `{"type":"error","error":{"type":"api_error","message":...}}` | `{"error":{"message":...,"type":"server_error","param":null,"code":"model_busy"}}` |
| 413 | `{"error":{"type":"invalid_request_error","message":...}}` | `{"type":"error","error":{"type":"request_too_large","message":...}}` | the Responses error body |
| 502 | `{"error":{"type":"structured_output_failed","code":"structured_output_failed","message":...}}` | `{"type":"error","error":{"type":"api_error","message":...}}` | `... "code":"structured_output_failed"` |
| 503 | `{"error":{"type":"server_error","message":...}}` | `{"type":"error","error":{"type":"overloaded_error","message":...}}` | `{"error":{"message":...,"type":"server_error","param":null,"code":"server_error"}}` |

Additional rules:

- The Anthropic envelope is always `{"type":"error","error":{...}}`; its inner error has only `type` and
  `message` (no `code`).
- A 404 for an unknown model carries `code: "model_not_found"` in the OpenAI and Responses shapes.
- Mid-stream failures do not change the status (headers are already sent): OpenAI sends an `error`
  chunk then `[DONE]`; Anthropic sends an `error` event; Responses sends `response.failed`.
- 403 for a refused Host or Origin is the server's own shape: `{"error":{"type":"forbidden"|"missing",
  "message":...}}` with the way out in the message.

## HTTP behaviour (keep-alive)

**Decision: keep HTTP/1.0 with `Connection: close` on every response** (V-API-01). The reasons are
evidence, not a guess:

- SSE answers have no `Content-Length` and end when the connection closes; keeping the connection would
  need chunked framing and a terminator per dialect.
- JSON answers already send an exact `Content-Length`, so the framing itself is correct; the cost is the
  TCP handshake per request.
- Pooled clients are not hypothetical: a .NET agent app put its next request on the closing socket and got
  "response ended prematurely" (2026-10-03). `Connection: close` is the honest answer to that.
- No loopback or LAN benchmark of the handshake cost was run for this change, so no number is claimed.
  `serve/test_server.py::ConnectionClose` pins the header for streamed and non-streamed answers. If a
  measurement later shows the cost matters, move to HTTP/1.1 with `Content-Length` for JSON and chunked SSE,
  one dialect at a time, with that measurement as the gate.

## Tested with

A claim names the client, its version and the test. Anything not listed here is **untested**, not
"compatible".

| client | protocol | fixture test in this repo | live test |
| --- | --- | --- | --- |
| raw HTTP (`urllib` / `http.client`, Python 3.12 stdlib) | all | `serve/test_server.py`, `serve/test_api_routes.py`, `serve/test_api_errors.py` | against the mock engine only |
| Claude Code 2.1.x request shapes | messages, count_tokens, `?beta=true` | `serve/test_claude_code_fixtures.py` + `serve/fixtures/claude_code/` | **hw, skipped**: needs a pinned Claude Code binary and the real engine |
| Codex CLI Responses shapes | responses | `serve/test_responses.py` | **not run** |
| OpenAI Python SDK | chat | **not installed, untested** | **not run** |
| Anthropic Python SDK | messages | **not installed, untested** | **not run** |
| opencode | chat | **not run** | **not run** |
| Open WebUI | chat + models | **not run** | **not run** |
| llama.cpp client (`/props`, `/slots`) | props | `serve/test_server.py::WebApp` | **not run** |

Live tests are marked `hw` and skipped with their reason; this suite never starts the real engine, a GPU
or port 8080.

## Coding-agent harnesses

A harness is only a client: it picks one of the dialects above and expects that dialect's
wire details to be exact. Compatibility is therefore a checklist of behaviours, not a list of
logos. Researched from each project's documentation or source, never guessed; "run here" means
the agent really drove this server.

| harness | dialect it uses here | tools | notes |
| --- | --- | --- | --- |
| opencode | OpenAI chat (`@ai-sdk/openai-compatible`) | yes | its provider parses `tool_calls` deltas by `index`, needs `finish_reason`, and sends `stream_options.include_usage` only in strict mode. With Code Mode on, an agent gets one `execute` tool and reaches the rest through it; denying `execute` lists the tools directly. |
| Pi (pi.dev) | OpenAI chat, Anthropic, or Responses (it picks per model) | yes | **run here**: a Qwen4 Pi session streams tool calls against this server. |
| Claude Code | Anthropic Messages (`?beta=true`, `count_tokens`) | yes | fixture-tested; the billing stamp is pinned for the prompt cache. |
| Codex CLI | OpenAI Responses | yes | `/v1/responses` is implemented and fixture-tested. |
| Cline, Roo Code, Kilo Code, Continue | OpenAI chat | yes | chat-completions clients; Continue also expects `/v1/embeddings` for its codebase index, which this server does not implement. |
| Aider | OpenAI chat (and legacy completions for some modes) | no native calls | edits through text; `/v1/completions` is not implemented. |
| Goose, Crush, OpenHands | OpenAI chat | yes | standard chat-completions clients. |
| LangChain, LlamaIndex, LiteLLM, Vercel AI SDK | OpenAI chat | yes | libraries under many harnesses; they set `stream_options.include_usage`, which the stream honours. |
| Open WebUI, LibreChat, SillyTavern, Jan, LM Studio | OpenAI chat + `/v1/models` | varies | chat works; RAG features want `/v1/embeddings`, not implemented. |
| Hermes, OpenClaw, Raycast | OpenAI chat / Responses | yes | listed harnesses of the OpenCode Console; they use the same base URLs. |

What a harness needs from us, and where each is covered:

- discovery: `GET /v1/models` with OpenAI's model fields (router extras are optional).
- chat: `messages`, `tools`, `tool_choice` (string or object), `stream`, `stop`, both max-token
  spellings, and the legacy `functions` / `function_call` / role `function` shapes.
- streaming: a role chunk, content and `reasoning_content` deltas, tool-call deltas with
  `index`, the first one carrying `id` and `type: "function"` and `function.name`, arguments as
  string pieces, `finish_reason: "tool_calls"` when every call is whole, `usage` (in its own
  chunk when `stream_options.include_usage` is set), then `data: [DONE]`.
- history: assistant `tool_calls` with ids, `role: "tool"` answers with `tool_call_id`.
- errors: the dialect's own error object, with a 4xx for a bad request and a 5xx for a busy or
  dying engine.
- browser clients: CORS only for the configured `cors_origins`, echoing the requested headers.

Not honoured, and answered honestly rather than silently: `n > 1` is a 400; `parallel_tool_calls`
does not limit the model; `logprobs`, `echo` and `/v1/embeddings` are not implemented;
`/v1/completions` and the Gemini API (`/v1beta/models/<model>:generateContent`) are not
implemented. A harness that needs one of those gets a 404, never a wrong answer.

To test a new harness: run it against the server with `HYPER_DEBUG=1`, capture the exact
request (dialect, tools, stream flag), the first failing call (tool name, arguments, error
text) and the server's reply, and add a fixture test here before claiming compatibility.
