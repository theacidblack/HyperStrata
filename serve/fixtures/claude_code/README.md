# Claude Code request shapes

Recorded request bodies for the Anthropic Messages surface Claude Code uses. Each file is the JSON body
as sent; the test (`serve/test_claude_code_fixtures.py`) replays it against the mock engine, except where a
shape needs the vision encoder (then only the parser is exercised).

| file | shape |
| --- | --- |
| `01-system-billing.json` | system as text blocks, the first the pinned billing header |
| `02-tools.json` | tool definitions with `input_schema`, `tool_choice: auto` |
| `03-tool-result-image.json` | `tool_use` answered by a `tool_result` carrying text and an image |
| `04-thinking-on.json` | `thinking: {type: enabled, budget_tokens}` |
| `05-thinking-off.json` | `thinking: {type: disabled}` (a short helper call, non-streamed) |
| `06-count-tokens.json` | the same conversation posted to `/v1/messages/count_tokens` |
| `07-beta-query.json` | the ordinary body, posted to `/v1/messages?beta=true` |

The live smoke test is marked `hw` and skipped with its reason: it needs a pinned Claude Code binary on
this machine, and this suite never starts the real engine or a GPU.
