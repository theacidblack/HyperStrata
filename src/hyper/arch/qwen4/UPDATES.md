# Qwen4 engine changes

Newest first. One bullet a user-visible change. The lab shows this file's
newer entries during engine install/update.

## unreleased

- `--defaults` now prints effective preset values: window prints 4 (the loader's computed default) instead of the raw 0 sentinel.
- `--defaults` gains rows: `tail-skip` (0) and `expert-swaps` (-1, preallocation floor only; the swap table grows uncapped).
- Expert swap table uncapped: `--expert-swaps N` no longer limits how many expert copies may be in flight.
- No fixed caps: scheduler asks refuse only for physical reasons (no victim slot, margin, recording), never for entry counts.
- Capture safety: staging/follower threads no longer issue synchronizing CUDA calls while a graph capture is open.
