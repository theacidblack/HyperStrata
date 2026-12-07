// include/hyper/core/batch_finish.hpp - why a batch slot's answer ends with the token just produced.
//
// The solo path stops on a non-finite row and drops the conversation (main.cpp, `DONE ... nonfinite`).  A batch
// slot must do the same: a poisoned row is not a token to show, and its sequence must not be adopted later.  This
// one decision is kept pure so a host test can pin the order: a non-finite row wins over a stop token, a cancel or
// the length, because the others would report a clean answer that was not one.
#pragma once

namespace hyper::core {

/// The finish reason, or nullptr when the answer goes on.  `room` is false when the next token would pass the
/// context.  A non-finite row comes first; the sequence it came from must be dropped, not reused.
inline const char* batch_finish(bool nonfinite, bool eos, bool stopped, long long produced, long long max_new,
                                bool room) {
    if (nonfinite) return "nonfinite";
    if (eos) return "stop";
    if (stopped) return "cancel";
    if (produced >= max_new) return "length";
    if (!room) return "length";
    return nullptr;
}

}  // namespace hyper::core
