// src/hyper/arch/qwen4/experts/router_fused.hpp - the router in one launch: the gate matvec, the softmax over
// every expert and the top-k with its renormalisation.  Structure from Strata's q4lite/q4_router.cu (1170c1b43,
// b6644b8ca): one launch, grid (E/8 + 1, rows), one warp a gate row, a float4 lane-strided dot with the loads
// hoisted, and a per-token atomic ticket so the last block of a column finishes the softmax and the top-k.
//
// What it replaces on our step: lin() (a gemv_f32 launch), the host route() loop (route_experts over 256 scores
// for every token) and, when the doorbell is armed, the publish launch.  The picks and the weights land in the
// mapped pinned block runtime/doorbell.hpp already owns, so the host reads them by polling the same ready word
// instead of waiting on ev_ and copying.  It is the same publication protocol, not a second doorbell.
//
// The rule is qwen4::route_experts() (model/qwen4_layout.hpp), not Strata's: mx scanned ascending, exp of the
// float difference in double, the sum accumulated ascending in double, inv = (float)(1/all), the k largest by
// probability with the LOWEST expert id winning a tie, w = p * inv renormalised by their sum under ggml's
// 6.103515625e-5 floor.  A non-finite probability raises the block's fallback word and the caller runs route()
// exactly as it always did, so a NaN can never change an answer.
//
// HYPER_QWEN4_ROUTER_FUSED=0 disarms it; unset arms it (owner order 2026-12-10: the fast path is the default).
#pragma once

#include "runtime/doorbell.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hyper::router_fused {

// On unless the word turns it off: the owner order of 2026-12-10 is that the fast path is the default.
// One read at load; no token loop calls getenv.
inline bool parse_armed(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return true;
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

inline bool enabled() noexcept {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_ROUTER_FUSED"));
    return on;
}

// The shape the one-launch form reads: one warp a row needs E a multiple of 8 (E/8 blocks), a lane-strided
// float4 dot needs n_embd a multiple of 128, the static shared softmax holds up to 512 experts, and the k-pass
// selection holds up to 16 picks.  A type other than F32 or BF16 has no read path here and keeps lin().
bool supported(int n_expert, int n_embd, int top_k, uint32_t type) noexcept;

// The one launch.  `gate` is the router weight matrix (n_expert rows of n_embd, in `type`), `x` the rows'
// input, `scores` the caller's n_expert-a-row score buffer (written, as lin() did).  The picks and weights go
// into `db`'s mapped regions (d_idx/d_w) and are published with the doorbell's own sense/ready protocol: the
// device bounded-waits for `want` on sense, copies the row's scores and input into the mapped block, then
// raises ready to `step`.  False when supported() is false; nothing is launched then.
//
// Call shape: launch(L.gate_inp.p, L.gate_inp.type, xn_, rl_, doorbell_block_, n, n_expert_, n_embd_, n_used_,
//                    want, step, st_)
bool launch(const void* gate, uint32_t type, const float* x, float* scores, doorbell::Block& db, int rows,
            int n_expert, int n_embd, int top_k, uint32_t want, uint32_t step, void* stream);

// True when the arm is on, the shape and the type are supported, and the block is armed and holds this call.
// Kept here so moe_router() (which launches) and moe() (which reads the picks) take the same decision.
inline bool ready(const doorbell::State& st, const doorbell::Block& b, int n, int n_expert, int n_embd, int top_k,
                  uint32_t type) noexcept {
    return enabled() && supported(n_expert, n_embd, top_k, type) && doorbell::engaged(st, b, n) && n <= b.rows;
}

// Launch accounting for the test that counts them: the old sequence is a gemv, a softmax and a top-k (three
// launches); this file issues one launch a call.  Diagnostic only.
struct Stats {
    unsigned launches = 0;   ///< launch() calls that enqueued a kernel
    unsigned refused = 0;    ///< launch() calls that returned false (the shape, the type or the block)
    unsigned fallbacks = 0;  ///< the device raised the fallback word (a non-finite probability)
};
Stats& stats() noexcept;

}  // namespace hyper::router_fused
