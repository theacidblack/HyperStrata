// src/hyper/qwen4_math.hpp - the one arithmetic rule of Qwen4's gated delta net that the shared
// gdn_step() does not do, in a form a host test can pin.
//
// llama.cpp's Qwen3.6 graph gates a delta net's output with silu(z): out = rms_norm(o) * ssm_norm *
// z * sigmoid(z).  Qwen4exp gates with sigmoid(z) alone (HANDOFF.md landmine 2).  gdn_step() is shared
// and writes the silu form, so the unit calls it with z = 1 (silu(1) is a constant), undoes that
// constant with one axpy, then multiplies by sigmoid(z) with mul_sigmoid().  The host rule below is
// exactly what those two passes compute, and the host test asserts it equals rms_norm(o) * ssm_norm *
// sigmoid(z) and is nowhere near the silu gate.
#pragma once

#include <cmath>

namespace strata::poly::qwen4 {

/// silu(1) = 1 * sigmoid(1), the factor gdn_step() applies when it is handed a gate of 1.
inline constexpr float kSiluOne = 0.7310585786300049f;

/// Qwen4's GDN output gate.  gated is what gdn_step() wrote for a gate of 1, i.e.
/// rms_norm(o) * ssm_norm * kSiluOne; z is the projection the model calls the output gate.
inline float gdn_out(float gated, float z) {
    return gated * (1.f / kSiluOne) * (1.f / (1.f + std::exp(-z)));
}

/// What the other family's gate would give for the same z: rms_norm(o) * ssm_norm * silu(z), with
/// gated as above.  Only a host reference; nothing in the engine calls it.
inline float gdn_out_silu(float gated, float z) {
    return gated * (1.f / kSiluOne) * (z * (1.f / (1.f + std::exp(-z))));
}

}  // namespace strata::poly::qwen4
