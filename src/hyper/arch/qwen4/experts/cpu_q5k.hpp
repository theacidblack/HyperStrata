// src/hyper/arch/qwen4/experts/cpu_q5k.hpp - the Qwen4 host expert's 8-row Q5_K CPU kernel.
//
// The host expert path runs ggml-cpu's vec_dot a (weight row, activation row) pair at a time.  For Q5_K those calls
// decode one 176-byte block (super-block scale/min, 6-bit sub-block scales and mins, 32 high-bit bytes, 128 packed
// nibbles) and rebuild the activation sub-block sums once per weight row.  This kernel decodes a tile of up to eight
// weight rows once per sub-block and applies them to one Q8_K activation: the activation bytes and their sub-block
// sums are loaded once for the tile, which is the same arithmetic in the same integer order per pair:
// dy*(d*sc*sum(q5*a) - dmin*m*sum(a)), one term a sub-block, dy the Q8_K block scale.
//
// The arm is ON by default (HYPER_QWEN4_CPU_Q5K_AVX2=0 keeps ggml).  The SIMD path needs the translation unit built with
// /arch:AVX2 (MSVC) or -mavx2 -mfma -mf16c (GCC/Clang); without that flag, or on a CPU without AVX2, q5k_rows_avx2
// returns false and the call site keeps ggml-cpu's vec_dot byte for byte.
#pragma once

#include <cstdint>
#include <cstring>

namespace hyper {
namespace cpu_q5k {

// HYPER_QWEN4_CPU_Q5K_AVX2: the 8-row Q5_K host expert kernel.  ON by default (2026-12-10 audit): the
// model's down projection IS Q5_K in the shipped file, so every CPU-miss expert paid ggml's generic
// vec_dot while this kernel sat armed-off; its parity test (cpu_q5k_test) proves the arithmetic, it
// self-refuses on a build/CPU without AVX2 (ggml fallback), and =0/off/no is the control arm.
inline constexpr bool kEnvCpuQ5kDefault = true;

/// GGML_TYPE_Q5_K: the down-projection type in the Qwen4 file this engine runs.
inline constexpr int kTypeQ5K = 13;

/// One Q5_K block is 256 values: 176 bytes.  One Q8_K block is 256 values: 292 bytes (float d, 256 int8, 16 bsums).
inline constexpr int kQK = 256;
inline constexpr int kQ5KBlockBytes = 176;
inline constexpr int kQ8KBlockBytes = 292;

/// The arm word, pure: unset or empty keeps the compiled default (on); 0/off/no is off; any other word is on.
inline bool parse_armed(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return kEnvCpuQ5kDefault;   // one constant, never a literal
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

/// HYPER_QWEN4_CPU_Q5K_AVX2: armed by any word other than 0/off/no.  Read once for the process; default on.
bool enabled() noexcept;

/// True when the 8-row SIMD path is in this build and the CPU has AVX2.  False keeps ggml-cpu's vec_dot.
bool supported(int type) noexcept;

/// out[r] = dot(w_row r, xq8) for r in [0, n_rows): w is n_rows contiguous Q5_K rows of n_in values, xq8 one
/// Q8_K activation row of n_in values (blocks of 292 bytes: float scale, 256 int8, 16 bsums, the bsums unused).
/// Weight rows are taken eight at a time.  Returns false, writing nothing, when n_in is not a whole number of
/// 256-value blocks, a pointer is null, or this build/CPU has no AVX2 path, so the caller keeps ggml's vec_dot.
bool q5k_rows_avx2(const uint8_t* w, const int8_t* xq8, int n_in, int n_rows, float* out) noexcept;

/// The transposed down form: one Q5_K weight tile decoded once and applied to n_act Q8_K activations (audit
/// bc38a312b finding 2: a run sharing one expert re-decoded the same down rows for every use).  The weight rows
/// are taken two at a time and the activations eight at a time; each (row, activation) pair walks blocks and
/// sub-blocks in the same order and applies the same two FMAs per sub-block as q5k_rows_avx2 for that pair, so
/// its result is that kernel's result for the pair, bit for bit (pinned in cpu_q5k_test).
/// out[a * n_rows + r] = dot(w_row r, acts[a]) for a in [0, n_act), r in [0, n_rows): w is n_rows contiguous
/// Q5_K rows of n_in values, acts[a] one Q8_K row of n_in values.  Gated by the same arm as q5k_rows_avx2
/// (HYPER_QWEN4_CPU_Q5K_AVX2, ON by default in this file's convention, kEnvCpuQ5kDefault): no new arm.
/// Returns false, writing nothing, when n_in is not a whole number of 256-value blocks, w/acts/out or any
/// acts[a] is null, n_rows or n_act is not positive, or this build/CPU has no AVX2 path, so the caller keeps
/// its per-activation loop (itself falling back to ggml's vec_dot row by row).
bool q5k_down_multi_avx2(const uint8_t* w, const int8_t* const* acts, int n_in, int n_rows, int n_act,
                         float* out) noexcept;

}  // namespace cpu_q5k
}  // namespace hyper
