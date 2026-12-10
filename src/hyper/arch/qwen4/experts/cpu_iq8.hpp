// src/hyper/arch/qwen4/experts/cpu_iq8.hpp - the Qwen4 host expert's 8-row Q4_K CPU kernel.
//
// The host expert path runs ggml-cpu's vec_dot a (weight row, activation row) pair at a time.  For Q4_K those calls
// decode the same 144-byte block (super-block scales, 6-bit sub-block scales and mins, 128 packed nibbles) once per
// activation, so a layer's token that uses an expert eight times decodes that block eight times.  This kernel
// decodes a weight block once and applies it to up to eight Q8_K activations, which is the same arithmetic in the
// same integer order per pair: sum(q4*q8)*d*sc - sum(q8)*dmin*m, one term a sub-block.
//
// The arm is OFF by default (HYPER_QWEN4_CPU_Q4K8=1 arms it).  The SIMD path needs the translation unit built with
// /arch:AVX2 (MSVC) or -mavx2 -mfma -mf16c (GCC/Clang); without that flag this file compiles its scalar reference
// only and supported() is false, so the call site keeps ggml-cpu's vec_dot byte for byte.  The scalar reference
// stays for the parity test.
#pragma once

#include <cstdint>

namespace hyper {
namespace cpu_q4k8 {

// HYPER_QWEN4_CPU_Q4K8: the 8-row Q4_K host expert kernel.  Off, because it is a new numeric path:
// its parity test proves it, but a default arms it for every user before a same-binary A/B does.
inline constexpr bool kEnvCpuQ4k8Default = false;

/// GGML_TYPE_Q4_K: the most common expert type in the Qwen4 file this engine runs.
inline constexpr int kTypeQ4K = 12;

/// One Q4_K block is 256 values: 144 bytes.  One Q8_K block is 256 values: 292 bytes (float d, 256 int8, 16 bsums).
inline constexpr int kQK = 256;
inline constexpr int kQ4KBlockBytes = 144;

/// HYPER_QWEN4_CPU_Q4K8: armed by any word other than 0/off/no.  Read once for the process; default off.
bool enabled() noexcept;

/// True when the 8-row SIMD path is in this build and the CPU has AVX2.  False keeps ggml-cpu's vec_dot.
bool supported(int type) noexcept;

/// out[k] = dot(w_row, act_rows[k]) for k in [0, m), m <= 8, n a multiple of 256, act_rows[k] a Q8_K row of n values.
/// Uses the 8-row AVX2 kernel when this build has it (and the CPU supports it), else the scalar reference.
void dot_rows(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;

/// The scalar reference: the same arithmetic, one activation at a time, for the parity test and any CPU.
void dot_rows_scalar(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;

}  // namespace cpu_q4k8
}  // namespace hyper
