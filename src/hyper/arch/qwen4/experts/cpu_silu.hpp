// src/hyper/arch/qwen4/experts/cpu_silu.hpp - the Qwen4 host expert's vector silu epilogue kernel.
//
// The CPU expert path's gate/up epilogue is silu(min(gate, limit)) * clamp(up, -limit, limit), one
// std::exp and one division per element, scalar: the TU that carries it is built without /arch:AVX2, so
// nothing vectorizes there (audit bc38a312b, estimated 80-90 us per all-CPU layer-call).  This kernel is
// the same epilogue eight floats at a time: clamp applied by the caller exactly as today, then
// silu(g) = g / (1 + exp(-g)) with a polynomial exp (range reduction by ln2, FMA Horner) and a
// reciprocal-refined division.  It is NOT bit-identical to std::exp - the measured error bound is
// printed by qwen4_cpu_silu_test and the owner tolerance call is pending, so the arm defaults OFF.
//
// The arm is HYPER_QWEN4_CPU_SILU_VEC, exact "1" only, default OFF.  The SIMD path needs its own
// translation unit built with /arch:AVX2 (MSVC) or -mavx2 -mfma (GCC/Clang); without that flag, or on
// a CPU without AVX2+FMA, silu_mul_avx2 returns false writing nothing and the caller keeps the scalar
// std::exp expression byte for byte.  Correctness never gates on the ISA tier (AGENTS.md section 12).
#pragma once

#include <cstring>

namespace hyper {
namespace cpu_silu {

/// HYPER_QWEN4_CPU_SILU_VEC's compiled default: OFF.  The vector silu's error bound is measured
/// (qwen4_cpu_silu_test prints it) but the tolerance call is the owner's, so unset keeps the scalar
/// std::exp epilogue byte for byte until that call is made.
inline constexpr bool kEnvCpuSiluVecDefault = false;

/// The arm word, pure: only the exact word "1" arms it.  Unset, empty, "0" and every other word
/// keep the scalar reference.
inline bool parse_armed(const char* value) noexcept {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

/// HYPER_QWEN4_CPU_SILU_VEC: armed only by the exact word "1".  Read once for the process.
bool enabled() noexcept;

/// True when the AVX2+FMA translation unit is in this build and the CPU has AVX2+FMA.  False keeps
/// the scalar std::exp reference in the caller, byte for byte.
bool supported() noexcept;

/// out[i] = silu(gate[i]) * up[i] for i in [0, n), silu(g) = g / (1 + exp(-g)).
/// gate and up are the caller's already-clamped values (min(gate, limit), clamp(up, -limit, limit)),
/// exactly as the scalar sites form them before the silu expression.  Elements past the last whole
/// eight use the scalar expression itself, so a tail is the reference arithmetic, not an approximation.
/// Returns false, writing nothing, when a pointer is null, n is not positive, or this build/CPU has
/// no AVX2+FMA path, so the caller keeps its scalar loop.
bool silu_mul_avx2(const float* gate, const float* up, float* out, int n) noexcept;

}  // namespace cpu_silu
}  // namespace hyper
