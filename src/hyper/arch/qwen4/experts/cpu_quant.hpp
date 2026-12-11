// src/hyper/arch/qwen4/experts/cpu_quant.hpp - the Qwen4 host expert's vector Q8_K activation quantizer.
//
// The CPU expert path quantizes its activations (the gate/up rows from x, and the h rows before the
// down product) with ggml-cpu's scalar from_float: microseconds a row, which on one thread kept the
// others waiting (audit bc38a312b, estimated 10-25 us per all-CPU layer-call).  This kernel is the
// same quantizer eight floats at a time, in ggml's own arithmetic: the block's signed max (the FIRST
// element of the largest magnitude), iscale = -127/max as one scalar division, each code rounded by
// ggml's nearest_int magic add (12582912.f) after one IEEE multiply, clamped at min(127, v) into
// int8, bsums the per-16 code sums, d = 1/iscale.  A zero block writes d = 0 and zero qs and leaves
// bsums unwritten, exactly as ggml's reference does.  Whether the bytes are bit-identical to the
// scalar reference is MEASURED by qwen4_cpu_quant_test (it prints the code diff); the arm defaults
// OFF until the owner makes that call.
//
// The arm is HYPER_QWEN4_CPU_QUANT_VEC, exact "1" only, default OFF.  The SIMD path needs its own
// translation unit built with /arch:AVX2 (MSVC) or -mavx2 -mfma (GCC/Clang); without that flag, or on
// a CPU without AVX2+FMA, quantize_q8k_avx2 returns false writing nothing and the caller keeps
// ggml's from_float byte for byte.  Correctness never gates on the ISA tier (AGENTS.md section 12).
#pragma once

namespace hyper {
namespace cpu_quant {

/// HYPER_QWEN4_CPU_QUANT_VEC's compiled default: OFF.  The code-diff bound against ggml's scalar
/// quantizer is measured (qwen4_cpu_quant_test prints it) but the tolerance call is the owner's, so
/// unset keeps ggml's from_float byte for byte until that call is made.
inline constexpr bool kEnvCpuQuantVecDefault = false;

/// The arm word, pure: only the exact word "1" arms it.  Unset, empty, "0" and every other word
/// keep ggml's scalar quantizer.
inline bool parse_armed(const char* value) noexcept {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

/// HYPER_QWEN4_CPU_QUANT_VEC: armed only by the exact word "1".  Read once for the process.
bool enabled() noexcept;

/// True when the AVX2+FMA translation unit is in this build and the CPU has AVX2+FMA.  False keeps
/// ggml's from_float in the caller, byte for byte.
bool supported() noexcept;

/// One row of n floats (a whole number of 256-blocks) to ggml's block_q8_K image: 292 bytes a
/// block, { float d; int8_t qs[256]; int16_t bsums[16] }.  n is the caller's row length (n_embd
/// for the gate/up activations, n_ff for h); the caller gates on the dot's type being Q8_K.
/// Returns false, writing nothing, when a pointer is null, n is not a positive whole number of
/// blocks, or this build/CPU has no AVX2+FMA path, so the caller keeps ggml's from_float.
bool quantize_q8k_avx2(const float* x, void* y, int n) noexcept;

}  // namespace cpu_quant
}  // namespace hyper
