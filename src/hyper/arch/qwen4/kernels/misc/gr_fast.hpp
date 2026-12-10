// src/hyper/arch/qwen4/kernels/misc/gr_fast.hpp - the GR_FAST arm, read once, on by default (HYPER_QWEN4_GR_FAST=0 disarms).
//
// Strata's commit 1103ead ("GR_FAST", STRATA_POLY_GR_FAST, on for SM < 64) carries three pieces
// (the reference engine's poly qwen4.cu, read 2026-12-09):
//   (a) the float4 MoE combine: the shared-gate multiply, the routed sum over the down rows and the
//       hyper-connection tail write (r = r + b*h over the hc streams) in one 128-bit pass, measured
//       0-ULP against the scalar kernel it replaces (q4_moe_combine_gr_write_vec4_kernel);
//   (b) Q4_K / Q5_K GR down specialisations (144-byte Q4KB, 176-byte Q5KB blocks, one block an
//       output row, native_mmvq's thread mapping) fused with the GR epilogue;
//   (c) fence-free GR: PDL around the GR down/up chain (pdl_trigger / pdl_wait).
//
// Ported here, behind this arm: (a), as two float4 kernels, because this unit's routed sum and its
// tail write are different launches at different call sites, not one kernel:
//   hyper::kernels::moe_sum   -> moe_sum_vec4_kernel    (the routed sum over the Q5_K down rows)
//   hyper::qwen4::hc_combine  -> hc_combine_vec4_kernel (the GR tail write, r += b*h a stream at a time)
// Each element keeps the scalar kernel's own expression (moe_sum_kernel's `s += w*x` in the same k
// order; hc_apply's `x + b*h`), so the bytes are today's.  Every refusal - the arm off, a channel count
// that is not a whole float4, a pointer that is not 16-byte aligned - takes today's kernel unchanged.
//
// The fused twins keep their scalar write-back on purpose: hc_combine_norm_kernel and
// hc_combine_norm_q8_kernel (the default decode tail, HYPER_QWEN4_TAIL_FUSE) accumulate the stream's
// RMS over the i's one thread owns at stride blockDim, so a float4 pass would visit a different set of
// i's a thread and reorder that sum.  Their xh would stop being the norm kernel's answer; they are not
// part of this arm.
//
// NOT ported, and named so nobody reads the arm as wider than it is:
//   (b) has no site in this unit.  The hyper-connection down/up matrices are stored Q8_0 here
//       (MODEL.md, hc_*_down_inject 8192 x 260 Q8_0), read by hc_read_fused / hc_read_fused2 over a
//       34-byte Q8_0 block; the reference's Q4KB/Q5KB readers would be dead code.  The Q5_K down
//       projection this model does have is the routed expert matrix, read by native_mmvq_ids /
//       native_mmvq_slots over a per-entry slot table with 2- to 32-row groups, not one block an
//       output row; a Q5KB reader there needs a slot-mapped kernel and a down y-write that writes the
//       combine's input, which is later work (TODO.md, tailored kernels T1/T2/T3).
//   (c) is not taken: these two kernels are plain launches outside the verify window's PDL scope
//       (kernels/misc/pdl.hpp), and a griddepcontrol pair on a kernel that is never launched with the
//       programmatic attribute is a no-op.  Arm it only with the down/up chain it was measured on.
#pragma once

#include <cstdlib>

namespace hyper::qwen4 {

/// The arm: read once.  ON by default (2026-12-10 speed pass): the float4 kernels keep the
/// scalar kernels' exact per-element expressions (0-ULP argument in the file head), and every
/// refusal (unaligned, non-float4 shape) keeps today's kernel.  Only the exact word "0" disarms
/// it, so HYPER_QWEN4_GR_FAST=0 is the statement-identical control arm.
inline bool gr_fast_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_GR_FAST");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

}  // namespace hyper::qwen4
