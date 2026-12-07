// src/hyper/arch/qwen35/kernels/mmq_gate.hpp
//
// The one gate a batched expert product passes before it enters llama.cpp's tile kernels.  Header-only and
// free of CUDA, so the fast lane can pin it with no card and no context.
//
// Why the gate exists: Mmq::fits() is asked once at load (the engine's layer pass) and again at every prompt
// batch by the dense path (lin_raw()).  The expert path answered from the load-time flag (Layer::mmq) alone,
// and the launcher re-picks its tile width for the card it sees now (mul_mat_q_switch_J).  A card that
// answers differently than at load leaves J_best at 0 and that path ends in GGML_ABORT("fatal error"):
// ggml/src/ggml-cuda/mmq.cuh:1553, reached from mul_mat_q_case at mmq.cuh:1561 and called at this folder's
// kernels/mmq.cu:177.  An abort is a dead server; a false here costs one prompt batch through the per-token
// native_mmvq() path, which is the path decode runs anyway.
#pragma once

namespace hyper {

/// have_mmq: the engine built an Mmq at all.  layer_mmq: this layer's experts were kept for the tiles at
/// load.  rows: tokens in this batch.  stage_rows: kStageRows, the shortest batch the tiles are used for.
/// tiles_hold: Mmq::fits() asked again now, for this layer's expert types and shapes.
///
/// All four must hold.  tiles_hold == false is never a reason to call mul_mat_q_case().
inline bool mmq_batch_gate(bool have_mmq, bool layer_mmq, int rows, int stage_rows, bool tiles_hold) noexcept {
    return have_mmq && layer_mmq && rows >= stage_rows && tiles_hold;
}

}  // namespace hyper
