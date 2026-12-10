// src/hyper/arch/qwen4/drafter/argmax_multi.hpp - the greedy pick over ~151K logits, split across blocks.
//
// One block over the whole vocabulary is a few tens of microseconds of idle SMs on this lane: the scan is a
// straight read of 607 KB and every block after the first waits for it.  The multi-block form scans the row in
// tiles, one partial per block in a small device array, and the block that draws the last ticket merges them.
// The pick must stay the one-block pick, bit for bit, including ties (lowest index wins, as `arg_take` in
// kernels/verify/verify_kernels.cu orders them) and a NaN, which is never selected.
//
// Off by default: HYPER_QWEN4_ARGMAX_MULTI=1 arms the multi-block grid.  Anything else, or a vocabulary past the
// block cap, keeps the one-block scan and the launcher says so once.
#pragma once

#include <cstdint>

namespace hyper::qwen4 {

/// True when HYPER_QWEN4_ARGMAX_MULTI=1 (read once).  Off by default.
bool argmax_multi_enabled();

/// out_val[0] = the row's maximum (the first index's value on a tie), out_idx[0] = its lowest index, or 0 when no
/// value in the row is above -inf (the one-block answer).  NaN is never picked; +inf is picked exactly as the
/// serial scan picks it.  Returns true when the multi-block grid ran, false when the one-block fallback did (the
/// arm is off, n <= 0, or n is past the block cap).  Graph-capturable; the scratch is owned here and left clean.
bool argmax_multi_launch(const float* logits, int n, float* out_val, int32_t* out_idx, void* stream);

}  // namespace hyper::qwen4
