// src/hyper/arch/qwen4/experts/shexp_fold.hpp - Qwen4's shared expert as row 0 of the routed expert grid.
//
// Today the shared expert is six launches a block (model/block.cpp, moe_shared): gate lin, up lin, swiglu_clamp,
// down lin, the gate_inp lin and mul_sigmoid.  Forty blocks a token.  This file makes the whole shared expert two
// launches: its gate, up, swiglu, Q8_1 image and its scalar gate dot in one grid, and its down product times the
// gate's sigmoid in the next.  blockIdx.y == 0 is the shared row; blockIdx.y == 1..count are routed rows the caller
// hands in as a slot table (an expert's pointer set, its activation row and its weight), so a decode step's routed
// experts ride the same two grids the shared expert needs.  6 - 2 == 4 launches a layer.
//
// Arithmetic is the engine's, not an approximation: the same row_dot over the same GGUF blocks in the same
// block order and the same warp tree the routed launches use (kernels/iq/iq_kernels.cu, native_gu_kernel,
// native_down_kernel), the same swiglu expression (g = min(g, clamp), u = min(max(u, -clamp), clamp),
// h = g / (1 + exp(-g)) * u), the same Q8_1 quantiser (qwen4_shexp.cu, shexp_gate_up_kernel's warp max/sum and
// roundf), gemv_kernel<float>'s own 512-thread walk and block tree for the scalar gate (lin(gate_inp) at n <
// kStageRows), and mul_sigmoid_kernel's own `acc *= sigmoid(g)` on the down product's write.  The four product
// values, the gate dot and the multiply are therefore the chain's own, not a re-derivation of them.
//
// Types are per tensor, never assumed: gate/up is IQ4_XS (23) on our UD-Q4_K_M file, down is Q5_K (13); Q8_0 (8)
// is carried for the Q8_0 control file.  shexp_fold_supported() decides by the actual pair.
//
// The arm is HYPER_QWEN4_SHEXP_FOLD=1, off by default; experts/qwen4_shexp.cu stays the fallback and is untouched.
// Every refusal (a type with no folded row, a shape that is not whole blocks, a stream the caller did not give)
// leaves the caller its six calls, in their own order, with nothing enqueued by this file.
#pragma once

#include <cstdint>

namespace hyper::qwen4 {

/// GGML type ids this fold dispatches on (ggml type enum).
constexpr int kShexpFoldIq4Xs = 23;   ///< IQ4_XS gate/up, 136 bytes a 256-value block
constexpr int kShexpFoldQ8_0 = 8;     ///< Q8_0 gate/up and down, 34 bytes a 32-value block
constexpr int kShexpFoldQ5K = 13;     ///< Q5_K down, 176 bytes a 256-value block

/// Launches the shared expert costs in model/block.cpp's six-call chain (moe_shared): gate, up, swiglu, down, the
/// gate_inp dot and mul_sigmoid.
constexpr int kShexpChainLaunches = 6;
/// Launches the fold costs: the gate/up/swiglu/Q8_1 grid (which also writes the scalar gate) and the down grid
/// (which also writes the sigmoid multiply).  The four product launches and the chain's last two are inside them.
constexpr int kShexpFoldLaunches = 2;

/// Routed rows one grid takes beside the shared row (kernels/native/native_mmvq.hpp, kMmvqSlotsMax, less the one
/// blockIdx.y the shared expert owns).  The routed launches a decode step already makes are that many a group.
constexpr int kShexpFoldSlotRows = 31;

/// One routed row of the same grid: an expert's weights (gate rows | up rows | down rows, in gu_type/d_type), that
/// token's Q8_1 input, that token's Q8_1 h image, its two products and the weight its down row is written with.
/// `hq`/`down`/`weight` may be null/1 for a row whose down product the caller does not want from this grid.
struct ShexpFoldRow {
    const void* blob = nullptr;   ///< gate rows | up rows | down rows, in gu_type/d_type
    const void* x = nullptr;      ///< this row's Q8_1 activation, n_embd values
    const void* hq = nullptr;     ///< this row's Q8_1 h image, n_ff values
    float* gu = nullptr;          ///< 2*n_ff floats an entry: [0,n_ff) gate, [n_ff,2*n_ff) up
    float* down = nullptr;        ///< n_embd floats, raw (times `weight` when the caller sets one)
    float weight = 1.0f;          ///< the routed weight, applied on the down write; 1 leaves it raw
};

/// The routed rows of one call, in the order the grid takes them.  Passed to the kernels by value, as
/// native_mmvq_slots' table is: no allocation, no copy and no wait.
struct ShexpFoldGrid {
    ShexpFoldRow row[kShexpFoldSlotRows];
    int count = 0;
};

/// True when this shape and this gate/up type fit the fold.  `type` is the shared expert's gate/up type; the down
/// type is the matching one shexp_fold_down_type() names, and shexp_fold_launch() refuses a pair that does not
/// match it.  The folded grid needs n_embd a multiple of 256 (IQ4_XS/Q5_K qk) or 32 (Q8_0), n_ff a whole number of
/// the down type's 256-value blocks and 32 (the shared h image), n_embd a whole number of 64-row down blocks, and
/// n_embd in (1024, 2048] so that the scalar gate's block is gemv_kernel<float>'s own 512 threads.
bool shexp_fold_supported(int n_ff, int n_embd, int type) noexcept;

/// Why shexp_fold_supported() said no, or null when it fits.  Never a silent fallback: the launcher throws this
/// line, and a caller that cannot take it keeps the six-call chain.
const char* shexp_fold_refusal(int n_ff, int n_embd, int type) noexcept;

/// The down type that pairs with a gate/up type: Q5_K for IQ4_XS (our file), Q8_0 for Q8_0, -1 otherwise.
int shexp_fold_down_type(int gu_type) noexcept;

/// A lane that may run the fold, through platform/gpu_tier.hpp's lane table.  Null when the lane is supported, else
/// the refusal line to print or throw.  The fold is plain CUDA dots, so every lane in kLaneRules runs it.
const char* shexp_fold_lane_refusal(int cc) noexcept;

/// One fold call.  Device pointers throughout; no allocation and no wait.  The shared expert's own activation image
/// is sh_hq (n_tok rows of n_ff/32 Q8_1 blocks); sh_sig holds the scalar gate's dot (n_tok floats, before the
/// sigmoid); sh_out is the down product times the sigmoid, which is what mul_sigmoid() leaves in the chain.  `xn`
/// is the f32 input the scalar gate reads, `xq_q8_1` the same rows already in Q8_1.  grid names the routed rows the
/// same two grids carry at blockIdx.y == 1..grid.count; a caller with none leaves it empty and still pays two
/// launches.
struct ShexpFoldArgs {
    const void* xq_q8_1 = nullptr;   ///< n_tok rows, n_embd values, Q8_1
    const float* xn = nullptr;       ///< n_tok rows, n_embd f32 (the gate_inp dot's input)
    const void* sh_gate = nullptr;   ///< n_ff rows of n_embd, gu_type
    const void* sh_up = nullptr;
    const void* sh_down = nullptr;   ///< n_embd rows of n_ff, d_type
    const float* gate_inp = nullptr; ///< n_embd f32, its weight scale already 1
    float clamp = 0.0f;              ///< clamp_shexp_[il]
    ShexpFoldGrid grid{};            ///< the routed rows of this call, blockIdx.y == 1..count
    int64_t n_embd = 0;
    int64_t n_ff = 0;
    int n_tok = 0;
    int gu_type = -1;
    int d_type = -1;
    void* sh_hq = nullptr;
    float* sh_sig = nullptr;
    float* sh_out = nullptr;
    void* stream = nullptr;
};

/// Launch the fold: the gate/up/swiglu/Q8_1 grid (with the scalar gate) and the down grid (with the sigmoid
/// multiply), 1 + grid.count rows each, row 0 the shared expert.  Returns false with nothing enqueued when the
/// shape, the type pair, a required pointer or a routed row does not fit (shexp_fold_refusal() names the shape and
/// type reasons).  Otherwise true and shexp_fold_last_launches() reports the launches this call made: 2.
bool shexp_fold_launch(const ShexpFoldArgs& a) noexcept;

/// Launches issued by the last shexp_fold_launch() (0 after a refused call).  The regression test counts them.
uint64_t shexp_fold_last_launches() noexcept;

}  // namespace hyper::qwen4
