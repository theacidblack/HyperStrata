// kernels/prefill/prefill_mmq_down.hpp - the staged-tile K-quant expert DOWN projection for the prompt
// path: one block stages one tile of down rows in shared memory once, then applies those bytes to every
// entry of the group (in prompt chunks of kPrefillMmqDownPromptTile), so each staged weight block is
// read from global memory once a block instead of once an entry. Ported from the staged instances of
// the reference form (the 512-thread 128-row staging,
// measured on an RTX A4000) and the %256 down rule, retiled for this card
// (see the tile note below) and kept on this engine's own integer accumulation order so a parity test
// can gate it bit for bit against kernels/misc/kernels.cu's moe_q5k_dot walk.
//
// Shapes (MODEL.md sections 2 and 4, which win over ARCH.md): n_embd 2048, an expert's n_ff 512,
// gate/up IQ4_XS (GGUF type 23, 136 B a 256-value block), down Q5_K (type 13, 176 B a block). This
// launch is the DOWN half only; gate/up keep today's path. The pair-type gate below (23/13) is what
// refuses a layer this tile does not own (block 40's all-Q5_K experts included) to the MMQ fallback.
//
// Tile shape and shared memory. Block: 128 threads (4 warps, the warps-per-row of
// kernels/misc/kernels.cu's moe_row_dot_t_multi, whose walk this kernel copies). Grid:
// (ceil(n_embd / kPrefillMmqDownTileRows), n_groups) - at n_embd 2048 that is 64 blocks an expert
// group. A block stages kPrefillMmqDownTileRows (32) down rows and, a chunk an entry loop, stages
// kPrefillMmqDownPromptTile (8) entries' Q8_1 intermediates. At n_ff 512:
//   weights       32 rows * (512/256 blocks * 176 B) = 32 * 352   = 11,264 B
//   activations    8 entries * (512/32 blocks * 36 B) = 8 * 576    =  4,608 B
//   warp partials (4-1) * 32 lanes * 8 entries * 4 B               =  3,072 B
//   total (prefill_mmq_down_smem_bytes(512))                        = 18,944 B
// That is the size for this rig, not the reference card's: the reference staged instance is a
// 512-thread 128-row tile under the 99 KiB opt-in ceiling (the reference staging), one block
// an SM. This card is an RTX 3070 Ti Laptop, sm_86, 46 SMs, 100 KiB of shared memory an SM, 8 GB
// (MODEL.md section 12). At 18,944 B a block, five blocks resident an SM fit by shared memory
// (5 * 18,944 = 94,720 B of 102,400 B), so latency hiding comes from block parallelism across the
// 46 SMs - 64 row tiles * every live expert group at a 1024-row prompt is tens of thousands of
// blocks - not from one wide tensor-core tile, whose different sum order could not be parity-pinned
// to moe_q5k_dot. The launch allocates nothing persistent: the staged bytes live in shared memory
// for the block's life, and the only scratch is the caller's hq/out (prefill_mmq_down_hq_bytes /
// _out_bytes below), the same buffers the down kernel it replaces uses. Unmeasured: PENDING until a
// same-binary A/B on the prefill prompt; the 2000 t/s bar is the caller's gate, not this header's claim.
//
// Lane/OS: no tensor-core, cp.async or card-specific instruction is used - the dot is
// kernels/misc/dp4a.hpp's HYPER_DP4A, which carries its own fallback - so the kernel runs on every
// supported lane and OS. The fallback for a lane or layer it refuses is the existing MMQ path:
// prefill_mmq_down_supported() false, the arm off, or shared memory over the cap launches nothing
// and the caller keeps Mmq::mul exactly as today.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace hyper::qwen4 {

// GGUF type ids this tile takes: IQ4_XS gate/up (23) with Q5_K down (13), UD-Q4_K_M's trunk layer
// (MODEL.md section 13). Anything else is refused to the MMQ fallback by name in supported().
inline constexpr uint32_t kPrefillMmqDownGuType = 23;
inline constexpr uint32_t kPrefillMmqDownType = 13;
inline constexpr int kPrefillMmqDownQk = 256;          // values a quant super-block
inline constexpr int kPrefillMmqDownIq4XsBytes = 136;  // bytes an IQ4_XS super-block (gate/up, not launched here)
inline constexpr int kPrefillMmqDownQ5kBytes = 176;    // bytes a Q5_K super-block
inline constexpr int kPrefillMmqDownBlock = 32;        // values a Q8_1 block (36 bytes)
inline constexpr int kPrefillMmqDownWarps = 4;         // warps a row's dot: kernels/misc/kernels.cu's kMoeWarps
inline constexpr int kPrefillMmqDownThreads = kPrefillMmqDownWarps * 32;
inline constexpr int kPrefillMmqDownTileRows = 32;     // down rows staged and computed a block (BN)
inline constexpr int kPrefillMmqDownPromptTile = 8;    // entries staged a chunk (BM); a block loops the group in these
inline constexpr std::size_t kPrefillMmqDownMaxSmemBytes = 48 * 1024;  // over this, the launch refuses and MMQ keeps the layer

// HYPER_QWEN4_PREFILL_MMQ_DOWN's compiled default: off. A new arm ships off until a same-binary A/B
// on the prefill prompt turns it on (ARCH.md: a new arm never ships on by default).
inline constexpr bool kPrefillMmqDownDefault = false;

// An off-by-default switch (the same words as kernels/moe/moe_fused_iq.hpp's moe_fused_iq_armed):
// unset is the compiled default (off); 1, on, yes, true is on; 0, off, no, false is off; any other
// word is on. `v` may be null.
inline bool prefill_mmq_down_armed(const char* v) {
    if (v == nullptr || v[0] == '\0') return kPrefillMmqDownDefault;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    auto eq = [](const char* a, const char* b) {
        while (*a && *b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? char(*a - 'A' + 'a') : *a;
            const char cb = (*b >= 'A' && *b <= 'Z') ? char(*b - 'A' + 'a') : *b;
            ++a, ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq(v, "off") || eq(v, "no") || eq(v, "false")) return false;
    return true;
}

// HYPER_QWEN4_PREFILL_MMQ_DOWN, read once when this inline is first called, so no launch path ever
// calls getenv. Off (the default) launches nothing here; the caller keeps the MMQ path.
inline bool prefill_mmq_down_on() {
    static const bool on = [] { return prefill_mmq_down_armed(std::getenv("HYPER_QWEN4_PREFILL_MMQ_DOWN")); }();
    return on;
}

// True when this tile takes the layer: IQ4_XS gate/up and Q5_K down, and n_ff a whole number of
// 256-value super-blocks (Qwen4's 512 is two). n_embd must be whole super-blocks too, the walk's
// row geometry. Anything else - a mistyped pair, n_ff % 256 != 0 - is refused here and the caller
// falls back to the existing MMQ path byte for byte.
inline bool prefill_mmq_down_supported(int n_embd, int n_ff, uint32_t gu_type, uint32_t down_type) noexcept {
    if (gu_type != kPrefillMmqDownGuType || down_type != kPrefillMmqDownType) return false;
    if (n_embd <= 0 || n_ff <= 0) return false;
    if (n_ff % kPrefillMmqDownQk != 0) return false;
    if (n_embd % kPrefillMmqDownQk != 0) return false;
    return n_embd % kPrefillMmqDownBlock == 0 && n_ff % kPrefillMmqDownBlock == 0;
}

// Bytes a down row reads from: whole Q5_K super-blocks along n_ff (352 B at n_ff 512).
inline constexpr std::size_t prefill_mmq_down_row_bytes(int n_ff) {
    return std::size_t(n_ff / kPrefillMmqDownQk) * std::size_t(kPrefillMmqDownQ5kBytes);
}

// Bytes a gate/up row would read from (not launched here; pinned so the pair's geometry is checked
// in one place): whole IQ4_XS super-blocks along n_embd (1,088 B at n_embd 2048).
inline constexpr std::size_t prefill_mmq_down_gu_row_bytes(int n_embd) {
    return std::size_t(n_embd / kPrefillMmqDownQk) * std::size_t(kPrefillMmqDownIq4XsBytes);
}

// Grid x of the launch: one block a tile of down rows (64 at n_embd 2048).
inline constexpr int prefill_mmq_down_blocks(int n_embd) {
    return (n_embd + kPrefillMmqDownTileRows - 1) / kPrefillMmqDownTileRows;
}

inline constexpr std::size_t prefill_mmq_down_align16(std::size_t n) { return (n + 15) / 16 * 16; }

// Dynamic shared memory the launch requests at n_ff: the staged weight segment, then the staged
// activation segment, then the warp partials, each segment 16-byte aligned (18,944 B at n_ff 512:
// 11,264 + 4,608 + 3,072). The kernel lays its segments out in this order with these sizes.
inline constexpr std::size_t prefill_mmq_down_smem_bytes(int n_ff) {
    const std::size_t w = prefill_mmq_down_align16(
        std::size_t(kPrefillMmqDownTileRows) * prefill_mmq_down_row_bytes(n_ff));
    const std::size_t x = prefill_mmq_down_align16(std::size_t(kPrefillMmqDownPromptTile) *
                                                   std::size_t(n_ff / kPrefillMmqDownBlock) * 36);
    const std::size_t p = prefill_mmq_down_align16(std::size_t(kPrefillMmqDownWarps - 1) * 32 *
                                                   std::size_t(kPrefillMmqDownPromptTile) * sizeof(float));
    return w + x + p;
}

// Caller scratch, in the layouts the kernel reads and writes: hq is the entries' Q8_1 intermediates
// (36 B a 32-value block, n_ff/32 blocks an entry) and out their down rows (n_embd floats an entry,
// what the combine reads). At n_ff 512 and n_embd 2048 with 8,192 entries (a 1,024-row prompt at 8
// routed experts): 4,718,592 B and 67,108,864 B.
inline constexpr std::size_t prefill_mmq_down_hq_bytes(int64_t entries, int n_ff) {
    return std::size_t(entries) * std::size_t(n_ff / kPrefillMmqDownBlock) * 36;
}
inline constexpr std::size_t prefill_mmq_down_out_bytes(int64_t entries, int n_embd) {
    return std::size_t(entries) * std::size_t(n_embd) * sizeof(float);
}

// The launch's inputs, laid out as kernels/misc/kernels.cu's moe_down_q_kernel reads them: `table`
// holds one expert blob a group with its down matrix at +down_off, `grp_expert` each group's expert,
// `grp_start` each group's first entry, `ent_slot` each entry's row in `hq` and `out`. `hq` is the
// intermediates in the fused pair's Q8_1 layout (36 B blocks), NOT the MMQ q8_1_mmq image
// Mmq::quantize writes: a caller coming from the MMQ path quantizes hx_ with the native Q8_1 image
// (as rows.cpp's fused arm does for xq_) or does not take this launch. `gu_type`/`down_type` are
// the layer's own ids; the launch refuses anything but 23/13.
struct PrefillMmqDownArgs {
    const void* const* table = nullptr;   ///< device: a routed expert's blob, its down at +down_off
    const int32_t* grp_expert = nullptr;  ///< device: the expert id of each group [n_groups]
    const int32_t* grp_start = nullptr;   ///< device: the group's first entry [n_groups + 1]
    const int32_t* ent_slot = nullptr;    ///< device: where the entry's hq row and out row live [count]
    const void* hq = nullptr;             ///< device: Q8_1 intermediates, n_ff / 32 blocks an entry (36 B a block)
    float* out = nullptr;                 ///< device: down rows, n_embd floats an entry
    int n_groups = 0;                     ///< the groups this launch covers
    int n_embd = 0;                       ///< the down output width (2048 on Qwen4)
    int n_ff = 0;                         ///< the down reduction width (512 on Qwen4)
    uint32_t gu_type = 0;                 ///< the layer's gate/up GGUF type (23 for this tile)
    uint32_t down_type = 0;               ///< the layer's down GGUF type (13 for this tile)
    std::size_t down_off = 0;             ///< the down matrix's byte offset in the blob
    std::size_t d_row = 0;                ///< the down's bytes a row (prefill_mmq_down_row_bytes(n_ff))
};

// The staged DOWN launch: one kernel over (row tiles, groups), staging each block's weight tile
// once and applying it to every entry of its group. Launches nothing - and the caller then runs
// the existing MMQ path unchanged - when the arm HYPER_QWEN4_PREFILL_MMQ_DOWN is off, when
// prefill_mmq_down_supported() refuses the shapes or types, when d_row is not the Q5_K row the
// walk reads, or when the shared-memory figure at n_ff passes kPrefillMmqDownMaxSmemBytes.
void prefill_mmq_down_launch(const PrefillMmqDownArgs& a, void* stream);

// 1 if the last prefill_mmq_down_launch() enqueued its kernel, 0 for a refused one.
int prefill_mmq_down_last_launches();

}  // namespace hyper::qwen4
