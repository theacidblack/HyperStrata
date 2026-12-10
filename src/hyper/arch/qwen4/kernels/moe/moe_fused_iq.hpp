// kernels/moe/moe_fused_iq.hpp - The fused IQ MoE pair (moe_fused_iq.cu) ported for Qwen4's IQ4_XS gate/up + Q5_K down: one launch a group for gate+up+SwiGLU+Q8_1, one for down.
// Default OFF: the arm stays off until a same-binary A/B on the prefill prompt beats the unfused sequence.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace hyper::qwen4 {

// GGUF type ids and block sizes this pair takes (kernels/misc/kernels.cu moe_type_bytes):
// IQ4_XS gate/up (23, 136 B a 256-value block), Q5_K down (13, 176 B a 256-value block).
inline constexpr uint32_t kMoeFusedIqGuType = 23;
inline constexpr uint32_t kMoeFusedIqDownType = 13;
inline constexpr int kMoeFusedIqQk = 256;          // values a quant super-block
inline constexpr int kMoeFusedIqIq4XsBytes = 136;  // bytes a IQ4_XS super-block
inline constexpr int kMoeFusedIqQ5kBytes = 176;    // bytes a Q5_K super-block
inline constexpr int kMoeFusedIqBlock = 32;        // values a Q8_1 block
inline constexpr int kMoeFusedIqWarps = 4;         // warps a row's dot (native_mmvq's ncols = 1 layout)
inline constexpr int kMoeFusedIqThreads = kMoeFusedIqWarps * 32;
inline constexpr int kMoeFusedIqGuTile = 32;       // gate rows (and up rows) a block computes: one Q8_1 block an entry
inline constexpr int kMoeFusedIqDownTile = 64;     // down rows a block computes
inline constexpr int kMoeFusedIqGroupMax = 8;      // entries a chunk of a group: the shared-memory partials' bound

// HYPER_QWEN4_MOE_FUSED_IQ's compiled default: off. The existing pair (kernels/misc/kernels.cu,
// HYPER_QWEN4_MOE_FUSED) lost its prefill A/B (324 against 1,179 t/s) before it was restructured, so this
// port inherits the off default until its own same-binary A/B wins.
inline constexpr bool kMoeFusedIqDefault = false;

// An off-by-default switch: unset is the compiled
// default (off); 1, on, yes, true is on; 0, off, no, false is off; any other word is on. `v` may be null.
inline bool moe_fused_iq_armed(const char* v) {
    if (v == nullptr || v[0] == '\0') return kMoeFusedIqDefault;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    auto eq = [](const char* a, const char* b) {
        while (*a && *b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? char(*a - 'A' + 'a') : *a;
            const char cb = (*b >= 'A' && *b <= 'Z') ? char(*b - 'A' + 'a') : *b;
            if (ca != cb) return false;
            ++a, ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq(v, "off") || eq(v, "no") || eq(v, "false")) return false;
    return true;
}

// HYPER_QWEN4_MOE_FUSED_IQ, read once when this header's inline is first called, so no launch path ever
// calls getenv. Off (the default) launches nothing here; the caller keeps today's sequence.
inline bool moe_fused_iq_on() {
    static const bool on = [] { return moe_fused_iq_armed(std::getenv("HYPER_QWEN4_MOE_FUSED_IQ")); }();
    return on;
}

// Bytes of one 256-value super-block of `type`, or 0 for a type this pair does not take.
inline constexpr int moe_fused_iq_block_bytes(uint32_t type) {
    return type == kMoeFusedIqGuType ? kMoeFusedIqIq4XsBytes : type == kMoeFusedIqDownType ? kMoeFusedIqQ5kBytes : 0;
}

// Bytes a gate/up row read from: whole IQ4_XS super-blocks along n_embd.
inline constexpr std::size_t moe_fused_iq_gu_row_bytes(int n_embd) {
    return std::size_t(n_embd / kMoeFusedIqQk) * std::size_t(kMoeFusedIqIq4XsBytes);
}

// Bytes a down row read from: whole Q5_K super-blocks along n_ff.
inline constexpr std::size_t moe_fused_iq_down_row_bytes(int n_ff) {
    return std::size_t(n_ff / kMoeFusedIqQk) * std::size_t(kMoeFusedIqQ5kBytes);
}

// Grid x of the gate/up launch: one block a Q8_1 block of the intermediate row (n_ff / 32).
inline constexpr int moe_fused_iq_gu_blocks(int n_ff) { return n_ff / kMoeFusedIqBlock; }

// Grid x of the down launch: one block a tile of down rows (ceil(n_embd / 64)).
inline constexpr int moe_fused_iq_down_blocks(int n_embd) {
    return (n_embd + kMoeFusedIqDownTile - 1) / kMoeFusedIqDownTile;
}

// Entries of one chunk of a group: at most kMoeFusedIqGroupMax, the bound the kernels' shared partials hold.
inline constexpr int moe_fused_iq_group_chunk(int remaining) {
    return remaining <= 0 ? 0 : (remaining < kMoeFusedIqGroupMax ? remaining : kMoeFusedIqGroupMax);
}

// True when the fused IQ pair takes this layer: IQ4_XS gate and up, Q5_K down, each width a whole number of
// 256-value super-blocks. Anything else (a Q4_K/IQ down, a mixed pair, a width off the super-block) is
// refused by name here and keeps today's sequence byte for byte.
inline bool moe_fused_iq_supported(int n_embd, int n_ff, uint32_t gu_type, uint32_t down_type) noexcept {
    if (gu_type != kMoeFusedIqGuType || down_type != kMoeFusedIqDownType) return false;
    if (n_embd <= 0 || n_ff <= 0) return false;
    if (n_ff % kMoeFusedIqQk != 0) return false;
    if (n_embd % kMoeFusedIqQk != 0) return false;
    return n_embd % kMoeFusedIqBlock == 0 && n_ff % kMoeFusedIqBlock == 0;
}

// The fused pair's inputs, laid out as kernels/misc/kernels.cu's MoeFusedArgs reads them: `table` holds one
// expert blob a group (its gate at +0, its up at +up_off, its down at +down_off), `grp_start` gives each
// group's first entry, `ent_tok` each entry's token row in `xq`, `ent_slot` each entry's row in `hq`/`out`.
struct MoeFusedIqArgs {
    uint32_t gu_type = kMoeFusedIqGuType;     ///< the gate/up rows' GGUF type (the caller's layer, not a constant)
    uint32_t down_type = kMoeFusedIqDownType;  ///< the down rows' GGUF type (the caller's layer, not a constant)
    const void* const* table = nullptr;   ///< device: a routed expert's blob, its gate at +0 and its up at +up_off
    const int32_t* grp_expert = nullptr;  ///< device: the expert id of each group [n_groups]
    const int32_t* grp_start = nullptr;   ///< device: the group's first entry [n_groups + 1]
    const int32_t* ent_tok = nullptr;     ///< device: the token row of each entry [count]
    const int32_t* ent_slot = nullptr;    ///< device: where the entry's down row goes in out/hq [count]
    const void* xq = nullptr;             ///< device: the call's Q8_1 activations, n_embd / 32 blocks a token
    void* hq = nullptr;                   ///< device: scratch, n_ff / 32 Q8_1 blocks an entry (36 bytes a block)
    float* out = nullptr;                 ///< device: scratch, n_embd floats an entry
    int n_groups = 0;                     ///< the groups this launch covers
    int n_embd = 0;                       ///< the gate/up reduction width (2048 on Qwen4)
    int n_ff = 0;                         ///< an expert's intermediate width (512 on Qwen4)
    std::size_t up_off = 0;               ///< the up matrix's byte offset in the blob
    std::size_t gu_row = 0;               ///< the gate's (and the up's) bytes a row
    std::size_t down_off = 0;             ///< the down matrix's byte offset in the blob
    std::size_t d_row = 0;                ///< the down's bytes a row
    float limit = 0.0f;                   ///< SwiGLU's clamp limit
};

// The fused pair: gate + up + SwiGLU + clamp + Q8_1, then down, grouped by expert, in two launches whose
// every row is kernels/misc/kernels.cu's moe_gu_q_kernel<1>/moe_down_q_kernel<3> bits. With nothing
// launched where a shape is outside the contract or the arm is off at the caller, the caller then runs
// the unfused sequence exactly as before.
void moe_fused_iq_launch(const MoeFusedIqArgs& a, void* stream);

// The launches the last accepted moe_fused_iq_launch() call enqueued: 2, or 0 for a refused one.
int moe_fused_iq_last_launches();

}  // namespace hyper::qwen4
