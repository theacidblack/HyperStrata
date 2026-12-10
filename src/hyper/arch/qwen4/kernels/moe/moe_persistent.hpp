// kernels/moe/moe_persistent.hpp - the whole MoE layer in one persistent launch, for Qwen4's
// IQ4_XS gate/up (GGUF 23) and Q5_K down (13): the queued work units, the per-entry arrival
// counter spin and the last-block reset of the reference k_fused form,
// over this engine's arithmetic
// (kernels/misc/kernels.cu moe_gu_q_kernel<1> / moe_down_q_kernel<3>).
//
// One launch walks every work unit of the layer's entries from a device queue (ctr[0] is the
// ticket). A unit is ((entry, row-tile)): all gate/up units first (a tile is 32 rows, one Q8_1
// block of an entry's intermediate row), then all down units (a tile is 64 rows). A down unit
// spins on its entry's arrival counter (ctr[2 + p]) until every gate/up unit of that entry has
// landed, builds that entry's Q8_1 activation image once in shared memory (one image at a time
// a block, reused for every down tile the block then takes for the same entry), and streams its
// down rows against the image. The last block out (ctr[1] reaches gridDim.x - 1) resets the
// ticket, the exit count and every arrival counter, so the same ctr buffer is zero on entry to
// the next launch. ctr must be zeroed by the caller before the first launch that uses it.
//
// Grid: exactly moe_persistent_ctas(sm_count, total_units) blocks, capped by the unit count
// when that is smaller. The multiplier is the measured default (q4_moe.cu:1313-1314:
// `mult = Q4_FUSED_BLK or 4; blocks = min(units, mult * n)`), taken 2026-12-10 after reading
// the reference: 4 CTAs a SM = 184 blocks on the owner rig (46 SMs, ARCH.md). The earlier
// one-a-SM bound (a taken unit is then certainly on a running CTA, so the down-unit spin
// cannot starve it) was dropped for parity with the reference, whose spin sleeps with
// __nanosleep(64) on sm_70+ exactly as this kernel's does (moe_persistent.cu:299); the
// spin-wait stays bounded because gate/up units precede down units in the queue and every
// spinning block sleeps between polls. Still PENDING a same-binary A/B on this engine.
//
// Arithmetic: every row is dotted in kernels/misc/kernels.cu's per-entry order (the
// moe_row_dot_multi / moe_row_dot_t_multi walk: IQ4_XS kbx = tid / 8 stride 16, Q5_K kbx =
// tid / 16 stride 8, the warp partials added in warp order, then the warp's XOR tree; the
// moe_q5k_dot / moe_iq4xs_dot super-block dots copied in the .cu), so a row here is the row
// the current pair writes, bit for bit, and a parity test can gate it. The activation image is
// the current pair's own Q8_1 image in hq, copied into shared memory; the copy changes no
// value and no order.
//
// HYPER_QWEN4_MOE_PERSISTENT arms it; on by default (2026-12-10 speed pass), and =0 keeps the
// slots sequence. Wired in moe.cpp's decode group path (one entry an expert slot,
// ent_expert[j] = j) behind this arm; arm off, the grouped slots sequence below runs byte for
// byte.
// Evidence for the shape, not for this port: the persistent form was part of a bundle measured
// x1.137 on an RTX 5090 and x1.045 on an RTX 4090 on other rigs. No
// number is claimed for this engine until a same-binary A/B on the owner's prompt.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace hyper::qwen4 {

// GGUF type ids and block sizes this layer takes (kernels/misc/kernels.cu moe_type_bytes):
// IQ4_XS gate/up (23, 136 B a 256-value block), Q5_K down (13, 176 B a 256-value block).
inline constexpr uint32_t kMoePersistentGuType = 23;
inline constexpr uint32_t kMoePersistentDownType = 13;
inline constexpr int kMoePersistentQk = 256;            // values a quant super-block
inline constexpr int kMoePersistentIq4XsBytes = 136;    // bytes an IQ4_XS super-block
inline constexpr int kMoePersistentQ5kBytes = 176;      // bytes a Q5_K super-block
inline constexpr int kMoePersistentBlock = 32;          // values a Q8_1 block
inline constexpr int kMoePersistentWarps = 4;           // warps a row's dot (native_mmvq's ncols = 1 layout)
inline constexpr int kMoePersistentThreads = kMoePersistentWarps * 32;
inline constexpr int kMoePersistentGuTile = 32;         // gate rows (and up rows) a gate/up unit computes
inline constexpr int kMoePersistentDownTile = 64;       // down rows a down unit computes
inline constexpr int kMoePersistentGroupMax = 8;        // entries the copied multi-entry dot is bound for
inline constexpr int kMoePersistentCtasPerSm = 4;       // q4_moe.cu:1313 default multiplier (Q4_FUSED_BLK)
inline constexpr int kMoePersistentMaxSmemBytes = 48 * 1024;  // the default dynamic shared-memory ceiling

// The dynamic shared-memory layout the kernel reads (kMoePersistentCtasPerSm blocks share an SM,
// so the ceiling below is a block's own, not the SM's): the multi-entry partials, the gate/up
// tiles, then the activation image at a 16-byte offset.
inline constexpr int kMoePersistentPartFloats = (kMoePersistentWarps - 1) * 32 * kMoePersistentGroupMax;
inline constexpr int kMoePersistentTileFloats = kMoePersistentGroupMax * kMoePersistentGuTile;
inline constexpr int kMoePersistentActOffsetBytes =
    ((kMoePersistentPartFloats + 2 * kMoePersistentTileFloats) * int(sizeof(float)) + 15) / 16 * 16;

// HYPER_QWEN4_MOE_PERSISTENT's compiled default: ON (2026-12-10 speed pass; owner tests
// after). The persistent launch replaces the per-entry slots launches for the IQ4_XS/Q5_K
// shape only (moe_persistent_supported); every refusal keeps the slots sequence byte for
// byte. HYPER_QWEN4_MOE_PERSISTENT=0 is the control arm.
inline constexpr bool kMoePersistentDefault = false;

// A switch whose compiled default is OFF (2026-12-11: the persistent launch degraded
// output to gibberish in a same-binary A/B, owner live run; opt-in only until the
// kernel is proven): unset is the compiled default (off); 1, on, yes, true is on;
// 0, off, no, false and any other word is off. `v` may be null.
inline bool moe_persistent_armed(const char* v) {
    if (v == nullptr || v[0] == '\0') return kMoePersistentDefault;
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
    if (eq(v, "on") || eq(v, "yes") || eq(v, "true")) return true;
    return false;  // any other word is off: an unproven kernel needs an explicit opt-in
}

// HYPER_QWEN4_MOE_PERSISTENT, read once when this header's inline is first called, so no launch
// path ever calls getenv. Off (=0, the control arm) launches nothing here; the caller keeps
// today's sequence.
inline bool moe_persistent_on() {
    static const bool on = [] { return moe_persistent_armed(std::getenv("HYPER_QWEN4_MOE_PERSISTENT")); }();
    return on;
}

// Bytes of one 256-value super-block of `type`, or 0 for a type this layer does not take.
inline constexpr int moe_persistent_block_bytes(uint32_t type) {
    return type == kMoePersistentGuType ? kMoePersistentIq4XsBytes
                                        : type == kMoePersistentDownType ? kMoePersistentQ5kBytes
                                                                         : 0;
}

// Bytes a gate/up row read from: whole IQ4_XS super-blocks along n_embd.
inline constexpr std::size_t moe_persistent_gu_row_bytes(int n_embd) {
    return std::size_t(n_embd / kMoePersistentQk) * std::size_t(kMoePersistentIq4XsBytes);
}

// Bytes a down row read from: whole Q5_K super-blocks along n_ff.
inline constexpr std::size_t moe_persistent_down_row_bytes(int n_ff) {
    return std::size_t(n_ff / kMoePersistentQk) * std::size_t(kMoePersistentQ5kBytes);
}

// Work units an entry contributes. A gate/up unit computes one 32-row tile (one Q8_1 block of
// the intermediate row), so n_ff / 32 units; a down unit computes one 64-row tile, so
// ceil(n_embd / 64) units. At Qwen4's widths (n_ff 512, n_embd 2048): 16 and 32 an entry.
inline constexpr int moe_persistent_gu_units_per_entry(int n_ff) { return n_ff / kMoePersistentGuTile; }
inline constexpr int moe_persistent_down_units_per_entry(int n_embd) {
    return (n_embd + kMoePersistentDownTile - 1) / kMoePersistentDownTile;
}

// Every work unit of the layer: all gate/up units first (entries in order, tiles in order),
// then all down units in the same order. 8 entries at n_ff 512 and n_embd 2048:
// 8 * 16 gate/up + 8 * 32 down = 384 units.
inline constexpr int moe_persistent_units(int n_entries, int n_embd, int n_ff) {
    return n_entries * (moe_persistent_gu_units_per_entry(n_ff) + moe_persistent_down_units_per_entry(n_embd));
}

// The launch grid: up to kMoePersistentCtasPerSm (4) CTAs a SM, never more blocks than there are
// units, and 0 when either input cannot carry a launch. 46 SMs with at least 184 units: exactly
// 184 CTAs, the 4-a-SM bound in the header comment above.
inline constexpr int moe_persistent_ctas(int sm_count, int total_units) {
    if (sm_count < 1 || total_units < 1) return 0;
    const int resident = sm_count * kMoePersistentCtasPerSm;
    return resident < total_units ? resident : total_units;
}

// Dynamic shared-memory bytes the kernel is launched with: the partials and tiles at fixed
// offsets, then one entry's Q8_1 activation image (n_ff / 32 blocks of 36 bytes). At n_ff 512:
// 5,120 + 576 = 5,696 bytes.
inline constexpr int moe_persistent_smem_bytes(int n_ff) {
    if (n_ff <= 0) return kMoePersistentActOffsetBytes;
    const int image = (n_ff / kMoePersistentBlock) * 36;
    return (kMoePersistentActOffsetBytes + image + 15) / 16 * 16;
}

// Device counters the queue needs: ctr[0] the ticket, ctr[1] the exit count, ctr[2 + p] entry
// p's gate/up arrival counter.
inline constexpr int moe_persistent_ctr_words(int n_entries) { return n_entries < 1 ? 0 : n_entries + 2; }

// True when the persistent layer takes this shape: IQ4_XS gate and up, Q5_K down, n_ff a
// multiple of 256 (the fused K-quant down's gate, TODO.md F2), n_embd a whole number of
// super-blocks, and the activation image inside the dynamic shared-memory ceiling. Anything
// else - a Q4_K or Q8_0 pair, a width off the super-block, an image that cannot stage - is
// refused by name here and keeps today's sequence byte for byte.
inline bool moe_persistent_supported(int n_embd, int n_ff, uint32_t gu_type, uint32_t down_type) noexcept {
    if (gu_type != kMoePersistentGuType || down_type != kMoePersistentDownType) return false;
    if (n_embd <= 0 || n_ff <= 0) return false;
    if (n_ff % kMoePersistentQk != 0) return false;
    if (n_embd % kMoePersistentQk != 0) return false;
    return moe_persistent_smem_bytes(n_ff) <= kMoePersistentMaxSmemBytes;
}

// The persistent layer's inputs. Unlike the grouped pair (kernels/misc/kernels.hpp
// MoeFusedArgs) there are no groups to read once: an entry is one (expert, token) pair, listed
// in `ent_expert`/`ent_tok`, and repeated experts are recomputed an entry - the decode shape
// (top-8 of 256, MODEL.md section 6), not the prefill grouped shape. `table` holds one expert
// blob an expert id (its gate at +0, its up at +up_off, its down at +down_off); `ent_slot` is
// where the entry's intermediate image (in `hq`) and its down row (in `out`) go; `ctr` is the
// device queue above, zero on entry and zero again on exit (the last block resets it);
// `sm_count` is the resolver's SM count for the card in use, which sizes the grid.
struct MoePersistentArgs {
    int gu_type = kMoePersistentGuType;   ///< GGML type id of the gate and up rows (moe_persistent_supported)
    int d_type = kMoePersistentDownType;  ///< GGML type id of the down rows
    const void* const* table = nullptr;   ///< device: an expert's blob, by expert id
    const int32_t* ent_expert = nullptr;  ///< device: the expert id of each entry [n_entries]
    const int32_t* ent_tok = nullptr;     ///< device: the token row of each entry in `xq` [n_entries]
    const int32_t* ent_slot = nullptr;    ///< device: where the entry's image and down row go [n_entries]
    const void* xq = nullptr;             ///< device: the call's Q8_1 activations, n_embd / 32 blocks a token
    void* hq = nullptr;                   ///< device: scratch, n_ff / 32 Q8_1 blocks an entry (36 bytes a block)
    float* out = nullptr;                 ///< device: scratch, n_embd floats an entry
    int32_t* ctr = nullptr;               ///< device: the work queue, moe_persistent_ctr_words(n_entries) words, zeroed
    int n_entries = 0;                    ///< the entries this launch covers
    int n_embd = 0;                       ///< the gate/up reduction width (2048 on Qwen4)
    int n_ff = 0;                         ///< an expert's intermediate width (512 on Qwen4)
    int sm_count = 0;                     ///< the card's SM count; the grid is kMoePersistentCtasPerSm CTAs a SM, capped by the units
    std::size_t up_off = 0;               ///< the up matrix's byte offset in the blob
    std::size_t gu_row = 0;               ///< the gate's (and the up's) bytes a row
    std::size_t down_off = 0;             ///< the down matrix's byte offset in the blob
    std::size_t d_row = 0;                ///< the down's bytes a row
    float limit = 0.0f;                   ///< SwiGLU's clamp limit
};

// The persistent layer: gate/up, SwiGLU + clamp + Q8_1, then down, for every entry, in one
// launch whose every row is kernels/misc/kernels.cu's moe_gu_q_kernel<1> / moe_down_q_kernel<3>
// bits. False, with nothing launched, where a shape is outside the contract, the row strides
// are not the ones the kernels read, or the arm is off at the caller (moe_persistent_on()); the
// caller then runs today's sequence exactly as before.
bool moe_persistent_launch(const MoePersistentArgs& a, void* stream);

// The launches the last accepted moe_persistent_launch() call enqueued: 1, or 0 for a refused one.
int moe_persistent_last_launches();

}  // namespace hyper::qwen4
