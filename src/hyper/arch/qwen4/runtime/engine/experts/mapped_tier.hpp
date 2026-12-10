// src/hyper/arch/qwen4/runtime/engine/experts/mapped_tier.hpp - the CPU-tier result buffer in
// page-locked, device-mapped memory, one slot per layer.
//
// WHY.  A layer whose routed experts miss VRAM is computed on the host (moe.cpp's cpu_experts())
// and its summed rows wait in h_cpu_.  moe_add() then pays a host round trip a layer: join the
// workers, cudaMemcpyAsync the rows host-to-device, record and wait on an event before the slot
// may be reused (moe.cpp:1327-1350).  This buffer is the mapped form of that sum: the CPU writes
// its result rows straight into page-locked memory the card can also see, so there is no staging
// copy and no event in the path.  It replaces that host round trip - the copy, its event and the
// join-side wait that guards reuse of the slot.
//
// THE COST, IN BYTES.  One Qwen4 expert is gate/up in IQ4_XS (136 B a 256-element block) and down
// in Q5_K (176 B a block), each matrix 2048 x 512 elements (n_embd 2048, n_ff 512): 557,056 B
// a gate/up matrix and 720,896 B of down, 1,835,008 B an expert (MODEL.md section 4, ARCH.md
// "Bytes that decide speed").  mapped_tier_bytes(rows) is that expert size times the rows a step
// carries, per layer: 1,835,008 B at one row, 7,340,032 B at four.  The published payload is the
// first rows * n_embd floats of the slot (8,192 B a row); the slot is sized an expert a row so a
// reader sees, next to the expert traffic on the miss path, what staging through mapped memory
// costs in pinned bytes.  The whole allocation is capped (kMaxBytes); over the cap is refused
// by name, never silently trimmed.
//
// WHAT THE GPU MUST DO TO CONSUME IT.  Two halves, mirroring the reference mapped results
// (the publisher writes rows to mapped memory with one system fence and then the doorbell word;
// the consumer polls both tiers' words with __nanosleep(32) and then takes one __threadfence_system):
//   publisher (host, publish() below): write the rows, then one fence word - a seq_cst fence and
//     a release store of the slot's generation.  Rows first, word second, always.
//   consumer (device, not in this file): poll the slot's generation word until it equals the
//     generation publish() returned, pacing the poll with __nanosleep(32) where the lane has it
//     (sm_70 and up; a plain spin below), bounded, with the give-up falling back to today's
//     copy-and-event path; then exactly one __threadfence_system(); then read the rows.  The
//     fence after the observed word is what orders the consumer's reads after the publisher's
//     row stores.  One fence, not one a row.
// A stale generation is refused: wait() only accepts the exact word publish() last rung for
// that layer, so a consumer can never read a previous step's rows under a new generation.
//
// THE ARM.  HYPER_QWEN4_MAPPED_TIER, read once, default OFF: unset is off, and only an explicit
// on word (1, on, yes, true) arms it.  Off keeps today's h_cpu_ + cudaMemcpyAsync path byte for
// byte.  Nothing wires this into moe.cpp yet; that is a later change with its own A/B.
//
// NO CUDA HERE.  This header carries plain structs only.  The pinned-plus-mapped allocation
// itself is supplied through Allocator, whose adapter (a later CUDA-side TU, with the resolver's
// canMapHostMemory answer in `supported`) must return the host pointer and its device alias of
// the same bytes.  With no adapter, or supported=false, allocate() refuses by name instead of
// pretending obviously pageable memory is mapped.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hyper::qwen4::mapped_tier {

// ---- the model's expert bytes (MODEL.md section 4) -------------------------------------------------

inline constexpr int kNEmbd = 2048;                       ///< hidden width
inline constexpr int kNFf = 512;                          ///< one expert's feed-forward width
inline constexpr std::size_t kBlockElems = 256;           ///< elements a quant block
inline constexpr std::size_t kIq4XsBlockBytes = 136;      ///< IQ4_XS: bytes a block (gate/up)
inline constexpr std::size_t kQ5kBlockBytes = 176;        ///< Q5_K: bytes a block (down)
inline constexpr std::size_t kMatrixElems =
    (std::size_t) kNEmbd * (std::size_t) kNFf;            ///< 1,048,576 elements, every expert matrix

/// Bytes of one IQ4_XS gate or up matrix: 4,096 blocks x 136 B = 557,056 B.
inline constexpr std::size_t kGateUpMatrixBytes = kMatrixElems / kBlockElems * kIq4XsBlockBytes;
/// Bytes of the Q5_K down matrix: 4,096 blocks x 176 B = 720,896 B.
inline constexpr std::size_t kDownMatrixBytes = kMatrixElems / kBlockElems * kQ5kBlockBytes;
/// Bytes of one whole expert: gate + up + down = 1,835,008 B (1.75 MiB).
inline constexpr std::size_t kExpertBytes = 2 * kGateUpMatrixBytes + kDownMatrixBytes;

/// The stated cap on one whole allocation, all layers: 512 MiB of pinned memory.  Over it is
/// refused by name (kRefuseTooLarge); the caller keeps today's path.
inline constexpr std::size_t kMaxBytes = std::size_t(512) << 20;

/// One expert's bytes, named for the reader.
inline constexpr std::size_t expert_bytes() noexcept { return kExpertBytes; }

/// The payload a publish carries: rows of n_embd floats, 8,192 B a row.
inline constexpr std::size_t result_bytes(std::size_t rows) noexcept {
    return rows * (std::size_t) kNEmbd * sizeof(float);
}

/// The per-layer slot size: one expert a row the step carries.  1,835,008 B at one row,
/// 7,340,032 B at four.  The results live at the start of the slot; the slot's last word is
/// its generation (fence) word.
inline constexpr std::size_t mapped_tier_bytes(std::size_t rows) noexcept {
    return rows * kExpertBytes;
}

/// The whole allocation for `layers` slots of `rows` rows each.
inline constexpr std::size_t mapped_tier_total_bytes(std::size_t rows, std::size_t layers) noexcept {
    return mapped_tier_bytes(rows) * layers;
}

// ---- refusals, by name --------------------------------------------------------------------------------

/// No adapter reached the card's pinned-mapped support: nothing was allocated.
inline constexpr const char* kRefuseNoMapped =
    "hyper: qwen4 mapped tier: no pinned-mapped support on this platform";
/// The asked allocation is over kMaxBytes (or a row count past the slot): nothing was allocated.
inline constexpr const char* kRefuseTooLarge = "hyper: qwen4 mapped tier: size over the cap";
/// A null host or values pointer reached publish(): nothing was written and no word was rung.
inline constexpr const char* kRefuseNull = "hyper: qwen4 mapped tier: null buffer";
/// A layer or row count outside the allocated shape.
inline constexpr const char* kRefuseBadShape = "hyper: qwen4 mapped tier: layer or rows outside the allocation";

// ---- the arm ------------------------------------------------------------------------------------------

inline bool word_is(const char* v, const char* word) noexcept {
    if (v == nullptr || word == nullptr) return false;
    while (*v != '\0' && *word != '\0') {
        char a = *v, b = *word;
        if (a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = char(b - 'A' + 'a');
        if (a != b) return false;
        ++v;
        ++word;
    }
    return *v == '\0' && *word == '\0';
}

/// HYPER_QWEN4_MAPPED_TIER, parsed: off unless the word explicitly arms it.  Unset (null), empty,
/// 0, off, no and false are off; 1, on, yes and true are on; any other word is off - an arm that
/// changes where results live does not turn on by accident.
inline bool parse_armed(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return false;
    return word_is(value, "1") || word_is(value, "on") || word_is(value, "yes") || word_is(value, "true");
}

/// The environment arm, read once for the process.  A run cannot change it; a fresh process is a
/// fresh A/B.
inline bool enabled() noexcept {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_MAPPED_TIER"));
    return on;
}

// ---- the device-facing types, as plain structs ----------------------------------------------------------

/// The pinned-plus-mapped allocator the caller supplies.  `supported` is the platform answer
/// (the resolver's canMapHostMemory read on the chosen device), carried in because this header
/// may not ask CUDA itself.  allocate() must return the host pointer and set *device_alias to
/// the same bytes as the card sees them, or return null with *refusal set.
struct Allocator {
    void* ctx = nullptr;
    void* (*allocate)(void* ctx, std::size_t bytes, void** device_alias, const char** refusal) = nullptr;
    void (*release)(void* ctx, void* host) = nullptr;
    bool supported = false;   ///< pinned-mapped support known present on this platform/device
};

/// One layer's slot, host and device ends.  host_rows/device_rows are the same bytes; the
/// generation word is the slot's last word, host-written and device-polled.
struct LayerView {
    float* host_rows = nullptr;          ///< rows * n_embd floats at the slot's start
    void* device_rows = nullptr;         ///< the same rows, device-mapped alias
    uint32_t* host_generation = nullptr; ///< fence word: the generation publish() last rung
    void* device_generation = nullptr;   ///< the same word, device-mapped alias
    std::size_t stride_bytes = 0;        ///< mapped_tier_bytes(rows) for this allocation
};

/// The pure generation rule both ends share: only the exact published generation is current,
/// and generation 0 (never published) is current for nothing.
inline bool generation_ready(uint32_t published, uint32_t want) noexcept {
    return want != 0u && published == want;
}

// ---- the buffer -----------------------------------------------------------------------------------------

/// One mapped result buffer, one slot a layer.  Host side only: allocate/free through the
/// caller's Allocator, publish() writes a layer's CPU result and rings its generation word,
/// wait() is the pure host form of the device poll (exact generation, or refused).
class MappedTier {
public:
    MappedTier() = default;
    MappedTier(const MappedTier&) = delete;
    MappedTier& operator=(const MappedTier&) = delete;
    ~MappedTier();

    /// Allocate layers slots of rows rows each, through `alloc`.  False, with refusal() naming
    /// why, when there is no pinned-mapped support, when the size is over kMaxBytes, or when the
    /// allocator fails.  A second allocate() frees the first buffer first.
    bool allocate(std::size_t layers, std::size_t rows, const Allocator& alloc);

    /// Free through the allocator that allocated.  Safe on an empty tier, safe twice.
    void free_all() noexcept;

    /// Write `rows` result rows (rows * n_embd floats from `values`) into `layer`'s slot, then
    /// ring that slot's fence word once.  Returns the new generation (1, 2, ... a layer), or 0
    /// with refusal() set - nothing is written on a refusal.  The rows are stored before the
    /// release store of the word, which is the whole publication.
    uint32_t publish(int layer, std::size_t rows, const float* values) noexcept;

    /// The device side's question, in pure host form: true only when `layer`'s word currently
    /// carries exactly `generation`.  A stale (older), future or zero generation is refused.
    /// No spin and no sleep here; the device kernel polls with its own pacing (see the header).
    bool wait(int layer, uint32_t generation) const noexcept;

    bool ok() const noexcept { return base_ != nullptr; }
    std::size_t layers() const noexcept { return layers_; }
    std::size_t rows() const noexcept { return rows_; }
    std::size_t stride_bytes() const noexcept { return stride_; }
    std::size_t total_bytes() const noexcept { return layers_ * stride_; }
    const char* refusal() const noexcept { return refusal_; }

    /// The slot's two ends, or an all-null view for a layer outside the allocation.
    LayerView view(int layer) const noexcept;

    /// Host ends, null outside the allocation (device_rows/member views follow the same rule).
    float* host_rows(int layer) noexcept;
    uint32_t* host_generation(int layer) noexcept;
    /// The generation word's current value, 0 when there is none.
    uint32_t generation(int layer) const noexcept;

private:
    void* base_ = nullptr;              ///< host pointer, the whole allocation
    void* base_device_ = nullptr;       ///< device-mapped alias of the same bytes
    Allocator allocator_{};             ///< the adapter that owns base_'s release
    std::size_t layers_ = 0;
    std::size_t rows_ = 0;
    std::size_t stride_ = 0;            ///< mapped_tier_bytes(rows_)
    const char* refusal_ = nullptr;     ///< last refusal, one of the kRefuse* texts, or null
};

}  // namespace hyper::qwen4::mapped_tier
