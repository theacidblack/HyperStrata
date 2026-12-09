// src/hyper/arch/qwen4/model/qwen4.cpp - Qwen4-35B-A3B: the unit's caches, scratch, state and PLE
// streaming, and the hooks that have no clearer home.
//
// Split from the original model/qwen4.cpp with every body verbatim (owner order 2026-12-09).  The
// loader is in loader.cpp, the block forward in block.cpp, the KV store in attend_store.cpp, the
// attention layer in attend.cpp and the MTP drafter in mtp.cpp.

#include "qwen4.hpp"

#include "model/geometry.hpp"
#include "kernels/gdn/gdn_mma.hpp"
#include "gdn/qwen4_gdn.hpp"
#include "hyper_connections/qwen4_hc.hpp"
#include "hyper_connections/qwen4_hc2.hpp"
#include "qwen4_math.hpp"
#include "qwen4_meta.hpp"
#include "drafter/qwen4_mtp.hpp"
#include "experts/qwen4_shexp.hpp"
#include "ple/qwen4_ple.hpp"
#include "ple/qwen4_ple_block.hpp"
#include "attention/qwen4_attend_mask.hpp"
#include "attention/qwen4_attend_flash.hpp"
#include "attention/qwen4_qsa.hpp"
#include "qwen4_profile.hpp"

#include "runtime/runtime.hpp"
#include "kernels/misc/kernels.hpp"
#include "kernels/native/native_mmvq.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hyper {

namespace {

using qwen4::Profile;
using qwen4::Stage;

// The attention's scores, as the scratch buffer sizes them: the score buffer is chunk_ rows wide, and
// a launch asks dense_row_chunk() how many of those rows it needs for this call's positions.
constexpr size_t kScoreFloats = size_t(16) << 20;

}  // namespace

Qwen4::~Qwen4() { qwen4::qsa_select_workspace_destroy(&idx_ws_); }

namespace {
// The host KV tier's row table is read by the attention kernels on the card, so it is page-locked and
// device-mapped.  A pageable heap table is not a device address: the kernel faults on it.  The tier's
// arenas - the whole context's KV, 6.19 GiB at 1M - take the same allocator for a different reason:
// pageable memory that large is what the OS pages out under pressure, so a long run would stall on
// page faults.  A refused pin returns nullptr and the arena falls back to pageable memory.
void* qwen4_host_alloc(std::size_t bytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) != cudaSuccess) return nullptr;
    return p;
}
void qwen4_host_release(void* p) {
    if (p != nullptr) (void) cudaFreeHost(p);
}
}  // namespace

void Qwen4::begin_pass() {
    // the base calls this at the start of each of the two load passes, once layers_ is sized
    blocks_.assign(layers_.size(), Block{});
    n_gdn_ = n_attn_ = 0;
}

size_t Qwen4::recurrent_floats() const {
    return size_t(n_gdn_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_);
}

int Qwen4::widest() const { return std::max(conv_dim_, n_head_ * head_dim_); }

void Qwen4::alloc_caches() {
    if (opt_.kv_format != KvFmt::kQ4_0 && opt_.kv_format != KvFmt::kQ8_0 && opt_.kv_format != KvFmt::kFp16)
        throw std::runtime_error("Qwen4's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only other "
                                 "formats, and this run asked for neither");
    // Below 64 MiB a runner's slab cannot hold the 513 blocks one QSA call selects, so the floor in the
    // sizing below would be meaningless.  Refuse the value by name with the number rather than clamp it.
    if (opt_.kv_slab_mib != 0 && opt_.kv_slab_mib < 64)
        throw std::runtime_error("--kv-slab-mib " + std::to_string(opt_.kv_slab_mib) +
                                 ": the VRAM KV slab a runner needs 64 MiB or more to hold the 513 blocks one "
                                 "QSA call selects");
    // The host KV tier (q4_0, q8_0 or fp16): the KV lives in pinned host RAM, authoritative for the whole
    // context, and VRAM holds only a slab of the blocks a QSA selection resolves.  The tier carries one
    // arena set, row table and page table a sequence (Config::max_sequences), so the --batch loop may bind
    // more than one; the one VRAM slab a layer is partitioned into a contiguous slot range per sequence,
    // which resolve() writes and reports as absolute slab indices.
    const bool host_kv = opt_.kv_host_mib > 0;
    if (host_kv) {
        // The tier sizes one arena set and row table a sequence, up to the owner's concurrency cap of 8.
        // More sequences than that have no arena, so a run that asks for them is refused by name here
        // rather than failing later on an empty arena.  One sequence (opt_.batch 0) is unchanged.
        if (opt_.batch + 1 > 8)
            throw std::runtime_error("the host KV tier sizes at most 8 sequences (the concurrency cap); this "
                                     "run asked for " +
                                     std::to_string(opt_.batch + 1) + " (--batch " + std::to_string(opt_.batch) +
                                     ")");
        opt_.kv_grow = false;   // the arena is already the whole context; cover() maps nothing
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t row_bytes =
            2 * ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
        std::fprintf(stderr, "hyper: q4_0 KV cache: %zu bytes a row, %zu bytes a token in %d attention layers\n",
                     row_bytes, row_bytes * (size_t) n_attn_, n_attn_);
    }

    // HYPER_QWEN4_IDX_TIER=1: the raw indexer keys move to the three-tier host store and only the pooled
    // block keys stay in VRAM.  The arm is read once, like the other QSA arms, and is a single bool test on
    // every path below; off, every byte and every call is what it was.
    static const bool idx_tier_on = [] {
        const char* v = std::getenv("HYPER_QWEN4_IDX_TIER");
        const bool on = v != nullptr && std::atoi(v) == 1;
        if (on) std::fprintf(stderr, "hyper: qwen4exp: indexer raw-key tier on (HYPER_QWEN4_IDX_TIER=1)\n");
        return on;
    }();
    idx_tier_ = idx_tier_on && n_attn_ > 0;
    if (idx_tier_) {
        // The raw store keys a row by (sequence, layer, position) since 2026-12-09, so a second sequence and
        // a swapped conversation both write their own ring and arena instead of the first one's.  The old
        // `bound() != 0` refusal is gone with that key.
        // An explicit MiB form sizes the tiers: the pinned host arena and, when a page io is wired, the cold
        // spill.  This unit wires no page io file, so the cold tier is off (0 MiB) and a short host arena
        // reports its rows as unbacked rather than spilling; the NVMe figure is read for the report only.
        static const long tier_ram_mib = [] {
            const char* v = std::getenv("HYPER_QWEN4_IDX_TIER_RAM_MIB");
            return v != nullptr ? std::atol(v) : 256L;
        }();
        static const long tier_nvme_mib = [] {
            const char* v = std::getenv("HYPER_QWEN4_IDX_TIER_NVME_MIB");
            return v != nullptr ? std::atol(v) : 512L;
        }();
        int tier_ratio = qwen4::kQsaRatio;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            if (!runs(il) || blocks_[(size_t) il].gdn) continue;
            tier_ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : qwen4::kQsaRatio;
            break;
        }
        const int kb = qwen4::qsa_key_bytes(shape_.idx_key, qopt_.idx_fmt);
        const int64_t nblk = (opt_.max_context + tier_ratio - 1) / tier_ratio;
        const size_t pooled_bytes = (size_t) n_attn_ * (size_t) nblk * (size_t) kb;
        // One QSA window of raw rows is the ring: the pool reads a block's four rows the call that completes
        // it, so the ring only has to hold the newest window; older rows age through the host arena.
        const int ring = (int) std::min<int64_t>((int64_t) qwen4::kQsaTopBlocks * tier_ratio, opt_.max_context);
        const size_t vram = pooled_bytes + (size_t) n_attn_ * (size_t) ring * (size_t) kb;
        idx_tier_plan_ =
            qwen4::plan(opt_.max_context, n_attn_, tier_ratio, kb, vram, (size_t) tier_ram_mib << 20, 0);
        if (!idx_tier_plan_.ok)
            throw std::runtime_error(std::string("HYPER_QWEN4_IDX_TIER: the indexer cache split was refused: ") +
                                     qwen4::idx_plan_refuse_name(idx_tier_plan_));
        qwen4::RawStoreConfig cfg;
        cfg.layers = n_attn_;
        cfg.key_bytes = kb;
        cfg.ring_rows = idx_tier_plan_.raw_ring_rows;
        cfg.page_rows = 64;
        cfg.ram_bytes = idx_tier_plan_.raw_ram_bytes;
        cfg.nvme_bytes = 0;
        cfg.n_ctx = opt_.max_context;
        const char* why = nullptr;
        if (!idx_raw_store_.init(cfg, nullptr, &why))
            throw std::runtime_error(std::string("HYPER_QWEN4_IDX_TIER: the raw key store refused its shape: ") +
                                     (why != nullptr ? why : "?"));
        idx_tier_stage_bytes_ = 4u << 20;
        if (idx_tier_stage_ == nullptr)
            idx_tier_stage_ = (uint8_t*) dmalloc(idx_tier_stage_bytes_, "the indexer raw tier staging buffer");
        // One staging pass is at most stage_bytes of keys, so the D2H stage is the same size.
        if (idx_tier_host_.size() < idx_tier_stage_bytes_) idx_tier_host_.assign(idx_tier_stage_bytes_, 0);
        std::fprintf(stderr,
                     "hyper: qwen4exp: indexer raw tier: pooled %.1f MiB VRAM, ring %d rows, RAM %.1f MiB, "
                     "NVMe %.1f MiB (off: no page io, %ld MiB requested), unbacked %zu bytes\n",
                     (double) pooled_bytes / 1048576.0, cfg.ring_rows, (double) cfg.ram_bytes / 1048576.0, 0.0,
                     tier_nvme_mib, idx_tier_plan_.raw_unbacked_bytes);
    }

    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    // Open the host KV tier once and size its slab, staging buffers and plane table.  The slab is one
    // pool a layer, partitioned into one contiguous slot range per sequence (C2); the tier builds each
    // sequence's page table on its own quota so a sequence can never claim or evict another's slot.
    // Every index it reports is the absolute slab slot, so the device still reads one flat pool.
    if (host_kv && n_attn_ > 0) {
        size_t pr[4] = {0, 0, 0, 0};
        if (opt_.kv_format == KvFmt::kQ4_0) {
            pr[0] = pr[2] = (size_t) n_kv_ * head_dim_ / 2;
            pr[1] = pr[3] = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
            kv_planes_ = 4;
        } else if (opt_.kv_format == KvFmt::kQ8_0) {
            pr[0] = pr[2] = (size_t) n_kv_ * head_dim_;
            pr[1] = pr[3] = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
            kv_planes_ = 4;
        } else {
            pr[0] = pr[1] = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);   // keys, then vals
            kv_planes_ = 2;
        }
        for (int p = 0; p < 4; ++p) kv_plane_row_[p] = pr[p];
        const size_t slot_row = pr[0] + pr[1] + pr[2] + pr[3];
        const size_t slot_bytes = 4 * slot_row;
        // The slab is a runner's share of VRAM for the hot KV blocks.  --kv-slab-mib pins it per runner and
        // is capped at an eighth of the card so a big card can serve more workers; HYPER_KV_HOST_MIB /
        // --kv-host-mib above 1 keeps the operator's exact MiB and ignores the slab figure entirely.  With no
        // figure given (auto), the slab is arithmetic from the machine: the whole context's KV when it fits
        // beside the dense weights and a reserve, else half the spare so the expert cache keeps the other
        // half, never below 256 MiB a runner (one QSA call selects 513 blocks, ~12.7 MiB, so this keeps
        // several turns of selection resident).  The per-sequence quota below must still stay at 513 blocks,
        // checked by alloc's own refusal.  --kv-slab-mib only sizes the slab and never turns the tier on.
        const int slab_workers = std::min(8, std::max(1, opt_.batch + 1));
        size_t slab_bytes;
        if (opt_.kv_host_mib != 1) {
            // the operator pinned the whole per-runner figure; the slab arithmetic does not apply
            slab_bytes = (size_t) opt_.kv_host_mib << 20;
        } else if (opt_.kv_slab_mib > 0) {
            // explicit per-runner slab, still capped at an eighth of the card
            size_t slab_mib = (size_t) opt_.kv_slab_mib * (size_t) slab_workers;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
                const size_t ceiling_mib = std::max<size_t>(256, (total_b / 8) >> 20);
                if (slab_mib > ceiling_mib) slab_mib = ceiling_mib;
            } else {
                (void) cudaGetLastError();
            }
            slab_bytes = slab_mib << 20;
        } else {
            // Auto: how much of free VRAM the whole context's KV needs for every runner.  slot_row is the
            // per-token host KV of one layer (K+V quants and scales), so this equals kv_host_bytes_per_token()
            // * max_context * workers, the figure the fit guard in load.cpp sizes.
            const size_t per_token_all_layers = slot_row * (size_t) n_attn_;
            const size_t needed = per_token_all_layers * (size_t) opt_.max_context * (size_t) slab_workers;
            const size_t floor_bytes = ((size_t) 256 << 20) * (size_t) slab_workers;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                // no free figure to size from: clear the error and fall back to the flat floor
                (void) cudaGetLastError();
                slab_bytes = floor_bytes;
            } else {
                // Keep reserve_mib_ (or a 1024 MiB default) for the weights and the rest, split the rest in
                // half so the expert cache keeps the other half, and never ask for more than the context's KV.
                const int rsv = reserve_mib() > 0 ? reserve_mib() : 1024;
                const size_t reserve = (size_t) rsv << 20;
                const size_t spare = free_b > reserve ? free_b - reserve : 0;
                // Which side of the trade the spare goes to.  The recorded costs say an expert miss costs about 30x
                // a KV block miss a token while expert coverage is below 70%, so a MiB moved from KV to the
                // expert cache is worth more than one kept for KV.  Owner order 2026-12-09: at one runner a 256 MiB
                // slab is enough, and the rest of the card belongs to the experts - they are the decode bar.
                // HYPER_KV_SLAB_VRAM_FIRST=1 keeps the whole context's KV in VRAM instead; one same-binary A/B
                // decides that arm.
                const char* kv_first_env = std::getenv("HYPER_KV_SLAB_VRAM_FIRST");
                const bool vram_first = kv_first_env && kv_first_env[0] == '1';
                const size_t cap = vram_first ? needed : std::min(needed, floor_bytes);
                size_t slab = spare / 2;
                if (slab < floor_bytes) slab = floor_bytes;
                if (slab > cap) slab = cap;
                slab_bytes = slab;
                std::fprintf(stderr,
                             "hyper: kv slab auto: %zu MiB for %d runner(s); the context needs %zu MiB, "
                             "%zu MiB spare%s\n",
                             slab_bytes >> 20, slab_workers, needed >> 20, spare >> 20,
                             slab_bytes == needed ? "; the whole context's KV is in VRAM" : "");
            }
        }
        kv_slots_ = (int) std::max<size_t>(513, slab_bytes / ((size_t) n_attn_ * slot_bytes));
        if (!kv_host_.on()) {
            // The attention kernels read the row table on the card, so it must be page-locked and mapped.
            // Installed once, before the tier allocates its tables; a plain heap table faults the kernel.
            // The arenas take the same pair: their bytes are the context's authoritative KV, sized in
            // GiB, and the arena falls back to pageable memory itself if the pin is refused.
            kv_host::set_row_slot_alloc({&qwen4_host_alloc, &qwen4_host_release});
            kv_host::set_arena_alloc({&qwen4_host_alloc, &qwen4_host_release});
            kv_host::Config c;
            c.max_blocks = (opt_.max_context + 3) / 4;
            c.planes = kv_planes_;
            for (int p = 0; p < 4; ++p) c.plane_block[p] = p < kv_planes_ ? 4 * pr[p] : 0;
            c.layers = n_attn_;
            c.slots_per_layer = kv_slots_;
            c.max_rows = opt_.max_context;
            // One arena set and row table a sequence, up to the owner's concurrency cap of 8.  This first
            // alloc_caches() runs before the loader sizes seqs_ (opt_.batch + 1), so sequences() is still 0
            // here; size to the configured maximum and clamp, so one sequence keeps the old exact tier size.
            int want_seq = sequences();
            if (want_seq < 1) want_seq = opt_.batch + 1;
            if (want_seq < 1) want_seq = 1;
            if (want_seq > 8) want_seq = 8;
            c.max_sequences = want_seq;
            // A sequence owns slots_per_layer / max_sequences contiguous slab slots.  A QSA call
            // selects at most kQsaTopBlocks complete blocks plus the trailing block, and a chunk of
            // rows keeps one slot spare.  If the per-sequence quota is below that, one call cannot be
            // placed in a sequence's own range; refuse by name with the numbers rather than silently
            // shrinking the selection, which would answer from the wrong blocks.
            const int quota = kv_slots_ / want_seq;
            const int need = qwen4::kQsaTopBlocks + 1;
            if (quota < need)
                throw std::runtime_error(
                    "the host KV tier: " + std::to_string(kv_slots_) + " slab slots a layer over " +
                    std::to_string(want_seq) + " sequences leave " + std::to_string(quota) +
                    " a sequence, below the " + std::to_string(need) +
                    " a QSA call selects (512 blocks + trailing); raise the KV slab or lower the sequence count");
            std::string err;
            if (!kv_host_.open(c, err)) throw std::runtime_error("the host KV tier: " + err);
            for (int p = 0; p < kv_planes_; ++p) {
                kv_slab_[p].reserve((size_t) n_attn_);
                for (int o = 0; o < n_attn_; ++o)
                    kv_slab_[p].push_back((uint8_t*) dmalloc((size_t) kv_slots_ * c.plane_block[p],
                                                            "the host KV slab"));
            }
            kv_stage_bytes_ = (size_t) read_rows_ * slot_row;
            if (kv_stage_ == nullptr) kv_stage_ = dmalloc(kv_stage_bytes_, "the host KV staging buffer");
            if (kv_stage_host_ == nullptr) kv_stage_host_ = hmalloc(kv_stage_bytes_, "pinned memory");
            // The arenas were given the page-locked allocator above, but a pin can be refused: out of
            // locked memory, or a size the OS will not lock.  The arena falls back to pageable memory so
            // the run still starts, and this report must say which one the run actually got - the old
            // line claimed pinned unconditionally, which was untrue on the fallback and on a host build.
            size_t kv_pageable = 0;
            for (int s = 0; s < c.max_sequences; ++s)
                for (int l = 0; l < n_attn_; ++l)
                    for (int p = 0; p < kv_planes_; ++p) {
                        const kv_host::Arena& a = kv_host_.arena(l, p, s);
                        if (a.blocks() > 0 && !a.pinned()) kv_pageable += a.bytes();
                    }
            if (kv_pageable != 0)
                std::fprintf(stderr,
                             "hyper: qwen4exp: host KV tier: %.1f MiB could not be page-locked and is pageable; "
                             "raise the locked-memory limit (Linux ulimit -l, Windows Lock pages in memory) to "
                             "keep it resident\n",
                             kv_pageable / 1048576.0);
            std::fprintf(stderr, "hyper: qwen4exp: host KV tier: %.1f MiB %s host, %.1f MiB VRAM slab "
                                 "(%d slots a layer, %d blocks)\n",
                         kv_host_.host_bytes() / 1048576.0, kv_pageable == 0 ? "pinned" : "pageable",
                         kv_host_.vram_bytes() / 1048576.0, kv_host_.slots_per_layer(), c.max_blocks);
        }
    }
    // Every GDN call passes a snapshot bit, even outside a window: with bits 0 the kernels take another path
    // and a token computed in a window is not bit-identical to the same token computed alone.
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    float* st = state_;
    int attn_ord = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.gdn) {
            B.past = st;
            st += past_n;
            B.s = st;
            st += s_n;
            continue;
        }
        B.attn_ord = attn_ord++;
        if (opt_.kv_format == KvFmt::kQ8_0) {
            const size_t codes_row = (size_t) n_kv_ * head_dim_;
            const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
            if (host_kv) {
                B.k_codes = (int8_t*) kv_slab_[0][(size_t) B.attn_ord];
                B.k_scales = (uint16_t*) kv_slab_[1][(size_t) B.attn_ord];
                B.v_codes = (int8_t*) kv_slab_[2][(size_t) B.attn_ord];
                B.v_scales = (uint16_t*) kv_slab_[3][(size_t) B.attn_ord];
            } else {
                B.k_codes = (int8_t*) kv_alloc(codes_row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
                B.v_codes = (int8_t*) kv_alloc(codes_row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
            }
        } else if (opt_.kv_format == KvFmt::kQ4_0) {
            const size_t quants_row = (size_t) n_kv_ * head_dim_ / 2;
            const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
            if (host_kv) {
                B.k_quants = kv_slab_[0][(size_t) B.attn_ord];
                B.k_qscales = (uint16_t*) kv_slab_[1][(size_t) B.attn_ord];
                B.v_quants = kv_slab_[2][(size_t) B.attn_ord];
                B.v_qscales = (uint16_t*) kv_slab_[3][(size_t) B.attn_ord];
            } else {
                B.k_quants = (uint8_t*) kv_alloc(quants_row, 1);
                B.k_qscales = (uint16_t*) kv_alloc(scales_row, 1);
                B.v_quants = (uint8_t*) kv_alloc(quants_row, 1);
                B.v_qscales = (uint16_t*) kv_alloc(scales_row, 1);
            }
        } else {
            if (host_kv) {
                B.keys = (uint16_t*) kv_slab_[0][(size_t) B.attn_ord];
                B.vals = (uint16_t*) kv_slab_[1][(size_t) B.attn_ord];
            } else {
                B.keys = (uint16_t*) kv_alloc(row, 1);
                B.vals = (uint16_t*) kv_alloc(row, 1);
            }
        }
        // The QSA pool cache: one pooled key (idx_key values) per compress_ratio positions.
        const int ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : 4;
        B.idx_pool_rows = (opt_.max_context + ratio - 1) / ratio + 1;
        // The indexer cache in the selected format: quant bytes then the dim/32 half scales a key.  q4_0 is
        // 72 bytes a 128-key, 11.5 MiB a layer at 131072, against f16's 256 bytes and 40 MiB.
        const qwen4::QsaCacheLayout lay =
            qwen4::qsa_cache_layout_fmt(opt_.max_context, ratio, qopt_.idx_fmt);
        // Under the raw-key tier only the pooled blocks stay in VRAM, and idx_raw_bytes is 0 so the score
        // path's `idx_pool + idx_raw_bytes` is the pooled base unchanged.  It also drops this layer from the
        // session save: the raw rows are no longer on the card to copy (the save path still reads them).
        B.idx_raw_bytes = idx_tier_ ? 0 : lay.raw_bytes;
        B.idx_pool = (uint8_t*) seq_alloc(idx_tier_ ? lay.pooled_bytes : lay.total_bytes, "qwen4 indexer cache");
        if (idx_tier_) {
            std::fprintf(stderr, "hyper: qwen4exp: indexer cache layer %d: %.1f MiB pooled in VRAM, raw in the "
                                 "host tier, %s\n",
                         il, (double) lay.pooled_bytes / (1024.0 * 1024.0), qwen4::qsa_cache_fmt_name(qopt_.idx_fmt));
        } else {
            std::fprintf(stderr, "hyper: qwen4exp: indexer cache layer %d: %.1f MiB (%lld raw + %lld pooled), %s\n",
                         il, (double) lay.total_bytes / (1024.0 * 1024.0), (long long) lay.raw_bytes,
                         (long long) lay.pooled_bytes, qwen4::qsa_cache_fmt_name(qopt_.idx_fmt));
        }
    }
    // A picture's rows turn at the grid's positions: three axis values a row on the card, and the host twin.
    // Text alone never uploads one.  The buffer is 12 bytes a read row, 1.5 MiB at the shipped context.  The
    // guard keeps a later alloc_caches() (a second sequence's, or a re-bound one) from allocating it twice.
    if (h_axes_.size() < (size_t) read_rows_ * 3) h_axes_.resize((size_t) read_rows_ * 3);
    if (axes_rows_ < (size_t) read_rows_) {
        axes_ = (int32_t*) dmalloc((size_t) read_rows_ * 3 * sizeof(int32_t), "a read's rotary positions");
        axes_rows_ = (size_t) read_rows_;
    }
}

// One arena.  A layer is a gated delta net or an attention block, never both, so the attention's buffers lie
// over the delta net's; each family's own buffers within the arena do not overlap.
// The indexer's score buffer: 16 MiB of floats, independent of the context, because the group size is derived
// from each call's own block count and group * blocks never exceeds this.  File-local so no header changes.
static constexpr int64_t kIdxScoreCap = 4ll << 20;

void Qwen4::assign_scratch() {
    const size_t R = (size_t) rows_;
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
    const size_t hc_e = (size_t) shape_.hc * n_embd_;
    const size_t hc_u = (size_t) shape_.hc_lr + shape_.hc;
    const size_t per = 2 * (size_t) conv_dim_ + 3 * (size_t) d_inner_ + 2 * (size_t) v_heads_ +
                       2 * hc_e + hc_u + (size_t) shape_.hc_lr + 2 * (size_t) shape_.hc;
    arena_ = fbuf(R * per);
    // gated delta net: raw q|k|v|z projections, the convolution's output, beta|alpha, the gated output.
    proj_ = arena_;
    qkv_ = proj_ + R * conv_dim_;
    z_ = qkv_ + R * conv_dim_;
    alpha_ = z_ + R * d_inner_;
    beta_ = alpha_ + R * v_heads_;
    gated_ = beta_ + R * v_heads_;
    ones_ = gated_ + R * d_inner_;
    // hyper-connections: the normalized streams, the merged down+inject product, its SiLU, the up gate, the two
    // injects.  Outside the gated-delta-net / attention overlap, because both modules use them every layer.
    hc_xh_ = ones_ + R * d_inner_;
    hc_u_ = hc_xh_ + R * hc_e;
    hc_lo_ = hc_u_ + R * hc_u;
    hc_gate_ = hc_lo_ + R * shape_.hc_lr;
    hc_b_attn_ = hc_gate_ + R * hc_e;
    hc_b_ffn_ = hc_b_attn_ + R * shape_.hc;
    // attention: q with its gate, q, raw k, k, v, the attention's output.
    qg_ = arena_;
    q_ = qg_ + R * 2 * hq;
    kraw_ = q_ + R * hq;
    k_ = kraw_ + R * kv;
    v_ = k_ + R * kv;
    att_ = v_ + R * kv;
    // The dense attend() path runs only at a prefix the QSA rule leaves dense: a call ending at or below
    // kQsaSparseAbove (2048) positions.  Above that the trunk selects blocks and takes the sparse kernels, which
    // keep no pos-wide score array.  Sizing the score buffer for max_context therefore sized it 64x too wide for
    // every call that ever reaches it: chunk_ = kScoreFloats / (n_head * 131072) = 8 rows a launch, 128 launches a
    // 1024-row dense chunk, each an 8-row tile.  Sizing it for the dense prefix keeps the same 16 MiB while the
    // chunk rises to kScoreFloats / (n_head * 2048) = 512 rows, so a 1024-row chunk takes 2 launches.  A run that
    // forces the dense path at any length (qsa_mode_ 0, HYPER_QWEN4_QSA=0) keeps the max_context span, so no call
    // can ask for more score than the buffer holds.  dense_row_chunk() still fits each launch to its own
    // positions, so even a long dense call takes the small chunk the buffer allows.
    dense_ctx_ = qsa_mode_ == 0 ? (int64_t) opt_.max_context
                                : std::min<int64_t>((int64_t) opt_.max_context, qwen4::kQsaSparseAbove);
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * (size_t) dense_ctx_), 1,
                                      std::max<size_t>(1, R));
    score_ = fbuf((size_t) chunk_ * n_head_ * (size_t) dense_ctx_);
    sg_ = fbuf(R);
    // The PLE block's scratch, one chunk of rows at a time: the gathered rows, the key/value projections, the
    // two norms, the gate, the conv and its history.  Nothing here holds the table.  The gathered rows have two
    // slots, so the next chunk's upload is issued beside the current chunk's kernels; the pinned host twin of
    // those slots is allocated once, the way mtp_hr_ is, and goes back with host_allocs_.
    if (ple_on_) {
        const size_t chunk = (size_t) kPleChunk, hce = (size_t) shape_.hc * (size_t) n_embd_;
        ple_emb_ = fbuf(2 * chunk * (size_t) ple_in_);
        if (ple_pin_[0] == nullptr) {
            const size_t pin = chunk * (size_t) ple_in_ * sizeof(float);
            ple_pin_[0] = (float*) hmalloc(pin, "qwen4 ple rows a");
            ple_pin_[1] = (float*) hmalloc(pin, "qwen4 ple rows b");
        }
        ple_value_ = fbuf(chunk * (size_t) n_embd_);
        ple_key_ = fbuf(chunk * hce);
        ple_keyn_ = fbuf(chunk * hce);
        ple_qn_ = fbuf(chunk * hce);
        ple_gated_ = fbuf(chunk * hce);
        ple_conv_ = fbuf(chunk * hce);
        ple_normbuf_ = fbuf(((size_t) ple_hist_rows_ + chunk) * hce);
        // The conv history and the position ring are sequence state, not per-call scratch: a
        // second worker must not read or overwrite the first's rows.  seq_alloc() gives each
        // sequence its own buffer and replays the same one on every bind (again_), so
        // alloc_caches() (which runs once per bind) no longer zeroes whatever a sequence had.
        // A fresh sequence is cleared in ple_apply() at position 0, and a restored one by
        // load_extra(); sequence 0's values are the zeros it had before.
        ple_hist_ = (float*) seq_alloc((size_t) ple_hist_rows_ * hce * sizeof(float), "qwen4 ple history");
        ple_ring_ = (float*) seq_alloc((size_t) kPleRingRows * hce * sizeof(float), "qwen4 ple ring");
    }
    // The QSA indexer's scratch: the two projections' rows, the query after norm+rope, one group of scores,
    // and the per-row selection the mask kernel reads.  The score group is bounded so a 131072-token prefill
    // never needs the whole rows x blocks product at once.
    {
        const size_t R64 = (size_t) rows_;
        idx_kraw_ = fbuf(R64 * (size_t) shape_.idx_key);
        idx_qraw_ = fbuf(R64 * (size_t) shape_.idx_heads * (size_t) shape_.idx_key);
        idx_q_ = fbuf(R64 * (size_t) shape_.idx_heads * (size_t) shape_.idx_key);
        const int64_t nblk = (int64_t) opt_.max_context / 4 + 1;
        // The score group is sized from the call's own block count in idx_run(), not from the maximum context:
        // a 16k call has 4k blocks and can score 1024 rows a launch instead of 128, eight times fewer launches.
        // The buffer is the cap, so any call's group fits: group * blocks <= cap by construction.
        idx_score_rows_ = std::clamp<int64_t>(kIdxScoreCap / std::max<int64_t>(1, nblk), 1, (int64_t) rows_);
        idx_score_ = fbuf((size_t) kIdxScoreCap);
        idx_sel_ = (int32_t*) fbuf(R64 * (size_t) qwen4::kQsaTopBlocks);
        idx_tail_ = (int32_t*) fbuf(2 * R64);
        // The split sparse-attention partials, one slice a SM, sized for the widest call this unit serves.  It
        // comes from the same arena, so a captured graph always has its buffer.
        flash_scratch_bytes_ = qwen4::attend_flash_q4_split_scratch((int) R64, n_head_, n_kv_, head_dim_);
        flash_scratch_ = flash_scratch_bytes_ != 0
                             ? (void*) fbuf((flash_scratch_bytes_ + sizeof(float) - 1) / sizeof(float))
                             : nullptr;
        // P1's device results: one QsaSelection a row, and the selector's workspace sized for this context.
        // fbuf() counts the bytes in the first (measuring) pass and points into the arena in the second.
        idx_dsel_ = (uint8_t*) fbuf(((size_t) R64 * sizeof(qwen4::QsaSelection) + sizeof(float) - 1) / sizeof(float));
    }
    if (arena_ && !idx_host_select_ && !idx_ws_.ready()) {
        const int max_blocks = (int) (opt_.max_context / qwen4::kQsaRatio) + 2;
        if (!qwen4::qsa_select_workspace_init(&idx_ws_, max_blocks, st_)) {
            idx_host_select_ = true;   // no VRAM for the workspace: keep the host selector, never a stale one
            std::fprintf(stderr, "hyper: qwen4exp: no VRAM for the QSA selection workspace; selecting on the host\n");
        } else if (!qwen4::qsa_select_rows_prepare(idx_ws_.max_blocks)) {
            // The row selector works without this (it allocates on its first call), but that first call may be a
            // recorded one, and a graph capture cannot allocate.  Said out loud so a capture failure is not a
            // mystery; the engine still runs, eagerly for the attention layers when the host selector is used.
            std::fprintf(stderr, "hyper: qwen4exp: could not pre-allocate the QSA row selector scratch\n");
        }
    }
    // The host KV tier's resolve is host code and its store and pool copy a call's rows, which a captured
    // graph cannot do; the autotune may turn that tier on after the loader's flag, so the tier itself is the
    // reason here, not the flag.  (2026-12-09: without this a captured attention layer hit "operation not
    // permitted when stream is capturing" on the tier's first staging copy.)
    if (idx_host_select_ || idx_tier_ || kv_host_.on()) {
        // The host selector copies the scores down and syncs, which a captured graph cannot do.  The raw-key
        // tier copies a call's raw rows down and a pooled block's rows back up, so its store and pool are
        // host-driven launches too.  An attention layer runs eagerly then, exactly as it did before its
        // launches were made replayable.
        for (size_t il = 0; il < blocks_.size(); ++il)
            if (!blocks_[il].gdn) layers_[il].fixed = false;
    }
    // Block 40's scratch: the trunk residual the drafter conditions on, the block's own state for its second guess
    // onward, and one chunk of the input projection's pieces.  Allocated only when the drafter is on.
    if (block_layer_) {
        const size_t hce = (size_t) shape_.hc * (size_t) n_embd_;
        // The drafter's own pinned input copy: mtp_input() must never write h_r_, the trunk's pinned residual.
        if (mtp_hr_ == nullptr)
            mtp_hr_ = (float*) hmalloc((size_t) kMtpChunk * (size_t) n_embd_ * sizeof(float), "qwen4 mtp input");
        mtp_h_ = fbuf((size_t) rows_ * hce);
        mtp_own_ = fbuf(hce);
        mtp_cur_ = fbuf((size_t) kMtpChunk * (size_t) n_embd_);
        mtp_en_ = fbuf((size_t) kMtpChunk * (size_t) n_embd_);
        mtp_hn_ = fbuf((size_t) kMtpChunk * hce);
        mtp_cat_ = fbuf((size_t) kMtpChunk * 2 * hce);
        mtp_x_ = fbuf((size_t) kMtpChunk * hce);
        mtp_rows_ = 0;
    }
    // gdn_step() is handed a gate of 1, so it writes rms_norm(o) * ssm_norm * silu(1) (qwen4_math.hpp).
    // arena_ is null in the base's first (counting) pass; a re-fit builds a new arena, so fill it every time.
    if (arena_) {
        std::vector<float> one(R * (size_t) d_inner_, 1.f);
        ck(cudaMemcpy(ones_, one.data(), one.size() * sizeof(float), cudaMemcpyHostToDevice), "qwen4 gate");
    }
}

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (!B.past) return;
    const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
    ck(cudaMemcpy(dst + (size_t) (B.past - state_) * sizeof(float), B.past, n * sizeof(float),
                  cudaMemcpyDeviceToHost),
       "save state");
    // The PLE conv history behind every layer's state, with the two predecessor tokens a restored sequence
    // needs to hash against.
    if (il == 1 && ple_on_ && ple_hist_ != nullptr) {
        uint8_t* out = dst + state_n_ * sizeof(float);
        const size_t bytes = (size_t) ple_hist_rows_ * (size_t) shape_.hc * (size_t) n_embd_ * sizeof(float);
        if (bytes > 0)
            ck(cudaMemcpy(out, ple_hist_, bytes, cudaMemcpyDeviceToHost), "save ple history");
        out += bytes;
        const PleSeq& sh = ple_seq_.empty() ? PleSeq{} : ple_seq_[(size_t) bound()];
        int32_t tail[4] = {(int32_t) pos, sh.tok[0], sh.tok[1], 0};
        std::memcpy(out, tail, sizeof tail);
    }
}

size_t Qwen4::extra_bytes() const {
    if (!ple_on_) return 0;
    return (size_t) ple_hist_rows_ * (size_t) shape_.hc * (size_t) n_embd_ * sizeof(float) + 4 * sizeof(int32_t);
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    if (!ple_on_) return;
    const size_t bytes = (size_t) ple_hist_rows_ * (size_t) shape_.hc * (size_t) n_embd_ * sizeof(float);
    // ple_hist_ is this sequence's own buffer (seq_alloc), so a restore writes only its rows
    // and every other sequence keeps its own untouched.
    if (ple_hist_ != nullptr && bytes > 0) {
        if (pos == 0)
            ck(cudaMemset(ple_hist_, 0, bytes), "load ple history");
        else
            ck(cudaMemcpy(ple_hist_, src, bytes, cudaMemcpyHostToDevice), "load ple history");
    }
    int32_t tail[4] = {};
    std::memcpy(tail, src + bytes, sizeof tail);
    const int s = bound();
    if ((int) ple_seq_.size() <= s) ple_seq_.resize((size_t) s + 1);
    ple_seq_[(size_t) s].pos = tail[0];
    ple_seq_[(size_t) s].tok[0] = tail[1];
    ple_seq_[(size_t) s].tok[1] = tail[2];
    // The restored rows end at pos, so the position ring no longer describes this sequence's
    // newest rows: clear its tags and ple_apply() reseeds the ring from the rows just loaded.
    // A stale tag would let a same-position row from an older conversation answer.
    if ((int) ple_ring_seq_.size() <= s) ple_ring_seq_.resize((size_t) s + 1);
    PleRing& R = ple_ring_seq_[(size_t) s];
    R.tag.assign((size_t) kPleRingRows, -1);
    R.tok.assign((size_t) kPleRingRows, -1);
}


// The sampled token's PLE row is known before the block guessers run, so its pages are queued now and the
// gather at layer 1 finds them in flight instead of paying a demand fault a page on the compute thread.  The
// row hash is the one ple_apply() takes at p0: the two predecessors come from the position ring, not the last
// call, so a guess window that kept fewer tokens still hashes the right pair.  Advisory: nothing here can
// change an answer, and the gather reads whatever the pool did not finish.  HYPER_PLE_PREFETCH_DECODE=0 is
// the same-binary control arm.
void Qwen4::prefetch_token(int32_t tok) {
    if (!ple_on_ || tok < 0) return;
    const int s = bound();
    if (s < 0 || (size_t) s >= ple_ring_seq_.size()) return;
    const PleRing& R = ple_ring_seq_[(size_t) s];
    if (R.tag.size() != (size_t) kPleRingRows) return;
    const auto ring_tok = [&](int64_t p) -> int32_t {
        if (p < 0) return -1;
        const size_t slot = (size_t) (p % kPleRingRows);
        return R.tag[slot] == p ? R.tok[slot] : -1;
    };
    const int64_t p0 = pos_;
    ple_prefetch(tok, ring_tok(p0 - 1), ring_tok(p0 - 2));
}

// A guess window's rows, hashed with the window's own predecessors rather than the position ring: a guess at
// pos_ + 1 + i follows the guesses before it, which the ring does not hold until the window is verified.  The
// wrong pair can only send the pool after pages the gather will not need; it cannot change an answer.
void Qwen4::prefetch_guess(int32_t tok, int32_t prev1, int32_t prev2) { ple_prefetch(tok, prev1, prev2); }

void Qwen4::ple_prefetch(int32_t tok, int32_t prev1, int32_t prev2) {
    if (!ple_on_ || tok < 0) return;
    const char* arm = std::getenv("HYPER_PLE_PREFETCH_DECODE");
    if (arm != nullptr && arm[0] == '0') return;
    const int nhead = ple_.meta().n_head;
    if (nhead <= 0 || nhead > 64) return;   // the file declares 16; 64 is only a guard on a corrupt header
    uint32_t rows[64];
    ple_.rows_for_context(tok, prev1, prev2, rows);
    ple_.prefault_async(rows, (size_t) nhead);
    // The same rows, warmed into the ROW cache on the pool: the page touch alone left the layer-1 gather to
    // fill it, on the compute thread, at 0.3-0.6 ms a token.  Empty slots only, no eviction, no lock on the
    // gather's path; HYPER_PLE_WARM_ROWS=0 is the control arm.
    ple_.warm_rows_async(rows, (size_t) nhead);
}

// The window's other rows.  A verify pass hashes every row at layer 1, each with the two tokens before it
// inside the window (ple_apply()'s shift), and only row 0 was queued at the sample: rows 1..t-1 of a drafted
// window were queued a guess at a time, and a lookup window, which never calls draft(), was queued nowhere.
// This walks the window in ple_apply()'s own order, starting from the position ring's pair, and hands the
// whole set to the pool in one submission.  Bounded by the window the caller already built (at most 8 rows,
// so at most 7 queues); the caller only calls it for a window it is about to verify.  Advisory: a wrong window
// only reads pages the gather will not need, the switch and the off path are prefetch_token()'s, and nothing
// here waits on the pool.
void Qwen4::prefetch_window(const int32_t* tokens, int t) {
    if (!ple_on_ || tokens == nullptr) return;
    const char* arm = std::getenv("HYPER_PLE_PREFETCH_DECODE");
    if (arm != nullptr && arm[0] == '0') return;
    const int nhead = ple_.meta().n_head;
    if (nhead <= 0 || nhead > 64) return;   // the file declares 16; 64 is only a guard on a corrupt header
    const int rows_n = std::min(t, 8);       // a window is at most DraftPolicy::kMaxT rows; the buffer is that wide
    if (rows_n <= 1) return;                 // row 0 alone is prefetch_token()'s, queued at the sample
    const int s = bound();
    if (s < 0 || (size_t) s >= ple_ring_seq_.size()) return;
    const PleRing& R = ple_ring_seq_[(size_t) s];
    if (R.tag.size() != (size_t) kPleRingRows) return;
    const auto ring_tok = [&](int64_t p) -> int32_t {
        if (p < 0) return -1;
        const size_t slot = (size_t) (p % kPleRingRows);
        return R.tag[slot] == p ? R.tok[slot] : -1;
    };
    uint32_t rows[8 * 64];
    const int64_t p0 = pos_;
    int32_t p1 = ring_tok(p0 - 1), p2 = ring_tok(p0 - 2);
    for (int r = 0; r < rows_n; ++r) {
        // Row 0 is hashed only to carry its token into row 1's pair; it is already queued, so queueing it
        // again would only re-read pages the sample's call put in flight.
        if (r > 0) ple_.rows_for_context(tokens[r], p1, p2, rows + (size_t) (r - 1) * (size_t) nhead);
        p2 = p1;
        p1 = tokens[r];
    }
    ple_.prefault_async(rows, (size_t) (rows_n - 1) * (size_t) nhead);
}

// The per-layer embedding, block 1 only.  16 n-gram rows a token are streamed from the shard, decoded on the
// host, projected by ple_key/ple_value, gated per stream, convolved over the last 9 positions and added to all
// four residual streams.  The history and the two predecessors are kept by absolute position in a small ring:
// a window keeps n of its t tokens when the guesses are checked, so the next token must see the history of the
// kept positions and not of the last call.  ple_hist_ stays the session file's copy of the newest rows.
void Qwen4::read_ids(const int32_t* tokens, int n) {
    if (!ple_on_ || tokens == nullptr || n <= qwen4::kPleChunkRows) return;
    // The hash of every position and the page list behind it used to be built here, before the first layer:
    // 16 rows a token and a sort of every unique page.  The pool now takes the token ids and does that work
    // itself, 64 tokens at a time in prompt order, so the layer loop starts at once and the first batch's
    // pages are the first touched.  The two positions before the read only steer the first two tokens; the
    // pool uses -1 there (the EOS cut, which is what a fresh sequence has), which costs at most two rows the
    // gather still reads itself and never changes an answer.
    const bool timing = qwen4::profile_gate(std::getenv("HYPER_QWEN4_PROFILE"));
    const auto t0 = std::chrono::steady_clock::now();
    // A picture's rows carry negative ids (main's take_pictures()); the PLE hashes the image token they stand in
    // for, so the pages queued here are the pages ple_apply() will ask for at layer 1.  The copy is made only when
    // a picture meets this read, and it is ids, never rows: one int a token.
    std::vector<int32_t> ids;
    const int32_t* src = tokens;
    if (std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
            return im.at < pos_ + n && im.at + im.n > pos_;
        })) {
        ids.assign(tokens, tokens + n);
        for (int r = 0; r < n; ++r) ids[(size_t) r] = ple_id(pos_ + r, ids[(size_t) r]);
        src = ids.data();
    }
    // The control arm for a same-binary A/B: 1 hashes every row and builds the page list here, before the
    // first layer, exactly as the prefetch did before the pool took the token ids.  Unset runs the pool.
    const char* inline_env = std::getenv("HYPER_QWEN4_PLE_PREFAULT_INLINE");
    if (inline_env != nullptr && inline_env[0] == '1') {
        const int nhead = ple_.meta().n_head;
        std::vector<uint32_t> rows((size_t) n * (size_t) nhead);
        for (int r = 0; r < n; ++r)
            ple_.rows_for_context(src[r], r >= 1 ? src[r - 1] : -1, r >= 2 ? src[r - 2] : -1,
                                  rows.data() + (size_t) r * (size_t) nhead);
        ple_.prefault_async(rows.data(), (size_t) n * (size_t) nhead);
    } else {
        ple_.prefault_tokens_async(src, (size_t) n);
    }
    if (timing) {
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "hyper: qwen4exp: PLE setup: %d tokens queued, %.3f ms before layer 1%s\n", n, ms,
                     inline_env != nullptr && inline_env[0] == '1' ? " (inline control)" : "");
    }
}

void Qwen4::ple_apply(int n) {
    if (!ple_on_ || n <= 0) return;
    if (tok_ == nullptr) throw std::logic_error("qwen4exp: the PLE block has no token ids for this call");
    Profile& prof = Profile::get();
    const bool prof_here = prof.wants(n);
    Profile::Cpu ple_wall(Stage::Ple, n);
    qwen4::PleTable::Stats ple0;
    int ple_launch0 = 0;
    if (prof_here) {
        ple0 = ple_.stats();
        ple_launch0 = qwen4::ple_launch_count();
    }
    const int hc = shape_.hc, e = n_embd_;
    const int nhead = ple_.meta().n_head;
    const size_t hce = (size_t) hc * (size_t) e;
    const size_t hist_f = (size_t) ple_hist_rows_ * hce;
    const size_t ring_bytes = (size_t) kPleRingRows * hce * sizeof(float);
    const int s = bound();
    const int64_t p0 = pos_;
    if ((int) ple_seq_.size() <= s) ple_seq_.resize((size_t) s + 1);
    if ((int) ple_ring_seq_.size() <= s) ple_ring_seq_.resize((size_t) s + 1);
    PleRing& R = ple_ring_seq_[(size_t) s];
    if (R.tag.size() != (size_t) kPleRingRows) {
        R.tag.assign((size_t) kPleRingRows, -1);
        R.tok.assign((size_t) kPleRingRows, -1);
    }
    // ple_hist_ and ple_ring_ are this sequence's own card buffers (seq_alloc), so a bind
    // leaves another sequence's rows where they are and the old host swap is gone.  A
    // sequence at its first position starts from zero rows: clear its own buffers once
    // here, where before alloc_caches() did it and then wiped whoever was resident on the
    // next bind.  The tag reset means a reused slot cannot answer from its last conversation.
    if (p0 == 0) {
        if (hist_f > 0) ck(cudaMemsetAsync(ple_hist_, 0, hist_f * sizeof(float), cs(st_)), "ple history clear");
        ck(cudaMemsetAsync(ple_ring_, 0, ring_bytes, cs(st_)), "ple ring clear");
        R.tag.assign((size_t) kPleRingRows, -1);
        R.tok.assign((size_t) kPleRingRows, -1);
    }

    PleSeq& sh = ple_seq_[(size_t) s];
    // A restored sequence has ple_hist_ for the rows ending at p0-1 but no ring yet: seed it.  A fresh start
    // (p0 0) has nothing to seed.
    const bool ring_knows = p0 > 0 && R.tag[(size_t) ((p0 - 1) % kPleRingRows)] == p0 - 1;
    if (!ring_knows && p0 > 0 && ple_hist_rows_ > 0) {
        for (int i = 0; i < ple_hist_rows_; ++i) {
            const int64_t p = p0 - ple_hist_rows_ + i;
            if (p < 0) continue;
            const size_t slot = (size_t) (p % kPleRingRows);
            ck(cudaMemcpyAsync(ple_ring_ + slot * hce, ple_hist_ + (size_t) i * hce, hce * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "ple ring seed");
            R.tag[slot] = p;
            R.tok[slot] = -1;
        }
        if (sh.pos == p0) {
            const size_t a = (size_t) ((p0 - 2) % kPleRingRows), b = (size_t) ((p0 - 1) % kPleRingRows);
            if (p0 >= 2) R.tok[a] = sh.tok[0];
            R.tok[b] = sh.tok[1];
        }
    }
    const auto ring_row = [&](int64_t p, float* dst) {
        const size_t slot = p >= 0 ? (size_t) (p % kPleRingRows) : 0;
        if (p >= 0 && R.tag[slot] == p)
            ck(cudaMemcpyAsync(dst, ple_ring_ + slot * hce, hce * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "ple ring row");
        else
            ck(cudaMemsetAsync(dst, 0, hce * sizeof(float), cs(st_)), "ple ring row");
    };
    const auto ring_tok = [&](int64_t p) -> int32_t {
        if (p < 0) return -1;
        const size_t slot = (size_t) (p % kPleRingRows);
        return R.tag[slot] == p ? R.tok[slot] : -1;
    };

    Block& B = blocks_[1];
    if (ple_pin_[0] == nullptr || ple_pin_[1] == nullptr)
        throw std::logic_error("qwen4exp: the PLE block's pinned staging is not allocated");
    // P2: the hash, the gather and the block's math all run a chunk at a time (kPleChunk rows); ahead()
    // prefetches the next chunk while this one's kernels run.  The projections take the chunk's rows in one
    // launch, and ple_norm/ple_gate/ple_conv/ple_add already take a row count, so a chunk costs a fixed set of
    // launches instead of about ten a token.  A row is still bit-identical to a single-token call: within a
    // chunk the conv's recent taps read the rows already normed into this buffer, and the rows before row 0
    // come from the ring, exactly the positions a per-token call would have put there.
    //
    // The gathered rows land in a pinned slot, not a pageable vector: the upload is then a DMA from locked
    // memory instead of a copy the driver stages itself, and the two slots let the next chunk be gathered and
    // uploaded while this chunk's kernels are queued.  copy_done[b] is recorded after slot b's upload and
    // awaited before the slot is gathered into again, so a host write never meets a copy still in flight.
    struct PleCopyDone {
        cudaEvent_t ev[2] = {nullptr, nullptr};
        ~PleCopyDone() {
            for (cudaEvent_t e : ev)
                if (e != nullptr) cudaEventDestroy(e);
        }
    } copy_done;
    const int kChunk = kPleChunk;
    const size_t chunk_f = (size_t) kChunk * (size_t) ple_in_;
    std::vector<uint32_t> rows, next_rows, warm_rows;
    // HYPER_QWEN4_PLE_LATENCY=1: hand the pool the chunk after next, from tok_ directly, one iteration
    // before its gather.  The hash here is advisory (a wrong pair can only read pages the gather will not
    // need) and it never changes a row.  Mapped backing only: the positioned path's ahead() already overlaps
    // the next chunk and keeps today's order and bytes.  Flag off, this is never called.
    const bool latency = ple_.latency_armed() && ple_.is_mapped();
    const auto warm_ahead = [&](int s0, int cnt) {
        if (!latency || cnt <= 0 || s0 < 0 || s0 + cnt > n) return;
        warm_rows.resize((size_t) cnt * (size_t) nhead);
        for (int r = 0; r < cnt; ++r) {
            const int s = s0 + r;
            const int32_t tok = ple_id(p0 + s, tok_[s]);
            int32_t q1, q2;
            if (s >= 2) {
                q1 = ple_id(p0 + s - 1, tok_[s - 1]);
                q2 = ple_id(p0 + s - 2, tok_[s - 2]);
            } else if (s == 1) {
                q1 = ple_id(p0 + s - 1, tok_[s - 1]);
                q2 = ring_tok(p0 - 1);
            } else {
                q1 = ring_tok(p0 - 1);
                q2 = ring_tok(p0 - 2);
            }
            ple_.rows_for_context(tok, q1, q2, warm_rows.data() + (size_t) r * (size_t) nhead);
        }
        ple_.warm_rows_async(warm_rows.data(), warm_rows.size());
    };
    int32_t p1 = ring_tok(p0 - 1), p2 = ring_tok(p0 - 2);
    int t0 = 0;
    int m = std::min(kChunk, n);
    rows.resize((size_t) m * (size_t) nhead);
    for (int r = 0; r < m; ++r) {
        const int32_t tok = ple_id(p0 + t0 + r, tok_[t0 + r]);
        ple_.rows_for_context(tok, p1, p2, rows.data() + (size_t) r * (size_t) nhead);
        p2 = p1;
        p1 = tok;
    }
    if (n > kChunk)
        for (int b = 0; b < 2; ++b)
            ck(cudaEventCreateWithFlags(&copy_done.ev[b], cudaEventDisableTiming), "qwen4 ple rows");
    int emb_slot = 0;
    bool slot_ready[2] = {false, false};
    {
        Profile::Cpu g(Stage::PleGather, n);
        if (!ple_.gather(rows.data(), m * nhead, ple_pin_[0]))
            throw std::runtime_error(
                "qwen4exp: the PLE table read failed: " +
                (ple_.last_error().empty() ? std::string("no reader reason was recorded") : ple_.last_error()) +
                "; the shard holding per_layer_token_embd.weight is not readable");
    }
    // The first next chunk is warmed before the loop, so it has the whole pre-loop and chunk-0 kernel window
    // to land.  Chunk 0 itself is the chunk the first gather needed now; it cannot be warmed earlier than the
    // pool's own prefault, and it keeps today's gather (a later chunk cannot help it).
    warm_ahead(m, std::min(kChunk, n - m));
    for (;;) {
        // This pass is one layer, the first, and can take seconds cold: tell the read how far into it we are so
        // the progress line moves instead of freezing at the layer before.
        (void) read_tick(t0, n);
        float* emb_dev = ple_emb_ + (size_t) emb_slot * chunk_f;
        // The next chunk's hash; its prefetch is issued after this chunk's kernels are launched, below.
        const int t1 = t0 + m;
        const int m2 = t1 < n ? std::min(kChunk, n - t1) : 0;
        if (m2 > 0) {
            Profile::Cpu g(Stage::PleGather, n);
            next_rows.resize((size_t) m2 * (size_t) nhead);
            for (int r = 0; r < m2; ++r) {
                const int32_t tok = ple_id(p0 + t1 + r, tok_[t1 + r]);
                ple_.rows_for_context(tok, p1, p2, next_rows.data() + (size_t) r * (size_t) nhead);
                p2 = p1;
                p1 = tok;
            }
        }
        Profile::Dev ple_dev(Stage::PleKernels, st_, n);
        if (!slot_ready[emb_slot]) {
            // This chunk's upload, inside the block's device stage as it always was: the prologue's chunk is
            // gathered above, later chunks at the end of the previous iteration.
            ck(cudaMemcpyAsync(emb_dev, ple_pin_[emb_slot], (size_t) m * (size_t) ple_in_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)),
               "qwen4 ple rows");
            if (copy_done.ev[emb_slot] != nullptr)
                ck(cudaEventRecord(copy_done.ev[emb_slot], cs(st_)), "qwen4 ple rows");
            slot_ready[emb_slot] = true;
        }
        if (!ple_batch_) {
            // The control arm: one token a call, the composition the batching replaced.
            for (int r = 0; r < m; ++r) {
                const int t = t0 + r;
                const float* pe = emb_dev + (size_t) r * (size_t) ple_in_;
                lin(B.ple_key, pe, ple_key_, 1);
                lin(B.ple_value, pe, ple_value_, 1);
                qwen4::ple_norm(ple_key_, fp(B.ple_norm_key), ple_keyn_, hc, e, 1, rms_eps_, st_);
                qwen4::ple_norm(r_ + (size_t) t * hce, fp(B.ple_norm_query), ple_qn_, hc, e, 1, rms_eps_, st_);
                qwen4::ple_gate(ple_keyn_, ple_qn_, ple_value_, ple_gated_, hc, e, 1, st_);
                for (int i = 0; i < ple_hist_rows_; ++i)
                    ring_row(p0 + t - ple_hist_rows_ + i, ple_normbuf_ + (size_t) i * hce);
                qwen4::ple_norm(ple_gated_, fp(B.ple_norm_conv), ple_normbuf_ + hist_f, hc, e, 1, rms_eps_, st_);
                qwen4::ple_conv(ple_normbuf_, fp(B.ple_conv), ple_conv_, hc, e, kPleTaps, shape_.ple_ngram, 1,
                                ple_hist_rows_, st_);
                qwen4::ple_add(r_ + (size_t) t * hce, ple_gated_, ple_conv_, hc, e, 1, st_);
                const size_t slot_r = (size_t) ((p0 + t) % kPleRingRows);
                ck(cudaMemcpyAsync(ple_ring_ + slot_r * hce, ple_normbuf_ + hist_f, hce * sizeof(float),
                                   cudaMemcpyDeviceToDevice, cs(st_)),
                   "ple ring out");
                R.tag[slot_r] = p0 + t;
                R.tok[slot_r] = ple_id(p0 + t, tok_[t]);
            }
        } else {
            lin(B.ple_key, emb_dev, ple_key_, m);
            lin(B.ple_value, emb_dev, ple_value_, m);
            // The whole post-GEMM chain in two launches: both norms, the gate, the value broadcast, the conv's
            // history read from the ring by position, the conv, silu, the add and the ring write.  The five-call
            // form (two norms, gate, conv, add) plus the host copies of the ring rows was a token's cost.
            qwen4::ple_postops(ple_key_, r_ + (size_t) t0 * hce, ple_value_, fp(B.ple_norm_key),
                               fp(B.ple_norm_query), fp(B.ple_norm_conv), fp(B.ple_conv), ple_keyn_, ple_qn_,
                               ple_gated_, ple_normbuf_, ple_ring_, kPleRingRows, p0 + t0,
                               r_ + (size_t) t0 * hce, hc, e, kPleTaps, shape_.ple_ngram, m, ple_hist_rows_,
                               rms_eps_, st_);
            // The ring's values were written by position inside the kernel; its tags and tokens are still the
            // host's bookkeeping, and they are what a restored sequence is checked against.
            for (int i = 0; i < m; ++i) {
                const int64_t p = p0 + t0 + i;
                const size_t sl = (size_t) (p % kPleRingRows);
                R.tag[sl] = p;
                R.tok[sl] = ple_id(p0 + t0 + i, tok_[t0 + i]);
            }
        }
        if (m2 == 0) break;
        // The next chunk's rows are handed to the pool only now, after this chunk's kernels are on the card,
        // so its page faults and its copy run on the pool beside those kernels.  The gather is I/O, the
        // compute thread is the clock, and a sync on it there is the cold-start cliff: the mapped arm warms
        // the row cache off this thread and this thread's gather then reads what the pool has landed, reading
        // the rest itself.  Nothing is waited for here; the positioned arm still submits its read batch.
        if (latency)
            warm_ahead(t1 + m2, std::min(kChunk, n - (t1 + m2)));   // chunk i+2; i+1 was warmed last iteration
        else if (ple_.is_mapped())
            ple_.warm_rows_async(next_rows.data(), (size_t) m2 * (size_t) nhead);  // gather reads the rest
        else
            (void) ple_.ahead(next_rows.data(), m2 * nhead);   // advisory: gather() reads what it still needs
        const int next_slot = 1 - emb_slot;
        {
            Profile::Cpu g(Stage::PleGather, n);
            // The slot's last upload has left it, so the host may write it again.
            if (copy_done.ev[next_slot] != nullptr)
                ck(cudaEventSynchronize(copy_done.ev[next_slot]), "qwen4 ple rows");
            if (!ple_.gather(next_rows.data(), m2 * nhead, ple_pin_[next_slot]))
                throw std::runtime_error(
                    "qwen4exp: the PLE table read failed: " +
                    (ple_.last_error().empty() ? std::string("no reader reason was recorded") : ple_.last_error()) +
                    "; the shard holding per_layer_token_embd.weight is not readable");
        }
        ck(cudaMemcpyAsync(ple_emb_ + (size_t) next_slot * chunk_f, ple_pin_[next_slot],
                           (size_t) m2 * (size_t) ple_in_ * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 ple rows");
        if (copy_done.ev[next_slot] != nullptr)
            ck(cudaEventRecord(copy_done.ev[next_slot], cs(st_)), "qwen4 ple rows");
        slot_ready[next_slot] = true;
        rows.swap(next_rows);
        t0 = t1;
        m = m2;
        emb_slot = next_slot;
    }
    // The session file's copy: the newest rows by position, so a saved state at a window's end is the kept one.
    // The ring slots for those positions are consecutive and only wrap once, so this is at most two copies; the
    // per-row form issued one copy (or one memset) a row, six launches on every decode token.
    {
        const int64_t first = p0 + n - ple_hist_rows_;
        bool consecutive = first >= 0;
        for (int i = 0; i < ple_hist_rows_ && consecutive; ++i)
            if (R.tag[(size_t) ((first + i) % kPleRingRows)] != first + i) consecutive = false;
        if (consecutive) {
            for (int i = 0; i < ple_hist_rows_;) {
                const int slot = (int) ((first + i) % kPleRingRows);
                const int run = std::min(ple_hist_rows_ - i, kPleRingRows - slot);
                ck(cudaMemcpyAsync(ple_hist_ + (size_t) i * hce, ple_ring_ + (size_t) slot * hce,
                                   (size_t) run * hce * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
                   "ple hist span");
                i += run;
            }
        } else {
            for (int i = 0; i < ple_hist_rows_; ++i)
                ring_row(first + i, ple_hist_ + (size_t) i * hce);
        }
    }
    sh.pos = p0 + n;
    sh.tok[0] = ring_tok(p0 + n - 2);
    sh.tok[1] = ring_tok(p0 + n - 1);

    // The streaming proof the owner can read: bytes the device gave per token over this window.  The window
    // closes here, where the tokens since the last printed line are taken; every counter in the line is the
    // delta from the same snapshot, so the bytes and the cache counters describe one span.
    ple_tokens_ += (uint64_t) n;
    if (qwen4::ple_io_line_due(ple_tokens_, n)) {
        const qwen4::PleTable::Stats now = ple_.stats();
        const qwen4::PleWindow w = qwen4::ple_window_delta(now, ple_io_before_, ple_tokens_);
        std::fprintf(stderr, "%s\n", qwen4::ple_io_line(w).c_str());
        ple_io_before_ = now;
        ple_tokens_ = 0;
    }
    if (prof_here) {
        const qwen4::PleTable::Stats& s = ple_.stats();
        prof.add_ple((int64_t) (s.bytes_read - ple0.bytes_read), (int64_t) (s.page_reads - ple0.page_reads),
                     (int64_t) (s.cache_hits - ple0.cache_hits), (int64_t) (s.cache_misses - ple0.cache_misses));
        prof.add_ple_launches((int64_t) (qwen4::ple_launch_count() - ple_launch0));
    }
}

}  // namespace hyper
