// src/hyper/arch/qwen4/model/attend_store.cpp - Qwen4-35B-A3B: the KV store paths.
//
// The per-format store (attn_store), the host KV tier's store and block placement, and the saved
// state rows: the KV and indexer rows a conversation keeps.  Split out of model/qwen4.cpp with every
// body verbatim (owner order 2026-12-09).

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

// The full attention block: per-head RMS norm of width 256, partial RoPE on 64, GQA 16/2, scale 1/16, and the
// sigmoid of the interleaved per-head gate on the output.  Below 2051 positions QSA selects the whole causal
// prefix, so this dense path is exact there (R-A-ARCH.md 3.4).
void Qwen4::attn_store(Block& B, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    attn_store(B, pos, n, axes, first);
}

void Qwen4::attn_store(Block& B, int64_t pos, int n, const int32_t* axes, int64_t first) {
    // A recorded launch reads the rows' place from the card (at_), so a replayed graph stores at the token it is
    // replayed for and not at the one it was recorded at.
    const long long* at = recording_ ? at_ : nullptr;
    // A batched head's rows may belong to different sequences (Engine::rows_of_): a row's KV row belongs to that
    // row's own sequence, at that row's own position, and one call must not pour every row into the sequence the
    // engine happens to have bound.  The route is taken only when the engine published exactly this call's rows;
    // a prompt chunk, an unbatched step row and a draft step publish no table (or a longer one), and the bound
    // path below then runs unchanged.  seq_buf(bound(), p) is p itself, so a one-row call with the row's sequence
    // bound lands on the same pointer at the same place as the bound path, launch for launch.
    const bool per_row = rows_of_ != nullptr && n > 0 && n_rows_of_ == n;
    lin(B.wk, xn_, kraw_, n, xq_);
    // --kv-rotate: K leaves head_norm_rope already in the orthonormal Hadamard basis (its own fused pass), so
    // the store writes it as it lies.  V is projected plain and the store's fused pass rotates it on the way
    // into the cache, once, with no pass over v_ of its own.  The stores see the same floats either way, so
    // q4_0, q8_0 and fp16 all keep their own layout.
    const int vrot = opt_.kv_rotate ? head_dim_ : 0;
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                   nullptr, axes, sections_, at, opt_.kv_rotate);
    lin(B.wv, xn_, v_, n, xq_);
    const int kv = n_kv_ * head_dim_;
    if (kv_host_.on()) {
        // The host planes are authoritative: the store packs the rows into the stage, append() writes every
        // row there into the arena of the sequence that owns it, and only rows whose block already holds a
        // slab slot are copied to the slab.  kv_store_host() reads the same rows_of_ table this call did, so
        // a batched head's rows each land in their own sequence; every other call appends its one run under
        // the bound sequence exactly as before.  A row that crosses sequences is no longer refused here.
        kv_store_host(B, pos, n, vrot);
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        if (per_row) {
            // Each row through its own sequence's cache at its own position; the source row moves with it, so the
            // same kernel sees the same bytes it would have seen as row r of the bound call.
            for (int r = 0; r < n; ++r) {
                const int s = rows_of_[r].seq;
                const float* rk = k_ + (size_t) r * (size_t) kv;
                const float* rv = v_ + (size_t) r * (size_t) kv;
                auto* kc = (int8_t*) seq_buf(s, B.k_codes);
                auto* ks = (uint16_t*) seq_buf(s, B.k_scales);
                auto* vc = (int8_t*) seq_buf(s, B.v_codes);
                auto* vs = (uint16_t*) seq_buf(s, B.v_scales);
                if (at) {
                    store_q8_at(rk, kc, ks, kv, at + 2 * (size_t) r, 1, 0, st_);
                    store_q8_at(rv, vc, vs, kv, at + 2 * (size_t) r, 1, 0, st_, vrot);
                } else {
                    store_q8(rk, kc, ks, kv, rows_of_[r].pos, 1, st_);
                    store_q8(rv, vc, vs, kv, rows_of_[r].pos, 1, st_, vrot);
                }
            }
        } else if (at) {
            store_q8_at(k_, B.k_codes, B.k_scales, kv, at, n, 0, st_);
            store_q8_at(v_, B.v_codes, B.v_scales, kv, at, n, 0, st_, vrot);
        } else {
            store_q8(k_, B.k_codes, B.k_scales, kv, pos, n, st_);
            store_q8(v_, B.v_codes, B.v_scales, kv, pos, n, st_, vrot);
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        if (per_row) {
            for (int r = 0; r < n; ++r) {
                const int s = rows_of_[r].seq;
                const float* rk = k_ + (size_t) r * (size_t) kv;
                const float* rv = v_ + (size_t) r * (size_t) kv;
                auto* kq = (uint8_t*) seq_buf(s, B.k_quants);
                auto* ks = (uint16_t*) seq_buf(s, B.k_qscales);
                auto* vq = (uint8_t*) seq_buf(s, B.v_quants);
                auto* vs = (uint16_t*) seq_buf(s, B.v_qscales);
                if (at) {
                    store_q4_at(rk, kq, ks, kv, at + 2 * (size_t) r, 1, 0, st_);
                    store_q4_at(rv, vq, vs, kv, at + 2 * (size_t) r, 1, 0, st_, vrot);
                } else {
                    store_q4(rk, kq, ks, kv, rows_of_[r].pos, 1, st_);
                    store_q4(rv, vq, vs, kv, rows_of_[r].pos, 1, st_, vrot);
                }
            }
        } else if (at) {
            store_q4_at(k_, B.k_quants, B.k_qscales, kv, at, n, 0, st_);
            store_q4_at(v_, B.v_quants, B.v_qscales, kv, at, n, 0, st_, vrot);
        } else {
            store_q4(k_, B.k_quants, B.k_qscales, kv, pos, n, st_);
            store_q4(v_, B.v_quants, B.v_qscales, kv, pos, n, st_, vrot);
        }
    } else if (per_row) {
        for (int r = 0; r < n; ++r) {
            const int s = rows_of_[r].seq;
            const float* rk = k_ + (size_t) r * (size_t) kv;
            const float* rv = v_ + (size_t) r * (size_t) kv;
            auto* kc = (uint16_t*) seq_buf(s, B.keys);
            auto* vc = (uint16_t*) seq_buf(s, B.vals);
            if (at) {
                store_f16_at(rk, kc, kv, at + 2 * (size_t) r, 1, 0, st_);
                store_f16_at(rv, vc, kv, at + 2 * (size_t) r, 1, 0, st_, vrot);
            } else {
                store_f16(rk, kc, kv, rows_of_[r].pos, 1, st_);
                store_f16(rv, vc, kv, rows_of_[r].pos, 1, st_, vrot);
            }
        }
    } else if (at) {
        store_f16_at(k_, B.keys, kv, at, n, 0, st_);
        store_f16_at(v_, B.vals, kv, at, n, 0, st_, vrot);
    } else {
        store_f16(k_, B.keys, kv, pos, n, st_);
        store_f16(v_, B.vals, kv, pos, n, st_, vrot);
    }
}

// The host KV tier's store for one attention layer.  The rows are packed into the device stage at row 0,
// copied once to the pinned host stage, appended to the authoritative host planes, and every row whose
// block already holds a slab slot is copied back up.  A resident row's copy is a cache fill, never a write:
// append never claims and never evicts.  Each append names the sequence that owns the rows it writes, so a
// batched head whose rows belong to different sequences writes each row into its own arena; the signature
// is unchanged because the rows arrive on Engine::rows_of_.  One helper so the async ring can later replace
// the synchronous staging without touching the caller.
void Qwen4::kv_store_host(Block& B, int64_t pos, int n, int vrot) {
    const int ord = B.attn_ord;
    if (ord < 0 || ord >= kv_host_.layers())
        throw std::runtime_error("the host KV tier has no layer for this attention block");
    const int kv = n_kv_ * head_dim_;
    uint8_t* db = (uint8_t*) kv_stage_;
    uint8_t* hb = (uint8_t*) kv_stage_host_;
    uint8_t* d[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* h[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t off = 0;
    for (int p = 0; p < kv_planes_; ++p) {
        d[p] = db + off;
        h[p] = hb + off;
        off += (size_t) read_rows_ * kv_plane_row_[p];
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
        store_q4(k_, d[0], (uint16_t*) d[1], kv, 0, n, st_);
        store_q4(v_, d[2], (uint16_t*) d[3], kv, 0, n, st_, vrot);
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        store_q8(k_, (int8_t*) d[0], (uint16_t*) d[1], kv, 0, n, st_);
        store_q8(v_, (int8_t*) d[2], (uint16_t*) d[3], kv, 0, n, st_, vrot);
    } else {
        store_f16(k_, (uint16_t*) d[0], kv, 0, n, st_);
        store_f16(v_, (uint16_t*) d[1], kv, 0, n, st_, vrot);
    }
    for (int p = 0; p < kv_planes_; ++p)
        ck(cudaMemcpyAsync(h[p], d[p], (size_t) n * kv_plane_row_[p], cudaMemcpyDeviceToHost, cs(st_)),
           "host KV staging");
    ck(cudaStreamSynchronize(cs(st_)), "host KV staging");
    kv_claims_.clear();
    kv_claims_.reserve((size_t) n);
    // The tier keys its host planes and row table by sequence, so every append names the sequence that owns
    // the rows it writes.  A batched head publishes exactly this call's rows (the same test attn_store() takes
    // for its per-row store), and those rows may belong to different sequences and need not be contiguous, so
    // each is appended on its own at its own position; every other call, m = 1 included, appends one
    // contiguous run under the bound sequence, which is the store this tier has always had.
    const bool per_row = rows_of_ != nullptr && n > 0 && n_rows_of_ == n;
    if (per_row) {
        for (int r = 0; r < n; ++r) {
            // The pinned stage holds the call's rows in order, so row r's plane bytes are its own source.
            uint8_t* rp[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int p = 0; p < kv_planes_; ++p) rp[p] = h[p] + (size_t) r * kv_plane_row_[p];
            const int s = rows_of_[r].seq;
            const int64_t rpos = rows_of_[r].pos;
            if (!kv_host_.append(ord, rpos, 1, rp[0], kv_planes_ > 1 ? rp[1] : nullptr,
                                 kv_planes_ > 2 ? rp[2] : nullptr, kv_planes_ > 3 ? rp[3] : nullptr,
                                 kv_claims_, s))
                throw std::runtime_error("the host KV tier refused to append a row at position " +
                                         std::to_string(rpos) + " in sequence " + std::to_string(s));
            for (const kv_host::Claim& c : kv_claims_) {
                // One appended row yields at most that row's claim; anything else would copy another row's bytes.
                if (c.block * 4 + (c.slot & 3) != rpos)
                    throw std::runtime_error("the host KV tier reported a slab row outside the appended row");
                for (int p = 0; p < kv_planes_; ++p) {
                    const size_t rb = kv_plane_row_[p];
                    ck(cudaMemcpyAsync(kv_slab_[p][(size_t) ord] + (size_t) c.slot * rb, rp[p], rb,
                                       cudaMemcpyHostToDevice, cs(st_)),
                       "host KV slab");
                }
            }
            kv_claims_.clear();
        }
        return;
    }
    const int seq = bound();
    if (!kv_host_.append(ord, pos, n, h[0], kv_planes_ > 1 ? h[1] : nullptr,
                         kv_planes_ > 2 ? h[2] : nullptr, kv_planes_ > 3 ? h[3] : nullptr, kv_claims_, seq))
        throw std::runtime_error("the host KV tier refused to append rows at position " + std::to_string(pos));
    for (const kv_host::Claim& c : kv_claims_) {
        // append() reports a slab row (slot * 4 + row in block); the stage holds the call's rows in order.
        const int i = c.block * 4 + (c.slot & 3) - (int) pos;
        if (i < 0 || i >= n)
            throw std::runtime_error("the host KV tier reported a slab row outside the appended rows");
        for (int p = 0; p < kv_planes_; ++p) {
            const size_t rb = kv_plane_row_[p];
            ck(cudaMemcpyAsync(kv_slab_[p][(size_t) ord] + (size_t) c.slot * rb, h[p] + (size_t) i * rb, rb,
                               cudaMemcpyHostToDevice, cs(st_)),
               "host KV slab");
        }
    }
}

// Place one block into a slab slot: the whole block of every plane, from the host arena (the authority).
// resolve() reports a slot index, so all four rows move together.  The arena is sequence-major: the claim's
// slot is absolute (base + local, kv_tier.hpp), so the sequence that owns the block is the one whose
// contiguous slab range holds that slot.  Reading it back from the slot keeps a block in the arena of the
// sequence that placed it, even when a batched head's row is not the bound sequence's; with one sequence the
// quota is every slot, so the sequence is 0, the bound id, and today's copy is unchanged.
void Qwen4::kv_place_block(int ord, int block, int slot) {
    const int quota = kv_host_.slots_per_sequence();
    if (quota <= 0 || slot < 0 || slot >= kv_host_.slots_per_layer())
        throw std::runtime_error("the host KV tier was handed a slab slot outside its pool");
    const int seq = slot / quota;
    for (int p = 0; p < kv_planes_; ++p) {
        const uint8_t* src = kv_host_.arena(ord, p, seq).block_ptr(block);
        if (src == nullptr)
            throw std::runtime_error("the host KV tier has no arena block " + std::to_string(block));
        const size_t bytes = kv_plane_row_[p] * 4;
        ck(cudaMemcpyAsync(kv_slab_[p][(size_t) ord] + (size_t) slot * bytes, src, bytes, cudaMemcpyHostToDevice,
                           cs(st_)),
           "host KV slab");
    }
}

size_t Qwen4::card_row_bytes() const {
    const qwen4::IndexerRows idx = qwen4::indexer_rows_bytes(qwen4::qsa_key_bytes(shape_.idx_key, qopt_.idx_fmt));
    size_t kv = 0;
    if (opt_.kv_format == KvFmt::kQ8_0)
        kv = (size_t) n_attn_ * 2 *
             ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else if (opt_.kv_format == KvFmt::kQ4_0)
        kv = (size_t) n_attn_ * 2 *
             ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else
        kv = (size_t) n_attn_ * 2 * n_kv_ * head_dim_ * sizeof(uint16_t);
    // Every used indexer pool is saved, block 40's included when its own QSA runs: a restored drafter that
    // scores another conversation's keys loses its acceptance.
    int idx_layers = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (qwen4::indexer_layer_saved(il, n_layer_, B.idx_pool != nullptr, B.idx_raw_bytes != 0,
                                       qwen4::mtp_qsa_enabled()))
            ++idx_layers;
    }
    // The indexer rows are saved beside the KV rows.  Their size is part of the row stride, so an older state
    // file whose header still carries the KV-only stride fails Conversations::read_start()'s row_bytes check
    // and is refused, never read as this layout.
    return (size_t) qwen4::indexer_state_row_bytes((int64_t) kv, idx_layers, idx);
}

uint8_t* Qwen4::save_indexer_rows(int64_t first, int64_t n, uint8_t* dst) const {
    const qwen4::IndexerRows g = qwen4::indexer_rows_bytes(qwen4::qsa_key_bytes(shape_.idx_key, qopt_.idx_fmt));
    if (n <= 0) return dst;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!qwen4::indexer_layer_saved(il, n_layer_, B.idx_pool != nullptr, B.idx_raw_bytes != 0,
                                        qwen4::mtp_qsa_enabled()))
            continue;
        const int ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : qwen4::kQsaRatio;
        const size_t raw_n = (size_t) n * (size_t) g.raw_row;
        const size_t pool_n = (size_t) n * (size_t) g.pooled_row;
        ck(cudaMemcpy(dst, B.idx_pool + (size_t) first * (size_t) g.raw_row, raw_n, cudaMemcpyDeviceToHost),
           "save indexer rows");
        // Only a block's last token fills a pooled slot.  The rest of the reservation is padding so the row
        // stride stays constant; zero it, so two saves of one conversation write the same bytes.
        std::memset(dst + raw_n, 0, pool_n);
        const qwen4::BlockSpan span = qwen4::complete_blocks(first, n, ratio);
        if (!span.empty())
            ck(cudaMemcpy(dst + raw_n, B.idx_pool + B.idx_raw_bytes + (size_t) span.b0 * (size_t) g.pooled_row,
                          (size_t) span.count * (size_t) g.pooled_row, cudaMemcpyDeviceToHost),
               "save indexer pool");
        dst += raw_n + pool_n;
    }
    return dst;
}

const uint8_t* Qwen4::load_indexer_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first,
                                        int64_t n) {
    const qwen4::IndexerRows g = qwen4::indexer_rows_bytes(qwen4::qsa_key_bytes(shape_.idx_key, qopt_.idx_fmt));
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!qwen4::indexer_layer_saved(il, n_layer_, B.idx_pool != nullptr, B.idx_raw_bytes != 0,
                                        qwen4::mtp_qsa_enabled()))
            continue;
        const int ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : qwen4::kQsaRatio;
        const size_t piece_bytes = (size_t) count * (size_t) g.row_bytes();
        const size_t raw_n = (size_t) n * (size_t) g.raw_row;
        if (raw_n > 0)
            ck(cudaMemcpy(B.idx_pool + (size_t) first * (size_t) g.raw_row,
                          src + (size_t) (first - from) * (size_t) g.raw_row, raw_n, cudaMemcpyHostToDevice),
               "load indexer rows");
        const qwen4::BlockSpan pspan = qwen4::complete_blocks(from, count, ratio);
        const qwen4::BlockSpan span = qwen4::complete_blocks(first, n, ratio);
        if (!span.empty()) {
            if (span.b0 < pspan.b0)
                throw std::logic_error("load indexer: a requested block is outside the saved piece");
            const size_t src_off = (size_t) count * (size_t) g.raw_row +
                                   (size_t) (span.b0 - pspan.b0) * (size_t) g.pooled_row;
            ck(cudaMemcpy(B.idx_pool + B.idx_raw_bytes + (size_t) span.b0 * (size_t) g.pooled_row, src + src_off,
                          (size_t) span.count * (size_t) g.pooled_row, cudaMemcpyHostToDevice),
               "load indexer pool");
        }
        src += piece_bytes;
    }
    return src;
}

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (kv_host_.on())
        throw std::runtime_error("HYPER_KV_HOST (the host KV tier) addresses the KV by block, not by "
                                 "position; saving KV rows by position is refused under the arm");
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
        const size_t n_c = (size_t) n * crow, n_s = (size_t) n * srow;
        for (const Block& B : blocks_) {
            if (!B.k_codes || n == 0) continue;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
        }
        save_indexer_rows(first, n, dst);
        return;
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t qrow = (size_t) n_kv_ * head_dim_ / 2,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_q = (size_t) first * qrow, at_s = (size_t) first * srow;
        const size_t n_q = (size_t) n * qrow, n_s = (size_t) n * srow;
        for (const Block& B : blocks_) {
            if (!B.k_quants || n == 0) continue;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_quants + at_q, n_q, cudaMemcpyDeviceToHost), "save rows");
            dst += n_q;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_qscales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_quants + at_q, n_q, cudaMemcpyDeviceToHost), "save rows");
            dst += n_q;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_qscales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
        }
        save_indexer_rows(first, n, dst);
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), at = (size_t) first * row,
                 bytes = (size_t) n * row;
    for (const Block& B : blocks_) {
        if (!B.keys || bytes == 0) continue;
        for (const uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy(dst, (const uint8_t*) cache + at, bytes, cudaMemcpyDeviceToHost), "save rows");
            dst += bytes;
        }
    }
    save_indexer_rows(first, n, dst);
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (kv_host_.on())
        throw std::runtime_error("HYPER_KV_HOST (the host KV tier) addresses the KV by block, not by "
                                 "position; loading KV rows by position is refused under the arm");
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
        const size_t n_c = (size_t) n * crow, n_s = (size_t) n * srow;
        const size_t sk_c = (size_t) (first - from) * crow, sk_s = (size_t) (first - from) * srow;
        const size_t all_c = (size_t) count * crow, all_s = (size_t) count * srow;
        for (const Block& B : blocks_) {
            if (!B.k_codes || n == 0) continue;
            ck(cudaMemcpy((uint8_t*) B.k_codes + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice), "load rows");
            src += all_c;
            ck(cudaMemcpy((uint8_t*) B.k_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
            ck(cudaMemcpy((uint8_t*) B.v_codes + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice), "load rows");
            src += all_c;
            ck(cudaMemcpy((uint8_t*) B.v_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
        }
        load_indexer_rows(src, from, count, first, n);
        return;
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t qrow = (size_t) n_kv_ * head_dim_ / 2,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_q = (size_t) first * qrow, at_s = (size_t) first * srow;
        const size_t n_q = (size_t) n * qrow, n_s = (size_t) n * srow;
        const size_t sk_q = (size_t) (first - from) * qrow, sk_s = (size_t) (first - from) * srow;
        const size_t all_q = (size_t) count * qrow, all_s = (size_t) count * srow;
        for (const Block& B : blocks_) {
            if (!B.k_quants || n == 0) continue;
            ck(cudaMemcpy((uint8_t*) B.k_quants + at_q, src + sk_q, n_q, cudaMemcpyHostToDevice), "load rows");
            src += all_q;
            ck(cudaMemcpy((uint8_t*) B.k_qscales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
            ck(cudaMemcpy((uint8_t*) B.v_quants + at_q, src + sk_q, n_q, cudaMemcpyHostToDevice), "load rows");
            src += all_q;
            ck(cudaMemcpy((uint8_t*) B.v_qscales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
        }
        load_indexer_rows(src, from, count, first, n);
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), at = (size_t) first * row,
                 bytes = (size_t) n * row;
    const size_t skip = (size_t) (first - from) * row, all = (size_t) count * row;
    for (const Block& B : blocks_) {
        if (!B.keys || bytes == 0) continue;
        for (uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy((uint8_t*) cache + at, src + skip, bytes, cudaMemcpyHostToDevice), "load rows");
            src += all;
        }
    }
    load_indexer_rows(src, from, count, first, n);
}

}  // namespace hyper
