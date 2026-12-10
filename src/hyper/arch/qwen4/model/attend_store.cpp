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
#include "cache/kv_host/append_ring.hpp"
#include "runtime/cli/defaults.hpp"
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

// The deferred KV append ring, one per engine instance (a split run has one an instance).  The
// bookkeeping lives in kv_host::AppendRing; this holds the card's rows, the pinned copy the host
// appends from, and the event that marks that copy done.  It is opened once and never a token:
// every buffer below is sized at the first store call and reused for the life of the engine.
struct KvAppendRing {
    kv_host::AppendRing ring;
    int layers = 0;
    int planes = 0;
    int rows = 0;
    size_t row_bytes[4] = {0, 0, 0, 0};
    size_t off[4] = {0, 0, 0, 0};   // plane p's byte offset inside one layer's buffer
    size_t layer_bytes = 0;
    std::vector<uint8_t*> dev;      // layers: the card's ring rows
    std::vector<uint8_t*> host;     // layers: pinned, where the deferred D2H lands
    std::vector<cudaEvent_t> ev;    // layers: the D2H of the rows waiting to be appended
    std::vector<uint8_t> recording; // layers: 1 while ev holds a recorded, unwaited copy
    bool said_fallback = false;     // the fallback note is once a request
    const void* owner = nullptr;
};

std::vector<KvAppendRing>& kv_append_rings() {
    static std::vector<KvAppendRing> rings;
    return rings;
}

// The ring this engine opened, or nullptr.  Allocation is the caller's (it needs the engine's
// device and pinned allocators), so this only looks.
KvAppendRing* kv_append_ring_find(const void* owner) {
    for (KvAppendRing& r : kv_append_rings())
        if (r.owner == owner) return &r;
    return nullptr;
}

// HYPER_QWEN4_RING_GUARD: the validity guard on the deferred ring's flush.  On unless an explicit
// off word, because the guard is the default path; =0 restores the unchecked append it replaced,
// byte for byte, so a bisect can tell the guard from the corruption it fixes.  Read once: a store
// call must not read the environment, and the arm cannot change under a run.  The compiled default
// is the one the CLI prints, so --defaults and this file cannot drift.
bool ring_guard_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_RING_GUARD");
        if (v == nullptr || *v == '\0') return cli::kEnvRingGuardDefault;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
    }();
    return on;
}

// HYPER_QWEN4_KV_SNAPSHOT_PACK=1 (model/qwen4_layout.hpp: kv_snapshot_pack_armed, exact word "1" only):
// saved rows carry each pooled indexer row at resident-effective density - one share (pooled_row /
// ratio) a token, the four shares of a block concatenating to the pooled row in token order - instead
// of a whole pooled row reserved a token.  The stride stays constant (that is what lets the
// conversation store's piece cutting, the wrapper's card offset and the session binding carry it
// unchanged: all three read card_row_bytes()), and a load expands the shares back into the resident
// pooled rows.  Off - the default - is today's snapshot byte for byte: every packed branch below is
// behind this one bool and the unpacked bodies are untouched.
bool kv_snapshot_pack_on() {
    static const bool on = qwen4::kv_snapshot_pack_armed(std::getenv("HYPER_QWEN4_KV_SNAPSHOT_PACK"));
    return on;
}

}  // namespace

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
// is unchanged because the rows arrive on Engine::rows_of_.
//
// The census this path answers: one decode token waited on this function's staging sync eleven times (one
// an attention layer), each wait the token's own row: 576 bytes for q4_0 (kq 256, ks 32, vq 256, vs 32:
// 2 * n_kv * head_dim / 2 plus 2 * n_kv * (head_dim / 32) * 2), 1088 for q8_0, 2048 for fp16.  The token
// stood still until the host had read bytes the card had just written.  HYPER_QWEN4_KV_ASYNC (on by default)
// leaves the rows in a bounded ring on the card, lets the attention read them there, and appends them to the
// host arena one call later, when the copy has long completed.  =0 runs the blocking append below byte for
// byte.
void Qwen4::kv_store_host(Block& B, int64_t pos, int n, int vrot) {
    const int ord = B.attn_ord;
    if (ord < 0 || ord >= kv_host_.layers())
        throw std::runtime_error("the host KV tier has no layer for this attention block");
    const int kv = n_kv_ * head_dim_;
    const bool per_row = rows_of_ != nullptr && n > 0 && n_rows_of_ == n;
    const int seq = bound();

    // Open the ring once.  A ring that cannot be opened (no VRAM, no pinned memory) prints once and
    // leaves the blocking path below untouched: a run never fails because the ring is missing.
    const auto ring_open = [&]() -> KvAppendRing* {
        if (!kv_host::AppendRing::armed()) return nullptr;
        if (KvAppendRing* have = kv_append_ring_find(this)) return have;
        try {
            const int rows = kv_host::kAppendRingRows;
            const int layers = kv_host_.layers();
            if (rows <= 0 || layers <= 0) return nullptr;
            kv_append_rings().emplace_back();
            KvAppendRing& r = kv_append_rings().back();
            r.layers = layers;
            r.planes = kv_planes_;
            r.rows = rows;
            size_t bytes = 0;
            for (int p = 0; p < kv_planes_; ++p) {
                r.row_bytes[p] = kv_plane_row_[p];
                r.off[p] = bytes;
                bytes += (size_t) rows * kv_plane_row_[p];
            }
            r.layer_bytes = bytes;
            r.ring.open(layers, rows);
            r.dev.assign((size_t) layers, nullptr);
            r.host.assign((size_t) layers, nullptr);
            r.ev.assign((size_t) layers, nullptr);
            r.recording.assign((size_t) layers, 0);
            for (int l = 0; l < layers; ++l) {
                r.dev[(size_t) l] = (uint8_t*) dmalloc(bytes, "the deferred KV ring");
                r.host[(size_t) l] = (uint8_t*) hmalloc(bytes, "pinned memory");
                ck(cudaEventCreateWithFlags(&r.ev[(size_t) l], cudaEventDisableTiming),
                   "the deferred KV ring");
            }
            r.owner = this;
            return &r;
        } catch (const std::exception& e) {
            // Stick the failure to this engine: a ring that could not be opened is not retried a token.
            // The entry stays (closed) so the next call finds it and takes the blocking append.
            if (!kv_append_rings().empty()) {
                KvAppendRing& r = kv_append_rings().back();
                r.ring.close();
                r.dev.clear();
                r.host.clear();
                r.ev.clear();
                r.recording.clear();
                r.owner = this;
            }
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr,
                             "hyper: qwen4exp: the deferred KV append is off (%s); the host tier appends on "
                             "the token's path\n", e.what());
            }
            return nullptr;
        }
    };

    // Append every row the ring still holds, from the pinned copy the card filled a call ago.  The
    // wait is on an event, never on the stream: it answers the D2H of this layer's last call, which
    // the card finished while the token in flight was computed, so it is not the token's own wait.
    const auto ring_flush = [&](KvAppendRing& R, int layer) {
        const int pend = R.ring.pending(layer);
        if (pend <= 0) return;
        if (R.recording[(size_t) layer]) {
            ck(cudaEventSynchronize(R.ev[(size_t) layer]), "the deferred KV append");
            R.recording[(size_t) layer] = 0;
        }
        kv_claims_.clear();
        kv_claims_.reserve((size_t) pend);
        const auto append_one = [&](int64_t p, int idx) {
            uint8_t* rp[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int pl = 0; pl < kv_planes_; ++pl)
                rp[pl] = R.host[(size_t) layer] + R.off[pl] + (size_t) idx * kv_plane_row_[pl];
            if (!kv_host_.append(layer, p, 1, rp[0], kv_planes_ > 1 ? rp[1] : nullptr,
                                 kv_planes_ > 2 ? rp[2] : nullptr, kv_planes_ > 3 ? rp[3] : nullptr,
                                 kv_claims_, R.ring.seq(layer)))
                throw std::runtime_error("the host KV tier refused to append a row at position " +
                                         std::to_string(p));
            for (const kv_host::Claim& c : kv_claims_) {
                if (c.block * 4 + (c.slot & 3) != p)
                    throw std::runtime_error("the host KV tier reported a slab row outside the appended row");
                for (int pl = 0; pl < kv_planes_; ++pl) {
                    const size_t rb = kv_plane_row_[pl];
                    ck(cudaMemcpyAsync(kv_slab_[pl][(size_t) layer] + (size_t) c.slot * rb, rp[pl], rb,
                                       cudaMemcpyHostToDevice, cs(st_)),
                       "host KV slab");
                }
            }
            kv_claims_.clear();
        };
        if (ring_guard_enabled()) {
            // The guard, and why.  A gear downgrade rolls the window back: rows the card wrote for
            // positions the round rejected are still pending, and appending one puts a rejected
            // position in the arena and a slab slot, which the next store's can_defer() then trips
            // over.  A pending row is appended only when it is this window's live slot (row(), the
            // ring's own position and generation check) and a kept position (before this call's
            // pos); anything else is dropped, and the re-base below moves the generation on so a
            // stale slot can never be read or appended again.
            const int64_t first = R.ring.pending_pos(layer, 0);
            for (int i = 0; i < pend; ++i) {
                const int64_t p = first + i;
                const int idx = R.ring.row(layer, R.ring.seq(layer), p);
                if (idx < 0 || p >= pos) continue;
                append_one(p, idx);
            }
            R.ring.consumed(layer, pend);
        } else {
            // HYPER_QWEN4_RING_GUARD=0: today's unchecked append, byte for byte.
            for (int i = 0; i < pend; ++i) {
                const int64_t p = R.ring.pending_pos(layer, i);
                const int r = R.ring.pending_row(layer, i);
                append_one(p, r);
                R.ring.consumed(layer, 1);
            }
        }
        R.ring.reset(layer, R.ring.produced(layer));   // an empty window: the next run starts at row 0
    };

    // The card writes the call's rows into the ring.  Nothing is read back before the attention runs: a
    // block that already holds a slab slot takes the row by a device copy now, and a block this call
    // claims is filled from the ring by kv_place_block().
    const auto ring_write = [&](KvAppendRing& R, int layer, int s, int64_t p, int rows, int vw) {
        uint8_t* base = R.dev[(size_t) layer];
        uint8_t* dd[4] = {nullptr, nullptr, nullptr, nullptr};
        for (int pl = 0; pl < kv_planes_; ++pl) dd[pl] = base + R.off[pl];
        if (opt_.kv_format == KvFmt::kQ4_0) {
            store_q4(k_, dd[0], (uint16_t*) dd[1], kv, 0, rows, st_);
            store_q4(v_, dd[2], (uint16_t*) dd[3], kv, 0, rows, st_, vw);
        } else if (opt_.kv_format == KvFmt::kQ8_0) {
            store_q8(k_, (int8_t*) dd[0], (uint16_t*) dd[1], kv, 0, rows, st_);
            store_q8(v_, (int8_t*) dd[2], (uint16_t*) dd[3], kv, 0, rows, st_, vw);
        } else {
            store_f16(k_, (uint16_t*) dd[0], kv, 0, rows, st_);
            store_f16(v_, (uint16_t*) dd[1], kv, 0, rows, st_, vw);
        }
        // The page table, never a row-slot entry, says whether the block is resident: an eviction leaves
        // row_slot stale, and writing this row into a slot another block now holds would corrupt it.  The
        // table is the sequence's own (KvTier holds one a layer a sequence, built on its quota), so its
        // row is the default sequence 0; the slab address adds this sequence's base below.
        const kv_host::PageTable& pt = kv_host_.page_table(layer, s);
        const int quota = kv_host_.slots_per_sequence();
        for (int r = 0; r < rows; ++r) {
            const int64_t rp = p + r;
            const int loc = pt.slot_of((int) (rp / 4));
            if (loc < 0) continue;
            const size_t row_addr = (size_t) (s * quota + loc) * 4 + (size_t) (rp % 4);
            for (int pl = 0; pl < kv_planes_; ++pl) {
                const size_t rb = kv_plane_row_[pl];
                ck(cudaMemcpyAsync(kv_slab_[pl][(size_t) layer] + row_addr * rb,
                                   base + R.off[pl] + (size_t) r * rb, rb, cudaMemcpyDeviceToDevice,
                                   cs(st_)),
                   "host KV slab");
            }
        }
        // The host copy the next call's append takes.  Queued, not waited: that is the wait this moves
        // off the token, and it lands on the pinned buffer the host reads a token later.
        if (R.recording[(size_t) layer]) {
            ck(cudaEventSynchronize(R.ev[(size_t) layer]), "the deferred KV append");
            R.recording[(size_t) layer] = 0;
        }
        for (int pl = 0; pl < kv_planes_; ++pl)
            ck(cudaMemcpyAsync(R.host[(size_t) layer] + R.off[pl], base + R.off[pl],
                               (size_t) rows * kv_plane_row_[pl], cudaMemcpyDeviceToHost, cs(st_)),
               "host KV staging");
        ck(cudaEventRecord(R.ev[(size_t) layer], cs(st_)), "the deferred KV append");
        R.recording[(size_t) layer] = 1;
        R.ring.publish(layer, s, p, rows);
    };

    KvAppendRing* R = ring_open();
    if (R != nullptr) {
        ring_flush(*R, ord);
        if (pos == 0) R->said_fallback = false;   // the note is once a request
        // A recorded launch is replayed for another token, and the ring's D2H and event are host work a
        // capture cannot hold; the host tier already runs its attention layers eagerly (model/qwen4.cpp,
        // "the host KV tier's resolve is host code"), so this only keeps a replay off the ring.
        if (!recording_ && !per_row && R->ring.can_defer(ord, seq, pos, n)) {
            ring_write(*R, ord, seq, pos, n, vrot);
            return;
        }
        if (!R->said_fallback) {
            R->said_fallback = true;
            R->ring.note_fallback();
            std::fprintf(stderr,
                         "hyper: qwen4exp: the deferred KV append took the blocking store (%s; %d rows in "
                         "the call, %d a layer)\n",
                         n > R->rows ? "the ring is full" : "the run is not the ring's next one", n, R->rows);
        }
    }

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
        // The rows were appended at positions of their own, so the ring's window is not the next run's.
        if (R != nullptr) R->ring.forget(ord);
        return;
    }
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
    // The arena now holds these rows: the ring's next window starts where this run ended.
    if (R != nullptr) R->ring.sync(ord, seq, pos + n);
}

// Place one block into a slab slot: the whole block of every plane, from the host arena (the authority).
// resolve() reports a slot index, so all four rows move together.  The arena is sequence-major: the claim's
// slot is absolute (base + local, kv_tier.hpp), so the sequence that owns the block is the one whose
// contiguous slab range holds that slot.  Reading it back from the slot keeps a block in the arena of the
// sequence that placed it, even when a batched head's row is not the bound sequence's; with one sequence the
// quota is every slot, so the sequence is 0, the bound id, and today's copy is unchanged.
//
// The arena copy covers the rows the host has already appended.  A row still in the deferred ring has not
// been appended, so it is copied from the ring over the arena's stale row: the block the attention reads is
// the same bytes it would have read had the append already run (HYPER_QWEN4_KV_ASYNC).
void Qwen4::kv_place_block(int ord, int block, int slot, void* stream) {
    const int quota = kv_host_.slots_per_sequence();
    if (quota <= 0 || slot < 0 || slot >= kv_host_.slots_per_layer())
        throw std::runtime_error("the host KV tier was handed a slab slot outside its pool");
    const int seq = slot / quota;
    const cudaStream_t s = stream != nullptr ? (cudaStream_t) stream : cs(st_);
    for (int p = 0; p < kv_planes_; ++p) {
        const uint8_t* src = kv_host_.arena(ord, p, seq).block_ptr(block);
        if (src == nullptr)
            throw std::runtime_error("the host KV tier has no arena block " + std::to_string(block));
        const size_t bytes = kv_plane_row_[p] * 4;
        ck(cudaMemcpyAsync(kv_slab_[p][(size_t) ord] + (size_t) slot * bytes, src, bytes, cudaMemcpyHostToDevice,
                           s),
           "host KV slab");
    }
    kv_place_ring_fixups(ord, block, slot, stream);
}

// The deferred-ring half of kv_place_block, split out for the BasinKV gather seam (K1 slice 2,
// pick A): the gather replaces only the arena copies above, and this pass then overwrites the
// rows still in the ring, on the same stream, exactly as the tail of kv_place_block always did.
// It recomputes quota/seq itself, so there is one derivation site, and it self-gates on the ring
// being absent, off, or short of this layer.
void Qwen4::kv_place_ring_fixups(int ord, int block, int slot, void* stream) {
    const int quota = kv_host_.slots_per_sequence();
    if (quota <= 0) return;
    const int seq = slot / quota;
    const KvAppendRing* R = kv_append_ring_find(this);
    if (R == nullptr || !R->ring.on() || (size_t) ord >= R->dev.size()) return;
    const cudaStream_t s = stream != nullptr ? (cudaStream_t) stream : cs(st_);
    for (int r = 0; r < 4; ++r) {
        const int64_t p = (int64_t) block * 4 + r;
        const int idx = R->ring.row(ord, seq, p);
        if (idx < 0) continue;   // appended: the arena copy above is this row
        for (int pl = 0; pl < kv_planes_; ++pl) {
            const size_t rb = kv_plane_row_[pl];
            ck(cudaMemcpyAsync(kv_slab_[pl][(size_t) ord] + (size_t) slot * 4 * rb + (size_t) r * rb,
                               R->dev[(size_t) ord] + R->off[pl] + (size_t) idx * rb, rb,
                               cudaMemcpyDeviceToDevice, s),
               "host KV slab");
        }
    }
}

// The gather seam's ring gate (K1 slice 2): if the ring is opened for this engine, its live
// window is not another sequence's -- ring.seq(ord) < 0 || ring.seq(ord) == seq. A mismatched
// live window would make row() answer -1 over stale arena rows, so the seam proves this instead
// of assuming it. No ring, or a ring that is off, leaves the gather's arena rows authoritative.
bool Qwen4::kv_gather_ring_ok(int ord, int seq) {
    const KvAppendRing* R = kv_append_ring_find(this);
    if (R == nullptr || !R->ring.on() || ord < 0 || ord >= R->ring.layers()) return true;
    return R->ring.seq(ord) < 0 || R->ring.seq(ord) == seq;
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
    int64_t packed_idx = 0;
    bool packable = true;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (qwen4::indexer_layer_saved(il, n_layer_, B.idx_pool != nullptr, B.idx_raw_bytes != 0,
                                       qwen4::mtp_qsa_enabled())) {
            ++idx_layers;
            const int ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : qwen4::kQsaRatio;
            const int64_t packed = qwen4::indexer_packed_row_bytes(idx, ratio);
            if (packed < 0)
                packable = false;
            else
                packed_idx += packed;
        }
    }
    // HYPER_QWEN4_KV_SNAPSHOT_PACK=1: the same stride with each pooled row at resident-effective
    // density (raw + pooled/ratio a layer; 6,336 + 11 * (72 + 18) = 7,326 B/tok at the shipped shape
    // against 7,920 unpacked).  A layer whose pooled row does not divide by its compress ratio has no
    // constant packed stride, so the arm is refused by name here - the one sizing every other site
    // reads - rather than silently saving unpacked under a packed stride.
    if (kv_snapshot_pack_on()) {
        if (!packable)
            throw std::runtime_error("HYPER_QWEN4_KV_SNAPSHOT_PACK=1 refused by name: a saved indexer "
                                     "layer's pooled row is not divisible by its compress ratio, so no "
                                     "constant packed stride exists");
        return (size_t) ((int64_t) kv + packed_idx);
    }
    // The indexer rows are saved beside the KV rows.  Their size is part of the row stride, so an older state
    // file whose header still carries the KV-only stride fails Conversations::read_start()'s row_bytes check
    // and is refused, never read as this layout.
    return (size_t) qwen4::indexer_state_row_bytes((int64_t) kv, idx_layers, idx);
}

// Engine::snapshot_quantum(), beside the packed row code that gives it its number.  A packed saved row carries
// one pooled share a token, so a parked blob must start and end on a boundary of the indexer's block: the arm
// is on, the quantum is kQsaRatio (4); otherwise one, and Conversations::park() is today's body byte for byte.
// This reads the same single arm bool as every packed site (kv_snapshot_pack_on), never a second getenv.
size_t Qwen4::snapshot_quantum() const { return kv_snapshot_pack_on() ? (size_t) qwen4::kQsaRatio : 1; }

uint8_t* Qwen4::save_indexer_rows(int64_t first, int64_t n, uint8_t* dst) const {
    const qwen4::IndexerRows g = qwen4::indexer_rows_bytes(qwen4::qsa_key_bytes(shape_.idx_key, qopt_.idx_fmt));
    if (n <= 0) return dst;
    if (kv_snapshot_pack_on()) {
        // Packed pooled plane: n shares a layer, one a token in token order.  Token t's share is slice
        // (t % ratio) of pooled block (t / ratio), read out of the resident pooled rows those tokens
        // touch in one copy, so resident bytes -> saved shares -> loaded rows is the identity on every
        // completed block.  A block not yet complete in the resident cache (packed_pool_block_valid
        // against pos()) writes zeros, as the unpacked save zeroes its reservation; its pooled slot is
        // not snapshot state in either layout.  Every packed save range is either a piece of a whole
        // conversation already resident to its end, or a parked blob whose ends Conversations::park() rounds to
        // snapshot-quantum boundaries (the arm's block ratio) so no block is split across blobs, so pos() is
        // that end and a block completing later in the conversation but after this piece still has its resident
        // row to slice.  Raw plane unchanged.
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            const Block& B = blocks_[(size_t) il];
            if (!qwen4::indexer_layer_saved(il, n_layer_, B.idx_pool != nullptr, B.idx_raw_bytes != 0,
                                            qwen4::mtp_qsa_enabled()))
                continue;
            const int ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : qwen4::kQsaRatio;
            const int64_t share = qwen4::indexer_packed_share(g.pooled_row, ratio);
            if (share < 0)
                throw std::runtime_error("HYPER_QWEN4_KV_SNAPSHOT_PACK=1 refused by name: a saved indexer "
                                         "layer's pooled row is not divisible by its compress ratio, so no "
                                         "constant packed stride exists");
            const size_t raw_n = (size_t) n * (size_t) g.raw_row;
            ck(cudaMemcpy(dst, B.idx_pool + (size_t) first * (size_t) g.raw_row, raw_n, cudaMemcpyDeviceToHost),
               "save indexer rows");
            std::vector<uint8_t> plane((size_t) n * (size_t) share, 0);
            const int64_t b_lo = first / ratio, b_hi = (first + n - 1) / ratio;
            std::vector<uint8_t> rows((size_t) (b_hi - b_lo + 1) * (size_t) g.pooled_row);
            ck(cudaMemcpy(rows.data(), B.idx_pool + B.idx_raw_bytes + (size_t) b_lo * (size_t) g.pooled_row,
                          rows.size(), cudaMemcpyDeviceToHost),
               "save indexer pool");
            for (int64_t i = 0; i < n; ++i) {
                const int64_t t = first + i, b = t / ratio;
                if (qwen4::packed_pool_block_valid(b, ratio, pos()))
                    std::memcpy(plane.data() + (size_t) i * (size_t) share,
                                rows.data() + (size_t) (b - b_lo) * (size_t) g.pooled_row +
                                    (size_t) (t % ratio) * (size_t) share,
                                (size_t) share);
            }
            std::memcpy(dst + raw_n, plane.data(), plane.size());
            dst += raw_n + plane.size();
        }
        return dst;
    }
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
    if (kv_snapshot_pack_on()) {
        // Packed inverse: expand the shares back into the resident pooled rows.  The resident rows the
        // requested tokens touch are read out first, so a slice a token does not carry keeps the resident
        // bytes it already has; then every share whose token lies both in the saved piece
        // [from, from + count) and in those blocks is overlaid at its slice offset.  Gathering shares for
        // tokens before `first` (still in the piece) rebuilds a completing block whole even when the
        // requested range starts mid-block, and shares for tokens in earlier pieces were overlaid by
        // those pieces' loads - every caller loads a conversation's pieces/blobs in token order
        // (cache/conversations.hpp restore/from_pinned/enter), so a completed block's four shares are
        // all resident slices of the row that was saved.  A parked blob reaches here only when its ends are
        // snapshot-quantum boundaries (Conversations::park() rounds them), so every block it carries is whole:
        // no blob can hand back shares of a pooled row that did not exist when it was written.  Raw plane unchanged.
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            Block& B = blocks_[(size_t) il];
            if (!qwen4::indexer_layer_saved(il, n_layer_, B.idx_pool != nullptr, B.idx_raw_bytes != 0,
                                            qwen4::mtp_qsa_enabled()))
                continue;
            const int ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : qwen4::kQsaRatio;
            const int64_t share = qwen4::indexer_packed_share(g.pooled_row, ratio);
            if (share < 0)
                throw std::runtime_error("HYPER_QWEN4_KV_SNAPSHOT_PACK=1 refused by name: a saved indexer "
                                         "layer's pooled row is not divisible by its compress ratio, so no "
                                         "constant packed stride exists");
            const size_t piece_bytes = (size_t) count * ((size_t) g.raw_row + (size_t) share);
            const size_t raw_n = (size_t) n * (size_t) g.raw_row;
            if (raw_n > 0)
                ck(cudaMemcpy(B.idx_pool + (size_t) first * (size_t) g.raw_row,
                              src + (size_t) (first - from) * (size_t) g.raw_row, raw_n, cudaMemcpyHostToDevice),
                   "load indexer rows");
            if (n > 0) {
                const int64_t b_lo = first / ratio, b_hi = (first + n - 1) / ratio;
                std::vector<uint8_t> rows((size_t) (b_hi - b_lo + 1) * (size_t) g.pooled_row);
                ck(cudaMemcpy(rows.data(), B.idx_pool + B.idx_raw_bytes + (size_t) b_lo * (size_t) g.pooled_row,
                              rows.size(), cudaMemcpyDeviceToHost),
                   "load indexer pool");
                const int64_t t_lo = std::max<int64_t>(from, b_lo * ratio);
                const int64_t t_hi = std::min<int64_t>(from + count, (b_hi + 1) * ratio);
                for (int64_t t = t_lo; t < t_hi; ++t) {
                    const int64_t b = t / ratio;
                    std::memcpy(rows.data() + (size_t) (b - b_lo) * (size_t) g.pooled_row +
                                    (size_t) (t % ratio) * (size_t) share,
                                src + (size_t) count * (size_t) g.raw_row + (size_t) (t - from) * (size_t) share,
                                (size_t) share);
                }
                ck(cudaMemcpy(B.idx_pool + B.idx_raw_bytes + (size_t) b_lo * (size_t) g.pooled_row, rows.data(),
                              rows.size(), cudaMemcpyHostToDevice),
                   "load indexer pool");
            }
            src += piece_bytes;
        }
        return src;
    }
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
