// kernels/prefill/prefill_stats.hpp - the prompt (prefill) path's three off-by-default arms and the pure
// arithmetic they share: the variance line, the sync batching and the device-side router picks.
//
// HYPER_QWEN4_PREFILL_STATS=1: once a read, one line with the calls, the groups, the free VRAM seen at the
// start of each group, the bytes lent, the phase swap taken or skipped, and the host waits counted on the
// prompt path.  Off (the default) reads one bool a read and allocates nothing on the card or the host beyond
// this header's < 1 KiB thread-local accumulator, which is touched only when the arm is on.
//
// HYPER_QWEN4_PREFILL_SYNC_BATCH=1: two prompt-loop changes ride this arm.  In the grouped read the end of
// each group records one event on the compute stream and stage_restore() waits that one event (the last
// group's) instead of the final stream sync plus the two restore stream syncs that freed the slices and the
// arena; the staging stream's own drain stays, because a copy queued for a layer that never ran may still be
// landing in a slice that is about to be freed.  And every free-VRAM sizing decision of the grouped setup
// (the staging slices, the group width, the arena lend) reads the one snapshot taken after widen_stage(),
// less the slice bytes allocated since, instead of three live reads that can disagree inside one read.
//
// HYPER_QWEN4_PREFILL_DEVICE_ROUTE=1: in moe_router(), a prompt-sized call (above the doorbell block's
// 16 rows) routes on the card (route_card into d_ids_/d_wts_, the picks the prompt batch path in
// rows.cpp already consumes as device ids) and copies back only the picks and weights - 64 KiB at 1,024
// rows against the 9,437,184 bytes of scores plus input - and moe() reads them where it read the fused
// router's picks.  The input rows still come back whenever a CPU expert may need them (any expert without
// a VRAM slot), because moe()'s CPU experts read h_x_; with every expert resident they do not, and the
// copy is skipped.  On the grouped prompt path itself the weights never leave the card at all
// (rows.cpp's tab_card arm); what still depends on a host copy there is the 32 KiB of ids a layer, which
// the expert counters, the partner hint and the staging plan are built from, and the input rows in the
// CPU-share branch, which the CPU experts it spawns read.
//
// Lane and OS: this header is host arithmetic only, no CUDA, so it runs on every supported lane and OS.
// The fallback for every arm is the sequence it replaces, byte for byte, when the arm is off or a gate
// (shape, buffers, cache bias, a recording) refuses.  VRAM cost: zero.  Host cost: the accumulator above
// and, for the device-route arm, two pinned buffers grown once to rows * top-k * (id + weight) bytes
// (64 KiB at the shipped 1,024-row prompt batch), in RAM the expert cache already budgets from.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hyper::qwen4 {

// ---- the three arms: on only for the word "1", off for unset, empty, "0" and every other word ----------
inline bool prefill_stats_armed(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool prefill_sync_batch_armed(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool prefill_device_route_armed(const char* v) noexcept {
    // ON by default (2026-12-10 speed pass): a prompt-sized call routes on the card and copies back
    // only picks/weights (64 KiB at 1024 rows vs 9.4 MB of scores+input). Only "0" disarms it, keeping
    // the fused-router/host picks byte for byte. PREFFILL_STATS stays =1-only (diagnostic).
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// Read once at first use, so no call or group loop ever calls getenv again.
inline bool prefill_stats_on() noexcept {
    static const bool on = prefill_stats_armed(std::getenv("HYPER_QWEN4_PREFILL_STATS"));
    return on;
}
inline bool prefill_sync_batch_on() noexcept {
    static const bool on = prefill_sync_batch_armed(std::getenv("HYPER_QWEN4_PREFILL_SYNC_BATCH"));
    return on;
}
inline bool prefill_device_route_on() noexcept {
    static const bool on = prefill_device_route_armed(std::getenv("HYPER_QWEN4_PREFILL_DEVICE_ROUTE"));
    return on;
}

// ---- router bytes: what a layer's routing costs the host link, three ways -------------------------------
inline int64_t prefill_router_scores_bytes(int rows, int n_expert) noexcept {
    return rows > 0 && n_expert > 0 ? (int64_t) rows * (int64_t) n_expert * (int64_t) sizeof(float) : 0;
}
inline int64_t prefill_router_input_bytes(int rows, int n_embd) noexcept {
    return rows > 0 && n_embd > 0 ? (int64_t) rows * (int64_t) n_embd * (int64_t) sizeof(float) : 0;
}
inline int64_t prefill_device_ids_bytes(int rows, int used) noexcept {
    return rows > 0 && used > 0 ? (int64_t) rows * (int64_t) used * (int64_t) sizeof(float) : 0;
}

// Whether a prompt call keeps its picks on the card: the arm on, a card route exists for the layer, the
// call is prompt-sized (above the doorbell block's 16 rows), and no CPU-share expert needs the rows on
// the host.  The same shape as rows.cpp's tab_card gate (n > 16 and not spare), stated once here.
inline bool prefill_device_ids_kept(bool arm_on, int rows, bool cpu_spare, bool has_route_card) noexcept {
    return arm_on && has_route_card && rows > 16 && !cpu_spare;
}

// ---- host waits on the grouped prompt path, success path, one card, slices and arena present ------------
// Counted here: the grouped entry drain, the final join and the restore drains in prompt.cpp.  Not
// counted: the phase-swap shrink sync in begin_prefill_phase() (taken only when the swap is taken; the
// live counter in PrefillStats includes it when it happens) and any mark, cancel or error sync, which the
// caller adds itself.  The batched arm replaces the final stream sync and the two restore stream syncs
// with one wait on the last chunk's event; the staging stream's drain is a different stream and stays.
inline int64_t prefill_grouped_stream_syncs(int calls, int groups, int marks, bool batched) noexcept {
    if (calls <= 0 || groups <= 0) return 0;
    const int64_t entry = 1;
    const int64_t tail = batched ? 1 : 4;   // batched: the staging drain.  Legacy: final + staging + 2 restore.
    return entry + tail + (marks > 0 ? (int64_t) marks : 0);
}

// Event waits on the same path: one await_h_r() a call (the single h_r_ host buffer's copy must land
// before the next call fills it; that hazard is real and stays an event wait, never a stream join), plus,
// batched, the one chunk-event wait in stage_restore().
inline int64_t prefill_grouped_event_waits(int calls, bool batched) noexcept {
    if (calls <= 0) return 0;
    return (int64_t) calls + (batched ? 1 : 0);
}

// ---- the free-VRAM snapshot: one read a read, less what this read itself allocated since -----------------
inline size_t prefill_free_after(size_t free_snapshot_bytes, size_t spent_bytes) noexcept {
    return free_snapshot_bytes > spent_bytes ? free_snapshot_bytes - spent_bytes : 0;
}
inline size_t prefill_arena_have(size_t free_snapshot_bytes, size_t spent_bytes, size_t keep_bytes) noexcept {
    const size_t free_now = prefill_free_after(free_snapshot_bytes, spent_bytes);
    return free_now > keep_bytes ? free_now - keep_bytes : 0;
}

// ---- the variance accumulator: one a read, on the reading thread -----------------------------------------
struct PrefillStats {
    int calls = 0;
    int groups = 0;                 // groups seen (note_group_free calls), past the tracked cap too
    int64_t tokens = 0;
    double ms = 0.0;
    double ms_per_token = 0.0;
    size_t lent_bytes = 0;
    int swap_taken = 0;
    int swap_skipped = 0;
    int64_t stream_syncs = 0;       // cudaStreamSynchronize sites prompt.cpp counts, when the arm is on
    int64_t event_waits = 0;        // cudaEventSynchronize sites prompt.cpp counts, when the arm is on
    static constexpr int kMaxFreeTracked = 32;
    size_t free_mib[kMaxFreeTracked] = {};   // free VRAM at each group's start, MiB, first 32 groups
    int free_seen = 0;

    void begin(int calls_, int64_t tokens_) {
        *this = PrefillStats{};
        calls = calls_;
        tokens = tokens_;
    }
    void note_group_free(size_t free_bytes) {
        if (free_seen < kMaxFreeTracked) free_mib[free_seen++] = free_bytes >> 20;
        ++groups;
    }
    void note_lent(size_t bytes) { lent_bytes += bytes; }
    void note_swap(bool taken) {
        if (taken) ++swap_taken;
        else ++swap_skipped;
    }
    void finish(double ms_) {
        ms = ms_;
        ms_per_token = tokens > 0 ? ms_ / (double) tokens : 0.0;
    }
};

inline PrefillStats& prefill_stats_tls() {
    thread_local PrefillStats s;
    return s;
}
inline bool& prefill_stats_tls_on() {
    thread_local bool on = false;
    return on;
}
inline void prefill_note_stream_sync() {
    if (prefill_stats_tls_on()) ++prefill_stats_tls().stream_syncs;
}
inline void prefill_note_event_wait() {
    if (prefill_stats_tls_on()) ++prefill_stats_tls().event_waits;
}

// The one line a read prints.  Pure: the same accumulator formats the same bytes twice.
inline void prefill_stats_format(const PrefillStats& s, char* buf, std::size_t cap) {
    if (buf == nullptr || cap == 0) return;
    char free_list[512] = "";
    std::size_t off = 0;
    for (int i = 0; i < s.free_seen && off + 24 < sizeof free_list; ++i) {
        const int n = std::snprintf(free_list + off, sizeof free_list - off, "%s%zu", i ? " " : "",
                                    s.free_mib[i]);
        if (n <= 0) break;
        off += (std::size_t) n;
    }
    std::snprintf(buf, cap,
                  "hyper: qwen4 prefill stats: calls %d, groups %d, free MiB at group start [%s], tokens %lld, "
                  "%.1f ms, %.3f ms a token, lent %zu MiB, swap taken %d skipped %d, stream syncs %lld, "
                  "event waits %lld",
                  s.calls, s.groups, free_list, (long long) s.tokens, s.ms, s.ms_per_token,
                  s.lent_bytes >> 20, s.swap_taken, s.swap_skipped, (long long) s.stream_syncs,
                  (long long) s.event_waits);
}

}  // namespace hyper::qwen4
