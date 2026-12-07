// src/hyper/arch/qwen4/model/qwen4_profile.hpp - the Qwen4 prefill profile: the stage buckets, the counters and the report.
//
// This header is host-only and includes no CUDA type, so the host test links it alone.  The event half (the
// stream scopes and the flush) lives in qwen4_profile.cpp.  The profile is off unless STRATA_QWEN4_PROFILE is
// set to a non-zero value, and it measures a prompt call only (n >= kProfileRows); a decode window is never
// touched, so the graph replay path can never see an event recorded inside a capture.
//
// One scope is one pair of events on the stream.  A scope's device time is the time the card spent inside it,
// so an idle gap between two scopes is not charged to either one.  A CPU scope is the host wall inside it, so a
// blocking copy, a stream sync or the PLE gather shows up as host time even when the card waits.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::poly::qwen4 {

// The rows a call needs for the profile to arm.  Prompts are 1024-row calls; a decode window is at most 8.
inline constexpr int kProfileRows = 32;

// Stage buckets, in the report's order.  The first seven are top-level: they do not overlap each other, so
// their sum is the card's busy time.  The indexer and sparse-attention buckets nest inside Attn.
enum class Stage : int {
    HcAttn = 0,   // the attention hyper-connection mix and its quantise
    Gdn,          // the gated delta net block
    Attn,         // the attention block, everything inside it (top level)
    AttnStore,    //   the K/V projections and the cache store
    Idx,          //   the QSA indexer, everything inside it
    IdxStore,     //     the raw key store
    IdxPool,      //     the block pool, norm and rope
    IdxQuery,     //     the query projection, norm and rope
    IdxScore,     //     the score kernel
    IdxSelect,    //     the selection and its copies
    Sparse,       //   the sparse attention kernel
    Gate,         //   the output gate and the out projection
    FfnHc,        // the FFN hyper-connection mix and its quantise
    Ple,          // block 1's per-layer embedding (host wall and device time)
    PleGather,    //   the table gather, the host's blocking read
    PleKernels,   //   the per-token projection, gate, conv and add
    ExpertGap,    // head end to tail start: routing, shared expert, staging, routed experts
    Tail,         // the FFN write-back
    Count
};

inline constexpr int kStageCount = static_cast<int>(Stage::Count);

inline int stage_index(Stage s) { return static_cast<int>(s); }

// The top-level buckets: the card's busy time and the idle gap use only these.  PleKernels is here and Ple is
// not: Ple is the host wall of block 1 (the gather included), which the card does not spend; the per-token
// kernels that it launches are the device time.
inline bool stage_top_level(Stage s) {
    switch (s) {
        case Stage::HcAttn:
        case Stage::Gdn:
        case Stage::Attn:
        case Stage::FfnHc:
        case Stage::PleKernels:
        case Stage::ExpertGap:
        case Stage::Tail:
            return true;
        default:
            return false;
    }
}

// The report name of a bucket.  One word, no spaces, so a log line is easy to read.
inline const char* stage_name(Stage s) {
    switch (s) {
        case Stage::HcAttn: return "hc_attn";
        case Stage::Gdn: return "gdn";
        case Stage::Attn: return "attn";
        case Stage::AttnStore: return "attn_store";
        case Stage::Idx: return "idx";
        case Stage::IdxStore: return "idx_store";
        case Stage::IdxPool: return "idx_pool";
        case Stage::IdxQuery: return "idx_query";
        case Stage::IdxScore: return "idx_score";
        case Stage::IdxSelect: return "idx_select";
        case Stage::Sparse: return "sparse";
        case Stage::Gate: return "gate";
        case Stage::FfnHc: return "ffn_hc";
        case Stage::Ple: return "ple";
        case Stage::PleGather: return "ple_gather";
        case Stage::PleKernels: return "ple_kernels";
        case Stage::ExpertGap: return "experts";
        case Stage::Tail: return "tail";
        case Stage::Count: break;
    }
    return "?";
}

// The env gate.  A missing or empty value is off; "0" is off; anything else is on, which matches the engine's
// other STRATA_ switches.  Kept pure so the test can pin it with no environment.
inline bool profile_gate(const char* value) {
    return value != nullptr && value[0] != '\0' && !(value[0] == '0' && value[1] == '\0');
}

struct StageTally {
    double dev_ms = 0.0;        // the card's time inside this stage's scopes
    double cpu_ms = 0.0;        // the host's wall inside this stage's CPU scopes
    std::int64_t dev_scopes = 0;
    std::int64_t cpu_scopes = 0;

    void add_dev(double ms) {
        dev_ms += ms;
        ++dev_scopes;
    }
    void add_cpu(double ms) {
        cpu_ms += ms;
        ++cpu_scopes;
    }
    void reset() { *this = StageTally{}; }
};

// One prompt call's measurements.  Every field is a number, and an unmeasured field stays zero.
struct BatchTally {
    std::int64_t rows = 0;
    std::int64_t pos = 0;
    double wall_ms = 0.0;       // host wall of the call
    double dev_span_ms = 0.0;   // first row to last row on the device timeline
    double idle_ms = 0.0;       // dev_span_ms minus the top-level stages, clamped at zero

    StageTally stages[kStageCount];

    // Experts, from the engine's own counters, for this read only.
    std::int64_t calls = 0;
    std::int64_t cached_rows = 0;
    std::int64_t staged_rows = 0;
    std::int64_t staged_bytes = 0;
    double route_wait_ms = 0.0;
    double expert_cpu_ms = 0.0;

    // The PLE table, from PleTable::stats(), for this call only.
    std::int64_t ple_bytes = 0;
    std::int64_t ple_pages = 0;
    std::int64_t ple_hits = 0;
    std::int64_t ple_misses = 0;
    std::int64_t ple_launches = 0;   // ple_norm/ple_gate/ple_conv/ple_add launches, a function of the chunks when batched

    void reset() { *this = BatchTally{}; }

    double dev_busy_ms() const {
        double busy = 0.0;
        for (int s = 0; s < kStageCount; ++s)
            if (stage_top_level(static_cast<Stage>(s))) busy += stages[s].dev_ms;
        return busy;
    }
    double tokens_per_s() const { return wall_ms > 0.0 ? 1000.0 * static_cast<double>(rows) / wall_ms : 0.0; }
    double pct_of_dev(double ms) const { return dev_span_ms > 0.0 ? 100.0 * ms / dev_span_ms : 0.0; }
    double pct_of_wall(double ms) const { return wall_ms > 0.0 ? 100.0 * ms / wall_ms : 0.0; }
};

// The report.  One summary line, then a line per bucket that measured something, then the counters.  Every
// percentage is of the device span, never of the host's wall, so a stage's share says what the card did.
inline std::string format_report(const BatchTally& b) {
    char line[512];
    std::string out;
    std::snprintf(line, sizeof line,
                  "hyper: qwen4exp: PROFILE rows=%lld pos=%lld calls=%lld wall_ms=%.1f dev_ms=%.1f idle_ms=%.1f "
                  "tps=%.1f\n",
                  static_cast<long long>(b.rows), static_cast<long long>(b.pos), static_cast<long long>(b.calls),
                  b.wall_ms, b.dev_span_ms, b.idle_ms, b.tokens_per_s());
    out += line;
    for (int s = 0; s < kStageCount; ++s) {
        const StageTally& t = b.stages[s];
        if (t.dev_scopes == 0 && t.cpu_scopes == 0) continue;
        std::snprintf(line, sizeof line,
                      "hyper: qwen4exp: PROFILE   %-10s dev=%8.1fms %5.1f%%  cpu=%8.1fms %5.1f%%  n=%lld\n",
                      stage_name(static_cast<Stage>(s)), t.dev_ms, b.pct_of_dev(t.dev_ms), t.cpu_ms,
                      b.pct_of_wall(t.cpu_ms), static_cast<long long>(t.dev_scopes + t.cpu_scopes));
        out += line;
    }
    std::snprintf(line, sizeof line,
                  "hyper: qwen4exp: PROFILE   experts    cached_rows=%lld staged_rows=%lld bytes=%lld "
                  "route_wait=%.1fms cpu_ms=%.1f\n",
                  static_cast<long long>(b.cached_rows), static_cast<long long>(b.staged_rows),
                  static_cast<long long>(b.staged_bytes), b.route_wait_ms, b.expert_cpu_ms);
    out += line;
    std::snprintf(line, sizeof line,
                  "hyper: qwen4exp: PROFILE   ple_table  bytes=%lld pages=%lld hits=%lld misses=%lld "
                  "launches=%lld\n",
                  static_cast<long long>(b.ple_bytes), static_cast<long long>(b.ple_pages),
                  static_cast<long long>(b.ple_hits), static_cast<long long>(b.ple_misses),
                  static_cast<long long>(b.ple_launches));
    out += line;
    out += "hyper: qwen4exp: PROFILE end\n";
    return out;
}

// The event half.  Declared here so qwen4.cpp can scope a call; every member is a void* or a number, so this
// header stays free of cuda_runtime.h.  get() is defined in qwen4_profile.cpp.
class Profile {
public:
    Profile();
    static Profile& get();

    bool on() const { return on_; }
    // The profile arms for a prompt call only, or for every call under STRATA_QWEN4_PROFILE=all.
    bool wants(int n) const { return on_ && (all_ || n >= kProfileRows); }

    // The per-read frame.  begin_call() runs at the first layer of a read, add_call_rows() adds each later
    // call's rows at the same layer, and end_call() runs at the read's last layer.  A prompt read is layer-major:
    // every call goes through one layer before any goes on, so a call cannot close its own frame.
    void begin_call(int64_t rows, int64_t pos, void* stream);
    void add_call_rows(int64_t rows);
    void end_call(void* stream);
    bool in_call() const { return open_; }

    // The expert gap: the end of layer_head to the start of layer_tail, which is the routing, the shared
    // expert, the staging and the routed experts together.
    void head_done(void* stream);
    void tail_begin(void* stream);

    // The counters for the whole read, handed in once at its last layer.
    void set_experts(int64_t cached_rows, int64_t staged_rows, int64_t staged_bytes, double route_wait_ms,
                     double cpu_ms);
    void add_ple(int64_t bytes, int64_t pages, int64_t hits, int64_t misses);
    void add_ple_launches(int64_t launches);

    // A device-time scope.  Off, or a decode call, it records no event and takes no pool slot.
    class Dev {
    public:
        Dev(Stage s, void* stream, int n);
        ~Dev();
        Dev(const Dev&) = delete;
        Dev& operator=(const Dev&) = delete;

    private:
        int pair_ = -1;
        void* stream_ = nullptr;
    };

    // A host-time scope.
    class Cpu {
    public:
        Cpu(Stage s, int n);
        ~Cpu();
        Cpu(const Cpu&) = delete;
        Cpu& operator=(const Cpu&) = delete;

    private:
        Stage stage_ = Stage::Count;
        std::int64_t t0_ = 0;
        bool armed_ = false;
    };

    // Test seams and the flush body.  resolve_and_report() is public so the test can drive a frame with no GPU.
    std::vector<void*> pool_;   // two events a pair: a, b
    int used_ = 0;
    int take_pair(Stage s);
    void resolve_and_report();
    const BatchTally& frame() const { return frame_; }

private:
    friend class Dev;
    friend class Cpu;
    bool on_ = false;
    bool all_ = false;
    bool open_ = false;
    void* stream_ = nullptr;
    std::int64_t wall0_ = 0;
    int span_pair_ = -1;
    int head_pair_ = -1;
    BatchTally frame_;
    std::vector<Stage> pair_stage_;   // the bucket of each pair, in pool order
    std::vector<char> pair_done_;     // 1 when both events of the pair were recorded
};

}  // namespace strata::poly::qwen4
