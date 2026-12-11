// src/hyper/arch/qwen4/runtime/cli/serve.cpp - the serve loop and its wiring.
//
// The line protocol serve/server.py speaks, the batch slots, the session files (SAVE, RESTORE, PIN)
// and the stdin thread that sees a STOP while a request runs.  main() calls serve() once; everything
// in this file runs behind that call.  The session itself (Session, the sampler, the lookup gate) is
// session.hpp and session.cpp.
#include "runtime/cli/session.hpp"
#include "runtime/cli/cli.hpp"
#include "runtime/cli/defaults.hpp"
#include "cache/cache_policy.hpp"
#include "cache/conversations.hpp"
#include "runtime/cpu_pin_list.hpp"
#include "runtime/dev_log.hpp"
#include "runtime/dev_env.hpp"
#include "runtime/dev_steps.hpp"
#include "runtime/engine.hpp"
#include "runtime/net_load/report.hpp"
#include "drafter/guesses.hpp"
#include "model/qwen4_meta.hpp"
#include "ple/qwen4_ple.hpp"
#include "runtime/subsystem_log.hpp"
#include "vision/vision.hpp"
#include "vision/vision_registry.hpp"
#include "hyper/host/conversation_file.hpp"
#include "hyper/host/conversation_memory.hpp"
#include "platform/device.hpp"
#include "platform/gpu_lane.hpp"
#include "runtime/batch_finish.hpp"
#include "runtime/tail_policy.hpp"
#include "runtime/logit_guard.hpp"
#include "spec/draft_policy.hpp"
#include "spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

// The per-token emit (2026-12-10 fused-lane trace): one hand-formatted line, one fd write.  The old
// printf+fflush paid CRT FILE locking and formatting per token before the same syscall; at a 200 t/s
// target (5 ms a token) every host-side brick on the token path is measured against that budget.
// Every other stdout writer in this file fflushes after its line, so bypassing the FILE buffer here
// cannot reorder output.
inline void emit_token_line(int32_t id) {
    char buf[24];
    char* p = buf;
    *p++ = 'T';
    *p++ = ' ';
    char digits[12];
    int nd = 0;
    if (id < 0) { *p++ = '-'; id = -id; }
    uint32_t v = (uint32_t) id;
    if (v == 0) digits[nd++] = '0';
    while (v > 0) { digits[nd++] = char('0' + v % 10); v /= 10; }
    while (nd > 0) *p++ = digits[--nd];
    *p++ = '\n';
#if defined(_WIN32)
    _write(1, buf, (unsigned) (p - buf));
#else
    ssize_t wr = write(1, buf, (size_t) (p - buf));
    (void) wr;
#endif
}

// Batch-slot token line, same law as emit_token_line: one hand-formatted fd write per slot token, no
// CRT FILE lock/format per token. BDONE lines stay printf (a slot ends once; the step's fflush flushes
// them, and a BT fd write can never land after its own BDONE because both are issued in program order
// and the BDONE printf is issued after the BT write returns).
inline void emit_bt_line(size_t slot, int32_t id) {
    char buf[40];
    char* p = buf;
    auto put_u64 = [&](uint64_t v) {
        char digits[20];
        int nd = 0;
        if (v == 0) digits[nd++] = '0';
        while (v > 0) { digits[nd++] = char('0' + v % 10); v /= 10; }
        while (nd > 0) *p++ = digits[--nd];
    };
    *p++ = 'B'; *p++ = 'T'; *p++ = ' ';
    put_u64((uint64_t) slot);
    *p++ = ' ';
    if (id < 0) { *p++ = '-'; put_u64((uint64_t) -(int64_t) id); }
    else put_u64((uint64_t) id);
    *p++ = '\n';
#if defined(_WIN32)
    _write(1, buf, (unsigned) (p - buf));
#else
    ssize_t wr = write(1, buf, (size_t) (p - buf));
    (void) wr;
#endif
}

bool parse_ids(const char* s, std::vector<int32_t>& out) {
    out.clear();
    while (*s == ' ') ++s;
    while (*s != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v < 0 || v > INT32_MAX) return false;
        out.push_back((int32_t) v);
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') ++s;
        else if (*s != '\0') return false;
    }
    return !out.empty();
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// Reads a request's pictures and finds their places: each takes the next run of `pad` in ids, a token a row.
// Those ids then become numbers below zero made from the picture, so that the conversation cache tells a picture
// from another one of the same size.  Returns what is wrong, or nothing.
std::string take_pictures(const std::string& path, int32_t pad, int n_embd, std::vector<int32_t>& ids, Pictures& out) {
    struct Record {
        int n, nx;
        size_t off;
    };
    std::vector<Record> records;
    out = Pictures{};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string err;
    for (;;) {
        int32_t hdr[5];   // 'SVE1', rows, rows of a line, lines, a row's floats
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > 1 << 20 || hdr[2] < 1 || hdr[3] < 1 ||
            (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd) {
            err = "bad embeddings file (expected hyper-vision records of width " + std::to_string(n_embd) + ")";
            break;
        }
        constexpr int64_t kMaxPictureValues = int64_t(64) << 20;   // 67,108,864 values (256 MiB of float) a record
        if ((int64_t) hdr[1] * (int64_t) n_embd > kMaxPictureValues) {
            err = "bad embeddings file (record " + std::to_string(records.size() + 1) + " has " +
                  std::to_string((long long) hdr[1]) + " rows x " + std::to_string(n_embd) + " values, over the " +
                  std::to_string((long long) kMaxPictureValues) + "-value cap)";
            break;
        }
        const size_t off = out.rows.size(), count = (size_t) hdr[1] * (size_t) n_embd;
        out.rows.resize(off + count);
        if (std::fread(out.rows.data() + off, sizeof(float), count, f) != count) {
            err = "short embeddings file";
            break;
        }
        records.push_back({hdr[1], hdr[2], off});
    }
    std::fclose(f);
    if (!err.empty()) return err;

    size_t i = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        const Record& r = records[k];
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < r.n; ++j)
            if (i + (size_t) j >= ids.size() || ids[i + (size_t) j] != pad)
                return "picture " + std::to_string(k + 1) + " has " + std::to_string(r.n) +
                       " rows and the prompt fewer places for it";
        const float* rows = out.rows.data() + r.off;
        const int32_t grid[2] = {r.n, r.nx};
        const uint64_t h = fnv1a(rows, (size_t) r.n * (size_t) n_embd * sizeof(float), fnv1a(grid, sizeof grid));
        for (int j = 0; j < r.n; ++j)
            ids[i + (size_t) j] = -1 - (int32_t) ((h + (uint64_t) j * 0x9E3779B97F4A7C15ull) >> 33);
        out.at.push_back({(int64_t) i, r.n, r.nx, rows});
        i += (size_t) r.n;
    }
    if (std::find(ids.begin() + (std::ptrdiff_t) i, ids.end(), pad) != ids.end())
        return "the prompt has more pictures than the embeddings file";
    if (!ids.empty() && ids.back() < 0) return "a prompt cannot end in a picture";
    return {};
}

// stdin on its own thread, so a STOP is seen while a request runs
class Lines {
public:
    Lines() : th_([this] { read(); }) { th_.detach(); }

    std::string pop() {
        std::unique_lock<std::mutex> l(m_);
        while (q_.empty()) {
            if (g_stop_requested.load(std::memory_order_relaxed)) return "QUIT";   // leave as a QUIT line does
            cv_.wait_for(l, std::chrono::milliseconds(100));                      // wakes to see a stop request
        }
        std::string s = std::move(q_.front());
        q_.pop_front();
        return s;
    }
    /// The next line when there is one.
    bool try_pop(std::string& s) {
        std::lock_guard<std::mutex> l(m_);
        if (q_.empty()) return false;
        s = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    /// The lines waiting that start with `head`, out of the queue, the others left in their order.
    std::vector<std::string> take(const char* head) {
        std::lock_guard<std::mutex> l(m_);
        std::vector<std::string> out;
        for (auto it = q_.begin(); it != q_.end();) {
            if (it->rfind(head, 0) == 0) {
                out.push_back(std::move(*it));
                it = q_.erase(it);
            } else {
                ++it;
            }
        }
        return out;
    }

    std::atomic<bool> stop{false};

private:
    void read() {
        std::string l;
        while (std::getline(std::cin, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") stop.store(true);
            else push(l);
        }
        push("QUIT");
    }
    void push(std::string s) {
        { std::lock_guard<std::mutex> l(m_); q_.push_back(std::move(s)); }
        cv_.notify_one();
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::thread th_;
};

// GEN <max_new> [key=value ...] <id,id,...>, or GENI with the file of the prompt's pictures ahead of the ids and
// the key image_pad, the token whose runs in the ids are the pictures' places.  turn_at is the place in the ids
// where the prompt's last turn begins (the server knows the template's turn tokens): a checkpoint goes there.
bool parse_gen(const std::string& line, long long& max_new, Sampling& s, int32_t& pad, int64_t& turn_at,
               std::string& pictures, std::vector<int32_t>& ids) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    char* p = nullptr;
    max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &p, 10);
    if (max_new < 1) return false;
    pad = -1;
    turn_at = -1;
    for (;;) {   // key=value tokens, then the file and the ids
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        const std::string tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            p = const_cast<char*>(start);
            break;
        }
        const std::string key = tok.substr(0, eq);
        const char* v = tok.c_str() + eq + 1;
        if (key == "temperature") s.temperature = std::strtof(v, nullptr);
        else if (key == "top_p") s.top_p = std::strtof(v, nullptr);
        else if (key == "top_k") s.top_k = std::atoi(v);
        else if (key == "min_p") s.min_p = std::strtof(v, nullptr);
        else if (key == "penalty_last_n") s.penalty_last_n = std::atoi(v);
        else if (key == "penalty_repeat") s.penalty_repeat = std::strtof(v, nullptr);
        else if (key == "penalty_freq") s.penalty_freq = std::strtof(v, nullptr);
        else if (key == "penalty_present") s.penalty_present = std::strtof(v, nullptr);
        else if (key == "seed") s.seed = std::strtoull(v, nullptr, 10);
        else if (key == "image_pad") pad = (int32_t) std::atoi(v);
        else if (key == "turn_at") turn_at = std::strtoll(v, nullptr, 10);
        // keys this engine does not read are skipped
    }
    pictures.clear();
    if (geni) {
        const char* end = std::strchr(p, ' ');
        if (!end || end == p || pad < 0) return false;
        pictures.assign(p, (size_t) (end - p));
        p = const_cast<char*>(end);
    }
    return parse_ids(p, ids);
}

// R1 (TODO.md research port queue): the upstream multi-segment single-launch --batch windows
// (qwen4-upstream/poly13-census.md:188-210).  Every active slot's window
// would go through a stage in ONE launch, each slot its own segment (its sequence, position, KV and
// indexer cache), instead of one launch a row.  Upstream measured 5060 8 GB --batch 4 93.7 -> 100.4 t/s
// at 6.34 GiB and 4090 --batch 16 585 -> 826 t/s; those are upstream's numbers, not this engine's.
//
// Where the seam is, and why slice 1 does not take it.  A step's rows are already gathered here (seqs,
// feed, which), but the per-segment launches are inside the engine: one layer_head a row
// (runtime/engine/graphs.cpp:893), and inside it the indexer store a row (model/attend.cpp:718), the
// selection a row (model/attend.cpp:656) and the sparse read a row (model/attend.cpp:662).  Fusing them
// needs a segment-aware kernel pair this tree does not carry, and a capture of that path is refused
// today because the host KV tier's batched head drains the stream inside attn() (model/attend.cpp:380,
// and the doorbell give-up at :369) - the reason attention layers already run eager with the tier on
// (model/qwen4.cpp:609-616).  So the arm is read, its plan is named, and today's calls run unchanged.
//
// Next step, in the order the blocker demands it:
//   1. one segment-aware kernel pair: the indexer store/pool/select and the sparse KV read take a per-row
//      (sequence base pointer, position) descriptor array and cover the window in one launch, bit for
//      bit the per-row loop they replace (attend.cpp:627-664, :718-722);
//   2. that head's selection reaches the host without a stream drain, through the SelDoorbell poll
//      already in attend.cpp:347-372, so the head may be captured (qwen4.cpp:609-616's refusal lifts
//      for that one shape);
//   3. graphs.cpp step() captures one graph per (layer, rows, the active segment list) in place of a
//      row's head (:893-911) and launches it once a layer.
// Only then may multi_seg_plan() report fused = true.
struct MultiSegPlan {
    bool fused = false;        // one capture/launch over the step's segments: not taken in slice 1
    int segments = 0;          // active slots this step, one segment each
    const char* seam = "";     // where today's per-segment launches are
    const char* blocker = "";  // the first reason the one launch is not taken, file:line
};

MultiSegPlan multi_seg_plan(int segments) {
    MultiSegPlan p;
    p.segments = segments;
    p.seam = "one layer_head a row (runtime/engine/graphs.cpp:893), and inside it a row a launch for the "
             "indexer store (model/attend.cpp:718), the selection (model/attend.cpp:656) and the sparse "
             "read (model/attend.cpp:662)";
    if (segments < 2) {
        p.blocker = "one active slot is one segment: there is no second segment to fuse, so the step stays "
                    "the single row it is";
        return p;
    }
    p.blocker = "no segment-aware sparse indexer/attention kernel in this tree (upstream: "
                "attn_chunk_v2_seg, verify_attn_seg, qsa_merge_seg), and the path cannot be captured: the "
                "host KV tier's batched head drains the stream inside attn() (model/attend.cpp:380, "
                "doorbell give-up :369), illegal inside cudaStreamBeginCapture - attention layers already "
                "run eager for it (model/qwen4.cpp:609-616)";
    return p;
}

// HYPER_QWEN4_MULTI_SEG_BATCH: the one compiled default (off) is runtime/cli/defaults.hpp's
// kEnvMultiSegBatchDefault; unset is that default, and 0/off/no disarm.  Read once: a step asks it, and
// the environment does not change under a run.
bool multi_seg_batch_armed() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_MULTI_SEG_BATCH");
        if (!v || !*v) return hyper::cli::kEnvMultiSegBatchDefault;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
    }();
    return on;
}

// A batch slot (--batch): a request that goes on in a sequence of its own, slot b in sequence b + 1, written with
// the others a token each at a time (Engine::step()).  Its prompt is read in sequence 0, which the conversation
// cache knows, and copied over.
struct Slot {
    bool active = false, stop = false;
    int32_t next = 0;               // picked and not fed yet
    long long produced = 0, max_new = 0;
    Sampling s;
    std::mt19937_64 rng{std::random_device{}()};
    std::vector<int32_t> held;      // what its sequence has read: the prompt and the tokens fed since
    Clock::time_point t0;
};

}  // namespace

int serve(Session& ss, VisionEncoder* vision, const hyper::DevEnvInputs& env_in) {
    Engine& engine = ss.engine;
    // The fair turn: a primary answer gives the batch slots one step a token, so a long generation cannot hold
    // the engine until it ends.  It is on by default exactly when there is a second sequence to serve, because
    // that is the only case it can do anything; HYPER_QWEN4_FAIR_TURN=0 is the control arm and =1 forces it on
    // for a one-sequence diagnosis.  Read once, after the sequences exist, so the single-sequence path pays one
    // bool it already paid.
    const bool fair_turn = [&engine] {
        const char* v = std::getenv("HYPER_QWEN4_FAIR_TURN");
        if (v != nullptr) return v[0] == '1' && v[1] == '\0';
        return engine.sequences() > 1;
    }();
    // R1 (research port queue): HYPER_QWEN4_MULTI_SEG_BATCH=1 asks for one capture/launch over every
    // active batch slot's window.  Slice 1 carries the arm and its dispatch: armed, the step names the
    // blocker once and then runs today's engine calls byte for byte (multi_seg_plan(), above).  Read once,
    // off by default, so a run that never names it pays the one bool it already paid.
    const bool multi_seg = multi_seg_batch_armed();
    // N4 batched-step feed: the arm is the engine's cached bool, asked once here.  Draft probabilities from
    // the subset head are inflated (design spec-cost-plumbing-design.md section 4), so they are fed only when
    // HYPER_QWEN4_HEAD_SUBSET is off; the round cost is fed regardless of the subset arm.
    const bool spec_cost = engine.spec_cost();
    const bool subset_off = !hyper::qwen4::head_subset_enabled();
    ss.dev_log = hyper::dev_log_enabled();
    hyper::DevRun dev_run;
    std::vector<Slot> slots((size_t) engine.sequences() - 1);
    if (!ss.pinned.empty()) {
        // A file that cannot be used is named and the engine starts without it: the first request that brings the
        // prompt reads it then.
        bool io = false;
        if (const std::string why = pin_session(ss, ss.pinned, io); !why.empty())
            std::fprintf(stderr, "hyper: --pinned-session %s: %s; the engine starts without it\n",
                         ss.pinned.c_str(), why.c_str());
    }
    engine.trim();
    // Said once, on or off, so a run's log shows which it was.
    std::fprintf(stderr, "hyper: conversation cache: a checkpoint at the end of each answer is %s "
                         "(HYPER_CACHE_AFTER_ANSWER=0 turns it off)\n",
                 ss.flags.after_answer ? "on" : "off");
    std::printf("INFO context=%d expert_slots=%d expert_cache_mib=%lld pool_workers=%d conversation_cache_mib=%lld "
                "conversation_cache_slots=%d conversation_cache_min_free_mib=%lld vram_free_mib=%lld vram_elastic=1 "
                "batch_slots=%d sessions=1 pinned_tokens=%lld engine=" HYPER_VERSION " arch=%s\n",
                engine.max_context(), engine.cached_experts(), (long long) (engine.cached_gib() * 1024.0),
                engine.threads(), (long long) ss.flags.o.park_mib, ss.flags.o.park_slots, ss.flags.min_free_mib,
                (long long) engine.vram_free_mib(), (int) slots.size(), (long long) ss.kept.pinned_tokens(),
                hyper::core::compiled_gpu_archs());
    // The startup storybook: one header, once, before the first request.  It shares the developer
    // log's switch, so a run that sends DEV lines also says which machine, model and arms it ran.
    if (ss.dev_log && hyper::dev_env_enabled()) {
        const std::vector<std::string> lines =
            hyper::dev_env_lines(hyper::dev_env_gather(env_in));
        for (const std::string& line : lines) std::fprintf(stderr, "%s\n", line.c_str());
    }
    std::printf("READY %d stop\n", engine.max_context());
    std::fflush(stdout);

    static Lines lines;   // its thread may still be in a read when this function returns
    Pictures pictures;    // the engine reads the last request's until the next one's are set
    const auto writing = [&] {
        return std::any_of(slots.begin(), slots.end(), [](const Slot& sl) { return sl.active; });
    };
    // A token for every slot that writes: BT <slot> <token> each, and BDONE <slot> <produced> <finish> <ms> for a
    // slot that ends with it.  False when the engine failed, which leaves it in no known state.
    Sampler slot_sampler;
    std::vector<int> seqs, kept;
    std::vector<int32_t> feed, guess;
    std::vector<float> guess_prob;
    std::vector<char> spec_valid, spec_held;
    std::vector<size_t> which;
    bool multi_seg_told = false;   // the arm's one report a run, not one a step
    const auto step = [&] {
        seqs.clear();
        feed.clear();
        which.clear();
        guess.clear();
        guess_prob.clear();
        for (size_t b = 0; b < slots.size(); ++b)
            if (slots[b].active) {
                seqs.push_back((int) b + 1);
                feed.push_back(slots[b].next);
                which.push_back(b);
            }
        // --batch-mtp: each slot's draft block guesses the token after its next one, and the step checks it
        const bool guessing = engine.steps_guesses();
        // The arm's one report a run: an armed step says why the segments are not one launch, then runs
        // today's calls unchanged.  Off, this is the one bool read above.
        if (multi_seg && !multi_seg_told) {
            multi_seg_told = true;
            const MultiSegPlan plan = multi_seg_plan((int) seqs.size());
            std::fprintf(stderr, "hyper: qwen4 multi-seg batch: %d segments, single, seam: %s; blocker: %s\n",
                         plan.segments, plan.seam, plan.blocker);
        }
        const Clock::time_point round_t0 = spec_cost ? Clock::now() : Clock::time_point{};
        try {
            if (guessing) {
                guess.resize(seqs.size());
                guess_prob.resize(spec_cost && subset_off ? seqs.size() : 0);
                engine.draft_many(seqs.data(), feed.data(), (int) seqs.size(), guess.data(), (spec_cost && subset_off) ? guess_prob.data() : nullptr);
                engine.step(seqs.data(), feed.data(), (int) seqs.size(), guess.data());
            } else {
                engine.step(seqs.data(), feed.data(), (int) seqs.size());
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "hyper: batch: %s\n", e.what());
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            return false;
        }
        kept.assign(which.size(), 1);
        int R = (int) which.size();
        long long max_pos = 0;
        if (spec_cost && guessing) {
            spec_valid.assign(which.size(), 0);
            spec_held.assign(which.size(), 0);
        }
        for (size_t i = 0, row = 0; i < which.size(); ++i) {
            Slot& sl = slots[which[i]];
            sl.held.push_back(feed[i]);
            if (spec_cost && guessing) max_pos = std::max(max_pos, (long long) sl.held.size());
            const bool guessed = guessing && guess[i] >= 0;
            // A slot that ends is taken out of the write set and its tokens are forgotten, so a later request whose
            // prompt starts with them cannot adopt the failed sequence through from_slot().
            const auto end_slot = [&](const char* fin) {
                std::printf("BDONE %zu %lld %s %.1f\n", which[i], sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                sl.held.clear();
            };
            int32_t t = (int32_t) slot_sampler.pick(engine.logits_of((int) row), engine.n_vocab(), sl.s, sl.held, sl.rng);
            // A non-finite row is not a token: do not show it, do not feed it, and drop this slot's sequence.
            if (slot_sampler.nonfinite()) {
                end_slot("nonfinite");
                row += guessed ? 2 : 1;
                continue;
            }
            if (spec_cost && guessing) {
                const bool held_i = guessed && t == guess[i];
                R += guessed ? 1 : 0;
                spec_valid[i] = guessed ? 1 : 0;
                spec_held[i] = held_i ? 1 : 0;
            }
            // a token for the slot: false when its answer ends with it
            const auto emit = [&](int32_t id, bool nonfinite) {
                if (nonfinite) {
                    end_slot("nonfinite");
                    return false;
                }
                ++sl.produced;
                emit_bt_line(which[i], id);   // one fd write a slot token (was printf; step fflush stays for BDONE)
                const char* fin = hyper::core::batch_finish(
                    false, ss.is_eos(id), sl.stop, sl.produced, sl.max_new,
                    (long long) sl.held.size() + 2 <= engine.max_context());
                if (fin) end_slot(fin);
                return fin == nullptr;
            };
            // a guess that is what was picked has been through the model already, so the token after it is picked
            // too; the token an answer ends with is shown and never fed, as without guesses
            if (emit(t, false) && guessed && t == guess[i]) {
                sl.held.push_back(t);
                kept[i] = 2;
                t = (int32_t) slot_sampler.pick(engine.logits_of((int) row + 1), engine.n_vocab(), sl.s, sl.held, sl.rng);
                emit(t, slot_sampler.nonfinite());
            }
            sl.next = t;
            row += guessed ? 2 : 1;
        }
        if (guessing) {
            try {
                engine.keep_step(kept.data());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "hyper: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return false;
            }
        }
        if (spec_cost && guessing) {
            if (subset_off)
                for (size_t i = 0; i < which.size(); ++i)
                    if (spec_valid[i])
                        engine.spec_cost_probs(&guess_prob[i], 1, spec_held[i] ? 1 : 0);
            if (R <= hyper::spec::kCostMaxRows)
                engine.spec_cost_round(R, ms_since(round_t0), max_pos);
        }
        std::fflush(stdout);
        return true;
    };
    // A prompt that goes on from what a slot's sequence holds, further than from what sequence 0 holds, starts
    // from a copy of that: a request that left its slot to write alone again (with guesses), or the next turn of
    // a conversation a slot answered.
    const auto from_slot = [&](const std::vector<int32_t>& ids) {
        const auto common = [&](const std::vector<int32_t>& a) {
            size_t n = 0;
            while (n < a.size() && n < ids.size() && a[n] == ids[n]) ++n;
            return n;
        };
        size_t best = slots.size(), most = common(ss.kept.seq());
        for (size_t b = 0; b < slots.size(); ++b) {
            const std::vector<int32_t>& h = slots[b].held;
            if (!h.empty() && h.size() < ids.size() && common(h) == h.size() && h.size() > most) best = b, most = h.size();
        }
        if (best == slots.size()) return;
        engine.bind(0);
        ss.kept.leave();
        engine.copy_seq((int) best + 1, 0);
        ss.kept.adopt(slots[best].held);
    };
    // Between two pieces of a prompt read (Session::generate()): BSTOPs that came meanwhile, a BYIELD <slot> that
    // stops the read there to wait in that slot (YIELDED <slot> <tokens read>), and the slots' tokens for half the
    // time the piece took.  A read gives way only to a slot that does not write, with text alone, and with more than
    // a piece left: the rest is read the same way after it.
    int admit = -1, gives_to = -1;
    long long ids_n = 0;
    bool text = true, failed = false;
    // A turn skipped because a speculative window was still open is owed to the slots, so a step that keeps several
    // guessed rows does not buy the primary answer several turns.
    int fair_owed = 0;
    Clock::time_point piece_t0;
    const std::function<bool(int64_t)> between = [&](int64_t at) {
        for (const std::string& l : lines.take("BSTOP ")) {
            const int b = std::atoi(l.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
        }
        int to = -1;
        for (const std::string& l : lines.take("BYIELD")) to = l.size() > 7 ? std::atoi(l.c_str() + 7) : -1;
        if (to >= 0 && to < (int) slots.size() && !slots[(size_t) to].active && (admit < 0 || to == admit) && text &&
            ids_n - at > (long long) engine.max_rows()) {
            gives_to = to;
            return false;
        }
        const double piece_ms = ms_since(piece_t0);
        const Clock::time_point t0 = Clock::now();
        while (writing() && ms_since(t0) < 0.5 * piece_ms)
            if (!step()) {
                failed = true;
                throw std::runtime_error("a batch step failed");
            }
        ss.piece_calls = writing() ? 1 : kPiece;
        piece_t0 = Clock::now();
        return true;
    };
    for (;;) {
        std::string line;
        if (!writing()) {
            line = lines.pop();
        } else if (!lines.try_pop(line)) {
            if (!step()) return 1;
            continue;
        }
        if (line == "QUIT") break;
        if (line.empty()) continue;
        // ENC <image> <out>: the in-engine encoder (--mmproj), the same line the separate hyper-vision tool reads.
        // Paths are split at the last space, as the tool splits them, so an image path may contain spaces.
        if (line.rfind("ENC ", 0) == 0) {
            const std::string rest = line.substr(4);
            const size_t sp = rest.rfind(' ');
            if (!vision) {
                std::printf("ERR this engine was started without --mmproj\n");
            } else if (sp == std::string::npos || sp == 0 || sp + 1 >= rest.size()) {
                std::printf("ERR expected: ENC <image> <output>\n");
            } else {
                VisionEncoder::Result r;
                const std::string err = vision->encode(rest.substr(0, sp), rest.substr(sp + 1), r);
                if (err.empty()) std::printf("OK %d %d %d %.0f\n", r.n_tokens, r.nx, r.ny, r.ms);
                else std::printf("ERR %s\n", err.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        // BSTOP <slot>: the slot ends with its next token.  BYIELD is accepted and ignored: this engine reads a long
        // read to its end.
        if (line.rfind("BSTOP ", 0) == 0) {
            const int b = std::atoi(line.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            continue;
        }
        if (line.rfind("BYIELD", 0) == 0) continue;
        lines.stop.store(false);   // a STOP that came between requests is stale
        // BGEN <slot> <max_new> ... reads the prompt and picks its first token as GEN 1 does, then the request goes
        // on in that slot (BADM <slot> 1), or ends there (BADM <slot> 0)
        admit = -1;
        gives_to = -1;
        long long admit_max = 0;
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            const bool img = line[4] == 'I';
            char* e1 = nullptr;
            const long b = std::strtol(line.c_str() + (img ? 6 : 5), &e1, 10);
            char* e2 = nullptr;
            const long long mn = std::strtoll(e1, &e2, 10);
            if (b < 0 || b >= (long) slots.size() || mn < 1 || e2 == e1) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", (int) slots.size());
                std::fflush(stdout);
                continue;
            }
            // One thread advances every writing slot, so waiting here while stepping is a queue for this slot;
            // a refusal would make the caller retry blind until the slot frees.
            bool withdrew = false;
            while (slots[(size_t) b].active) {
                for (const std::string& l : lines.take("BSTOP ")) {
                    const int s = std::atoi(l.c_str() + 6);
                    if (s >= 0 && s < (int) slots.size()) slots[(size_t) s].stop = true;
                }
                if (lines.stop.load()) {
                    withdrew = true;
                    break;
                }
                if (!step()) return 1;
            }
            if (withdrew) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", (int) slots.size());
                std::fflush(stdout);
                continue;
            }
            admit = (int) b;
            admit_max = mn;
            line = std::string(img ? "GENI 1" : "GEN 1") + e2;
        }
        long long max_new = 0;
        Sampling s;
        std::vector<int32_t> ids;
        int32_t pad = -1;
        int64_t turn_at = -1;
        std::string file;
        // VRAM [reserve_mib], the server's POST /v1/vram: the expert cache sized again between requests, to leave
        // that much VRAM to other programs; alone, back to what the engine started with
        if (line.rfind("VRAM", 0) == 0 && (line.size() == 4 || line[4] == ' ')) {
            if (writing()) {
                std::printf("ERR VRAM: not while batch slots are writing\n");
                std::fflush(stdout);
                continue;
            }
            char* end = nullptr;
            const bool bare = line.find_first_not_of(' ', 4) == std::string::npos;
            const long long reserve = bare ? -1 : std::strtoll(line.c_str() + 4, &end, 10);
            if (!bare && (end == line.c_str() + 4 || reserve < 0 || reserve > (1LL << 24))) {
                std::printf("ERR expected: VRAM [reserve_mib]\n");
                std::fflush(stdout);
                continue;
            }
            try {
                const Clock::time_point t0 = Clock::now();
                const int before = engine.cached_experts();
                // The operator's resize is the one thing a freeze gives way to (HYPER_FREEZE_EXPERTS):
                // the cache it leaves is what every request after reads, and stays frozen again.
                engine.unfreeze_experts();
                engine.resize_cache((int) reserve);
                engine.refreeze_experts();
                const long long free_mib = (long long) engine.vram_free_mib();
                std::fprintf(stderr, "hyper: VRAM %d MiB kept free: the expert cache %d -> %d of %d experts "
                                     "(%.2f of %.2f GiB), %lld MiB free now, in %.0f ms\n",
                             engine.reserve_mib(), before, engine.cached_experts(), engine.full_experts(),
                             engine.cached_gib(), engine.full_gib(), free_mib, ms_since(t0));
                std::printf("VRAM reserve_mib=%d expert_slots=%d expert_slots_full=%d expert_cache_mib=%lld "
                            "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%d\n",
                            engine.reserve_mib(), engine.cached_experts(), engine.full_experts(),
                            (long long) (engine.cached_gib() * 1024.0), (long long) (engine.full_gib() * 1024.0),
                            free_mib, engine.max_rows());
            } catch (const std::exception& e) {
                std::printf("ERR VRAM: %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        // A refusal is in the session protocol's own words: a bare ERR is a reply out of step there, and the server
        // ended this engine for it (issue 114).
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool save = line[0] == 'S';
            if (!session_file(ss, save, line.substr(save ? 5 : 8), !slots.empty())) return 1;
            continue;
        }
        // PIN <path>: the start's --pinned-session, between requests (a server that has just saved the prompt).
        // PINNED <tokens> <bytes> <ms>, or SERR as a session file's
        if (line.rfind("PIN ", 0) == 0) {
            const Clock::time_point t0 = Clock::now();
            bool io = false;
            const std::string why = slots.empty() ? pin_session(ss, line.substr(4), io)
                                                  : "session files do not support --batch (parallel requests)";
            if (why.empty()) {
                std::printf("PINNED %lld %zu %.1f\n", (long long) ss.kept.pinned_tokens(), ss.kept.pinned_bytes(),
                            ms_since(t0));
            } else {
                std::fprintf(stderr, "hyper: session pin %s: %s\n", line.c_str() + 4, why.c_str());
                std::printf("SERR %s 0 %s\n", io ? "io" : "invalid", why.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> image_pad=<id> <file> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        if (!parse_gen(line, max_new, s, pad, turn_at, file, ids)) {
            std::printf("ERR bad request\n");
            std::fflush(stdout);
            continue;
        }
        const long long n = (long long) ids.size();
        if (n + max_new > engine.max_context()) {
            std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%d)\n", n, max_new,
                        engine.max_context());
            std::fflush(stdout);
            continue;
        }
        if (std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t >= engine.n_vocab(); })) {
            std::printf("ERR a token id is outside the vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        std::string wrong;
        if (file.empty()) pictures = Pictures{};
        else if (!engine.sees()) wrong = "this model does not read pictures";
        else wrong = take_pictures(file, pad, engine.n_embd(), ids, pictures);
        if (!wrong.empty()) {
            std::printf("ERR %s\n", wrong.c_str());
            std::fflush(stdout);
            continue;
        }

        const hyper::Stats before = engine.stats();
        // HYPER_QWEN4_ROUTER_CACHE=1: this request's own lane traffic, taken at the same boundary as the stats it
        // joins below.  The accessor is false with the arm off: nothing here is read and the line is today's.
        int64_t rc_a0 = 0, rc_h0 = 0, rc_ram0 = 0, rc_nv0 = 0, rc_ramb0 = 0, rc_nvb0 = 0;
        int64_t rc_s0 = 0, rc_f0 = 0, rc_b0 = 0;
        const bool rc_on = engine.router_cache_counters(rc_a0, rc_h0, rc_ram0, rc_nv0, rc_ramb0, rc_nvb0, rc_s0,
                                                        rc_f0, rc_b0);
        const hyper::qwen4::PleTable* ple = hyper::qwen4::ple_live_table();
        const hyper::qwen4::PleTable::Stats ple_before =
            ple != nullptr ? ple->stats() : hyper::qwen4::PleTable::Stats{};
        int64_t resume = 0;
        Session::Result r;
        int32_t first = -1;   // the token BGEN's read picks
        const Clock::time_point request_t0 = Clock::now();   // ttft_ms and answer_ms share this
        double ttft_ms = 0.0;
        try {
            fair_owed = 0;   // a new request does not inherit the last one's debt; the idle loop serves the slots
            engine.bind(0);
            from_slot(ids);
            ids_n = n;
            text = pictures.at.empty();
            ss.piece_calls = writing() ? 1 : kPiece;
            piece_t0 = Clock::now();
            const int had = engine.cached_experts();
            if (engine.mind_vram())
                std::fprintf(stderr, "hyper: the expert cache %d -> %d experts (%.2f GiB) for the VRAM free "
                                     "now, %lld MiB left\n",
                             had, engine.cached_experts(), engine.cached_gib(), (long long) engine.vram_free_mib());
            r = ss.generate(
                ids, pictures, pad, turn_at, max_new, s, lines.stop,
                [&](int32_t t) {
                    if (ttft_ms <= 0.0) ttft_ms = ms_since(request_t0);
                    first = t;
                    emit_token_line(t);
                    // The fair turn: one token is the primary answer's, and before it is fed the slots take one
                    // each (step() keeps their order and advances every active slot exactly one token).  bind(0) is
                    // the safe point: a speculative window's rows are not kept yet, and it refuses then, so a
                    // window is left alone and the next token after keep() takes the turn instead.
                    if (fair_turn && writing() && !failed && engine.bound() == 0) {
                        try {
                            engine.bind(0);
                        } catch (const std::logic_error&) {
                            ++fair_owed;   // a window's rows are not kept yet: the turn is paid after keep()
                            return;
                        }
                        for (int n = 0; n <= fair_owed; ++n)
                            if (!step()) {
                                failed = true;
                                throw std::runtime_error("a batch step failed");
                            }
                        fair_owed = 0;
                    }
                },
                [&](int64_t at, int64_t total, double ms, bool first) {
                    if (first) {
                        resume = at;
                        std::printf("RESUME %lld\n", (long long) at);
                    } else {
                        std::printf("PP %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                                    ms > 0.0 ? 1000.0 * (double) (at - resume) / ms : 0.0);
                    }
                    std::fflush(stdout);
                },
                slots.empty() ? nullptr : &between);
            if (r.gave_way >= 0) {
                engine.copy_seq(0, gives_to + 1);
                slots[(size_t) gives_to] = Slot{};
                slots[(size_t) gives_to].held = ss.kept.seq();
                std::printf("YIELDED %d %lld\n", gives_to, (long long) r.gave_way);
            }
        } catch (const std::exception& e) {
            if (failed) return 1;   // step() said ERR: the slots' sequences are in no known state
            // the engine's state is unknown now: the conversation it was reading is lost
            ss.kept.drop();
            try { engine.reset(); } catch (const std::exception&) {}
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            continue;
        }
        const double answer_ms = ms_since(request_t0);
        // HYPER_REQUEST_LINES=1: one stdout line per finished request, like Hyper's own engine (the same summary, to
        // the log on stderr so echo_requests picks it up): prompts, cached, fresh tokens read, and both rates.  Any
        // drafts go in the tail (the server reads them from that; DONE below is what it uses for its figures).
        const double pp = r.prompt_ms > 0 ? 1000.0 * r.read / r.prompt_ms : 0.0;
        const double tg = r.decode_ms > 0 ? 1000.0 * r.produced / r.decode_ms : 0.0;
        std::fprintf(stderr, "hyper serve: prompt %lld tokens = %lld reused + %lld read in %.0f ms (%.1f tok/s), %lld generated in %.0f ms (%.1f tok/s)",
                     n, (long long) r.resume, (long long) r.read, r.prompt_ms, pp, (long long) r.produced, r.decode_ms, tg);
        if (const long long mff = engine.moe_fused_take())   // HYPER_QWEN4_MOE_FUSED: cached class runs the pair refused
            std::fprintf(stderr, ", %lld fused fallbacks", mff);
        if (r.guessed > 0)   // MTP drafts: the ones guessed right of the total guesses made
            std::fprintf(stderr, ", drafts accepted %lld of %lld", (long long) r.guessed_right, (long long) r.guessed);
        // HYPER_QWEN4_ROUTER_CACHE=1: the router cache's own accounting on the request line - the asks, the
        // leased hits, both copy lanes' traffic in MiB, and every refusal by name.  Both lanes must demonstrably
        // carry traffic under the arm; the numbers come from the engine's counters, never from config arithmetic.
        if (rc_on) {
            int64_t rc_a = 0, rc_h = 0, rc_ram = 0, rc_nv = 0, rc_ramb = 0, rc_nvb = 0, rc_s = 0, rc_f = 0, rc_b = 0;
            (void) engine.router_cache_counters(rc_a, rc_h, rc_ram, rc_nv, rc_ramb, rc_nvb, rc_s, rc_f, rc_b);
            std::fprintf(stderr,
                         ", router cache asks %lld hits %lld, copies ram %lld (%.1f MiB) nvme %lld (%.1f MiB), "
                         "refused split %lld floor %lld busy %lld",
                         (long long) (rc_a - rc_a0), (long long) (rc_h - rc_h0), (long long) (rc_ram - rc_ram0),
                         (double) (rc_ramb - rc_ramb0) / (1024.0 * 1024.0), (long long) (rc_nv - rc_nv0),
                         (double) (rc_nvb - rc_nvb0) / (1024.0 * 1024.0), (long long) (rc_s - rc_s0),
                         (long long) (rc_f - rc_f0), (long long) (rc_b - rc_b0));
        }
        // The net-load fragment is appended after every existing field, never before: the three
        // tier totals in MiB and the top three classes by bytes.  Freshness note: this line is
        // emitted before engine.trim() below, so the census reflects the previous request (the
        // load-time census for the first).  Off by default, so this costs one string when on.
        const std::string nl_tail = hyper::net_load::Report().request_tail(engine.net_load_table());
        std::fprintf(stderr, "%s\n", nl_tail.c_str());
        // HYPER_DEV_LOG=1: the developer line, right after the engine's own summary.  Off by
        // default and silent; every number is a counter the engine already holds.
        const hyper::Stats& now = engine.stats();
        // the cache's share of the experts looked up while answering: a prompt batch's go through VRAM either way
        const long long hits = now.gpu_experts - before.gpu_experts;
        const long long misses = now.cpu_experts - before.cpu_experts;
        if (ss.dev_log) {
            hyper::DevRequest d;
            d.request = dev_run.requests + 1;
            d.position = engine.pos();
            d.context_max = engine.max_context();
            d.asked = n;
            d.reused = r.resume;
            d.read = r.read;
            d.prompt_ms = r.prompt_ms;
            d.pp = pp;
            d.gen = r.produced;
            d.dec_ms = r.decode_ms;
            d.tg = tg;
            d.finish = r.finish;
            d.drafts_ok = r.guessed_right;
            d.drafts_n = r.guessed;
            d.ngram_ok = r.look_accepted;
            d.ngram_n = r.look_offered;
            d.ngram_steps = r.look_steps;
            d.gpu = hits;
            d.cpu = misses;
            d.total = hits + misses;
            d.swaps = now.swapped_experts - before.swapped_experts;
            d.tail = now.tail_experts - before.tail_experts;
            d.cache_experts = engine.cached_experts();
            d.cache_gib = engine.cached_gib();
            d.cpu_ms = now.cpu_ms - before.cpu_ms;
            d.route_ms = now.route_wait_ms - before.route_wait_ms;
            if (ple != nullptr) {
                // The same in-memory counters ple_request_line divides; no table read and no I/O.
                const hyper::qwen4::PleTable::Stats& ps = ple->stats();
                const uint64_t ph = ps.cache_hits - ple_before.cache_hits;
                const uint64_t pm = ps.cache_misses - ple_before.cache_misses;
                d.ple_pages = (long long) (ps.page_reads - ple_before.page_reads);
                d.ple_mib = double(ps.bytes_read - ple_before.bytes_read) / (1024.0 * 1024.0);
                d.ple_hit = (ph + pm) > 0 ? 100.0 * double(ph) / double(ph + pm) : 0.0;
            }
            d.batch_cached = now.batch_cached - before.batch_cached;
            d.batch_staged = now.batch_staged - before.batch_staged;
            d.arch = engine.arch_name();
            d.kv_fmt = hyper::dev_kv_format_name((int) engine.kv_format());
            d.kv_rot = engine.kv_rotate() ? 1 : 0;
            const char* idx = std::getenv("HYPER_QWEN4_IDX_KV");
            d.idx_fmt = (idx != nullptr && *idx != '\0') ? idx : "q4_0";
            d.mtp_depth = ss.mtp_guesses;
            d.window = engine.max_window();
            d.batch = engine.max_rows();
            d.tail_skip = engine.tail_skip();
            d.ttft_ms = ttft_ms;
            d.answer_ms = answer_ms;
            d.draft_ms = r.draft_ms;
            for (int k = 0; k <= 8; ++k) d.accept[k] = r.accept[k];
            d.verify_rows = r.verify_rows;
            d.kv_rows = r.read + (r.produced > 0 ? r.produced - 1 : 0);
            d.kv_reused = r.resume;
            d.free_vram_mib = (long long) engine.vram_free_mib();
            d.ram_hold_mib = engine.ram_experts_mib();
            std::fprintf(stderr, "%s\n", hyper::dev_request_line(d).c_str());
            dev_run.requests = d.request;
            dev_run.asked += d.asked;
            dev_run.reused += d.reused;
            dev_run.read += d.read;
            dev_run.read_ms += d.prompt_ms;
            dev_run.gen += d.gen;
            dev_run.dec_ms += d.dec_ms;
            dev_run.drafts_ok += d.drafts_ok;
            dev_run.drafts_n += d.drafts_n;
            dev_run.ngram_ok += d.ngram_ok;
            dev_run.ngram_n += d.ngram_n;
            dev_run.gpu += d.gpu;
            dev_run.cpu += d.cpu;
            dev_run.ple_pages += d.ple_pages;
            dev_run.ple_mib += d.ple_mib;
            if (d.position > dev_run.max_pos) dev_run.max_pos = d.position;
            dev_run.arch = d.arch;
            dev_run.kv_fmt = d.kv_fmt;
            dev_run.kv_rot = d.kv_rot;
            dev_run.idx_fmt = d.idx_fmt;
            dev_run.mtp_depth = d.mtp_depth;
            dev_run.window = d.window;
            dev_run.batch = d.batch;
            dev_run.tail_skip = d.tail_skip;
            dev_run.answer_ms += d.answer_ms;
            dev_run.draft_ms += d.draft_ms;
            for (int k = 0; k <= 8; ++k) dev_run.accept[k] += d.accept[k];
            dev_run.verify_rows += d.verify_rows;
            dev_run.kv_rows += d.kv_rows;
            dev_run.kv_reused += d.kv_reused;
            dev_run.free_vram_mib = d.free_vram_mib;
            if (d.ram_hold_mib > dev_run.ram_hold_mib) dev_run.ram_hold_mib = d.ram_hold_mib;
            if (d.ttft_ms > 0.0) dev_run.ttft_ms.push_back(d.ttft_ms);
            const std::string steps = r.steps.line();
            if (!steps.empty()) std::fprintf(stderr, "%s\n", steps.c_str());
        }
        // One line per subsystem that did work in THIS request, from its own counters, under the same silence
        // switch: the PLE table (only when a row was read) and the repeat lookup (only when it proposed).
        if (hyper::subsystem_log_enabled()) {
            if (ple != nullptr) {
                const std::string line = hyper::qwen4::ple_request_line(
                    *ple, ple_before, r.read + r.produced);
                if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
            }
            const std::string looked = hyper::lookup_request_line(r.look_offered, r.look_accepted, r.look_steps);
            if (!looked.empty()) std::fprintf(stderr, "%s\n", looked.c_str());
        }
        // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused>
        //      <experts from VRAM> <experts> <RAM blobs> <file blobs> <file MB> <prompt tokens read> <offloaded>
        std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld 0 0 0.0 %lld 0\n", (long long) r.produced, n,
                    r.prompt_ms, r.decode_ms, r.finish, (long long) r.guessed_right, (long long) r.guessed,
                    (long long) r.resume, hits, hits + misses, (long long) r.read);
        std::fflush(stdout);
        engine.trim();
        if (engine.net_load_detail()) {
            const std::string nl_line = hyper::net_load::Report().line(engine.net_load_table());
            const std::string nl_counts = hyper::net_load::Report().counters(engine.net_load_table());
            std::fprintf(stderr, "%s\n%s\n", nl_line.c_str(), nl_counts.c_str());
        }
        ss.kept.release();
        if (admit >= 0) {
            Slot& sl = slots[(size_t) admit];
            const bool goes_on = std::strcmp(r.finish, "length") == 0 && first >= 0 && admit_max > 1 &&
                                 n + 2 <= engine.max_context();
            sl = Slot{};
            try {
                engine.copy_seq(0, admit + 1);
                sl.held = ss.kept.seq();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "hyper: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return 1;
            }
            if (goes_on) {
                sl.active = true;
                sl.next = first;
                sl.produced = 1;
                sl.max_new = admit_max;
                sl.s = s;
                if (s.seed != 0) sl.rng.seed(s.seed + 1 + (unsigned long long) admit);   // one stream per slot
                sl.t0 = Clock::now();
            }
            std::printf("BADM %d %d\n", admit, goes_on ? 1 : 0);
            std::fflush(stdout);
        }
    }
    if (ss.dev_log) std::fprintf(stderr, "%s\n", hyper::dev_run_line(dev_run).c_str());
    std::fprintf(stderr, "hyper: %lld of %lld prompt tokens were not read again (%.1f%%); %zu conversations "
                         "parked in %zu MiB, %zu pushed out; %lld MiB of VRAM free at the end\n",
                 ss.reused, ss.asked, ss.asked > 0 ? 100.0 * (double) ss.reused / (double) ss.asked : 0.0,
                 ss.kept.parked(), ss.kept.parked_bytes() >> 20, ss.kept.evictions(), (long long) engine.vram_free_mib());
    return 0;
}
