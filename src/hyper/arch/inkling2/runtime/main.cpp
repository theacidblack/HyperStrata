// src/hyper/arch/inkling2/runtime/main.cpp - hyper: an Inkling 2 engine that reads its GGUF files.
//
//   hyper --model M.gguf --tokens 1,2,3 [--max-new N]   one prompt; prints the generated ids
//   hyper --model M.gguf --serve                        the line protocol serve/server.py speaks
//
// The protocol is the one `hyper --serve` speaks (src/program/generate.cpp): GEN, GENI for a prompt with pictures,
// STOP and QUIT in, and RESUME, PP, T, DONE and ERR out.
#include "cache/cache_policy.hpp"
#include "cache/conversations.hpp"
#include "cpu_pin_list.hpp"
#include "dev_log.hpp"
#include "dev_env.hpp"
#include "defaults.hpp"
#include "dev_steps.hpp"
#include "engine.hpp"
#include "drafter/guesses.hpp"
#include "main_cli_env.hpp"
#include "model/meta_defaults.hpp"
#include "subsystem_log.hpp"
#include "vision/vision.hpp"
#include "vision/vision_registry.hpp"
#include "hyper/host/conversation_file.hpp"
#include "hyper/host/conversation_memory.hpp"
#include "core/device.hpp"
#include "core/gpu_lane.hpp"
#include "core/batch_finish.hpp"
#include "core/tail_policy.hpp"
#include "core/logit_guard.hpp"
#include "spec/draft_policy.hpp"
#include "spec/suffix_drafter.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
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

#if defined(__linux__)
#include <sched.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#undef far   // a word of this file's
#endif

#ifndef HYPER_VERSION
#define HYPER_VERSION "dev"
#endif
#if __has_include("hyper_build_stamp.hpp")
#include "hyper_build_stamp.hpp"
#endif
#ifndef HYPER_BUILD_ID
#define HYPER_BUILD_ID "unstamped"
#endif

namespace {

using hyper::CacheOptions;
using hyper::Conversations;
using hyper::Engine;
using hyper::Guesses;
using hyper::KvFmt;
using hyper::cache_bias_help;
using hyper::kv_format_help;
using hyper::Options;
using hyper::VisionEncoder;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// A stop request from the OS: Ctrl+C (or a console close) on Windows, SIGINT/SIGTERM elsewhere.  The handler only
// sets this flag; the serve loop checks it between requests and leaves by the QUIT path, so save_profile() still
// runs.  Nothing here touches the protocol.
std::atomic<bool> g_stop_requested{false};

#ifdef _WIN32
BOOL WINAPI console_ctrl_handler(DWORD type) {
    if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT || type == CTRL_CLOSE_EVENT || type == CTRL_SHUTDOWN_EVENT) {
        g_stop_requested.store(true, std::memory_order_relaxed);
        return TRUE;
    }
    return FALSE;
}
#else
extern "C" void stop_signal_handler(int) {
    // async-signal-safe: one atomic store, and the loop wakes and leaves as QUIT does
    g_stop_requested.store(true, std::memory_order_relaxed);
}
#endif

void install_stop_handlers() {
#ifdef _WIN32
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
    std::signal(SIGPIPE, SIG_IGN);   // a closed stdout pipe fails the write instead of killing the engine
    struct sigaction sa {};
    sa.sa_handler = stop_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;                 // no SA_RESTART: a blocked read returns EINTR and the loop sees the flag
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
#endif
}

// The expert profile is written once, on unload (the clean exit below).  There is no timer: a running server does
// not touch the disk for it.

// The most tokens of a window whose guesses are the block's: the token the model has and three guesses, each
// from the one before.  A repeat of the conversation may fill a longer window (Options::window), and so may a
// model whose guesses come together (Engine::guesses_at_once()).
constexpr int kBlockWindow = 4;

// A window longer than that is for a copy: a repeat of the conversation whose match is this many tokens or more.// A repeat of a few tokens is in any text, and what followed it there is seldom what follows here for long.
constexpr int kCopyMatch = 8;

// With batch slots a prompt is read in pieces: between two, a BYIELD can stop the read and the slots write for half
// the time the piece took.  A piece is a call (max_rows()) while slots write, so that they are not held up long,
// and this many calls while none does, as Hyper's engine reads its chunks.
constexpr int kPiece = 8;

// A session file (SAVE, RESTORE) starts with this, moves its rows this many bytes at a time, each followed by a
// SESSION line, and a SAVE leaves this much of its disk free, the default of the other engine's.
constexpr char kSessionMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
constexpr size_t kSessionPiece = 16u << 20;
constexpr uint64_t kSessionFreeMib = 4096;
constexpr uint64_t kSessionFrame = sizeof kSessionMagic + 8 + 8;   // around the conversation's bytes: the magic,
                                                                   // what the file is bound to, the hash

struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
};

// llama.cpp's sampler chain in its default order: penalties, top-k, top-p, min-p, temperature, then the draw.
class Sampler {
public:
    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng) {
        nonfinite_ = false;
        if (penalizes(s)) {
            pen_.assign(logits, logits + n_vocab);
            penalize(s, history);
            logits = pen_.data();
        }
        if (s.temperature <= 0.f) {
            const int id = hyper::most_likely(logits, n_vocab);
            // A NaN or an infinity is not a probability.  The caller ends the answer and drops the state.
            if (n_vocab <= 0 || !std::isfinite(logits[id])) nonfinite_ = true;
            return id;
        }

        // The k best, the best first and of equals the lower id.  A token is a candidate only when it beats the
        // worst of the k so far, which is the heap's first; most of a vocabulary never does.  A NaN or +inf is
        // poison: it is never placed in the heap, whose ordering would not be a strict weak order with a NaN in it
        // (undefined behaviour), and the answer stops after the pass.  A -inf is a banned token, not a candidate.
        auto by_logit = [](const Cand& a, const Cand& b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
        const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
        cand_.clear();
        bool poison = false;
        for (int i = 0; i < n_vocab; ++i) {
            if (hyper::core::logit_unusable(logits[i])) {
                poison = true;
                continue;
            }
            if (!std::isfinite(logits[i])) continue;   // -inf: banned by a bias, never a candidate
            if (cand_.size() == k) {
                if (!(logits[i] > cand_.front().logit)) continue;   // an equal with a higher id is no better
                std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                cand_.back() = {logits[i], i};
            } else {
                cand_.push_back({logits[i], i});
            }
            std::push_heap(cand_.begin(), cand_.end(), by_logit);
        }
        if (poison) {
            nonfinite_ = true;
            return hyper::core::finite_argmax(logits, n_vocab);
        }
        std::sort_heap(cand_.begin(), cand_.end(), by_logit);

        // A list that is empty here cannot be normalised (a row of banned tokens only); report it and leave a
        // finite token behind.  The caller stops the answer instead of drawing from poison.
        sel_logits_.resize(cand_.size());
        for (size_t i = 0; i < cand_.size(); ++i) sel_logits_[i] = cand_[i].logit;
        if (hyper::core::list_unusable(sel_logits_.data(), (int) sel_logits_.size())) {
            nonfinite_ = true;
            return hyper::core::finite_argmax(logits, n_vocab);
        }

        if (s.top_p < 1.f) {
            softmax();
            double cum = 0.0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += p_[i];
                if (cum >= s.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand_.resize(keep);
        }
        if (s.min_p > 0.f) {
            const float floor = cand_[0].logit + std::log(s.min_p);
            size_t keep = 1;
            while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
        }
        for (Cand& c : cand_) c.logit /= s.temperature;
        // A very small temperature, or a weight that is already huge, can turn a finite logit into +inf or NaN
        // here, after the check above.  The normaliser would then be NaN and the draw a fixed slot, so the scaled
        // list is checked too.  Temperature 0 was handled above; this guards any positive value the config takes.
        sel_logits_.resize(cand_.size());
        for (size_t i = 0; i < cand_.size(); ++i) sel_logits_[i] = cand_[i].logit;
        if (hyper::core::list_unusable(sel_logits_.data(), (int) sel_logits_.size())) {
            nonfinite_ = true;
            return hyper::core::finite_argmax(logits, n_vocab);
        }
        softmax();
        return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
    }

    /// The last pick saw a NaN or an infinity in the logits it would draw from.
    bool nonfinite() const { return nonfinite_; }

private:
    struct Cand {
        float logit;
        int id;
    };

    static bool penalizes(const Sampling& s) {
        return s.penalty_last_n != 0 &&
               (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
    }

    // on pen_, the logits' copy
    void penalize(const Sampling& s, const std::vector<int32_t>& history) {
        const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
        seen_.clear();
        for (size_t i = history.size() - n; i < history.size(); ++i) ++seen_[history[i]];
        for (const auto& [id, count] : seen_) {
            if (id < 0 || (size_t) id >= pen_.size()) continue;   // a picture's placeholder id is not a logit
            float& l = pen_[(size_t) id];
            l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= (float) count * s.penalty_freq + s.penalty_present;
        }
    }

    void softmax() {
        p_.resize(cand_.size());
        float mx = cand_[0].logit;
        for (const Cand& c : cand_) mx = std::max(mx, c.logit);
        double sum = 0.0;
        for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
        for (double& p : p_) p /= sum;
    }

    std::vector<Cand> cand_;
    std::vector<float> pen_;
    std::vector<float> sel_logits_;   // cand_'s logits in order, for the non-finite check
    bool nonfinite_ = false;   // the last pick saw a NaN or an infinity in the logits it would draw from
    std::vector<double> p_;
    std::unordered_map<int32_t, int> seen_;
};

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

// A request's pictures: hyper-vision's records (tools/vision/hyper_vision.cpp), one after the other in the
// order of the prompt.
struct Pictures {
    std::vector<float> rows;
    std::vector<hyper::Image> at;
};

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

// What the conversation cache is told on the command line.
struct CacheFlags {
    CacheOptions o;
    long long min_free_mib = 2560;   // parking leaves this much physical RAM free
    bool park_auto = false;          // --conversation-cache-mib auto: park_mib from the RAM free once loaded
    bool after_answer = true;        // a checkpoint at each answer's end; HYPER_CACHE_AFTER_ANSWER=0 is the control
};

// Whether the repeat lookup still pays, over the rounds of one request (Session::generate()).  A lookup round is
// priced against a token alone: every accepted guess is one model pass the answer did not need, and the round's
// measured time over that one pass is what the wider window and the proposal cost.  Over the last kWindow lookup
// rounds (the rounds that verified repeat guesses) the passes saved must cover that extra time; when they do not,
// or when the whole window takes no guess at all, the repeat is not asked again and the round evaluates one token,
// as a round with no guesses does.  kCooldown rounds later one proposal is let through, and every request starts
// fresh, so a workload that changes turns the guesses back on.  The state lives in this process only.
struct LookupGate {
    static constexpr int kWindow = 32;     // lookup rounds the verdict is taken over
    static constexpr int kAtLeast = 8;     // of them before the guesses can be turned off
    static constexpr int kTimed = 4;       // of them timed before the times can turn them off
    static constexpr int kCooldown = 64;   // decode rounds with no proposal before one is tried again

    bool on = true;                        // the repeat may be asked this round
    bool announced = false;                // this run has said which way it is
    int off_for = 0;                       // decode rounds since the guesses were turned off
    // HYPER_SPEC_FIXED=1: the repeat is never turned off on measured time; the ring is still filled.
    const bool fixed = std::getenv("HYPER_SPEC_FIXED") != nullptr;
    int head = 0, used = 0;                // the ring's next slot, and the slots in it
    int offered = 0, accepted = 0;         // the window's guesses, and the accepted ones
    int timed = 0;                         // its rounds whose time was counted
    double saved = 0.0, spent = 0.0;       // ms of passes saved, and ms the rounds took over one pass
    int off_ring_[kWindow] = {}, acc_ring_[kWindow] = {};
    bool timed_ring_[kWindow] = {};
    double save_ring_[kWindow] = {}, spend_ring_[kWindow] = {};

    // A request begins: its rounds judge the guesses afresh.
    void begin_request() {
        if (!announced || !on) std::fprintf(stderr, "hyper: lookup guesses on\n");
        announced = true;
        clear();
        on = true;
        off_for = 0;
    }

    // A decode round is about to guess: whether the repeat is asked for its continuation.
    bool wants() {
        if (on) return true;
        if (++off_for < kCooldown) return false;
        std::fprintf(stderr, "hyper: lookup guesses on\n");
        clear();
        on = true;
        off_for = 0;
        return true;
    }

    // A round that verified `n_offered` repeat guesses, `n_accepted` of them taken, in `round_ms`; `one_ms` is a
    // token-alone round's measured time.  `timed_round` is false for a round that recorded launches, whose clock
    // is many rounds'.
    void saw(int n_offered, int n_accepted, double one_ms, double round_ms, bool timed_round) {
        offered -= off_ring_[head];
        accepted -= acc_ring_[head];
        if (timed_ring_[head]) {
            --timed;
            saved -= save_ring_[head];
            spent -= spend_ring_[head];
        }
        const double save = timed_round ? n_accepted * one_ms : 0.0;
        const double spend = timed_round ? std::max(0.0, round_ms - one_ms) : 0.0;
        off_ring_[head] = n_offered;
        acc_ring_[head] = n_accepted;
        timed_ring_[head] = timed_round;
        save_ring_[head] = save;
        spend_ring_[head] = spend;
        offered += n_offered;
        accepted += n_accepted;
        if (timed_round) {
            ++timed;
            saved += save;
            spent += spend;
        }
        if (used < kWindow) ++used;
        head = (head + 1) % kWindow;
        if (on && !fixed && used >= kAtLeast && (accepted < 1 || (timed >= kTimed && saved < spent))) {
            std::fprintf(stderr, "hyper: lookup guesses off: %d accepted of %d in the last %d rounds "
                                 "(%.1f ms of passes saved, %.1f ms spent)\n",
                         accepted, offered, used, saved, spent);
            on = false;
            off_for = 0;
        }
    }

private:
    void clear() {
        head = used = offered = accepted = timed = 0;
        saved = spent = 0.0;
        for (int i = 0; i < kWindow; ++i) {
            off_ring_[i] = acc_ring_[i] = 0;
            timed_ring_[i] = false;
            save_ring_[i] = spend_ring_[i] = 0.0;
        }
    }
};

// The drafters' own settings.  They are separate systems: DRAFT is a separate draft head (a file), MTP is the
// model's own block, NGRAM is the suffix lookup.  A model runs one block at most, so DRAFT and MTP never both
// apply; NGRAM is independent of both.
struct SpecOpts {
    bool block = true;      // the block that guesses ahead (the model's MTP, or the draft head)
    bool ngram = true;      // the suffix lookup
    int mtp_guesses = 3;    // most tokens the block may guess in a round
    int ngram_guesses = 7;  // most tokens the suffix lookup may fill
    int ngram_match = 3;    // shortest repeat worth proposing from
};

struct Session {
    Engine& engine;
    std::vector<int32_t> eos;
    CacheFlags flags;
    Conversations<Engine> kept;   // the conversation in the engine, and the parked ones
    Sampler sampler;
    std::mt19937_64 rng{std::random_device{}()};
    const std::vector<int32_t>* follow = nullptr;   // --follow: the answer's tokens, taken in place of the picks
    const float* picked_from = nullptr;             // the logits of the last token picked
    long long asked = 0, reused = 0;   // prompt tokens of every request, and those of them not read again
    // Guesses at the tokens to come, checked a window at a time (Engine::window).  They come from the block some
    // files carry for it (Engine::draft), and from the conversation: when the last tokens repeat an earlier stretch
    // of it, what followed there is the guess.  The policy learns from the windows so far, their hits and their
    // time, which of the two pays.  It and the repeats are the other engine's (hyper/spec).
    int most;                             // the tokens of a window at most; 1: no guesses
    bool look;                            // guess from repeats
    int mtp_guesses;                      // the block's own depth
    int ngram_guesses;                    // the repeat's own depth
    hyper::spec::SuffixDrafter repeats;
    hyper::spec::DraftPolicy policy;
    LookupGate gate;                      // whether the repeat is asked at all: its guesses must pay (LookupGate)
    Guesses guesses;                      // whether the block is asked in a round, and for how many (guesses.hpp)
    int piece_calls = kPiece;             // generate()'s pieces when it is given `between`
    std::string pinned;                   // --pinned-session: the file serve() pins before its first request
    bool block_on;                        // the block may be asked this request
    // HYPER_DEV_LOG=1: the developer line's two clock reads a round (drafter) and one an
    // accepted step (its histogram) run; nothing else in generate() changes.
    bool dev_log = false;
    // HYPER_SPEC_FIXED=1: the window's width and drafter are fixed by the proposal, never by measured time.
    const bool spec_fixed = std::getenv("HYPER_SPEC_FIXED") != nullptr;

    Session(Engine& e, std::vector<int32_t> eos_ids, const CacheFlags& f, const SpecOpts& s)
        : engine(e), eos(std::move(eos_ids)), flags(f), kept(e, with_floor(f)),
          most((s.ngram || s.block) && e.max_window() > 1
                   ? std::min<int>(e.max_window(), hyper::spec::DraftPolicy::kMaxT)
                   : 1),
          look(s.ngram && s.ngram_match > 0 && s.ngram_guesses > 0 && most > 1),
          mtp_guesses(s.mtp_guesses),
          ngram_guesses(s.ngram_guesses),
          repeats(std::max(s.ngram_match, 3), 64, (size_t) e.max_context() + 4096),
          policy(most),
          block_on(s.block && e.drafts() && s.mtp_guesses > 0) {
        // The startup line for the repeat lookup: on in every family, no weights loaded.  Off is quiet unless
        // HYPER_SUBSYSTEM_DEBUG=1, and HYPER_SUBSYSTEM_LOG=0 silences both.
        if (hyper::subsystem_log_enabled()) {
            const int window = std::min(most, std::max(1, s.ngram_guesses + 1));
            if (look)
                std::fprintf(stderr, "%s\n",
                             hyper::lookup_start_line(true, s.ngram_match, window, s.ngram_guesses).c_str());
            else if (hyper::subsystem_debug_enabled())
                std::fprintf(stderr, "%s\n", hyper::lookup_start_line(false, 0, 0, 0).c_str());
        }
    }

    static CacheOptions with_floor(const CacheFlags& f) {
        CacheOptions o = f.o;
        o.log = stderr;
        o.admit = [floor = (uint64_t) f.min_free_mib << 20](size_t bytes) {
            return hyper::core::conversation_memory_admit(hyper::core::available_host_bytes(), bytes, floor);
        };
        return o;
    }

    bool is_eos(int32_t t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }

    struct Result {
        int64_t produced = 0, resume = 0, read = 0;
        int64_t gave_way = -1;   // where `between` stopped the read
        int64_t guessed = 0, guessed_right = 0;
        int64_t look_offered = 0, look_accepted = 0, look_steps = 0;   // the repeat lookup's own work
        double prompt_ms = 0, decode_ms = 0;
        const char* finish = "length";
        // The developer line's own counters, filled only when dev_log is on.
        double draft_ms = 0;                       // time in the drafter, two reads a round
        int64_t accept[9] = {};                    // verified steps that accepted k extra tokens
        int64_t verify_rows = 0;                   // rows of every verify pass, summed
        hyper::DevSteps steps;              // one duration per decode step, for the histogram
    };

    // Reads the prompt and generates.  on_token gets every token, the end-of-sequence one included.  The rows of
    // the prompt's pictures have ids below zero (take_pictures()); `pad` is the token they stand in for.
    // `between`, when given, reads the prompt in pieces of piece_calls calls and is asked after each but the last
    // one, with where the read is: false stops it there, as a cancel does, and the conversation holds what was read.
    template<class OnToken, class OnProgress>
    Result generate(const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, int64_t turn_at,
                    int64_t max_new, const Sampling& s, const std::atomic<bool>& stop, OnToken on_token,
                    OnProgress on_progress, const std::function<bool(int64_t)>* between = nullptr) {
        Result r;
        const int64_t n = (int64_t) ids.size();
        Clock::time_point t0 = Clock::now(), shown = t0;   // bringing a parked conversation back is prompt time
        // HYPER_READ_TIMING=1: one line with the prompt's phases, so a fixed cost is seen rather than guessed at.
        // Off by default and no clock is read when it is unset.
        const bool rt = std::getenv("HYPER_READ_TIMING") != nullptr;
        double t_setup = 0, t_before = 0, t_read = 0, t_last = 0;
        engine.images(pictures.at.data(), (int) pictures.at.size());
        r.resume = kept.resume(ids);
        if (const size_t freed = engine.trim_kv(n)) {
            const int had = engine.cached_experts();
            engine.mind_vram();
            std::fprintf(stderr, "hyper: the attention caches gave back %.2f GiB that this request and the one "
                                 "before do not reach; the expert cache %d -> %d experts\n",
                         double(freed) / double(1ull << 30), had, engine.cached_experts());
        }
        kept.turn_at(turn_at);
        asked += n;
        reused += r.resume;
        on_progress(r.resume, n, 0.0, true);
        // One stream per pass: a continuation pass (the thinking budget wrapped, or a recovery)
        // must not replay the previous pass's draws, which would redraw the loop it is escaping.
        if (s.seed != 0) rng.seed(s.seed + (unsigned long long) asked);
        if (rt) t_setup = ms_since(t0);   // resume, trim_kv, mind_vram, images: the part no token count explains

        // The last token goes in alone, for the logits that come with it.  The tokens before it go in as many at
        // a time as the engine takes.  A stretch of prompt without pictures goes in several calls' worth at once,
        // which the engine reads faster than the calls (read()), and the checkpoints due inside are the engine's
        // to write.  A stretch with a picture goes through read() too, for a family that says it reads picture
        // rows (reads_picture_rows()): those rows are a normal run in positions, KV rows and routing.  A family
        // that does not read them keeps a picture in eval() calls, one picture a call, up to the checkpoint.
        const bool pictures_any = !pictures.at.empty();
        std::vector<std::pair<int64_t, uint8_t*>> due;
        std::vector<Engine::Mark> marks;
        for (int64_t i = r.resume; i < n;) {
            if (stop.load()) {
                r.finish = "cancel";
                break;
            }
            const bool last = i == n - 1;
            const int64_t most = between ? (int64_t) piece_calls * engine.max_rows() : INT64_MAX;
            // How far the text from i runs: to the next picture's first row, or to the last token, which goes in
            // alone.  A stretch with a picture's row can go through read() only where the family reads them.
            int64_t picture_at = n;
            bool in_picture = false;
            for (const auto& im : pictures.at) {
                if (i >= im.at && i < im.at + im.n) in_picture = true;
                else if (im.at > i && im.at < picture_at) picture_at = im.at;
            }
            const int64_t text_run = in_picture ? 0 : std::min<int64_t>(picture_at, n - 1) - i;
            const bool text = !pictures_any || text_run >= engine.max_rows();
            // A text stretch keeps its runs exactly as before; a picture stretch reaches over the pictures only
            // for a family that reads them, and is one call of at most max_rows() otherwise.
            const bool read_stretch = !last && (text || engine.takes_picture_rows());
            const int64_t room = std::min<int64_t>({text ? text_run : n - 1 - i,
                                                    read_stretch ? (int64_t) engine.max_read()
                                                                 : (int64_t) engine.max_rows(),
                                                    most});
            const int64_t m = last ? 1
                            : read_stretch ? room
                                           : engine.whole(i, kept.until_checkpoint(i, room));
            Clock::time_point tp = rt ? Clock::now() : Clock::time_point{};
            kept.before(i, last);
            if (rt) t_before += ms_since(tp);
            Clock::time_point tp2 = rt ? Clock::now() : Clock::time_point{};
            if (read_stretch) {
                kept.inside(i, m, due);
                marks.clear();
                for (const auto& d : due) marks.push_back({(int) d.first, d.second});
                // A long prompt is one read.  Between its layers the read says how far it is, and a request that
                // was stopped gives it up there: the conversation is then at its last checkpoint.
                const std::function<bool(int, int)> turn = [&](int done, int of) {
                    if (stop.load()) return false;
                    if (ms_since(shown) >= 500.0) {
                        on_progress(i + m * done / of, n, ms_since(t0), false);
                        shown = Clock::now();
                    }
                    return true;
                };
                if (!engine.read(ids.data() + i, (int) m, marks.data(), (int) marks.size(), &turn)) {
                    kept.rewind();
                    r.finish = "cancel";
                    break;
                }
            } else {
                if (last) engine.end_read();   // the last token, as the answer's, with the whole expert cache
                engine.eval(ids.data() + i, (int) m, last);
            }
            if (rt) { if (last) t_last += ms_since(tp2); else t_read += ms_since(tp2); }
            kept.read(ids.data() + i, m);
            i += m;
            r.read += m;
            if (ms_since(shown) >= 500.0 || last) {
                on_progress(i, n, ms_since(t0), false);
                shown = Clock::now();
            }
            if (between && i < n - 1 && !(*between)(i)) {
                r.gave_way = i;
                r.finish = "cancel";
                break;
            }
        }
        engine.end_read();
        kept.prompt_was(n);
        r.prompt_ms = ms_since(t0);
        if (rt)
            std::fprintf(stderr,
                         "hyper: prompt phases: setup %.0f ms, before %.0f ms, read %.0f ms, last %.0f ms, "
                         "rest %.0f ms, total %.0f ms, %lld fresh\n",
                         t_setup, t_before, t_read, t_last, r.prompt_ms - t_setup - t_before - t_read - t_last,
                         r.prompt_ms, (long long) r.read);
        if (std::strcmp(r.finish, "cancel") == 0) return r;

        t0 = Clock::now();
        std::vector<int32_t> history = kept.seq();
        std::replace_if(history.begin(), history.end(), [](int32_t t) { return t < 0; }, pad);
        if (look) {
            repeats.reset();
            repeats.append(history.data(), history.size());
            gate.begin_request();
        }
        // A non-finite row is not a distribution taken from: end the answer, and drop the state it came from.
        const auto pick = [&](const float* logits) -> int32_t {
            picked_from = logits;
            if (follow && r.produced < (int64_t) follow->size()) return (*follow)[(size_t) r.produced];
            const int32_t id = (int32_t) sampler.pick(logits, engine.n_vocab(), s, history, rng);
            if (sampler.nonfinite()) r.finish = "nonfinite";
            return id;
        };
        const auto forgot_bad = [&] {
            kept.drop_all();   // every parked copy too: a retry must not resume from the state that failed
            try { engine.reset(); } catch (...) {}
        };
        // Shows a token.  False when the answer ends with it.
        const auto show = [&](int32_t t) {
            on_token(t);
            ++r.produced;
            history.push_back(t);
            if (look) repeats.append(t);
            if (is_eos(t)) r.finish = "stop";
            else if (stop.load()) r.finish = "cancel";
            else return r.produced < max_new;
            return false;
        };
        if (max_new > 0) {
            int32_t w[hyper::spec::DraftPolicy::kMaxT], d[hyper::spec::DraftPolicy::kMaxT];
            // MTP's depth is its own: the block may guess this many tokens, never more than the window.
            const int block_window =
                engine.guesses_at_once() ? most : std::min(most, std::max(1, mtp_guesses + 1));
            const int ngram_window = std::min(most, std::max(1, ngram_guesses + 1));
            int32_t t = pick(engine.logits());   // picked, and not shown yet
            if (std::strcmp(r.finish, "nonfinite") == 0) forgot_bad();
            while (std::strcmp(r.finish, "nonfinite") != 0 && show(t)) {
                // HYPER_DEV_LOG=1: this step's duration, recorded on every exit (continue, break or the end).
                // Off by default; two clock reads a step, never a token.
                struct StepClock {
                    const bool on;
                    const Clock::time_point t0;
                    hyper::DevSteps* out;
                    explicit StepClock(hyper::DevSteps* o) : on(o != nullptr), t0(on ? Clock::now() : Clock::time_point{}), out(o) {}
                    ~StepClock() { if (on) out->add(ms_since(t0)); }
                } step_clock(dev_log ? &r.steps : nullptr);
                // t goes into the model now, and with it guesses at what follows when there are any that pay
                const Clock::time_point round = Clock::now();
                // t is chosen: a unit that reads the token's table row from storage starts that read here, so the
                // guess below covers it.  Advisory; the read still happens at the layer if a unit ignores it.
                engine.prefetch_token(t);
                const bool room = engine.pos() + most <= engine.max_context();
                const bool propose = look && room && gate.wants();
                // The suffix lookup proposes up to its own depth, never the block's.
                const int offered = propose ? repeats.propose(ngram_window - 1, w + 1) : 0;
                const int match = repeats.last_match();
                // A repeat of a few tokens is in any text; its continuation is only trusted inside the short cap.
                const int widest = std::min(most, match >= kCopyMatch ? ngram_window
                                                                     : std::min(ngram_window, kBlockWindow));
                const int k = std::min(offered, widest - 1);
                // A repeat that fills the window, from a match of a length that has been right nine times in ten,
                // is taken as it is: the block would mostly say the same, and asking it takes time.  Otherwise the
                // block guesses, each guess from the one before, while a guess more pays (Guesses).
                // HYPER_SPEC_FIXED: neither the confident-repeat rule nor the policy's learned choice weighs in;
                // the block's window is the one the file allows, so a round's rows do not depend on measured time.
                const bool blocks =
                    block_on && room && (spec_fixed || !(k == widest - 1 && policy.lookup_rate(match) >= 0.9));
                const bool ask = guesses.begin(blocks, policy, block_window);
                // the round's time, as the policy counts it: a window of `in` tokens wrote n of them
                const auto count = [&](int in, int n) {
                    return guesses.end(in, n, ms_since(round), engine.took_record());
                };
                hyper::spec::DraftPolicy::Pick use;
                if (spec_fixed) {
                    // the widest proposal the repeat made, else the block's full window: no time comparison
                    use.lookup = k > 0;
                    use.t = use.lookup ? 1 + k : (ask ? block_window : 1);
                } else {
                    use = policy.choose(1, k, match);
                }
                const Clock::time_point draft_t0 = dev_log ? Clock::now() : Clock::time_point{};
                if (ask) {
                    int n_d = 0;
                    for (int32_t from = t; n_d < block_window - 1 && guesses.wants(n_d); from = d[n_d++]) {
                        float p = 0.f;
                        const Clock::time_point asked_at = Clock::now();
                        d[n_d] = engine.draft(from, n_d, &p);
                        // The guess's own row, hashed with the guesses before it: the pool starts that read
                        // while the later guesses run, instead of at layer 1 of the verify window.
                        engine.prefetch_guess(d[n_d], n_d == 0 ? t : d[n_d - 1], n_d <= 1 ? t : d[n_d - 2]);
                        if (!guesses.takes(n_d, p, ms_since(asked_at))) break;
                    }
                    if (!spec_fixed) use = policy.choose(1 + n_d, k, match);
                }
                if (dev_log) r.draft_ms += ms_since(draft_t0);
                if (use.t == 1) {
                    engine.eval(&t, 1, true);
                    kept.read(&t, 1);
                    t = pick(engine.logits());
                    if (std::strcmp(r.finish, "nonfinite") == 0) { forgot_bad(); break; }
                    policy.observe(false, 1, 0, 0, count(1, 1));
                    continue;
                }
                w[0] = t;
                if (!use.lookup) std::copy(d, d + use.t - 1, w + 1);
                engine.window(w, use.t);
                if (dev_log) r.verify_rows += use.t;
                // logits_of(i) is what follows w[i].  A guess that is what was picked has been through the model
                // already; the token an answer ends with is shown and never fed, as without guesses.
                int right = 0;
                bool more = true;
                t = pick(engine.logits_of(0));
                bool nf = std::strcmp(r.finish, "nonfinite") == 0;
                while (!nf && right < use.t - 1 && t == w[right + 1] && (more = show(t))) {
                    t = pick(engine.logits_of(++right));
                    nf = std::strcmp(r.finish, "nonfinite") == 0;
                }
                engine.keep(right + 1);   // settle the window before the state is dropped
                kept.read(w, right + 1);
                if (nf) { forgot_bad(); break; }
                if (dev_log) {
                    const int accepted = right + (more ? 0 : 1);   // a guess that ends the answer is still right
                    if (accepted <= 8) ++r.accept[accepted];
                }
                r.guessed += use.t - 1;
                r.guessed_right += right + (more ? 0 : 1);
                const double round_ms = count(use.t, right + 1);
                const double one_ms = policy.cost_ms(1);   // a token alone, as the policy has measured it
                policy.observe(use.lookup, use.t, right, match, round_ms);
                // a lookup window's passes saved against the round's time over one pass, for LookupGate
                if (use.lookup) {
                    gate.saw(offered, right, one_ms, round_ms, round_ms > 0.0);
                    r.look_offered += offered;
                    r.look_accepted += right;
                    ++r.look_steps;
                }
                if (!more) break;
            }
        }
        r.decode_ms = ms_since(t0);
        // A checkpoint at the end of the answer, in the same ring the prompt's checkpoints use: a next turn whose
        // prompt keeps the answer whole goes on from here in place of reading the answer again.  The answer's last
        // token is shown and never fed (show(), above), so this is the furthest place the engine holds; that token
        // is the one the next turn reads before its own.  Not after a cancel: what the engine has then is not the
        // answer the client saw.  after_answer() keeps the ring's count and the host's min-free rule.
        if (flags.after_answer && r.produced > 0 && std::strcmp(r.finish, "cancel") != 0 &&
            engine.pos() == (int64_t) kept.seq().size())
            kept.after_answer();
        return r;
    }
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
        // other keys belong to the other engine and are skipped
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

// What a session file is bound to: this engine version, the model's files (each one's size, first and last MiB,
// read from where the engine has them mapped) and what decides the bytes of a row and of a state.  A change in
// the middle of a model file that keeps its size is not seen.
uint64_t session_binds(const Engine& engine) {
    hyper::core::SessionIdentityBuilder b(0x504f4c5953455353ull);
    b.str("engine", HYPER_VERSION);
    for (const auto& [data, size] : engine.model_views()) {
        const size_t edge = std::min<size_t>(size, 1u << 20);
        b.u64("size", size);
        b.bytes("head", data, edge);
        b.bytes("tail", data + (size - edge), edge);
    }
    b.i64("kv", engine.kv_format());
    b.i64("kvrot", engine.kv_rotate() ? 1 : 0);
    b.u64("row", engine.row_bytes());
    b.u64("state", engine.state_bytes());
    return b.digest();
}

// A session file's name as the server sends it and a command line gives it: UTF-8.
std::filesystem::path session_path(const std::string& name) {
    std::u8string utf8(name.size(), u8'\0');
    std::memcpy(utf8.data(), name.data(), name.size());
    return std::filesystem::path(utf8);
}

// Whether a file of `total` bytes starts as this engine's session files do: the magic and the binding, read with
// get().  Returns what is wrong with it, or nothing.
template<class Get>
std::string session_starts(uint64_t total, uint64_t binds, Get&& get) {
    char magic[sizeof kSessionMagic];
    uint64_t bound = 0;
    if (total < kSessionFrame || !get(magic, sizeof magic) || std::memcmp(magic, kSessionMagic, sizeof magic) != 0)
        return "not a hyper session file";
    if (!get(&bound, 8) || bound != binds) return "the file was saved with another model, engine version or --kv";
    return {};
}

// --pinned-session FILE before the first request, and PIN <path> between requests: the file's conversation becomes
// the pinned one (Conversations::pin()), a system prompt that was read once and saved, in place of one pinned
// before.  Returns what is wrong with the file, or nothing; then nothing is pinned.  `io`: it could not be read.
std::string pin_session(Session& ss, const std::string& name, bool& io) {
    namespace fs = std::filesystem;
    using Restored = Conversations<Engine>::Restored;
    const Clock::time_point t0 = Clock::now();
    io = false;
    const auto no = [&](const std::string& why) {
        ss.kept.unpin();
        return why;
    };
    std::error_code ec;
    const fs::path path = session_path(name);
    const uint64_t total = fs::file_size(path, ec);
    io = true;
    if (ec) return no("the file cannot be read: " + ec.message());
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return no("the file cannot be opened");
    io = false;
    hyper::core::SessionHasher hash;
    const auto get = [&](void* p, size_t n) {
        in.read((char*) p, (std::streamsize) n);
        if ((size_t) in.gcount() != n) return false;
        hash.update(p, n);
        return true;
    };
    if (const std::string why = session_starts(total, session_binds(ss.engine), get); !why.empty()) return no(why);
    const Restored r = ss.kept.pin(total - kSessionFrame, ss.engine.max_context(), kSessionPiece, get);
    if (r == Restored::other) return no("the file is not a whole session of this model within --max-context");
    if (r == Restored::memory) return no("no memory for it");
    uint64_t want = 0;
    if (r == Restored::ok) in.read((char*) &want, 8);
    if (r != Restored::ok || in.gcount() != 8 || want != hash.digest()) return no("the file is damaged");
    std::fprintf(stderr, "hyper: pinned session: %lld tokens, %zu MiB of rows and states beside the conversation "
                         "cache, read in %.0f ms; a prompt that starts with them goes on from there\n",
                 (long long) ss.kept.pinned_tokens(), ss.kept.pinned_bytes() >> 20, ms_since(t0));
    return {};
}

// SAVE <path> | RESTORE <path> between requests, answered as the Hyper project's engine answers them
// (docs/DETAILS.md, Session files): SAVED / RESTORED <tokens> <bytes> <ms>, SESSION <done> <total> on the way, and
// SERR <invalid|storage|memory|io> 0 <reason> for a file that is refused or fails, after which the engine goes on.
// The file: kSessionMagic, what it is bound to (session_binds()), Conversations::save()'s bytes, and a hash of all
// that.  It is written beside its name and renamed.  It is not flushed to the disk: a file that a power loss cut
// short fails its hash and is refused.  False: the engine cannot go on, and FATAL was answered.
bool session_file(Session& ss, bool save, const std::string& name, bool batch) {
    namespace fs = std::filesystem;
    using hyper::core::SessionError;
    using Restored = Conversations<Engine>::Restored;
    Engine& engine = ss.engine;
    const Clock::time_point t0 = Clock::now();
    const auto refuse = [&](SessionError kind, std::string why) {
        for (char& c : why)
            if (c == '\n' || c == '\r') c = ' ';
        std::fprintf(stderr, "hyper: session %s %s: %s\n", save ? "save" : "restore", name.c_str(), why.c_str());
        std::printf("SERR %s 0 %s\n", hyper::core::session_error_name(kind), why.c_str());
        std::fflush(stdout);
        return true;
    };
    if (name.empty()) return refuse(SessionError::invalid, "missing path");
    if (batch) return refuse(SessionError::invalid, "session files do not support --batch (parallel requests)");
    const uint64_t binds = session_binds(engine);
    const fs::path path = session_path(name);
    const uint64_t frame = kSessionFrame;
    std::error_code ec;
    hyper::core::SessionHasher hash;
    uint64_t done = 0, said = 0, total = 0;
    const auto moved = [&] {
        std::printf("SESSION %llu %llu\n", (unsigned long long) (said = done), (unsigned long long) total);
        std::fflush(stdout);
    };

    if (save) {
        const uint64_t body = ss.kept.save_bytes();
        if (body == 0 || engine.pos() != (int64_t) ss.kept.seq().size())
            return refuse(SessionError::invalid, "no complete conversation to save");
        total = frame + body;
        const fs::path dir = path.has_parent_path() ? path.parent_path() : fs::path(".");
        const fs::space_info room = fs::space(dir, ec);
        if (ec) return refuse(SessionError::io, "the folder of the file: " + ec.message());
        if (room.available < total + (kSessionFreeMib << 20))
            return refuse(SessionError::storage,
                          "the file takes " + std::to_string(total >> 20) + " MiB and has to leave " +
                              std::to_string(kSessionFreeMib) + " MiB free; the disk has " +
                              std::to_string(room.available >> 20) + " MiB");
        fs::path part = path;
        part += ".part";
        std::ofstream out(part, std::ios::binary | std::ios::trunc);
        // a conversation is its owner's to read, as the other engine's session files are (mode 0600)
        fs::permissions(part, fs::perms::owner_read | fs::perms::owner_write, ec);
        const auto put = [&](const void* p, size_t n) {
            out.write((const char*) p, (std::streamsize) n);
            hash.update(p, n);
            done += n;
            if (done - said >= kSessionPiece) moved();
            return out.good();
        };
        std::string why;
        bool ok = out.is_open() && put(kSessionMagic, sizeof kSessionMagic) && put(&binds, 8), no_memory = false;
        try {
            if (ok && !ss.kept.save(kSessionPiece, put)) ok = false, no_memory = out.good();
        } catch (const std::exception& e) {
            ok = false;
            why = e.what();
        }
        const uint64_t h = hash.digest();
        if (ok) out.write((const char*) &h, 8);
        out.close();
        ok = ok && !out.fail();
        if (ok) {
            fs::rename(part, path, ec);
            if (ec) ok = false, why = ec.message();
        }
        if (!ok) {
            fs::remove(part, ec);
            if (no_memory) return refuse(SessionError::memory, "no memory to move the conversation's rows");
            const fs::space_info left = fs::space(dir, ec);
            return refuse(!ec && left.available < total ? SessionError::storage : SessionError::io,
                          why.empty() ? "the file cannot be written" : why);
        }
        done = total;
        moved();
        std::fprintf(stderr, "hyper: session saved: %zu tokens, %llu MiB in %.0f ms\n", ss.kept.seq().size(),
                     (unsigned long long) (total >> 20), ms_since(t0));
        std::printf("SAVED %zu %llu %.1f\n", ss.kept.seq().size(), (unsigned long long) total, ms_since(t0));
        std::fflush(stdout);
        return true;
    }

    total = fs::file_size(path, ec);
    if (ec) return refuse(SessionError::io, "the file cannot be read: " + ec.message());
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return refuse(SessionError::io, "the file cannot be opened");
    const auto get = [&](void* p, size_t n) {
        in.read((char*) p, (std::streamsize) n);
        if ((size_t) in.gcount() != n) return false;
        hash.update(p, n);
        done += n;
        if (done - said >= kSessionPiece) moved();
        return true;
    };
    uint64_t want = 0;
    if (const std::string why = session_starts(total, binds, get); !why.empty())
        return refuse(SessionError::invalid, why);
    Restored r = Restored::other;
    try {
        r = ss.kept.restore(total - frame, engine.max_context(), kSessionPiece, get);
        if (r == Restored::ok) {
            in.read((char*) &want, 8);
            if (in.gcount() != 8 || want != hash.digest()) {
                ss.kept.drop();
                engine.reset();
                r = Restored::cut;
            }
        }
    } catch (const std::exception& e) {
        // the engine's state is unknown now, as after a request that failed
        ss.kept.drop();
        try {
            engine.reset();
        } catch (const std::exception& again) {
            std::printf("FATAL %s\n", again.what());
            std::fflush(stdout);
            return false;
        }
        return refuse(SessionError::io, std::string(e.what()) + "; the engine holds no conversation now");
    }
    if (r == Restored::other)
        return refuse(SessionError::invalid, "the file is not a whole session of this model within --max-context");
    if (r == Restored::memory) return refuse(SessionError::memory, "no memory for the session's checkpoints");
    if (r == Restored::cut)
        return refuse(SessionError::invalid, "the file is damaged; the engine holds no conversation now");
    done = total;
    moved();
    std::fprintf(stderr, "hyper: session restored: %zu tokens, %llu MiB in %.0f ms\n", ss.kept.seq().size(),
                 (unsigned long long) (total >> 20), ms_since(t0));
    std::printf("RESTORED %zu %llu %.1f\n", ss.kept.seq().size(), (unsigned long long) total, ms_since(t0));
    std::fflush(stdout);
    return true;
}

int serve(Session& ss, VisionEncoder* vision, const hyper::DevEnvInputs& env_in) {
    Engine& engine = ss.engine;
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
    std::vector<size_t> which;
    const auto step = [&] {
        seqs.clear();
        feed.clear();
        which.clear();
        guess.clear();
        for (size_t b = 0; b < slots.size(); ++b)
            if (slots[b].active) {
                seqs.push_back((int) b + 1);
                feed.push_back(slots[b].next);
                which.push_back(b);
            }
        // --batch-mtp: each slot's draft block guesses the token after its next one, and the step checks it
        const bool guessing = engine.steps_guesses();
        try {
            if (guessing) {
                guess.resize(seqs.size());
                engine.draft_many(seqs.data(), feed.data(), (int) seqs.size(), guess.data());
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
        for (size_t i = 0, row = 0; i < which.size(); ++i) {
            Slot& sl = slots[which[i]];
            sl.held.push_back(feed[i]);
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
            // a token for the slot: false when its answer ends with it
            const auto emit = [&](int32_t id, bool nonfinite) {
                if (nonfinite) {
                    end_slot("nonfinite");
                    return false;
                }
                ++sl.produced;
                std::printf("BT %zu %d\n", which[i], (int) id);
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
        // BSTOP <slot>: the slot ends with its next token.  BYIELD: a long read gives way to a shorter one in the
        // other engine only; this one reads it to its end.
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
            if (b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || mn < 1 || e2 == e1) {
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
        int64_t resume = 0;
        Session::Result r;
        int32_t first = -1;   // the token BGEN's read picks
        const Clock::time_point request_t0 = Clock::now();   // ttft_ms and answer_ms share this
        double ttft_ms = 0.0;
        try {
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
                    std::printf("T %d\n", (int) t);
                    std::fflush(stdout);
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
        if (r.guessed > 0)   // MTP drafts: the ones guessed right of the total guesses made
            std::fprintf(stderr, ", drafts accepted %lld of %lld\n", (long long) r.guessed_right, (long long) r.guessed);
        else
            std::fprintf(stderr, "\n");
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
            d.batch_cached = now.batch_cached - before.batch_cached;
            d.batch_staged = now.batch_staged - before.batch_staged;
            d.arch = engine.arch_name();
            d.kv_fmt = hyper::dev_kv_format_name((int) engine.kv_format());
            d.kv_rot = engine.kv_rotate() ? 1 : 0;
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
            if (d.position > dev_run.max_pos) dev_run.max_pos = d.position;
            dev_run.arch = d.arch;
            dev_run.kv_fmt = d.kv_fmt;
            dev_run.kv_rot = d.kv_rot;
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
        // switch: the repeat lookup (only when it proposed).
        if (hyper::subsystem_log_enabled()) {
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

// The n most likely next tokens with their probabilities, to hold against another engine's on the same prompt.
void print_top(const float* logits, int n_vocab, int n) {
    std::vector<int> order((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[(size_t) i] = i;
    n = std::min(n, n_vocab);
    std::partial_sort(order.begin(), order.begin() + n, order.end(),
                      [logits](int a, int b) { return logits[a] > logits[b]; });
    const float top = logits[order[0]];
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) (logits[i] - top));
    std::fprintf(stderr, "top");
    for (int i = 0; i < n; ++i)
        std::fprintf(stderr, " %d:%.6g", order[(size_t) i], std::exp((double) (logits[order[(size_t) i]] - top)) / sum);
    std::fprintf(stderr, "\n");
}

int once(Session& ss, const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, long long max_new,
         const Sampling& s, int top_probs) {
    std::atomic<bool> stop{false};
    std::string out;
    const Session::Result r = ss.generate(
        ids, pictures, pad, -1, max_new, s, stop,
        [&](int32_t t) {
            if (top_probs > 0) print_top(ss.picked_from, ss.engine.n_vocab(), top_probs);
            out += (out.empty() ? "" : ",") + std::to_string(t);
        },
        [](int64_t, int64_t, double, bool) {});
    std::printf("%s\n", out.c_str());
    const hyper::Stats& st = ss.engine.stats();
    const double experts = (double) std::max<int64_t>(st.gpu_experts + st.cpu_experts, 1);
    std::fprintf(stderr,
                 "prompt %lld tokens %.1f tok/s, generated %lld tokens %.2f tok/s (%s); experts from VRAM %.1f%%, "
                 "CPU experts %.1f ms/token, router wait %.1f ms/token, %lld experts swapped into VRAM, "
                 "%lld left out, %lld of %lld guessed tokens right\n",
                 (long long) r.read, r.prompt_ms > 0 ? 1000.0 * (double) r.read / r.prompt_ms : 0.0,
                 (long long) r.produced, r.decode_ms > 0 ? 1000.0 * (double) (r.produced - 1) / r.decode_ms : 0.0,
                 r.finish, 100.0 * (double) st.gpu_experts / experts, st.cpu_ms / (double) std::max<int64_t>(st.tokens, 1),
                 st.route_wait_ms / (double) std::max<int64_t>(st.tokens, 1), (long long) st.swapped_experts,
                 (long long) st.tail_experts, (long long) r.guessed_right, (long long) r.guessed);
    return 0;
}

// --check-batch K: K prompts, the --tokens one without its first 0, 1, ... K-1 tokens, each answered greedily on
// its own and then all of them together in their own sequences (Engine::step()).  Returns 1 when a token differs.
int check_batch(Engine& engine, const std::vector<int32_t>& ids, int k, long long max_new) {
    const auto read = [&](const std::vector<int32_t>& p) {
        engine.reset();
        for (size_t i = 0; i < p.size(); i += (size_t) engine.max_rows()) {
            const int m = (int) std::min(p.size() - i, (size_t) engine.max_rows());
            engine.eval(p.data() + i, m, i + (size_t) m == p.size());
        }
        return (int32_t) hyper::most_likely(engine.logits(), engine.n_vocab());
    };
    std::vector<std::vector<int32_t>> want((size_t) k), got((size_t) k);
    std::vector<int> seqs((size_t) k);
    std::vector<int32_t> next((size_t) k);
    for (int j = 0; j < k; ++j) {
        const std::vector<int32_t> p(ids.begin() + j, ids.end());
        engine.bind(0);
        int32_t t = read(p);
        for (long long n = 0; n < max_new; ++n) {
            want[(size_t) j].push_back(t);
            engine.eval(&t, 1, true);
            t = (int32_t) hyper::most_likely(engine.logits(), engine.n_vocab());
        }
    }
    const Clock::time_point t0 = Clock::now();
    for (int j = 0; j < k; ++j) {
        seqs[(size_t) j] = j + 1;
        engine.bind(j + 1);
        next[(size_t) j] = read(std::vector<int32_t>(ids.begin() + j, ids.end()));
    }
    engine.bind(0);
    const double read_ms = ms_since(t0);
    const Clock::time_point t1 = Clock::now();
    // --batch-mtp: each sequence guesses the token after its next one, a step checks the guesses, and a sequence
    // that has its max_new tokens leaves the steps
    const bool guessing = engine.steps_guesses();
    long long steps = 0, offered = 0, right = 0;
    std::vector<int> live, kept;
    std::vector<int32_t> feed, guess;
    while (true) {
        live.clear();
        feed.clear();
        guess.clear();
        for (int j = 0; j < k; ++j)
            if ((long long) got[(size_t) j].size() < max_new) {
                got[(size_t) j].push_back(next[(size_t) j]);
                live.push_back(j + 1);
                feed.push_back(next[(size_t) j]);
            }
        if (live.empty()) break;
        if (guessing) {
            guess.resize(live.size());
            engine.draft_many(live.data(), feed.data(), (int) live.size(), guess.data());
            for (size_t i = 0; i < live.size(); ++i) {
                if ((long long) got[(size_t) live[i] - 1].size() >= max_new) guess[i] = -1;   // no token wanted after
                offered += guess[i] >= 0;
            }
            engine.step(live.data(), feed.data(), (int) live.size(), guess.data());
        } else {
            engine.step(live.data(), feed.data(), (int) live.size());
        }
        ++steps;
        kept.assign(live.size(), 1);
        for (size_t i = 0, row = 0; i < live.size(); ++i) {
            const size_t j = (size_t) live[i] - 1;
            int32_t t = (int32_t) hyper::most_likely(engine.logits_of((int) row), engine.n_vocab());
            const bool guessed = guessing && guess[i] >= 0;
            if (guessed && t == guess[i]) {
                got[j].push_back(t);
                kept[i] = 2;
                ++right;
                t = (int32_t) hyper::most_likely(engine.logits_of((int) row + 1), engine.n_vocab());
            }
            next[j] = t;
            row += guessed ? 2 : 1;
        }
        if (guessing) engine.keep_step(kept.data());
    }
    for (int j = 0; j < k; ++j) got[(size_t) j].resize((size_t) max_new);
    const double step_ms = ms_since(t1);
    if (guessing)
        std::fprintf(stderr, "check-batch: --batch-mtp: %lld steps, %lld of %lld guesses right\n", steps, right,
                     offered);
    int rc = 0;
    for (int j = 0; j < k; ++j) {
        size_t same = 0;
        while (same < want[(size_t) j].size() && want[(size_t) j][same] == got[(size_t) j][same]) ++same;
        std::fprintf(stderr, "check-batch: sequence %d: the first %zu of %lld tokens as on its own\n", j + 1, same,
                     max_new);
        if (same < want[(size_t) j].size()) rc = 1;
    }
    std::fprintf(stderr, "check-batch: %d prompts read in %.0f ms, %lld steps of %d tokens in %.0f ms (%.1f tok/s "
                         "together)\n",
                 k, read_ms, max_new, k, step_ms, step_ms > 0 ? 1000.0 * (double) (max_new * k) / step_ms : 0.0);
    return rc;
}

void usage() {
    std::fprintf(stderr,
                 "usage: hyper --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])\n"
                 "  --version              print hyper's version and the CUDA architectures it was built for, then exit\n"
                 "  --defaults             print the run defaults this binary was built with, one row a line, then exit\n"
                 "  --warm                 bring up the CUDA driver, the card's primary context and cuBLAS, then exit\n"
                 "                         (the lab runs it once at boot, so the first model load pays no wake stall)\n"
                 "  --max-context N        tokens the attention caches hold (default 8192)\n"
                 "  --threads N            CPU threads for the experts that are not in VRAM (default: 70%% of the usable\n"
                 "                         CPUs; all of them in a container with a CPU quota)\n"
                 "  --cpu-cores N|LIST     deprecated alias of --cpu-threads: its numbers are logical processors too\n"
                 "                         (Windows and Linux)\n"
                 "  --cpu-threads N|LIST   keep the process on logical processors: N is a count taken from the\n"
                 "                         highest numbered ones down, or a list and ranges of logical processor\n"
                 "                         numbers, as 4,6,8,10,12,14 or 4-15 (default: absent = off; a bare 0\n"
                 "                         is logical processor 0; Windows and Linux)\n"
                 "  --vram-reserve-mib N   VRAM left free beside the expert cache, 128 at least (default: a\n"
                 "                         sixty-fourth of the card, 128 to 768, or a thirty-second, 128 to 1024,\n"
                 "                         when the PC's free RAM is within 5 GiB of the model's files, and then\n"
                 "                         kept whole; else half of it after the first request)\n"
                 "  --phase-swap P,D       free VRAM the expert cache gives up for a prompt read of 2048 tokens\n"
                 "                         or more (P MiB) and fills back for the answer (D MiB): the experts leave\n"
                 "                         least used first and come back most used first, from the copy in RAM\n"
                 "                         (default: off; the cache keeps what it has for both)\n"
                 "  --vram-pool            claim the card's VRAM once at load (what is free but for the reserve above,\n"
                 "                         which is then the margin left outside), keep it for the whole run and move\n"
                 "                         it between the expert cache and the attention caches as the context grows\n"
                 "                         and shrinks, in 2 MiB pieces; nothing is given back to the card (needs VMM)\n"
                 "  --layer-split S        the model's layers across the CUDA devices this process sees, in their\n"
                 "                         order: S is auto (by each card's free VRAM) or the first layer of each\n"
                 "                         later card, as 20 or 20,30 (default: the first card alone)\n"
                 "  --expert-profile FILE  expert use counts: read to choose the cached experts, written back on\n"
                 "                         a clean exit only\n"
                 "  --no-gpu-experts       keep every routed expert on the CPU\n"
                 "  --any-node             on a PC with several NUMA nodes, let the CPU threads run on any of them\n"
                 "                         (default: on the node whose memory holds most of the experts)\n"
                 "  --window N             the most tokens that go through the model at once while an answer is\n"
                 "                         written: the one that is known and guesses at the ones after it, which\n"
                 "                         count when they turn out right (1 = no guesses; default 8, of which\n"
                 "                         the block guesses 3)\n"
                 "  --lookup N             older name for --ngram-match (default 3, 0 = never)\n"
                 "  --draft on|off         a separate draft head from --draft-model (default off; not with --mtp)\n"
                 "  --mtp on|off           the model's own draft block (default on where the file has one)\n"
                 "  --mtp-guesses N        most tokens the block may guess in a round (default 3, 0 to 7)\n"
                 "  --ngram on|off         the suffix lookup; independent of the block (default on)\n"
                 "  --ngram-guesses N      most tokens the suffix lookup may fill (default 7, 0 to 7)\n"
                 "  --ngram-match N        the shortest repeat worth proposing from (default 3, 0 = never)\n"
                 "  --no-draft             older name for --mtp off and --draft off\n"
                 "  --draft-model FILE     a file of the same model to take that block from, when --model has none;\n"
                 "                         for a file that carries its own draft block\n"
                 "  --draft-vocab N        the block guesses among the vocabulary's first N tokens (default:\n"
                 "                         all of it; 0 = all)\n"
                 "  --no-graphs            launch a token's kernels one by one (default: a layer's are recorded once\n"
                 "                         as a CUDA graph and replayed)\n"
                 "  --kv-whole             give the attention caches VRAM for the whole context at load (default: as\n"
                 "                         the conversation grows, the expert cache having the rest until then)\n"
                 "  --kv fmt               the K and V attention caches' format: q4_0 (ggml Q4_0 blocks:\n"
                 "                         about a quarter of the fp16 VRAM, slightly different answers),\n"
                 "                         q8_0 (ggml Q8_0 blocks: half the fp16 VRAM, slightly different\n"
                 "                         answers) or fp16.  q4_0 is the default; q8_0 and fp16 are\n"
                 "                         opt-in, and every supported family takes all three\n"
                 "  --kv-rotate            transform every KV head (K, V and the query) by the orthonormal Hadamard\n"
                 "                         matrix before it is stored, and the attention output back.  The scores are\n"
                 "                         unchanged; a head's outliers spread over every dimension, so q4_0 and q8_0\n"
                 "                         keep more of each value.  Off by default; no effect on fp16's exact values\n"
                 "  --expert-swaps N       while an answer is written, up to N experts it keeps using are on their way\n"
                 "                         into VRAM, in place of cached ones it uses less (default -1: every resident\n"
                 "                         slot may be in flight; 0 = the cache stays as it was loaded)\n"
                 "  --expert-policy P      classic: a fixed admission margin (the default, the record\n"
                 "                         build's rule); adaptive: the margin follows the session's own\n"
                 "                         reuse rhythm, a resident's tier and the cost of a copy\n"
                 "                         (adaptive only).  Neither drops an expert, only placement\n"
                 "  --expert-stage-mib N   the VRAM an adaptive policy may spend on experts it predicts the answer will\n"
                 "                         use, in MiB (default 0: no staging)\n"
                 "  --expert-admit R       the admission rule: v1 compares one CPU miss with one copy and forbids a\n"
                 "                         promotion when the serve is cheaper; v2 compares the copy's expected payback\n"
                 "                         (the expert's measured rhythm inside the half-life) with the CPU serve, so a\n"
                 "                         hot expert keeps moving in even when one copy costs more than one miss\n"
                 "  --expert-half-min N    the adaptive cache's shortest half-life, in written tokens (default 128)\n"
                 "  --expert-half-max N    its longest half-life, in written tokens (default 4096)\n"
                 "  --expert-half-step F   the most one step may move the half-life, a share of its value (default 0.25)\n"
                 "  --expert-adapt-every N written tokens between two inner adaptation steps (default 256)\n"
                 "  --expert-admit-margin F  a fixed v2 admission margin, 1 or more (default: set by the hit rate)\n"
                 "  --expert-margin F      the v1 eviction margin (default 1.25)\n"
                 "  --expert-hit-target P  the cache hit rate, in percent, adapt_half() steers toward: a low hit rate\n"
                 "                         lengthens the memory, a high one lets it follow the workload (default 0: off)\n"
                 "  --expert-stage-min-share P  the percent of the stage budget always usable, whatever the prediction\n"
                 "                         confidence (default 25)\n"
                 "  --ram-experts-mib N    hold N MiB of RAM for the experts outside VRAM, during answers too: the ones\n"
                 "                         used most lately; the rest stay in the file cache for other programs to take,\n"
                 "                         and are read back when a token needs them (default: all of them when they\n"
                 "                         fit in the RAM that is free, else what is free less 4 GiB; -1: every expert\n"
                 "                         the card does not hold, so the model is one set split between VRAM and RAM,\n"
                 "                         each expert resident once)\n"
                 "  --lock-experts         lock the experts outside VRAM in RAM, so the system cannot drop them from the\n"
                 "                         file cache when other programs want the memory (Linux: up to ulimit -l)\n"
                 "  --prompt-batch N       prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each\n"
                 "  --stage-mib N          VRAM the experts outside the cache pass through in a prompt batch (default\n"
                 "                         128 on an NVIDIA card where a longer read widens it, else 2048; never more\n"
                 "                         than a layer's experts take); with less, more of them are copied after the\n"
                 "                         layer has routed\n"
                 "  --stage-ahead N        from N tokens, a batch copies those experts before it routes (default 1024,\n"
                 "                         0 = never)\n"
                 "  --stage-read-mib N     a prompt read of several batches grows the staging buffer to N MiB (at\n"
                 "                         most a layer's experts) with VRAM the expert cache lends it until the\n"
                 "                         answer starts (default 2048 with the 128 MiB --stage-mib default; 0 = never)\n"
                 "  --cpu-share F          under that, the share of those experts the CPU computes meanwhile, the\n"
                 "                         ones the fewest tokens chose (default: as the times say; 0 = none)\n"
                 "  --prompt-cache N       checkpoints kept of a conversation (default 6; 0 = a prompt is read\n"
                 "                         from its start unless it goes on from the last token)\n"
                 "  --prompt-cache-every N a checkpoint every N prompt tokens, besides the one at a prompt's end\n"
                 "                         (default 2048, 0 = none)\n"
                 "  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns\n"
                 "                         without being read again (default 0 = off; auto: 40%% of the RAM free\n"
                 "                         once loaded, above the floor below, at most 8192)\n"
                 "  --conversation-cache-slots N        parked conversations at most (default 4)\n"
                 "  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)\n"
                 "  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default\n"
                 "                         2560)\n"
                 "  --pinned-session FILE  --serve: a session file (SAVE) whose conversation stays for the whole run,\n"
                 "                         a system prompt read once: a prompt that starts with it goes on from\n"
                 "                         its end, whatever took the engine since; it is never pushed out\n"
                 "  --batch N              N answers written together, each in a sequence of its own with its own\n"
                 "                         state and attention rows (default 0 = one at a time; at most 8);\n"
                 "                         --slots N is the same\n"
                 "  --batch-mtp            with --batch and a draft block: each answer written together guesses its\n"
                 "                         next token and the step checks it, a guess right gives two tokens\n"
                 "                         (HYPER_BATCH_MTP=1 does the same)\n"
                 "  --check-batch K        with --tokens and --batch K or more: K prompts answered on their own and\n"
                 "                         then together, compared token by token (takes --kv-whole, so the expert\n"
                 "                         cache stays as it is)\n"
                 "  --eos-ids ID,ID,...    tokens that end a reply (default: the GGUF's eos, eot and eom)\n"
                 "  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens (default greedy)\n"
                 "  --mmproj FILE          the model's picture projector, encoded in this process on the CPU (only the\n"
                 "                         architectures with a picture path accept it; --help names them)\n"
                 "  --images FILE          with --tokens: the prompt's pictures, as hyper-vision writes them\n"
                 "  --image-pad ID         the token whose runs in --tokens are the pictures' places, a token a row\n"
                 "  --dump-layers          print a checksum of every layer's stages to stderr\n"
                 "  --top-probs N          with --tokens: print the N most likely ids of every step to stderr\n"
                 "  --follow ID,ID,...     with --tokens: write these tokens in place of the ones picked, for\n"
                 "                         --top-probs of the same answer under other settings\n"
                 "  --tail-skip N          an expert outside VRAM that every token of a window ranks at place N+1\n"
                 "                         or later among its experts is left out: faster, and the answers move a\n"
                 "                         little (default 0 = none is; setup gives 2)\n"
                 "  --tail-skip auto       drop only in a decode call, only place 3 or later, and only under 6%% of\n"
                 "                         a token's experts' weight; a prompt read is exact (the setup default)\n"
                 "  --attn-requant TYPE    Inkling 2: its attention's matrices quantized again to TYPE (q5_0, q4_0\n"
                 "                         or iq4_nl) at load: fewer bytes a token, and the answers move a little\n"
                 "                         (default: the file's types; setup gives an 8 GB card q5_0).  Not a KV\n"
                 "                         format: the caches stay q4_0\n"
                 "  --loop-bf16            Inkling 2: its loop controllers' matrices in BF16, not F32: half the bytes\n"
                 "                         a token, on a lossy path (default off)\n"
                 "  --skip-weight F        in place of --tail-skip: an expert outside VRAM that every token of a\n"
                 "                         window weighs under F of its experts' weight is left out (default 0 = off)\n"
                 "  --cache-bias F         %s: a token's router scores get F added for each expert in VRAM\n"
                 "                         before it picks, as it comes a few at a time; the weights stay the\n"
                 "                         router's own: fewer experts on the CPU, and the answers move (default 0\n"
                 "                         = off)\n"
                 "environment: HYPER_ROUTE_TAIL_SKIP=N  in place of --tail-skip (0 turns it off)\n"
                 "environment: HYPER_FREEZE_EXPERTS=1  hold the split of the routed experts between the card\n"
                 "                         and the CPU still, so the same request gives the same greedy answer\n"
                 "                         bit for bit; with guesses on, add --window 1 for a repeat everywhere\n"
                 "environment: HYPER_SPEC_FIXED=1  make every speculative decision independent of measured time:\n"
                 "                         the block and the repeat are asked every round, every guess the window\n"
                 "                         allows is taken, and the window's width is the proposal's own (the\n"
                 "                         experts' split is frozen too; for a repeatable answer, add\n"
                 "                         HYPER_FREEZE_EXPERTS=1 to keep that line from being printed)\n"
                 "environment: HYPER_EXPERT_CACHE=v2  the second-generation cache (unset is v1); inside v2\n"
                 "                         HYPER_EXPERT_CACHE_LAYER=0, HYPER_EXPERT_CACHE_CONTEXT=0 and\n"
                 "                         HYPER_EXPERT_CACHE_PARTNER=0 each turn one predictor off for an A/B\n"
                 "environment: HYPER_EXPERT_PREFETCH=1  inside v2, predicted copies go through a fixed pool of\n"
                 "                         pinned buffers, each with its own copy stream, and the main stream waits on\n"
                 "                         a copy only where the expert is read (default off);\n"
                 "                         HYPER_EXPERT_PREFETCH_SLOTS=N sets the pool size (default 4, most 8)\n"
                 "environment: HYPER_EXPERT_ADMIT=v2  inside v2, admission is an expected-value decision in the\n"
                 "                         engine's measured units - expected host ms saved per byte against the\n"
                 "environment: the remaining arms this binary reads (unset keeps the compiled default)\n"
                 "environment: HYPER_ALLOW_PTX_JIT  read in platform\\device.cu:64; unset keeps the compiled default\n"
                 "environment: HYPER_B6_MMVQ_ROWS  (lab, default 0 = off): see native_mmvq_set_b6_rows\n"
                 "environment: HYPER_BLOCK_GUESS  A model that guesses its own block runs every layer for it, so on\n"
                 "                         one card. Off unless HYPER_BLOCK_GUESS=1: a call of a few tokens\n"
                 "                         costs about as much more as it has tokens, each with\n"
                 "environment: HYPER_CACHE_AFTER_ANSWER  On by default: a checkpoint at an answer's end lets the next turn\n"
                 "                         resume from the answer it just received instead of reading it again,\n"
                 "                         which is 0.6 s for 500 tokens and 2.4 s for 2,000. It\n"
                 "environment: HYPER_CARDS  a split's N parts on the devices there are, in turn, so that a split\n"
                 "                         is tried on one card\n"
                 "environment: HYPER_CARD_ROUTING  read in runtime\\engine.cpp:3888; unset keeps the compiled default\n"
                 "environment: HYPER_DBG_GDN  read in kernels\\verify_kernels.cu:1047; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_DEV_LOG  read in runtime\\dev_log.cpp:41; unset keeps the compiled default\n"
                 "environment: HYPER_DF_PDL  opt-in until the A/B says otherwise\n"
                 "environment: HYPER_EMULATE_CC  read in core\\emulate.hpp:17; unset keeps the compiled default\n"
                 "environment: HYPER_EXPDEC  read in kernels\\iq_kernels.cu:3310; unset keeps the compiled default\n"
                 "environment: HYPER_EXPDEC_D20  1: EXPDEC also for the IQ4_NL down (bench: no gain, default kernel)\n"
                 "environment: HYPER_EXPDEC_DOWN  read in kernels\\iq_kernels.cu:3318; unset keeps the compiled default\n"
                 "environment: HYPER_EXPDEC_DR  down rows per lane: 1, 2, 4 (Q2_0: R=4 wins on both cards)\n"
                 "environment: HYPER_EXPDEC_DRB  down rows per block (0 = auto)\n"
                 "environment: HYPER_EXPDEC_MINB  gate/up __launch_bounds__ min blocks: 2 (<= 128 regs) or 4 (<= 64)\n"
                 "environment: HYPER_EXPDEC_MINBLK  auto: the most rows per block that keep this many blocks\n"
                 "environment: HYPER_EXPDEC_R  gate/up rows per lane: 1, 2 (bench: R=1 wins on the 2080 Ti)\n"
                 "environment: HYPER_EXPDEC_RB  gate/up rows per block (0 = auto)\n"
                 "environment: HYPER_EXPERT_ADAPT_EVERY  read in runtime\\main.cpp:2628; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_ADMIT_MARGIN  read in runtime\\main.cpp:2632; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_HALF_MAX  read in runtime\\main.cpp:2620; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_HALF_MIN  read in runtime\\main.cpp:2616; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_HALF_STEP  read in runtime\\main.cpp:2624; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_HIT_TARGET  read in runtime\\main.cpp:2640; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_MARGIN  read in runtime\\main.cpp:2636; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_POLICY  the same switch as --expert-policy, for the lab and for a run\n"
                 "                         config.\n"
                 "environment: HYPER_EXPERT_STAGE_MIB  the staging budget, the same number as --expert-stage-mib, for the\n"
                 "                         lab.\n"
                 "environment: HYPER_EXPERT_STAGE_MIN_SHARE  read in runtime\\main.cpp:2644; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_TRACE  read in runtime\\engine.cpp:2955; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_V2  read in kernels\\iq_kernels.cu:4344; unset keeps the compiled default\n"
                 "environment: HYPER_EXPERT_V2K  read in kernels\\iq_kernels.cu:4362; unset keeps the compiled default\n"
                 "environment: HYPER_EXP_MODE  read in kernels\\iq_kernels.cu:4234; unset keeps the compiled default\n"
                 "environment: HYPER_FATTN_KEYS  read in kernels\\kernels.cu:4173; unset keeps the compiled default\n"
                 "environment: HYPER_FATTN_Q4  read in kernels\\kernels.cu:4152; unset keeps the compiled default\n"
                 "environment: HYPER_GDN_COMMIT_SPLIT  read in kernels\\verify_kernels.cu:1046; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_GDN_SPLIT  read in kernels\\verify_kernels.cu:1045; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_GROUPED_V1  read in kernels\\iq_kernels.cu:4296; unset keeps the compiled default\n"
                 "environment: HYPER_HIP_SWIGLU_FUSED  gfx906: the separate SwiGLU and q8_1 passes stay the default (the\n"
                 "                         A/B baseline); the RDNA one-pass kernel (bitwise the same) with\n"
                 "                         HYPER_HIP_SWIGLU_FUSED=1\n"
                 "environment: HYPER_HOLD_EXPERTS  read in runtime\\engine.cpp:4984; unset keeps the compiled default\n"
                 "environment: HYPER_HOLD_TRACE  read in runtime\\engine.cpp:5046; unset keeps the compiled default\n"
                 "environment: HYPER_IQ_STAGE_GRID  read in kernels\\iq_kernels.cu:2599; unset keeps the compiled default\n"
                 "environment: HYPER_IQ_STAGE_GRID_MMVQ  read in kernels\\iq_kernels.cu:2606; unset keeps the compiled default\n"
                 "environment: HYPER_KERNEL_TIER  read in kernels\\kernels.cu:2762; unset keeps the compiled default\n"
                 "environment: HYPER_KV_MMA  The tensor-core path is the default up to 16k keys: the A/B has it\n"
                 "                         5~7%% ahead of the register-blocked one there (the gap is widest on a\n"
                 "                         prompt batch of 8 queries) and level with it past\n"
                 "environment: HYPER_KV_REG  read in kernels\\kernels.cu:3892; unset keeps the compiled default\n"
                 "environment: HYPER_KV_ROTATE  read in runtime\\main.cpp:2580; unset keeps the compiled default\n"
                 "environment: HYPER_MMVQ_IL_Q3K  read in kernels\\native_mmvq.cu:3412; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_MMVQ_IL_ROWS  read in kernels\\native_mmvq.cu:3427; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_MMVQ_IL_T1  read in kernels\\native_mmvq.cu:3411; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_MMVQ_WAVE  ---- AMD (wave64) layout: one wavefront per R rows, four wavefronts\n"
                 "                         per block, the row's blocks strided over the 64 lanes exactly as the\n"
                 "                         CUDA kernels stride them over a block (kbx = lane /\n"
                 "environment: HYPER_MOE_PIPELINE  read in runtime\\engine.cpp:2044; unset keeps the compiled default\n"
                 "environment: HYPER_MOE_TIME  read in runtime\\engine.cpp:87; unset keeps the compiled default\n"
                 "environment: HYPER_MULTI_BLOCK_ARGMAX  read in kernels\\verify_kernels.cu:951; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_NO_MMVQ_ROWS2  read in kernels\\native_mmvq.cu:1486; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_NO_SPILL  read in cache\\spill.cpp:218; unset keeps the compiled default\n"
                 "environment: HYPER_NO_SUB16_GU  read in kernels\\iq_kernels.cu:2596; unset keeps the compiled default\n"
                 "environment: HYPER_OLD_IQ_MMVQ  keeps the per-column kernels (bitwise equal to the new ones; kept\n"
                 "                         for A/B timing)\n"
                 "environment: HYPER_POLICY_STATS  read in runtime\\engine.cpp:5207; unset keeps the compiled default\n"
                 "environment: HYPER_PREFETCH  read in runtime\\engine.cpp:5555; unset keeps the compiled default\n"
                 "environment: HYPER_PREFILL_HOST_RESIDUAL  staging slices set up above are kept for the whole read, so a\n"
                 "                         physical layer's experts are staged once even across groups. A\n"
                 "                         family with more than one stream and more calls than the\n"
                 "environment: HYPER_PREFILL_NVFP4  read in kernels\\mmq.cu:43; unset keeps the compiled default\n"
                 "environment: HYPER_Q2_WARP  read in kernels\\native_mmvq.cu:2820; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_Q4_SPLIT  read in kernels\\kernels.cu:3328; unset keeps the compiled default\n"
                 "environment: HYPER_Q4_SPLIT_KEYS  read in kernels\\kernels.cu:1487; unset keeps the compiled default\n"
                 "environment: HYPER_Q6P_GRID  read in kernels\\native_mmvq.cu:2379; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_Q6P_SELFTEST  bitwise check against the GGUF-layout kernels (1..4 columns) and\n"
                 "                         paired timings\n"
                 "environment: HYPER_Q6_PACKED  read in kernels\\native_mmvq.cu:2539; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_Q8_PACKED  read in kernels\\native_mmvq.cu:2504; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_READ_AHEAD  read in platform\\memory.cpp:271; unset keeps the compiled default\n"
                 "environment: HYPER_READ_PICTURES  read in runtime\\engine.cpp:1095; unset keeps the compiled default\n"
                 "environment: HYPER_READ_TIMING  one line with the prompt's phases, so a fixed cost is seen rather\n"
                 "                         than guessed at. Off by default and no clock is read when it is\n"
                 "                         unset.\n"
                 "environment: HYPER_ROUTER_SPIN  The router fence polls its event instead of letting the driver block\n"
                 "                         on it. A blocking wait that is not already satisfied costs a\n"
                 "                         scheduler quantum on Windows, and this fence runs once a\n"
                 "environment: HYPER_SLOTS_WARP  read in kernels\\native_mmvq.cu:3246; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_SM60_TABLE  Pascal GP100 (sm_60): mode 8 too, on by default (Tesla P100: bitwise\n"
                 "                         equal on the model's layers, the down projection 116 -> 94 us and\n"
                 "                         IQ3_S gate/up 360 -> 229 us in a 28-group VRAM call);\n"
                 "environment: HYPER_SM61_TABLE  Pascal with dp4a (sm_61): mode 8 as well, on by default (Tesla P40,\n"
                 "                         native_expert_bench on the IQ3_S pack's layers, an 18-group call at\n"
                 "                         2 tokens: IQ3_S 390 -> 255 us, IQ3_XXS 345 -> 252 us,\n"
                 "environment: HYPER_SM70_TABLE  PR 1401: Volta's mode 8 is opt-in until confirmed on a V100\n"
                 "environment: HYPER_SM75_EXP  Turing (sm_75): mode 4 (native_expert_bench, real Q2_0 rows of\n"
                 "                         Flash-Next, bitwise equal to mode 0 on an RTX 2080 Ti: 10 experts x\n"
                 "                         1 entry 47.3 -> 41.4 us, 30 x 1 120.2 -> 100.2 us); the\n"
                 "environment: HYPER_SM75_IL  Pascal (sm_60, GP100): the same interleaved kernels (bitwise equal\n"
                 "                         to native_mmvq's, mmvq_il_parity), its own table kIlRows_60.\n"
                 "                         HYPER_SM60_TABLE=0 keeps native_mmvq's kernels on a P100; any\n"
                 "environment: HYPER_SM75_PERF  read in core\\sm75_series.hpp:27; unset keeps the compiled default\n"
                 "environment: HYPER_SPEC_TRACE  one line a round with what the gate weighed. Off by default; a\n"
                 "                         probe, not a clock.\n"
                 "environment: HYPER_SPLIT_MOE  read in runtime\\engine.cpp:128; unset keeps the compiled default\n"
                 "environment: HYPER_STAGED_TILES  read in runtime\\engine.cpp:3946; unset keeps the compiled default\n"
                 "environment: HYPER_STAGE_AB  read in experts\\stage_plan.hpp:19; unset keeps the compiled default\n"
                 "environment: HYPER_STREAM_STAGE  read in runtime\\engine.cpp:3916; unset keeps the compiled default\n"
                 "environment: HYPER_SUBSYSTEM_DEBUG  read in runtime\\subsystem_log.hpp:21; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_SUBSYSTEM_LOG  read in runtime\\subsystem_log.hpp:15; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_TSUM  the sums as one transposed butterfly per warp (s26_tsum.cuh; bitwise\n"
                 "                         the same values)\n"
                 "environment: HYPER_VMM_SETTLE  read in runtime\\engine.cpp:1369; unset keeps the compiled default\n"
                 "environment: HYPER_WARM  reads the windows with PrefetchVirtualMemory instead of ReadFile:\n"
                 "                         same pages, one syscall a window. Default: read and touch a window\n"
                 "                         at a time. HYPER_WARM=twopass keeps the old whole-range\n"
                 "environment: HYPER_WINDOW_HALVES  read in runtime\\halves_policy.hpp:34; unset keeps the compiled\n"
                 "                         default\n"
                 "environment: HYPER_WIN_CHECK  read in runtime\\engine.cpp:8497; unset keeps the compiled default\n"
                 "                         resident's - instead of a fixed density margin (default: the margin)\n",
                 kv_format_help(KvFmt::kQ4_0).c_str(), kv_format_help(KvFmt::kQ8_0).c_str(),
                 cache_bias_help().c_str());
}

}  // namespace

// Windows holds the threads of a process it takes for background work to the efficiency cores (power throttling):
// on a laptop with both kinds an answer after a long prompt came at 39 tokens/s where 58.  serve/winjob.py takes the
// engines the server starts out of it; this does the same for an engine anything else starts.
void no_power_throttling() {
#ifdef _WIN32
    for (const ULONG speed_and_timer : {0x1ul | 0x4ul, 0x1ul}) {   // Windows 10 knows the first bit only
        PROCESS_POWER_THROTTLING_STATE off{PROCESS_POWER_THROTTLING_CURRENT_VERSION, speed_and_timer, 0};
        if (SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &off, sizeof(off))) return;
    }
#endif
}

// --cpu-threads: keep the process on logical processors, so that a worker thread can avoid the SMT
// sibling of another worker.  --cpu-cores is the same flag under a deprecated name.  The value is a
// count, taken from the highest numbered logical processors down, or a list and ranges of logical
// processor numbers.  A pin only narrows the mask the process already has: it never widens onto a
// processor the launcher or the OS did not allow.  This runs once, in main, before the engine makes
// any thread: the process affinity covers every thread made afterwards, so no thread is pinned by
// hand.  With no pin flag the process mask is left untouched and nothing is printed.
void apply_cpu_affinity(const std::string& cores_spec, const std::string& threads_spec) {
    const bool alias = !cores_spec.empty();
    if (alias && !threads_spec.empty()) {
        std::fprintf(stderr,
                     "hyper: CPU affinity: --cpu-cores and --cpu-threads cannot both be given, left as it is\n");
        return;
    }
    const std::string& spec = alias ? cores_spec : threads_spec;
    if (spec.empty()) return;
    if (alias)
        std::fprintf(stderr, "hyper: CPU affinity: --cpu-cores is deprecated, its list names logical processors "
                             "like --cpu-threads\n");
#if defined(_WIN32)
    // SetProcessAffinityMask speaks of the process's own group only.  More than one group is refused
    // rather than guessed.
    {
        USHORT groups = 0;
        GetProcessGroupAffinity(GetCurrentProcess(), &groups, nullptr);
        if (groups == 0) groups = 1;
        // the API is known to count the WORD array twice, so give it room for both readings
        std::vector<WORD> list(2 * (size_t) groups);
        if (!GetProcessGroupAffinity(GetCurrentProcess(), &groups, list.data()) || groups != 1) {
            std::fprintf(stderr, "hyper: CPU affinity: the process is in several processor groups, left as it is\n");
            return;
        }
    }
    // The mask the process has now may already be narrowed by the launcher or the OS.  A pin only
    // chooses inside it: it never widens the mask onto a processor the process may not use.
    DWORD_PTR proc = 0, sys = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys) || proc == 0) {
        std::fprintf(stderr, "hyper: CPU affinity: the process mask cannot be read, left as it is\n");
        return;
    }
    std::vector<int> available;
    for (int lp = 0; lp < (int) (8 * sizeof(DWORD_PTR)); ++lp)
        if ((proc >> lp) & 1) available.push_back(lp);
    if (available.empty()) {
        std::fprintf(stderr, "hyper: CPU affinity: the process may use no logical processor, left as it is\n");
        return;
    }
    std::vector<int> chosen;
    std::string why;
    if (!hyper::hostcli::parse_cpu_pin(spec, available, chosen, &why) ||
        !hyper::hostcli::narrow_to_allowed(available, chosen, &why)) {
        std::fprintf(stderr, "hyper: CPU affinity: %s\n", why.c_str());
        return;
    }
    DWORD_PTR mask = 0;
    std::string list;
    for (const int lp : chosen) {
        mask |= (DWORD_PTR) 1 << lp;
        if (!list.empty()) list += ",";
        list += std::to_string(lp);
    }
    if ((mask & ~proc) != 0) {
        std::fprintf(stderr, "hyper: CPU affinity: a chosen processor is outside the process mask, left as it is\n");
        return;
    }
    if (!SetProcessAffinityMask(GetCurrentProcess(), mask)) {
        std::fprintf(stderr, "hyper: CPU affinity: the system refused the mask, left as it is\n");
        return;
    }
    std::fprintf(stderr, "hyper: CPU affinity: logical %s, %d of the %d processors this process may use, %d left\n",
                 list.c_str(), (int) chosen.size(), (int) available.size(),
                 (int) available.size() - (int) chosen.size());
#elif defined(__linux__)
    // The mask set here is inherited by every thread made afterwards, so the pool, the stagers and
    // the host loop all follow it.
    cpu_set_t allowed_set;
    CPU_ZERO(&allowed_set);
    if (sched_getaffinity(0, sizeof allowed_set, &allowed_set) != 0) {
        std::fprintf(stderr, "hyper: CPU affinity: the CPU topology cannot be read, left as it is\n");
        return;
    }
    std::vector<int> available;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &allowed_set)) available.push_back(c);
    std::vector<int> chosen;
    std::string why;
    if (!hyper::hostcli::parse_cpu_pin(spec, available, chosen, &why) ||
        !hyper::hostcli::narrow_to_allowed(available, chosen, &why)) {
        std::fprintf(stderr, "hyper: CPU affinity: %s\n", why.c_str());
        return;
    }
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::string list;
    for (const int lp : chosen) {
        CPU_SET(lp, &mask);
        if (!list.empty()) list += ",";
        list += std::to_string(lp);
    }
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask) && !CPU_ISSET(c, &allowed_set)) {
            std::fprintf(stderr,
                         "hyper: CPU affinity: a chosen processor is outside the process mask, left as it is\n");
            return;
        }
    }
    if (sched_setaffinity(0, sizeof mask, &mask) != 0) {
        std::fprintf(stderr, "hyper: CPU affinity: the system refused the mask, left as it is\n");
        return;
    }
    std::fprintf(stderr, "hyper: CPU affinity: logical %s, %d of the %d processors this process may use, %d left\n",
                 list.c_str(), (int) chosen.size(), (int) available.size(),
                 (int) available.size() - (int) chosen.size());
#else
    // Not Windows, not Linux: no pin is offered here.
    (void) spec;
    (void) cores_spec;
    (void) threads_spec;
    std::fprintf(stderr, "hyper: CPU affinity: no pin on this system, left as it is\n");
#endif
}

int main(int argc, char** argv) {
    install_stop_handlers();
    no_power_throttling();
    Options o;
    CacheFlags cache;
    Sampling s;
    bool want_serve = false;
    long long max_new = 32;
    int top_probs = 0, ngram_match = 3, mtp_guesses = 3, ngram_guesses = 7, image_pad = -1, check = 0;
    bool mtp_on = true, draft_head_on = false, ngram_on = true;
    std::string images, pinned, cpu_cores, cpu_threads;
    std::vector<int32_t> ids, eos, follow;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "hyper: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--version" || a == "-V") {
            std::printf("hyper %s\nbuild %s\ncuda arch %s\n", HYPER_VERSION, HYPER_BUILD_ID, hyper::core::compiled_gpu_archs());
            return 0;
        }
        // --warm: bring up the CUDA driver, the card's primary context and cuBLAS, then exit.  The lab runs it once at
        // boot: on a laptop the first CUDA context of a Windows session wakes the discrete card and loads the driver
        // libraries, which the first model otherwise pays for as a long stall on the load screen.
        if (a == "--warm") {
            const auto t0 = Clock::now();
            const cudaError_t up = cudaFree(0);
            if (up != cudaSuccess) {
                std::fprintf(stderr, "hyper: warm: the card did not start (%s)\n", cudaGetErrorString(up));
                return 1;
            }
            cudaStream_t stream = nullptr;
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess || !stream) {
                std::fprintf(stderr, "hyper: warm: no stream for the card\n");
                return 1;
            }
            void* blas = hyper::blas_create(stream);
            if (blas) hyper::blas_destroy(blas);
            cudaDeviceSynchronize();
            cudaStreamDestroy(stream);
            std::fprintf(stderr, "hyper: warm: card and cuBLAS ready in %.1f s\n", ms_since(t0) / 1000.0);
            return 0;
        }
        // --defaults: print the run defaults this binary was built with, one row a line, then exit.  A lab
        // newer than the binary reads them here instead of its own tables, so an older engine still starts.
        if (a == "--defaults") {
            hyper::cli::print_defaults();
            return 0;
        }
        if (a == "--model") o.model = val();
        else if (a == "--mmproj") o.mmproj = val();
        else if (a == "--serve") want_serve = true;
        else if (a == "--max-context") o.max_context = std::atoi(val());
        else if (a == "--threads") o.threads = std::atoi(val());
        else if (a == "--cpu-cores") cpu_cores = val();
        else if (a == "--cpu-threads") cpu_threads = val();
        else if (a == "--vram-reserve-mib") o.vram_reserve_mib = std::atoi(val());
        else if (a == "--phase-swap") {   // P,D: free VRAM a prompt read keeps, and one an answer keeps
            const std::string v = val();
            const size_t c = v.find(',');
            if (c == std::string::npos) {
                std::fprintf(stderr, "hyper: --phase-swap takes P,D: MiB free for a prompt read and for an answer\n");
                return 2;
            }
            o.phase_prefill_mib = std::atoi(v.substr(0, c).c_str());
            o.phase_decode_mib = std::atoi(v.c_str() + c + 1);
            if (o.phase_prefill_mib < 0 || o.phase_decode_mib < 0) {
                std::fprintf(stderr, "hyper: --phase-swap: both numbers are 0 or more\n");
                return 2;
            }
        }
        else if (a == "--vram-pool") o.vram_pool = true;
        else if (a == "--expert-profile") o.profile = val();
        else if (a == "--pinned-session") pinned = val();
        else if (a == "--no-gpu-experts") o.gpu_experts = false;
        else if (a == "--any-node") o.stay_near = false;
        else if (a == "--lock-experts") o.lock_experts = true;
        else if (a == "--no-graphs") o.graphs = false;
        else if (a == "--kv-whole") o.kv_grow = false;
        else if (a == "--kv-rotate") o.kv_rotate = true;
        else if (a == "--kv") {
            const std::string fmt = val();
            o.kv_given = true;
            if (fmt == "fp16") o.kv_format = KvFmt::kFp16;
            else if (fmt == "q8_0") o.kv_format = KvFmt::kQ8_0;
            else if (fmt == "q4_0") o.kv_format = KvFmt::kQ4_0;
            else if (fmt == "int8") o.kv_format = KvFmt::kInt8;
            else if (fmt == "int8k") o.kv_format = KvFmt::kInt8K;
            else {
                std::fprintf(stderr, "hyper: --kv %s: unknown format (use fp16, q8_0, q4_0, int8 or int8k)\n",
                             fmt.c_str());
                std::exit(2);
            }
        }
        else if (a == "--window") o.window = std::atoi(val());
        // Three separate drafters: --mtp is the model's block, --draft is a separate head (needs --draft-model),
        // --ngram is the suffix lookup.  A model runs one block at most, so the two block sources are exclusive.
        else if (a == "--mtp") {
            const std::string v = val();
            mtp_on = !(v == "off" || v == "0" || v == "no");
        } else if (a == "--draft") {
            const std::string v = val();
            draft_head_on = !(v == "off" || v == "0" || v == "no");
        } else if (a == "--ngram") {
            const std::string v = val();
            ngram_on = !(v == "off" || v == "0" || v == "no");
        } else if (a == "--mtp-guesses") {
            mtp_guesses = std::atoi(val());
            if (mtp_guesses < 0 || mtp_guesses > 7) {
                std::fprintf(stderr, "hyper: --mtp-guesses is 0 to 7\n");
                return 2;
            }
        } else if (a == "--ngram-guesses") {
            ngram_guesses = std::atoi(val());
            if (ngram_guesses < 0 || ngram_guesses > 7) {
                std::fprintf(stderr, "hyper: --ngram-guesses is 0 to 7\n");
                return 2;
            }
        } else if (a == "--ngram-match" || a == "--lookup") {
            ngram_match = std::atoi(val());
            if (ngram_match < 0) {
                std::fprintf(stderr, "hyper: --ngram-match is 0 or more\n");
                return 2;
            }
        } else if (a == "--no-draft") {
            mtp_on = false;
            draft_head_on = false;
        }
        else if (a == "--draft-model") o.draft_model = val();
        else if (a == "--expert-swaps") o.expert_swaps = std::atoi(val());
        else if (a == "--expert-policy") {
            const std::string v = val();
            if (v == "adaptive" || v == "1") o.expert_policy = 1;
            else if (v == "classic" || v == "0") o.expert_policy = 0;
            else {
                std::fprintf(stderr, "hyper: --expert-policy is classic or adaptive\n");
                return 2;
            }
        }
        else if (a == "--expert-stage-mib") {
            o.expert_stage_mib = std::atoi(val());
            if (o.expert_stage_mib < 0) {
                std::fprintf(stderr, "hyper: --expert-stage-mib is 0 or more\n");
                return 2;
            }
        }
        else if (a == "--expert-admit") {
            const std::string v = val();
            if (v == "v2" || v == "2" || v == "adaptive") o.expert_admit = 1;
            else if (v == "v1" || v == "1" || v == "classic") o.expert_admit = 0;
            else {
                std::fprintf(stderr, "hyper: --expert-admit is v1 or v2\n");
                return 2;
            }
        }
        else if (a == "--ram-experts-mib") o.ram_experts_mib = std::atoll(val());
        else if (a == "--expert-half-min") o.expert_half_min = (float) std::atof(val());
        else if (a == "--expert-half-max") o.expert_half_max = (float) std::atof(val());
        else if (a == "--expert-half-step") o.expert_half_step = (float) std::atof(val());
        else if (a == "--expert-adapt-every") o.expert_adapt_every = std::atoll(val());
        else if (a == "--expert-admit-margin") o.expert_admit_margin = (float) std::atof(val());
        else if (a == "--expert-margin") o.expert_margin = (float) std::atof(val());
        else if (a == "--expert-hit-target") o.expert_hit_target = (float) std::atof(val());
        else if (a == "--expert-stage-min-share") o.expert_stage_min_share = std::atoi(val());
        else if (a == "--tail-skip") {
            const std::string v = val();
            if (v == "auto") {
                o.tail_skip_auto = true;
                o.tail_skip = 0;
            } else {
                o.tail_skip_auto = false;
                o.tail_skip = std::atoi(v.c_str());
            }
        }
        else if (a == "--attn-requant") o.attn_requant = val();
        else if (a == "--loop-bf16") o.loop_bf16 = true;
        else if (a == "--skip-weight") o.skip_weight = (float) std::atof(val());
        else if (a == "--cache-bias") o.cache_bias = (float) std::atof(val());
        else if (a == "--layer-split") o.layer_split = val();
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(val());
        else if (a == "--batch-mtp") o.batch_mtp = true;
        else if (a == "--check-batch") check = std::atoi(val());
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(val());
        else if (a == "--prompt-batch") o.prompt_batch = std::atoi(val());
        else if (a == "--stage-mib") o.stage_mib = std::atoi(val());
        else if (a == "--stage-ahead") o.stage_ahead = std::atoi(val());
        else if (a == "--stage-read-mib") o.stage_read_mib = std::atoi(val());
        else if (a == "--cpu-share") o.cpu_share = (float) std::atof(val());
        else if (a == "--prompt-cache") cache.o.checkpoints = std::atoi(val());
        else if (a == "--prompt-cache-every") cache.o.every = std::atoll(val());
        else if (a == "--conversation-cache-mib") {
            const std::string v = val();
            cache.park_auto = v == "auto";
            cache.o.park_mib = cache.park_auto ? 0 : std::atoll(v.c_str());
        }
        else if (a == "--conversation-cache-slots") cache.o.park_slots = std::atoi(val());
        else if (a == "--conversation-cache-min-tokens") cache.o.park_min = std::atoll(val());
        else if (a == "--conversation-cache-min-free-mib") cache.min_free_mib = std::atoll(val());
        else if (a == "--dump-layers") o.dump = true;
        else if (a == "--images") images = val();
        else if (a == "--image-pad") image_pad = std::atoi(val());
        else if (a == "--top-probs") top_probs = std::atoi(val());
        else if (a == "--max-new") max_new = std::atoll(val());
        else if (a == "--temperature") s.temperature = std::strtof(val(), nullptr);
        else if (a == "--top-k") s.top_k = std::atoi(val());
        else if (a == "--top-p") s.top_p = std::strtof(val(), nullptr);
        else if (a == "--min-p") s.min_p = std::strtof(val(), nullptr);
        else if (a == "--seed") s.seed = std::strtoull(val(), nullptr, 10);
        else if (a == "--tokens" || a == "--eos-ids" || a == "--follow") {
            if (!parse_ids(val(), a == "--tokens" ? ids : a == "--eos-ids" ? eos : follow)) {
                std::fprintf(stderr, "hyper: %s takes token ids separated by commas\n", a.c_str());
                return 2;
            }
        } else {
            if (a != "--help" && a != "-h") { std::fprintf(stderr, "hyper: unknown option %s\n", a.c_str()); usage(); return 2; }
            usage();
            return 0;
        }
    }
    // Which block, if any, may guess.  A model runs its own MTP block or a separate draft head, never both; the
    // suffix lookup is independent and works with either, or with neither.
    if (draft_head_on && o.draft_model.empty()) {
        std::fprintf(stderr, "hyper: --draft on needs a draft head file (--draft-model)\n");
        return 2;
    }
    if (draft_head_on && mtp_on) {
        std::fprintf(stderr, "hyper: a draft head and the model's MTP cannot both be on; add --mtp off\n");
        return 2;
    }
    o.draft = o.draft_model.empty() ? mtp_on : draft_head_on;
    if (o.model.empty() || (!want_serve && ids.empty()) || max_new < 1) {
        usage();
        return 2;
    }
    if (o.batch < 0 || o.batch > 8 || check < 0 || check > o.batch || (check > 0 && (int) ids.size() <= check)) {
        std::fprintf(stderr, "hyper: --batch takes 0 to 8, and --check-batch at most --batch prompts, each "
                             "with tokens left of --tokens\n");
        return 2;
    }
    if (const char* v = std::getenv("HYPER_BATCH_MTP"); v && std::string(v) == "1") o.batch_mtp = true;
    // The KV head's Hadamard rotation, also as a flag: =1 turns it on, =0 leaves it off.
    if (const char* v = std::getenv("HYPER_KV_ROTATE"); v && std::string(v) == "1") o.kv_rotate = true;
    // --check-batch: K sequences growing together would take VRAM from the expert cache that the single runs had,
    // and an expert moved to the CPU rounds differently (issue 55).  Their attention rows get VRAM at load instead.
    if (check > 0) o.kv_grow = false;
    // over --tail-skip, as Hyper's engine reads it: =0 turns a model's default off
    if (const char* v = std::getenv("HYPER_ROUTE_TAIL_SKIP")) {
        const std::string s = v;
        if (s == "auto") {
            o.tail_skip_auto = true;
            o.tail_skip = 0;
        } else {
            o.tail_skip_auto = false;
            o.tail_skip = std::atoi(v);
        }
    }
    // On by default: a checkpoint at an answer's end lets the next turn resume from the answer it just received
    // instead of reading it again, which is 0.6 s for 500 tokens and 2.4 s for 2,000.  It costs one more state in
    // the ring, and after_answer() keeps the ring's count and the host's min-free rule.  HYPER_CACHE_AFTER_ANSWER=0
    // is the control arm.
    cache.after_answer = hyper::cache_after_answer_enabled(std::getenv("HYPER_CACHE_AFTER_ANSWER"));
    // HYPER_EXPERT_POLICY=adaptive: the same switch as --expert-policy, for the lab and for a run config.
    if (const char* v = std::getenv("HYPER_EXPERT_POLICY")) {
        const std::string s = v;
        if (s == "adaptive" || s == "1") o.expert_policy = 1;
        else if (s == "classic" || s == "0") o.expert_policy = 0;
    }
    // HYPER_EXPERT_STAGE_MIB: the staging budget, the same number as --expert-stage-mib, for the lab.
    if (const char* v = std::getenv("HYPER_EXPERT_STAGE_MIB")) o.expert_stage_mib = std::atoi(v);
    // HYPER_EXPERT_ADMIT=v2: the same choice as --expert-admit, for a run config or a same-binary A/B.
    if (const char* v = std::getenv("HYPER_EXPERT_ADMIT")) {
        const std::string s = v;
        if (s == "v2" || s == "2" || s == "adaptive") o.expert_admit = 1;
        else if (s == "v1" || s == "1" || s == "classic") o.expert_admit = 0;
    }
    // The adaptive cache's geometry, each the env twin of its --expert-* flag, so a run config can carry it
    // without a new argv token.  A value of 0 is "leave the policy's default", never a real setting.
    if (const char* v = std::getenv("HYPER_EXPERT_HALF_MIN")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_half_min = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_HALF_MAX")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_half_max = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_HALF_STEP")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_half_step = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_ADAPT_EVERY")) {
        const long long n = std::atoll(v);
        if (n > 0) o.expert_adapt_every = n;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_ADMIT_MARGIN")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_admit_margin = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_MARGIN")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_margin = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_HIT_TARGET")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_hit_target = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_STAGE_MIN_SHARE")) {
        const int n = std::atoi(v);
        if (n > 0) o.expert_stage_min_share = n;
    }
    // HYPER_EXPERT_CACHE=v2: the second-generation cache counters and code paths.  Unset, or any value but
    // v2 / 2, keeps today's v1.  v2 changes no residency decision in this build.
    if (const char* v = std::getenv("HYPER_EXPERT_CACHE")) {
        const std::string gen = v;
        o.expert_cache = (gen == "v2" || gen == "2") ? 2 : 1;
    }
    const long long most = 1LL << 24;   // MiB: 16 TiB
    if (cache.o.checkpoints < 0 || cache.o.every < 0 || cache.o.park_mib < 0 || cache.o.park_mib > most ||
        cache.o.park_slots < 0 || cache.o.park_slots > 1024 || cache.o.park_min < 0 || cache.min_free_mib < 0 ||
        cache.min_free_mib > most) {
        std::fprintf(stderr, "hyper: a cache option is negative or too large\n");
        return 2;
    }

    apply_cpu_affinity(cpu_cores, cpu_threads);   // before Engine::open: its first thread must be born in the mask

    std::unique_ptr<Engine> loaded;
    std::unique_ptr<VisionEncoder> vision;
    try {
        // What this binary carries against the card in front of it, in one line: the version, the architectures the
        // build recorded, and the card's own capability.  gpu_arch_problem() is the one refusal sentence below; it
        // answers "" when the card can run this binary or the build recorded no list (native / all).
        const hyper::core::DeviceInfo dev = hyper::core::device_info(0);
        const char* built = hyper::core::compiled_gpu_archs();
        const int card = dev.cc_major * 10 + dev.cc_minor;
        if (built[0] != '\0')
            std::fprintf(stderr, "hyper %s, built for sm_%s; this card is sm_%d (%s)\n", HYPER_VERSION, built, card,
                         dev.name.c_str());
        else
            std::fprintf(stderr, "hyper %s, built for an unrecorded architecture; this card is sm_%d (%s)\n",
                         HYPER_VERSION, card, dev.name.c_str());
        // The driver must understand the CUDA version this binary was built against; below it, the first kernel
        // launch fails with a runtime error that names no version.  Say both numbers before loading a model.
        {
            int driver = 0, runtime = 0;
            if (cudaDriverGetVersion(&driver) == cudaSuccess && cudaRuntimeGetVersion(&runtime) == cudaSuccess &&
                driver < runtime) {
                throw std::runtime_error(
                    "the NVIDIA driver supports CUDA " + std::to_string(driver / 1000) + "." +
                    std::to_string(driver % 1000 / 10) + ", but this engine was built against CUDA " +
                    std::to_string(runtime / 1000) + "." + std::to_string(runtime % 1000 / 10) +
                    "; update the driver for this card");
            }
        }
        if (const std::string why = hyper::core::gpu_arch_problem(0); !why.empty())
            throw std::runtime_error(why);
        // The lane says what this card can do, so a slow or a fallback run is explained before it starts
        // rather than after the first token.  A card the engine has no lane for cannot be trusted with the
        // rest of the startup, even when the build carried PTX for it.
        {
            const std::string lane = hyper::core::gpu_lane_line(card);
            if (!lane.empty()) std::fprintf(stderr, "hyper: lane: %s\n", lane.c_str());
            const std::string note = hyper::core::gpu_lane_note(card);
            if (!note.empty()) std::fprintf(stderr, "hyper: sm_%d: %s\n", card, note.c_str());
            const std::string stop = hyper::core::gpu_start_problem({card, 0, dev.free_bytes, dev.total_bytes});
            if (!stop.empty()) throw std::runtime_error(stop);
        }
        const Clock::time_point t0 = Clock::now();
        loaded = Engine::open(o);
        Engine& engine = *loaded;
        // HYPER_SPEC_FIXED makes the speculative policy take no decision from measured time, so a round's row
        // counts repeat.  The expert split decides a layer's sums, so it must be held still as well or the answer
        // still moves: ask for it here when the operator did not.
        if (std::getenv("HYPER_SPEC_FIXED") != nullptr && std::getenv("HYPER_FREEZE_EXPERTS") == nullptr) {
            std::fprintf(stderr, "hyper: HYPER_SPEC_FIXED=1 also freezes the experts' split (HYPER_FREEZE_EXPERTS); "
                                 "without it the same answer does not repeat\n");
            engine.ask_freeze_experts();
        }
        if (!o.mmproj.empty()) {
            const Clock::time_point vt0 = Clock::now();
            const std::string projector = hyper::vision_projector(engine.arch_name());
            vision = std::make_unique<VisionEncoder>(o.mmproj, engine.arch_name(), projector, engine.n_embd(),
                                                     engine.threads());
            std::fprintf(stderr, "hyper: pictures ready: %s projector, %d values a token, on the CPU, in %.1f s\n",
                         vision->projector().c_str(), vision->n_embd(), ms_since(vt0) / 1000.0);
        }
        std::fprintf(stderr, "hyper: loaded in %.1f s; %d of %d routed experts in VRAM (%.1f GiB), %d CPU threads\n",
                     ms_since(t0) / 1000.0, engine.cached_experts(), engine.total_experts(), engine.cached_gib(),
                     engine.threads());
        if (engine.ram_experts_mib() >= 0)
            std::fprintf(stderr, "hyper: %lld MiB of RAM for the %.1f GiB of experts outside VRAM; the others "
                                 "come from the file cache when a token needs them (--ram-experts-mib, -1 for all)\n",
                         (long long) engine.ram_experts_mib(), engine.outside_gib());
        if (o.cache_bias > 0)
            std::fprintf(stderr, "hyper: cache bias %.2f: a token that comes a few at a time routes with %.2f "
                                 "added to the score of each expert in VRAM; the weights stay the router's own\n",
                         o.cache_bias, o.cache_bias);
        if (o.skip_weight > 0)
            std::fprintf(stderr, "hyper: skip weight %.3f: an expert outside VRAM that every token of a window "
                                 "weighs under %.1f%% of its experts' weight is left out (in place of --tail-skip)\n",
                         o.skip_weight, 100.0 * o.skip_weight);
        else if (o.tail_skip_auto)
            std::fprintf(stderr, "hyper: tail skip auto: a decode call leaves out an expert outside VRAM at place "
                                 "%d or later that every token weighs under %.0f%%; a prompt read is exact; "
                                 "HYPER_ROUTE_TAIL_SKIP=0 turns it off\n",
                         hyper::core::kTailAutoMinPlace + 1, 100.0f * hyper::core::kTailAutoShare);
        else if (o.tail_skip > 0)
            std::fprintf(stderr, "hyper: tail skip %d: an expert outside VRAM that every token of a window ranks "
                                 "at place %d or later among its experts is left out; HYPER_ROUTE_TAIL_SKIP=0 turns "
                                 "it off\n",
                         o.tail_skip, o.tail_skip + 1);
        if (o.expert_swaps == 0)
            std::fprintf(stderr, "hyper: expert swaps 0: the cache stays as it was loaded, so an expert the "
                                 "answer asks for that is not in it comes from RAM or the disk\n");
        if (o.expert_policy != 0)
            std::fprintf(stderr, "hyper: expert cache policy: adaptive (the residency margin follows the session; "
                                 "HYPER_EXPERT_POLICY=classic turns it off)\n");
        std::fprintf(stderr, "hyper: expert cache %s\n",
                     o.expert_cache >= 2 ? "v2 (second-generation counters; HYPER_EXPERT_CACHE=unset is v1)"
                                         : "v1");
        if (o.expert_policy != 0 && o.expert_stage_mib > 0)
            std::fprintf(stderr, "hyper: expert stage budget %d MiB: the policy may let in an expert it predicts "
                                 "before the answer routes to it\n", o.expert_stage_mib);
        else if (o.expert_policy == 0 && o.expert_stage_mib > 0)
            std::fprintf(stderr, "hyper: expert staging needs --expert-policy adaptive; the %d MiB budget is "
                                 "ignored\n", o.expert_stage_mib);
        if (o.expert_admit != 0 && o.expert_policy == 0)
            std::fprintf(stderr, "hyper: --expert-admit needs --expert-policy adaptive; the choice is ignored\n");
        // Pages on another node than the threads are read at about two thirds of the speed.  The file cache puts a
        // page on the node of whatever read it first, so a file read back by something else lands on any.
        const bool far = engine.numa_share() > 0.0 && engine.numa_share() < 0.95;
        if (engine.numa_node() >= 0)
            std::fprintf(stderr, "hyper: the CPU threads stay on NUMA node %d, which has %.0f%% of the experts' "
                                 "pages%s\n", engine.numa_node(), 100.0 * engine.numa_share(),
                         far ? "; the rest is read from another node, more slowly" : "");
        else if (far)
            std::fprintf(stderr, "hyper: the experts' pages are on several NUMA nodes, %.0f%% on the fullest; "
                                 "the CPU reads the ones far from it more slowly\n", 100.0 * engine.numa_share());
        if (eos.empty()) {
            for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                    "tokenizer.ggml.eom_token_id"}) {
                const int64_t id = engine.meta_u(key, -1);
                if (id >= 0 && std::find(eos.begin(), eos.end(), (int32_t) id) == eos.end()) eos.push_back((int32_t) id);
            }
            // W12: a run that cannot stop is a defect, not a silent run to --max-new.
            hyper::inkling2::require_stop(!eos.empty());
        }
        // A fixed 8 GiB on a PC whose RAM the model's file already fills pushed that file out of the file cache.
        // Sized as Hyper's engine sizes it (#3493); admit() still keeps min_free_mib free at every park.
        if (cache.park_auto && want_serve && cache.o.checkpoints > 0 && cache.o.park_slots > 0) {
            cache.o.park_mib = hyper::core::auto_conversation_cache_mib(hyper::core::available_host_bytes(),
                                                                        cache.min_free_mib);
            if (cache.o.park_mib > 0)
                std::fprintf(stderr, "hyper: conversation cache sized from the free RAM: %lld MiB for up to %d "
                                     "parked conversations (--conversation-cache-mib N sets it, 0 turns it off)\n",
                             (long long) cache.o.park_mib, cache.o.park_slots);
            else
                std::fprintf(stderr, "hyper: conversation cache off: not enough free RAM to park conversations "
                                     "(--conversation-cache-mib N asks for one anyway)\n");
        }
        SpecOpts spec;
        spec.block = o.draft;
        spec.ngram = ngram_on;
        spec.mtp_guesses = mtp_guesses;
        spec.ngram_guesses = ngram_guesses;
        spec.ngram_match = ngram_match;
        Session ss(engine, eos, cache, spec);
        ss.pinned = pinned;
        hyper::DevEnvInputs env_in;
        env_in.model_file = o.model;
        env_in.model_arch = engine.arch_name();
        {
            const std::string prefix = std::string(engine.arch_name()) + ".";
            env_in.n_layer = engine.meta_u((prefix + "block_count").c_str(), -1);
            env_in.n_expert = engine.meta_u((prefix + "expert_count").c_str(), -1);
            env_in.n_ctx_train = engine.meta_u((prefix + "context_length").c_str(), -1);
            const auto views = engine.model_views();
            long long bytes = 0;
            for (const auto& view : views) bytes += (long long) view.second;
            env_in.model_bytes = bytes;
            env_in.shards = (long long) views.size();
        }
        env_in.ctx = engine.max_context();
        env_in.kv = hyper::dev_kv_format_name(engine.kv_format());
        env_in.kv_rot = engine.kv_rotate() ? 1 : 0;
        env_in.mtp_depth = ss.mtp_guesses;
        env_in.window = engine.max_window();
        env_in.batch = engine.max_rows();
        env_in.tail_skip = engine.tail_skip();
        env_in.engine_threads = engine.threads();
        env_in.expert_policy = o.expert_policy == 1 ? "adaptive" : "classic";
        env_in.expert_stage_mib = o.expert_stage_mib;
        env_in.expert_adapt_every = o.expert_adapt_every;
        env_in.expert_hit_target = o.expert_hit_target;
        env_in.expert_swaps = o.expert_swaps;
        env_in.conversation_cache_mib = ss.flags.o.park_mib;
        env_in.vram_reserve_mib = engine.reserve_mib();
        env_in.expert_cache_experts = engine.cached_experts();
        env_in.expert_cache_gib = engine.cached_gib();
        env_in.vram_free_mib = (long long) engine.vram_free_mib();
        env_in.sm = hyper::core::compiled_gpu_archs();
        int rc = 0;
        if (want_serve) {
            rc = serve(ss, vision.get(), env_in);
        } else if ((long long) ids.size() + max_new > engine.max_context()) {
            throw std::runtime_error("the prompt and --max-new together exceed --max-context");
        } else if (check > 0) {
            rc = check_batch(engine, ids, check, max_new);
        } else {
            Pictures pictures;
            if (!images.empty()) {
                if (!engine.sees()) throw std::runtime_error("this model does not read pictures");
                if (image_pad < 0) throw std::runtime_error("--images needs --image-pad");
                const std::string wrong = take_pictures(images, image_pad, engine.n_embd(), ids, pictures);
                if (!wrong.empty()) throw std::runtime_error(wrong);
            }
            if (!follow.empty()) ss.follow = &follow;
            rc = once(ss, ids, pictures, image_pad, max_new, s, top_probs);
        }
        engine.save_profile();
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hyper: %s\n", e.what());
        if (want_serve) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
        }
        return 1;
    }
}
