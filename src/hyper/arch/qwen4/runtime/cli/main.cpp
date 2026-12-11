// src/hyper/arch/qwen4/runtime/cli/main.cpp - hyper: Qwen4 from its GGUF files.
//
//   hyper --model M.gguf --tokens 1,2,3 [--max-new N]   one prompt; prints the generated ids
//   hyper --model M.gguf --serve                        the line protocol serve/server.py speaks
//
// The protocol is the one `hyper --serve` speaks (src/program/generate.cpp): GEN, GENI for a prompt with pictures,
// STOP and QUIT in, and RESUME, PP, T, DONE and ERR out.
//
// The command line itself is args.cpp, its environment twins are env.cpp, and cli.hpp is what the three share.
// The run is here: the usage text, the refusals, the engine, and the call into the serve loop (serve.cpp) or the
// one-prompt path.  Session and the sampler are session.hpp and session.cpp.
#include "runtime/cli/cli.hpp"
#include "runtime/cli/defaults.hpp"
#include "runtime/cli/session.hpp"
#include "cache/cache_policy.hpp"
#include "cache/conversations.hpp"
#include "runtime/dev_log.hpp"
#include "runtime/dev_env.hpp"
#include "runtime/dev_steps.hpp"
#include "runtime/engine.hpp"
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
#include <unistd.h>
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

// after windows.h: its near/far macros must not reach the headers above or the ones below
#include "runtime/cpu_pin_list.hpp"

#ifndef HYPER_VERSION
#define HYPER_VERSION "dev"
#endif
#if __has_include("hyper_build_stamp.hpp")
#include "hyper_build_stamp.hpp"
#endif
#ifndef HYPER_BUILD_ID
#define HYPER_BUILD_ID "unstamped"
#endif
// The release lane the build recorded: cu12, cu13, or dev when nothing named one.  Printed with the version so a
// machine can tell which binary it is running without looking at the file name.
#ifndef HYPER_LANE
#define HYPER_LANE "dev"
#endif

using hyper::cli::apply_env;
using hyper::cli::Args;
using hyper::cli::kParseContinue;
using hyper::cli::parse_args;
using hyper::cli::usage;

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

}  // namespace

namespace hyper::cli {

void usage() {
    std::fprintf(stderr,
                 "usage: hyper --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])\n"
                 "  --version              print hyper's version and the CUDA architectures it was built for, then exit\n"
                 "  --defaults             print the run defaults this binary was built with, one row a line, then exit\n"
                 "  --warm                 bring up the CUDA driver, the card's primary context and cuBLAS, then exit\n"
                 "                         (the lab runs it once at boot, so the first model load pays no wake stall)\n"
                 "  --max-context N        tokens the attention caches hold (default 8192)\n"
                 "  --threads N            CPU threads for the experts that are not in VRAM (default: one a physical\n"
                 "                         core the process may use; all of the quota in a container with a CPU\n"
                 "                         quota)\n"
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
                 "  --mtp-min-p P          drop a draft whose top token holds less than P of its own distribution\n"
                 "                         (default 0.05); the drafter's sampler, never the answer's\n"
                 "  --mtp-top-p P          the nucleus the draft's confidence is taken over (default 0.95)\n"
                 "  --mtp-temperature T    the draft logits' temperature, under 1 to sharpen a guess (default 0.7)\n"
                 "  --mtp-max-depth N      the adaptive draft gear's ceiling, 1 to 8 (default 3, the proven\n"
                 "                         gear; deeper gears are earned one step a 2-second period)\n"
                 "  --ngram on|off         the suffix lookup; independent of the block (default on)\n"
                 "  --ngram-guesses N      most tokens the suffix lookup may fill (default 7, 0 to 7)\n"
                 "  --ngram-match N        the shortest repeat worth proposing from (default 3, 0 = never)\n"
                 "  --no-draft             older name for --mtp off and --draft off\n"
                 "  --draft-model FILE     a file of the same model to take that block from, when --model has none;\n"
                 "                         for a file that carries its own draft block\n"
                 "  --dflash2-model FILE   the DFlash2 GGUF sidecar, opened only when HYPER_QWEN4_DFLASH2=1;\n"
                 "                         the flag wins over HYPER_QWEN4_DFLASH2_MODEL; neither set opens nothing\n"
                 "                         (default: empty, no sidecar)\n"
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
                 "  --ple-cache-mb N       Qwen4: the PLE table cache budget in MiB (a count 0 or more; the unit\n"
                 "                         clamps it; HYPER_QWEN4_PLE_CACHE_MB is the same knob)\n"
                 "  --qsa-top N            Qwen4: the QSA mask's top-block override, in complete blocks (a count 0\n"
                 "                         or more; the unit clamps it; HYPER_QWEN4_QSA_TOP is the same knob)\n"
                 "  --idx-kv F             Qwen4: the QSA indexer cache's storage, q4_0 (the default), q8_0 or\n"
                 "                         f16; the unit owns the default and the arithmetic\n"
                 "  --kv-rotate            transform every KV head (K, V and the query) by the orthonormal Hadamard\n"
                 "                         matrix before it is stored, and the attention output back.  The scores are\n"
                 "                         unchanged; a head's outliers spread over every dimension, so q4_0 and q8_0\n"
                 "                         keep more of each value.  Off by default; no effect on fp16's exact values\n"
                 "  --expert-swaps N       Qwen4: minimum swap-table entries preallocated at load (default -1: the\n"
                 "                         derived floor; 0: the seed entry only).  Bookkeeping only: the table\n"
                 "                         grows on demand past N, so no ask ever waits for an entry\n"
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
                 "  --expert-hit-target P  retired 2026-12-10 (lobotomy): parsed and ignored; the half-life\n"
                 "                         follows reuse gaps only (adapt_half_life), hit rate is reported, not steered to\n"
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
                 "  --prompt-cache N       checkpoints kept of a conversation (default 6; 0 = a prompt is\n"
                 "                         read from its start unless it goes on from the last token)\n"
                 "  --prompt-cache-every N a checkpoint every N prompt tokens, besides the one at a prompt's end\n"
                 "                         (default 2048, 0 = none)\n"
                 "  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns\n"
                 "                         without being read again (default 0 = off; auto: 40%% of the RAM free\n"
                 "                         once loaded, above the floor below, at most 8192)\n"
                 "  --conversation-cache-slots N        parked conversations at most (default 4)\n"
                 "  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)\n"
                 "  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default\n"
                 "                         2560)\n"
                 "  --conversation-cache-disk-dir DIR   with HYPER_QWEN4_CONV_DISK=1: on a RAM-cache admission grant,\n"
                 "                         also write one QPS2 park file in DIR (rows + checkpoint meta + digest),\n"
                 "                         capped by --conversation-cache-disk-mib, and resume at at==0 via the\n"
                 "                         disk_restore hook (identity-first; QPS1 refused by name; any refusal =\n"
                 "                         re-read); empty = no disk write or restore\n"
                 "  --conversation-cache-disk-mib N     the disk bytes this process may park under that arm; a\n"
                 "                         write over it is refused (default 0 = no disk write)\n"
                 "  --pinned-session FILE  --serve: a session file (SAVE) whose conversation stays for the whole run,\n"
                 "                         a system prompt read once: a prompt that starts with it goes on from\n"
                 "                         its end, whatever took the engine since; it is never pushed out\n"
                 "  --batch N              N extra sequences beside the first (N+1 answers written together),\n"
                 "                         each with its own state and attention rows (default 0 = one at a\n"
                 "                         time; 0 to 8, and the host KV tier, the default, serves at most 8\n"
                 "                         sequences, so 0 to 7 there); --slots N is the same\n"
                 "  --concurrency N        how many answers are served at once (default 1; at most 8); the\n"
                 "                         same setting as --batch N-1, named for what the owner asks for;\n"
                 "                         --parallel N is the same (1 to 8)\n"
                 "  --kv-slab-mib N        VRAM KV slab, the one pool every sequence shares, while the host KV\n"
                 "                         tier is on (default 256, minimum 64; capped at 1/8 of the card, and\n"
                 "                         never multiplied by the sequence count)\n"
                 "  --kv-host              the host KV tier, the standard way to run (owner order 2026-12-10):\n"
                 "                         the blocks live in pinned host RAM and VRAM holds the hot slab\n"
                 "  --kv-host-mib N        the host KV tier, sized by hand; 1 asks for the tier's own size (the\n"
                 "                         default), 0 turns it off and keeps the KV in VRAM (HYPER_KV_HOST wins)\n"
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
                 "                         little (default auto: a decode call only, place 1 under 3%% of the\n"
                 "                         weight and place 2 or later under 6%%; --tail-skip 0 is exact)\n"
                 "  --tail-skip auto       drop only in a decode call: place 2 or later under 6%% of a token's\n"
                 "                         experts' weight, and place 1 only under 3%%; a prompt read is exact\n"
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
                 "                         resident's - instead of a fixed density margin (default: the margin)\n"
                 "environment: Qwen4 arms. Each line is a variable, the compiled default this binary prints in\n"
                 "                         --defaults, and what it changes; unset is that default.\n"
                 "  HYPER_QWEN4_DOORBELL        on: =0 maps nothing and keeps the per-layer event sync\n"
                 "  HYPER_QWEN4_ROUTER_FUSED    on: =0 keeps gate matvec, softmax and top-k as three launches; on runs them\n"
                 "                             and publishes the picks into the doorbell block\n"
                 "  HYPER_QWEN4_PICK_SPLIT      on: =0 keeps the one-block pick; unset splits a fused pick row's max/tie scan across that row's blocks\n"
                 "                             and merges their partials in id order (the ids are identical,\n"
                 "                             ties included); the histogram, the cut and the draw stay one block's\n"
                 "  HYPER_QWEN4_FUSED_PICK      on: =0 keeps the host sampler over copied logits;\n"
                 "                             on picks each window row on the card (ids only cross the bus)\n"
                 "  HYPER_QWEN4_SEL_ASYNC       on: =0 keeps the blocking QSA selection copy\n"
                 "  HYPER_QWEN4_CPU_POST        on: =0 posts a layer's CPU experts after the split lane\n"
                 "  HYPER_QWEN4_CPU_PIPE        on: =0 keeps one host sum buffer for the posted CPU experts\n"
                 "  HYPER_QWEN4_CPU_SPIN        on: =0 keeps the full-quantum spin and leaves the caller unpinned\n"
                 "  HYPER_QWEN4_CPU_BENCH       N: runs the CPU expert path alone at N threads, prints GFLOP/s, exits;\n"
                 "                             never armed by --serve\n"
                 "  HYPER_QWEN4_CACHE_DECAY     on: =0 places experts only from the request-end heat map\n"
                 "  HYPER_QWEN4_HEAD_SUBSET     on: =0 scores the whole draft vocabulary every guess\n"
                 "  HYPER_QWEN4_SUBSET_PROB_GATE off: =1 keeps a head-subset draft prob out of session\n"
                 "                             pricing while HYPER_QWEN4_HEAD_SUBSET is on: the cost chain\n"
                 "                             and spec-cost prob learning are skipped, takes() gets a\n"
                 "                             neutral 1.0 for p>0 (a min-p 0 passes through) and the\n"
                 "                             prob-free round clock still runs; unset or subset-off keeps\n"
                 "                             today's calls byte for byte. Prob never reaches a sampler,\n"
                 "                             so no token can change\n"
                 "  HYPER_QWEN4_PLE_SPLIT       on: =0 gathers the PLE rows in one blocking read\n"
                 "  HYPER_QWEN4_PLE_LATENCY     on: =0 issues no row warm on the prefault pool\n"
                 "  HYPER_QWEN4_PLE_EARLY_ISSUE on: =0 issues a call's PLE rows at layer 0's head; unset issues\n"
                 "                             them at the top of the forward, before the embed and layer 0\n"
                  "  HYPER_QWEN4_FAST_BIND       on: =0 re-derives every layer's shape on each bind; on binds by pointer swap\n"
                  "                             instead of re-deriving every layer's shape on each bind\n"
                  "  HYPER_QWEN4_BATCH_HEADS     on: =0 keeps per-row heads; on (under HYPER_QWEN4_QSA=2) runs one head call\n"
                  "                             a layer for a step of two or more rows, each row on its own sequence; never a captured graph\n"
                 "  HYPER_QWEN4_KEEPWARM        on: =0 stops the idle touch of every resident allocation\n"
                 "  HYPER_QWEN4_CACHE_FLOOR     on: =0 drops the 1536-slot expert cache floor\n"
                 "  HYPER_QWEN4_SPLITK          1: =2, =4 or =8 splits a decode expert row's dot across that many\n"
                 "                             blocks and joins the partials; measured 7.4% slower at 2, stays off\n"
                 "  HYPER_QWEN4_LAYER_BANDS     off: =1 gives each expert layer its own band of the slot pool and\n"
                 "                             defers an admission that needs an eviction to the step boundary\n"
                 "  HYPER_QWEN4_ADAPT_WINDOW    on: =0 fixes the draft window instead of the 1-2-3 gear\n"
                 "  HYPER_QWEN4_SPEC_COST       on: prices a verify width by its own measured round time; =0/off/no keeps the acceptance-only gear\n"
                 "                             (3 context buckets, robust outliers) and keeps drafting only while\n"
                 "                             a wider window could still pay; which rows are verified only\n"
                 "  HYPER_QWEN4_KV_SNAPSHOT_PACK off: =1 saves conversation rows without the pooled\n"
                 "                             indexer padding (7,326 B/tok at the defaults against\n"
                 "                             7,920 unpacked; the resident format is unchanged),\n"
                 "                             and a load expands the shares back bit for bit;\n"
                 "                             =0 or unset keeps today's snapshot byte for byte\n"
                 "  HYPER_QWEN4_DFLASH2         off: =1 asks the session draft seam for DFlash2 drafting\n"
                 "                             (upstream --spec 6 --draft-conf 0.35, sm_75+, block-input tap);\n"
                 "                             slice 1 carries the arm only, so today's block40 MTP draft still runs\n"
                 "  HYPER_QWEN4_DMTP            off: =1 asks the same draft seam for the DMTP block drafter\n"
                 "                             (reference --dmtp / --drafter dmtp: T2..T7 behind the MTP's T1\n"
                 "                             in one 8-row block, multi-layer post-HC-mix taps, exact\n"
                 "                             rejection); slice 1 carries the arm only - no loader, tap capture,\n"
                 "                             block forward or rejection sampler - so block40 still drafts\n"
                 "  HYPER_QWEN4_CONV_DISK       off: =1 also writes, on a RAM-cache admission grant, one QPS2\n"
                 "                             park file (rows + checkpoint meta + digest) under\n"
                 "                             --conversation-cache-disk-dir, capped by\n"
                 "                             --conversation-cache-disk-mib, and resumes at at==0 via the\n"
                 "                             disk_restore hook (identity-first; QPS1 refused by name; any\n"
                 "                             refusal = re-read); unset keeps today's path\n"
                 "  HYPER_QWEN4_LIN_PATH        off: =1 prints one line a dense projection decision - the weight's\n"
                 "                             type and n_out x n_in, the call's tokens, and the path this build\n"
                 "                             resolves (mmq-tc, native_mmvq, native_mmvq-splitk, cublas,\n"
                 "                             gemv-f32, gemv-bf16) - for the first 64 decisions of a process,\n"
                 "                             then one suppress line; instrument only: no arithmetic, no\n"
                 "                             allocation and no launch moves\n"
                 "  HYPER_QWEN4_ROWS_PATH       off: =1 prints one line an expert down dispatch of a prompt's\n"
                 "                             routed rows - the site (a cached class run or a staged round),\n"
                 "                             the launch's matrices, the rows its activation covers, its\n"
                 "                             widest expert, and the path taken (mmq today) - for the first\n"
                 "                             64 dispatches of a process, then one suppress line; instrument\n"
                 "                             only: no arithmetic, no allocation and no launch moves\n"
                 "  HYPER_QWEN4_GPU_GROUP       off: =1 runs the F3 S1 GPU histogram shadow - the card counts\n"
                  "                             the routed picks beside the host's counts and the two are compared\n"
                  "                             (a mismatch counter and one stderr line); observe only: the host\n"
                  "                             counts still group and no launch moves (default off)\n"
                  "  HYPER_QWEN4_ROWS_DOWN      off: =1 arms the F2 rows-down down GEMM over a prompt class's\n"
                  "                             grouped rows - one expert a grid.y slice, each expert's EXACT\n"
                  "                             row count instead of the class's padded tile width (r.most);\n"
                  "                             DEAD until the rows.cpp switch (F3-S4 + the ROWS_PATH\n"
                  "                             measurement): no caller in rows.cpp today and the fallback is\n"
                  "                             today's two mmq_->mul statements, byte for byte\n"
                  "  HYPER_QWEN4_Q81_EPILOGUE   off: =1 runs the routed MoE act and its Q8_1 image in one\n"
                  "                             launch - the fused kernel writes the Q8_1 image directly and\n"
                  "                             h_ is not written; a GELU layer and a width that is not a\n"
                  "                             multiple of 32 keep today's act + quantize pair byte for byte,\n"
                  "                             as does an unset variable\n"
                  "  HYPER_QWEN4_CAPTURE_PROBE  off: =1 arms the C-1 capture legality probe - the seam\n"
                  "                             records its probe event after the whole pre launch on the same\n"
                  "                             stream and outside any capture, so a set landed event with an\n"
                  "                             unset probe is the stale pick the replay would read; unset,\n"
                  "                             empty and every other word leave it off\n"
                  "  HYPER_QWEN4_PHASE_WARM      on: =0 swaps the expert cache out for every read of 2,048 rows\n"
                  "  HYPER_QWEN4_PREFILL_ROOM    on: =0 caps a phase swap and the read's staging lend at the floor\n"
                 "  HYPER_QWEN4_KV_ASYNC        on: =0 blocks on the host KV append instead of the ring\n"
                 "  HYPER_QWEN4_BASINKV_GATHER off: =1 runs one fused gather a chunk over the host KV tier's\n"
                 "                         claims, in place of the per-block, per-plane copies, then D2D\n"
                 "                         ring fixups after it; ring-on OK behind the seq-match gate, the\n"
                 "                         arena must be page-locked, else an armed call keeps today's copies byte for byte\n"
                 "                         HYPER_QWEN4_KV_ASYNC=0 also works (the fixup helper no-ops with the ring off)\n"
                 "  HYPER_QWEN4_RING_GUARD      on: =0 appends a pending KV row with no kept-position test\n"
                 "  HYPER_QWEN4_PREFILL_STAGE   on: =0 plans each prompt layer's experts as it runs\n"
                 "  HYPER_QWEN4_PREFILL_CPU_SHARE 32: the CPU workers a prompt may use, clamped to the\n"
                 "                         machine's processors and to the one expert pool; =0 keeps the auto\n"
                 "                         count (one a physical core)\n"
                 "  HYPER_QWEN4_PREFILL_CPU_SHARE_NT off: =32 lets the CPU share take only the experts at\n"
                 "                         most 32 of a chunk's tokens routed to (the width, cheapest\n"
                 "                         first, chunks up to 6144); =0 or unset keeps today's unbounded share\n"
                 "  HYPER_QWEN4_PREFILL_CHUNK 1024: =2048 reads a prompt in 2048-token calls, 1024 to 4096\n"
                 "                         refused by name outside; 0 or unset keeps today's 1024 chunk\n"
                 "  HYPER_QWEN4_STAGE_RING      off: =1 stages a prompt group through the pinned ring on a copy stream\n"
                 "  HYPER_QWEN4_PROMPT_EVENT_SYNC on: =0 drains the prompt path's staging stream and rows\n"
                 "                         stream as whole-stream waits; unset lands them on an event ordered\n"
                 "                         against st_ instead of draining each beside the card's own drain\n"
                 "  HYPER_QWEN4_DECODE_EVENT_SYNC on: =0 drains st_ whole-stream at keep/keep_step before\n"
                 "                         follow() exactly as before; unset records the wait on an event and\n"
                 "                         follow() takes it only before handing a slot to the follower, so\n"
                 "                         its host scan overlaps the GPU tail\n"
                 "  HYPER_QWEN4_DEVICE_ROUTE    on: =0 restores the host route and its fence\n"
                 "  HYPER_QWEN4_MIXED_ROUTE     on: =0 restores the host route and its fence\n"
                  "  HYPER_QWEN4_TIER_PLAN       off: =1 arms the unified tier planner (not yet wired\n"
                  "                         into the product path); unset keeps the separate subsystems\n"
                 "  HYPER_QWEN4_NETLOAD_EXEC    on: =0 leaves the hands idle and the moves queued\n"
                  "  HYPER_SCHEDULE              off: =1 arms the transfer scheduler read once at load\n"
                  "                             (HYPER_SCHEDULE_BW, HYPER_SCHEDULE_LAYER_MS and\n"
                  "                             HYPER_SCHEDULE_SAFETY tune it); unset, empty and every\n"
                  "                             other word keep it off\n"
                 "  HYPER_QWEN4_GRAPH_SPLIT     off: =1 asks for a pre-router graph and a post graph with the\n"
                 "                             host's CPU experts between them; taken for a mixed layer on an\n"
                 "                             eager multi-row pass (pre ends at moe_sum(), post is moe_add())\n"
                 "  HYPER_QWEN4_MULTI_SEG_BATCH off: =1 asks for one capture/launch over every active --batch\n"
                 "                             slot's window, each slot its own segment;\n"
                 "                             slice 1 carries the arm and its dispatch - the segment-aware\n"
                 "                             kernel is not ported, so an armed step names its blocker and runs\n"
                 "                             today's per-row launches\n"
                 "  HYPER_QWEN4_VERIFY_DEVICE_HITS off: =1 asks for a resident expert group's hit plan to be built\n"
                 "                             on the card (device_plan_/device_hits_: a 64-byte skip word and\n"
                 "                             the slot table); the grouped-slot launches still read the host's\n"
                 "                             array, so the plan stays on the host\n"
                 "  HYPER_QWEN4_CPU_DOWN        off: =0 keeps ggml-cpu's vec_dot for the down projection\n"
"  HYPER_QWEN4_CPU_Q4K8        off: =1 runs the 8-row Q4_K host expert kernel at the gate/up dot\n"
                 "  HYPER_QWEN4_CPU_SILU_VEC    off: =1 (exact word only) runs the AVX2 vector silu in the\n"
                 "                             CPU experts' gate/up epilogue (polynomial exp, reciprocal\n"
                 "                             division) on a CPU with AVX2+FMA; unset keeps the scalar\n"
                 "                             std::exp epilogue byte for byte\n"
                 "  HYPER_QWEN4_CPU_QUANT_VEC   off: =1 (exact word only) runs the AVX2 vector Q8_K\n"
                 "                             quantizer for the CPU experts' activation rows (gate/up\n"
                 "                             and h) on a CPU with AVX2+FMA; unset keeps ggml's\n"
                 "                             from_float byte for byte\n"
                 "  HYPER_QWEN4_HOST_PATH       on: =0 restores the heap of the k best\n"
                 "  HYPER_QWEN4_ATTN_FAST       on: =0 keeps the two-CTA merge and the scratch round trip\n"
                 "  HYPER_QWEN4_STEP_DRAIN      on: =0 restores the three full stream drains\n"
                 "  HYPER_QWEN4_MISS_PROMOTE    on: =0 asks for a miss only at the next eval's follow()\n"
                  "  HYPER_QWEN4_EXPERT_PREDICT  on: =0 predicts nothing and prefetches at the next eval\n"
                  "  HYPER_QWEN4_EXPERT_COMPLEMENT off: =1 keeps every expert VRAM does not hold in one pinned\n"
                  "                         host arena, so a miss is a pointer and a length\n"
                 "  HYPER_QWEN4_GEMV_GROUP      32: entries per expert GEMV group at decode (=kSlots when wide,\n"
                 "                         8 otherwise; was 1: 1-row per block = 87 GB/s; ROWS=2 also ON\n"
                  "  HYPER_SLOTS_WARP            off: =1 arms the ROWS=2 wide slots kernel; unset keeps the\n"
                  "                         single-kernel path (ROWS=1, one token a launch)\n"
                  "  HYPER_QWEN4_EXPERT_FETCH    on: admits CPU-served experts to VRAM on the ordinary rules; =0 refuses experts cheaper to serve than copy\n"
                   "  HYPER_QWEN4_AUTO_EXPERT_PROFILE on: auto-loads the bundled profiles/qwen4exp-40x256.prof; =0 keeps the cold start\n"
                   "                             when no --expert-profile is given (40/41 layers, 256 experts only;\n"
                   "                             executable directory first, then the working directory)\n"
                   "  HYPER_AUTOTUNE_EXPERTS      on: =0 keeps the fixed expert sizing; unset lets the load\n"
                   "                             move the whole context's KV to the host when the live sizing\n"
                   "                             policy says the context cannot fit beside the dense floor\n"
                  "  HYPER_QWEN4_MOE_PERSISTENT  on: runs a decode expert group in one persistent; =0 keeps the slots sequence\n"
                  "                             launch (gate/up+SwiGLU+down over a device queue)\n"
                 "  HYPER_QWEN4_DRAFT_MAX       3: the widest adaptive draft gear, 1 to 8, clamped\n"
                 "  HYPER_QWEN4_CHUNK_AUTO      off: =1 sizes the prompt chunk from free VRAM and the cache's lend\n"
                 "  HYPER_BRAIN                 off: =1 arms the conductor's preload/evict decisions (default off\n"
                 "                             since 2026-12-11: progressive output rot with it on in an owner-rig\n"
                 "                             A/B. Recorded harm kept: 38.8 -> 26.2 t/s, hit rate 83-87% to 53-56% in a five-default b25 A/B;\n"
                 "                             the isolated same-binary re-ask\n"
                 "                             is owed (F1 record-truth fix, adaptive-systems-audit)\n"
                  "  HYPER_QWEN4_BRAIN_STATS     off: =1 prints one line a request with the conductor's ticks, routed\n"
                  "                             uses and their VRAM hits, preloads and evicts asked, decay actions,\n"
                  "                             depth and budget inputs; it never plans, so the answer is unchanged\n"
                  "  HYPER_QWEN4_BRAIN_READERS    off: =1 prices the conductor's copy budget at the pool's own reader\n"
                  "                             count (pool_threads_, eight today) instead of one; unset keeps the\n"
                  "                             one-reader budget budget() was written with\n"
                  "  HYPER_QWEN4_BRAIN_EVICT_ROOM off: =1 reserves the evict block's room inside the tick's cap, so a\n"
                  "                             tick whose view fills it still emits evictions instead of computing\n"
                  "                             them and dropping them every layer; unset asks the planner for all of it\n"
                 "  HYPER_PLE_MMAP              on: =0 reads the PLE table with positioned reads, not a mapping\n"
                  "  HYPER_PLE_RAM               off: =1 warms the mapped PLE table into OS RAM at open; pages stay in\n"
                  "                             the evictable file cache, never a private/VRAM copy\n"
                 "  HYPER_QWEN4_QSA             1: indexer mode 0 dense, 1 sparse above 2048, 2 mask at any length,\n"
                 "                         3 mask with an empty selection\n"
                 "  HYPER_QWEN4_PLE             on: =0 runs without the per-layer embedding\n"
                 "  HYPER_QWEN4_PLE_CACHE_MB    the PLE row cache budget, the same knob as --ple-cache-mb\n"
                 "  HYPER_QWEN4_PLE_CACHE_ROWS  off: =N caps the PLE row cache at N rows, converted at the\n"
                 "                             table's stride and clamped to the 608 MiB default budget;\n"
                 "                             =0 or unset keeps --ple-cache-mb (this arm wins when set)\n"
                 "  HYPER_QWEN4_QSA_TOP         the QSA top-block override, the same knob as --qsa-top\n"
                 "  HYPER_QWEN4_IDX_KV          the indexer cache format, the same knob as --idx-kv\n"
                 "  HYPER_QWEN4_HC_TWO_LAUNCH   on: inside the HYPER_QWEN4_HC_FUSED read, moves the grouped RMSNorm; =0 keeps the three-launch read\n"
                 "                             into the down launch\n"
                 "  HYPER_QWEN4_HC_MERGE_INJECT on: writes the hyper-connection write-back with b = 2*sigmoid(raw/4)\n"
                  "                             formed from the read's raw gate rows (hc_u_), one launch with the next\n"
                  "                             norm and its Q8_1 image; =0 keeps the stored b and hc_combine_norm_q8\n"
                  "                             (A/B pending)\n"
                  "  HYPER_QWEN4_HC_RPW1         on: inside the same fused read, makes a down block serve four rows; =0 keeps eight\n"
                 "                             in a decode window\n"
                 "  HYPER_QWEN4_GR_FAST         on: MoE routed sum and hc tail write, one float4 pass a channel (GR_FAST)\n"
                 "                             not ported: the Q4_K/Q5_K down site (hc down is Q8_0 here), PDL, the norm tails; =0 keeps the scalar kernels\n"
                 "  HYPER_QWEN4_QSA_MULTI       off: =1 takes the long-context decode select and its block score\n"
                 "                             over several CTAs a query (the long-select arm); this build\n"
                 "                             carries both pipelines and the scratch, and an eager decode of 1..8\n"
                 "                             rows of one sequence hands over its positions; a short field, a KV\n"
                 "                             selection window or no device position keeps today's kernels\n"
                 "  HYPER_MULTI_BLOCK_ARGMAX    on: =0 keeps the one-block greedy pick on the argmax_rows lanes\n"
                 "  HYPER_QWEN4_GDN_AB_UNROLL   on: runs adapted SMALL_UNR bit1 jj<8 @2048; =0 keeps today's runtime loop\n"
"  HYPER_QWEN4_GDN_STEP_SPLIT  off: =1 runs the two-phase column-sliced GDN step (sliced step + head epilogue); unset keeps today's one-launch step\n"
                 "                             in the GDN a/b loop, arithmetic unchanged; =0 or unset keeps today's\n"
                 "environment: the remaining Qwen4 arms this binary reads; unset is the compiled default\n"
                 "  HYPER_ALLOW_PTX_JIT         read in platform\\device.cu:63; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_B6_MMVQ_ROWS          (lab, default 1 = 2 rows/block): see native_mmvq_set_b6_rows.\n"
                 "                             Default on (2026-12-10, reverse-engineered from the reference:\n"
                 "                             B6=2 default on CUDA): the multi-column kernel loads each\n"
                 "                             weight\n"
                 "  HYPER_BLOCK_GUESS           A model that guesses its own block runs every layer for it, so\n"
                 "                             on one card. Off unless HYPER_BLOCK_GUESS=1: a call of a few\n"
                 "                             tokens costs about as much more as it has tokens, each with\n"
                 "  HYPER_BRAIN_EVERY           read in runtime\\engine\\load.cpp:1378; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_BRAIN_TRACE           read in runtime\\engine\\experts\\pool.cpp:929; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_CACHE_AFTER_ANSWER    On by default: a checkpoint at an answer's end lets the next\n"
                 "                             turn resume from the answer it just received instead of\n"
                 "                             reading it again, which is 0.6 s for 500 tokens and 2.4 s for\n"
                 "                             2,000. It\n"
                 "  HYPER_CACHE_ON_PROMPT       read in runtime\\engine\\experts\\cache_size.cpp:775; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_CARD_KINDS            a split's N parts on the devices there are, in turn, so that a\n"
                 "                             split is tried on one card\n"
                 "  HYPER_CARD_ROUTING          read in runtime\\engine\\load.cpp:580; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_DBG_GDN               read in kernels\\verify\\verify_kernels.cu:1080; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_DEV_LOG               read in runtime\\dev_log.cpp:41; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_DF_PDL                opt-in until the A/B says otherwise\n"
                 "  HYPER_EMULATE_CC            read in platform\\emulate.hpp:17; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_ADAPT_EVERY    read in runtime\\cli\\env.cpp:91; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_ADMIT_MARGIN   read in runtime\\cli\\env.cpp:95; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_HALF_MAX       read in runtime\\cli\\env.cpp:83; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_HALF_MIN       read in runtime\\cli\\env.cpp:79; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_HALF_STEP      read in runtime\\cli\\env.cpp:87; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_HEAT_GATE      read in experts\\policy\\admit.cpp:87; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_HIT_TARGET     read in runtime\\cli\\env.cpp:103; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_LAYER_COMPLETE  whole layers, not single experts. The card router of a layer\n"
                 "                             fires only when all 256 of its experts are resident (460 MiB a\n"
                 "                             layer); a diffuse per-expert fill leaves every layer short of\n"
                 "  HYPER_EXPERT_MARGIN         read in runtime\\cli\\env.cpp:99; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_OVERLAP        read in runtime\\engine\\experts\\moe.cpp:441; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_EXPERT_POLICY         the same switch as --expert-policy, for the lab and for a run\n"
                 "                             config.\n"
                 "  HYPER_EXPERT_PRELOAD        drops what the profile already knew. A heat map that was\n"
                 "                             absent, malformed or for another GGUF left heat_prior_ empty\n"
                 "                             (load_heat_map() decides that), so the arm is then a no-op,\n"
                 "                             not a\n"
                 "  HYPER_EXPERT_STAGE_MIB      the staging budget, the same number as --expert-stage-mib, for\n"
                 "                             the lab.\n"
                 "  HYPER_EXPERT_STAGE_MIN_SHARE  read in runtime\\cli\\env.cpp:107; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_EXPERT_TRACE          read in runtime\\engine\\experts\\residency.cpp:851; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_EXPERT_V2K            read in kernels\\iq\\iq_kernels.cu:3077; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_EXP_MODE              read in kernels\\iq\\iq_kernels.cu:2989; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_FATTN_KEYS            read in kernels\\misc\\kernels.cu:3544; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_FATTN_Q4              read in kernels\\misc\\kernels.cu:3523; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_GDN_COMMIT_SPLIT      read in kernels\\verify\\verify_kernels.cu:1079; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_GDN_MMA               The chunked prefill the rest of the tree uses, when this card\n"
                 "                             and shape fit it. Decode calls and calls that need a snapshot\n"
                 "                             stay on the chain; HYPER_GDN_MMA=0 is the same-binary control\n"
                 "                             arm.\n"
                 "  HYPER_GDN_SPLIT             read in kernels\\verify\\verify_kernels.cu:1078; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_GROUPED_V1            read in kernels\\iq\\iq_kernels.cu:3053; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_HC_MEAN_Q8            read in model\\block.cpp:228; unset keeps the compiled default\n"
                 "  HYPER_HEATMAP               read in runtime\\engine\\load.cpp:965; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_HEATMAP_EVERY         read in runtime\\engine\\load.cpp:970; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_HIP_SWIGLU_FUSED      gfx906: the separate SwiGLU and q8_1 passes stay the default\n"
                 "                             (the A/B baseline); the RDNA one-pass kernel (bitwise the\n"
                 "                             same) with HYPER_HIP_SWIGLU_FUSED=1\n"
                 "  HYPER_HOLD_EXPERTS          read in runtime\\engine\\experts\\residency.cpp:549; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_HOLD_TRACE            read in runtime\\engine\\experts\\residency.cpp:611; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_IQ_STAGE_GRID         read in kernels\\iq\\iq_kernels.cu:1951; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_IQ_STAGE_GRID_MMVQ    read in kernels\\iq\\iq_kernels.cu:1958; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_KERNEL_TIER           read in kernels\\misc\\kernels.cu:2647; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_KV_HOST_MIB           read in runtime\\cli\\env.cpp:27; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_KV_HOST_PREFER_EXPERTS  not. Every KV byte read from the host is a resolve on the\n"
                 "                             attention critical path, in prefill and in decode, and a\n"
                 "                             same-binary run measured 835 t/s with the KV in VRAM against\n"
                 "                             396 t/s with\n"
                 "  HYPER_KV_ROTATE             read in runtime\\cli\\env.cpp:20; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_KV_SLAB_VRAM_FIRST    read in model\\qwen4.cpp:271; unset keeps the compiled default\n"
                 "  HYPER_KV_TIER_LOG           read in cache\\kv_host\\kv_tier.cpp:28; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_MMVQ_IL_Q3K           read in kernels\\native\\native_mmvq.cu:4378; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_MMVQ_IL_ROWS          read in kernels\\native\\native_mmvq.cu:4393; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_MMVQ_IL_T1            read in kernels\\native\\native_mmvq.cu:4377; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_MMVQ_WAVE             ---- AMD (wave64) layout: one wavefront per R rows, four\n"
                 "                             wavefronts per block, the row's blocks strided over the 64\n"
                 "                             lanes exactly as the CUDA kernels stride them over a block\n"
                 "                             (kbx = lane /\n"
                 "  HYPER_MOE_PIPELINE          read in runtime\\engine\\load\\alloc.cpp:213; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_MOE_TIME              read in runtime\\engine\\experts\\moe.cpp:310; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_NETLOAD_DETAIL        read in runtime\\engine\\load.cpp:1394; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_NO_IQ256              read in experts\\cpu_experts.cpp:352; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_NO_MMVQ_ROWS2         read in kernels\\native\\native_mmvq.cu:1481; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_NO_SPILL              read in cache\\spill.cpp:218; unset keeps the compiled default\n"
                 "  HYPER_NO_SUB16_GU           read in kernels\\iq\\iq_kernels.cu:1948; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_NVFP4_HALVES          Default off: on this rig the LUT tile beat this one (563 vs\n"
                 "                             453 tok/s at 2k), so the halves path is opt-in for an A/B.\n"
                 "                             HYPER_NVFP4_HALVES=1 turns it on.\n"
                 "  HYPER_OLD_IQ_MMVQ           keeps the per-column kernels (bitwise equal to the new ones;\n"
                 "                             kept for A/B timing)\n"
                 "  HYPER_PLE_KEEPALIVE_MS      read in ple\\reader\\qwen4_ple_reader.cpp:705; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_PLE_PREFAULT          read in ple\\prefetch\\qwen4_ple_prefetch.cpp:481; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_PLE_PREFETCH          read in ple\\reader\\qwen4_ple_reader.cpp:716; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_PLE_PREFETCH_ADAPT    read in ple\\prefetch\\qwen4_ple_prefetch.cpp:114; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_PLE_PREFETCH_DECODE   read in model\\qwen4.cpp:828; unset keeps the compiled default\n"
                 "  HYPER_PLE_WARM_ROWS         The control arm is read per call, like the page prefetch's:\n"
                 "                             HYPER_PLE_WARM_ROWS=0 is exactly today's behaviour, and a\n"
                 "                             table opened with the page prefetch off keeps its rows cold\n"
                 "                             too.\n"
                 "  HYPER_POLICY_STATS          read in runtime\\engine\\experts\\residency.cpp:799; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_PREFETCH              read in runtime\\engine\\experts\\pool.cpp:315; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_PREFILL_HOST_RESIDUAL  read in runtime\\engine\\prompt.cpp:540; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_PREFILL_NVFP4         read in kernels\\mmq\\mmq.cu:46; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_Q2_WARP               read in kernels\\native\\native_mmvq.cu:3455; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_Q4_SPLIT              read in kernels\\misc\\kernels.cu:3337; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_Q4_SPLIT_KEYS         read in kernels\\misc\\kernels.cu:1165; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_Q6P_GRID              read in kernels\\native\\native_mmvq.cu:3014; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_Q6P_SELFTEST          bitwise check against the GGUF-layout kernels (1..4 columns)\n"
                 "                             and paired timings\n"
                 "  HYPER_Q6_PACKED             read in kernels\\native\\native_mmvq.cu:3174; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_Q8_PACKED             read in kernels\\native\\native_mmvq.cu:3139; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_ACTIVATION      is the control arm: nothing is built, nothing is printed, and\n"
                 "                             every activation branch below is one bool test. Unset or empty\n"
                 "                             is on, the default.\n"
                 "  HYPER_QWEN4_ARGMAX_MULTI    read in drafter\\argmax_multi.cu:161; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_ATTEND_TWO_CELLS  read in attention\\qwen4_attend_two.hpp:93; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_BRAIN_TUNED     read in experts\\brain\\brain_tuned.hpp:42; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_CARD_ROUTE      read in runtime\\engine\\experts\\moe.cpp:501; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_CPU_MAPPED      read in runtime\\doorbell.hpp:209; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_CPU_PREWARM     read in runtime\\engine\\experts.cpp:159; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_CPU_PREWARM_THREADS  read in runtime\\engine\\experts.cpp:596; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_CPU_Q5K_AVX2    read in experts\\cpu_q5k.cpp:225; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_CPU_QUOTA       read in runtime\\engine\\experts\\moe.cpp:244; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_CPU_SHARE_CAP   read in runtime\\engine\\experts\\cpu_share.hpp:62; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_QWEN4_DOORBELL_BOUND  read in runtime\\doorbell.hpp:53; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_DRAFT_DRAIN_SKIP  read in drafter\\draft_drain.hpp:34; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_DRAFT_SYNC      read in drafter\\draft_drain.hpp:36; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_FAIR_TURN       read in runtime\\cli\\serve.cpp:393; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_FLASH           read in model\\attend.cpp:472; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_FLASH_SPLIT     read in model\\attend.cpp:484; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_GDN             read in model\\loader.cpp:174; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_GDN_FUSED       read in gdn\\qwen4_gdn.cu:682; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_GDN_SLOTS       read in gdn\\qwen4_gdn.cu:672; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_GDN_WIDE64      read in gdn\\qwen4_gdn_wide64.cu:423; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_GRAPH_LOG       read in runtime\\engine\\graphs.cpp:114; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_GRAPH_PRUNE     read in runtime\\engine\\graphs.cpp:122; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_GROUP_TILE      read in experts\\moe_group.hpp:67; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_HC2             read in model\\block.cpp:247; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_HC_FAST         read in hyper_connections\\qwen4_hc.cu:703; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_HC_GR_FUSED     read in hyper_connections\\qwen4_hc_gr.cu:282; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_HC_MERGE1       read in hyper_connections\\qwen4_hc_merge.cu:40; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_QWEN4_HC_PLAN72       read in hyper_connections\\qwen4_hc_plan72.cu:200; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_QWEN4_HEAD_CAPTURE    read in runtime\\engine\\graphs.cpp:132; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_HEAD_TILE       read in model\\block.cpp:66; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_HEAT_EVICT      read in runtime\\engine.hpp:331; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_IDX_ROTATE      read in attention\\qwen4_qsa.hpp:195; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_IDX_TC          read in attention\\qsa\\score.cu:844; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_IDX_TIER        read in model\\qwen4.cpp:142; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_IDX_TIER_NVME_MIB  read in model\\qwen4.cpp:160; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_IDX_TIER_RAM_MIB  read in model\\qwen4.cpp:156; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_KV_PREFETCH     read in cache\\kv_host\\kv_tier.cpp:35; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_MAPPED_TIER     read in runtime\\engine\\experts\\mapped_tier.hpp:133; unset\n"
                 "                             keeps the compiled default\n"
                 "  HYPER_QWEN4_MMQ_ROWS        read in runtime\\engine\\experts\\moe.cpp:586; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_MOE_FUSED       read in runtime\\engine\\experts\\moe.cpp:329; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_MOE_FUSED_IQ    read in kernels\\moe\\moe_fused_iq.hpp:52; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_MOE_OVERLAP_MISS  read in runtime\\engine\\experts\\moe.cpp:113; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_MTP_QSA         read in attention\\qwen4_qsa.hpp:244; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_PLE_AHEAD       read in ple\\prefetch\\ple_ahead.cpp:35; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_PLE_BATCH       read in model\\loader.cpp:165; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_PLE_FAULT       read in ple\\reader\\qwen4_ple_reader.cpp:681; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_PLE_PREFAULT_INLINE  read in model\\qwen4.cpp:913; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_POLICY_V3       read in experts\\policy\\value.cpp:46; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_PREFILL_DEVICE_ROUTE  read in kernels\\prefill\\prefill_stats.hpp:68; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_PREFILL_LOG     read in runtime\\engine\\prompt.cpp:782; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_PREFILL_MMQ_DOWN  read in kernels\\prefill\\prefill_mmq_down.hpp:89; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_QWEN4_PREFILL_STATS   read in kernels\\prefill\\prefill_stats.hpp:60; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_PREFILL_SYNC_BATCH  read in kernels\\prefill\\prefill_stats.hpp:64; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_PROFILE         read in model\\qwen4.cpp:897; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_PROFILE_OUT     read in model\\qwen4_profile.cpp:161; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_PROFILE_STEPS   read in model\\qwen4_profile.cpp:40; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_QSA_PACK        read in model\\attend.cpp:1245; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_QSA_ROWS        read in model\\attend.cpp:1264; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_QSA_ROWSCORE    read in attention\\qsa\\score.cu:825; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_QSA_SELECT      read in model\\loader.cpp:192; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_QSA_SELECT_RADIX  read in attention\\qwen4_qsa_select_radix.hpp:136; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_QWEN4_QSA_SPLIT       read in attention\\qsa\\score.cu:817; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_READ_TRACE      read in runtime\\engine\\prompt.cpp:155; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_REPLAY          read in model\\loader.cpp:344; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_ROUTER_AHEAD    names an arm that would score layer L's router during layer\n"
                 "                             L-1. Its input is not there yet: layer_head() builds the\n"
                 "                             router's xn_ from the residual after L's own attention, so the\n"
                 "                             only\n"
                 "  HYPER_QWEN4_ROUTER_CACHE    read in runtime\\engine\\experts\\cpu_share.hpp:48; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_QWEN4_ROUTER_CACHE_TTL_TOKENS  read in runtime\\engine\\experts\\pool.cpp:162; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_ROUTER_FUSED_AHEAD  read in runtime\\engine\\experts\\moe.cpp:560; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_ROUTER_LANES    read in runtime\\engine\\experts.cpp:138; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_SCORE_KEYS      read in attention\\qsa\\score.cu:890; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_SELECT_CAPTURE  read in attention\\qsa\\select.cu:1375; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_SEQ_STATE       read in runtime\\multi\\seq_state.cpp:33; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_QWEN4_SHEXP_FOLD      read in model\\block.cpp:629; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_SLOT_TRACE      read in runtime\\engine\\experts\\cache_size.cpp:377; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_QWEN4_TAIL_FUSE       read in model\\block.cpp:81; unset keeps the compiled default\n"
                 "  HYPER_QWEN4_TIER_PLAN_DEVICE  read in runtime\\engine\\experts\\tier_abi.hpp:135; unset keeps\n"
                 "                             the compiled default\n"
                 "  HYPER_QWEN4_TRIM_STACK      read in runtime\\engine\\load.cpp:722; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_QWEN4_VIDEO           read in vision\\qwen4_video.cpp:18; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_RAM_MARGIN_MIB        read in runtime\\engine\\experts.cpp:278; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_RAM_REBALANCE         read in runtime\\engine\\experts.cpp:259; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_READ_AHEAD            read in platform\\memory.cpp:271; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_READ_PICTURES         read in runtime\\engine.cpp:143; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_READ_TIMING           one line with the prompt's phases, so a fixed cost is seen\n"
                 "                             rather than guessed at. Off by default and no clock is read\n"
                 "                             when it is unset.\n"
                 "  HYPER_ROUTER_JOIN           is the control: the fence is taken here, at the top of moe(),\n"
                 "                             as it always was. On (the default) it is taken at the first\n"
                 "                             host read of what ev_ ordered - h_rl_ for the route, h_ahead_\n"
                 "                             for\n"
                 "  HYPER_ROUTER_SPIN           The router fence polls its event instead of letting the driver\n"
                 "                             block on it. A blocking wait that is not already satisfied\n"
                 "                             costs a scheduler quantum on Windows, and this fence runs once\n"
                 "                             a\n"
                 "  HYPER_SHEXP_FUSED           read in model\\block.cpp:664; unset keeps the compiled default\n"
                 "  HYPER_SM60_TABLE            Pascal GP100 (sm_60): mode 8 too, on by default (Tesla P100:\n"
                 "                             bitwise equal on the model's layers, the down projection 116\n"
                 "                             -> 94 us and IQ3_S gate/up 360 -> 229 us in a 28-group VRAM\n"
                 "                             call);\n"
                 "  HYPER_SM61_TABLE            Pascal with dp4a (sm_61): mode 8 as well, on by default (Tesla\n"
                 "                             P40, native_expert_bench on the IQ3_S pack's layers, an\n"
                 "                             18-group call at 2 tokens: IQ3_S 390 -> 255 us, IQ3_XXS 345 ->\n"
                 "                             252 us,\n"
                 "  HYPER_SM70_TABLE            PR 1401: Volta's mode 8 is opt-in until confirmed on a V100\n"
                 "  HYPER_SM75_EXP              Turing (sm_75): mode 4 (native_expert_bench, real Q2_0 rows,\n"
                 "                             bitwise equal to mode 0 on an RTX 2080 Ti: 10 experts x 1\n"
                 "                             entry 47.3 -> 41.4 us, 30 x 1 120.2 -> 100.2 us); the down\n"
                 "                             projection\n"
                 "  HYPER_SM75_IL               Pascal (sm_60, GP100): the same interleaved kernels (bitwise\n"
                 "                             equal to native_mmvq's, mmvq_il_parity), its own table\n"
                 "                             kIlRows_60. HYPER_SM60_TABLE=0 keeps native_mmvq's kernels on\n"
                 "                             a P100; any\n"
                 "  HYPER_SM75_PERF             read in platform\\sm75_series.hpp:27; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_SPEC_TRACE            one line a round with what the gate weighed. Off by default; a\n"
                 "                             probe, not a clock.\n"
                 "  HYPER_SPLIT_MOE             read in runtime\\engine\\load.cpp:101; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_STAGED_TILE_KINDS     read in runtime\\engine\\load.cpp:671; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_STAGE_AB              read in experts\\stage_plan.hpp:19; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_STAGE_GROUP_MAX       read in runtime\\engine\\prompt.cpp:731; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_STAGE_INFO            read in runtime\\engine\\prompt.cpp:589; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_STAGE_LOG             read in runtime\\engine\\prompt.cpp:655; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_STAGE_LOOKAHEAD       read in runtime\\engine\\prompt.cpp:576; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_STREAM_STAGE_KINDS    read in runtime\\engine\\load.cpp:618; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_SUBSYSTEM_DEBUG       read in runtime\\subsystem_log.hpp:21; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_SUBSYSTEM_LOG         read in runtime\\subsystem_log.hpp:15; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_TSUM                  read in kernels\\native\\native_mmvq.cu:1350; unset keeps the\n"
                 "                             compiled default\n"
                 "  HYPER_WARM                  reads the windows with PrefetchVirtualMemory instead of\n"
                 "                             ReadFile: same pages, one syscall a window. Default: read and\n"
                 "                             touch a window at a time. HYPER_WARM=twopass keeps the old\n"
                 "                             whole-range\n"
                 "  HYPER_WINDOW_HALVES         read in runtime\\halves_policy.hpp:34; unset keeps the compiled\n"
                 "                             default\n"
                 "  HYPER_WIN_CHECK             read in runtime\\engine.cpp:621; unset keeps the compiled\n"
                 "                             default\n"
                 "                             runtime loop (A/B pending)\n",
                 kv_format_help(KvFmt::kQ4_0).c_str(), kv_format_help(KvFmt::kQ8_0).c_str(),
                 cache_bias_help().c_str());
}

}  // namespace hyper::cli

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
// hand.  With no pin flag the default policy applies: the first two physical cores are kept for
// the system, the rest are used, and a count spreads one logical processor a core before any SMT
// sibling.  --cpu-threads still wins unchanged when given.
void apply_cpu_affinity(const std::string& cores_spec, const std::string& threads_spec) {
    const bool alias = !cores_spec.empty();
    if (alias && !threads_spec.empty()) {
        std::fprintf(stderr,
                     "hyper: CPU affinity: --cpu-cores and --cpu-threads cannot both be given, left as it is\n");
        return;
    }
    const std::string& spec = alias ? cores_spec : threads_spec;
    const bool default_pin = spec.empty();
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
    int reserved = 0;
    bool assumed = false;
    // A launcher's own pin (Process Lasso and the like) is operator intent: the default policy must not
    // reserve two more cores out of an already narrowed mask, or a request for six cores would silently
    // run on four.  Only an unpinned process (mask equal to the system's) takes the default pin.
    if (default_pin && proc != sys) {
        std::fprintf(stderr, "hyper: CPU affinity: the process is already pinned by its launcher (%d logical "
                             "processors), left as it is\n", (int) available.size());
        return;
    }
    if (default_pin) {
        std::vector<int> core_of;
        assumed = !hyper::hostcli::topology_core_of(available, core_of);
        if (assumed) {   // one core a processor: still safe, just not spread over the real cores
            core_of.resize(available.size());
            for (size_t i = 0; i < available.size(); ++i) core_of[i] = (int) i;
        }
        if (!hyper::hostcli::default_cpu_pin(available, core_of, chosen, reserved, &why)) {
            std::fprintf(stderr, "hyper: CPU affinity: %s\n", why.c_str());
            return;
        }
    } else if (!hyper::hostcli::parse_cpu_pin(spec, available, chosen, &why) ||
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
    if (default_pin)
        std::fprintf(stderr,
                     "hyper: CPU affinity: default pin logical %s, %d of the %d processors this process may use, "
                     "%d physical cores kept for the system, %s topology\n",
                     list.c_str(), (int) chosen.size(), (int) available.size(), reserved,
                     assumed ? "assumed" : "real");
    else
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
    int reserved = 0;
    bool assumed = false;
    // Same rule as Windows: a mask a launcher or container already narrowed is operator intent, so the
    // default policy leaves it alone.  Only an unpinned process takes the default pin.
    {
        const long onln = sysconf(_SC_NPROCESSORS_ONLN);
        if (default_pin && onln > 0 && (long) CPU_COUNT(&allowed_set) < onln) {
            std::fprintf(stderr, "hyper: CPU affinity: the process is already pinned by its launcher (%d logical "
                                 "processors of %ld online), left as it is\n",
                         CPU_COUNT(&allowed_set), onln);
            return;
        }
    }
    if (default_pin) {
        std::vector<int> core_of;
        assumed = !hyper::hostcli::topology_core_of(available, core_of);
        if (assumed) {
            core_of.resize(available.size());
            for (size_t i = 0; i < available.size(); ++i) core_of[i] = (int) i;
        }
        if (!hyper::hostcli::default_cpu_pin(available, core_of, chosen, reserved, &why)) {
            std::fprintf(stderr, "hyper: CPU affinity: %s\n", why.c_str());
            return;
        }
    } else if (!hyper::hostcli::parse_cpu_pin(spec, available, chosen, &why) ||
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
    if (default_pin)
        std::fprintf(stderr,
                     "hyper: CPU affinity: default pin logical %s, %d of the %d processors this process may use, "
                     "%d physical cores kept for the system, %s topology\n",
                     list.c_str(), (int) chosen.size(), (int) available.size(), reserved,
                     assumed ? "assumed" : "real");
    else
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
    // The command line fills one Args; these references keep every line below reading exactly as
    // it did when they were locals of main, so the run path is unchanged by the split.
    Args a;
    if (const int rc = parse_args(argc, argv, a); rc != kParseContinue) return rc;

    // Run imprint (owner order 2026-12-10): every engine log opens with the build stamp and the exact
    // flags this run was launched with, so a logged speed record names the commit and the full flag set
    // that produced it - the blueprint is recoverable from the log alone.
    {
        std::string imprint = "hyper ";
        imprint += HYPER_VERSION;
        imprint += " build ";
        imprint += HYPER_BUILD_ID;
        imprint += " flags:";
        for (int i = 1; i < argc; ++i) {
            imprint += ' ';
            imprint += argv[i] ? argv[i] : "";
        }
        std::fprintf(stderr, "%s\n", imprint.c_str());
    }

    // HYPER_QWEN4_CPU_BENCH=<threads>: the CPU expert path alone over a synthetic layer, its GFLOP/s printed,
    // then exit 0.  A serve run never arms it: serving already owns the pool, and a bench inside it would be a
    // second job on the same workers.  The pin is applied first so the bench runs under the same mask a run does.
    if (const char* bench = std::getenv("HYPER_QWEN4_CPU_BENCH"); bench && bench[0] != '\0' && !a.want_serve) {
        apply_cpu_affinity(a.cpu_cores, a.cpu_threads);
        hyper::cpu_expert_bench(bench);
        return 0;
    }

    Options& o = a.o;
    CacheFlags& cache = a.cache;
    Sampling& s = a.sampling;
    bool& want_serve = a.want_serve;
    long long& max_new = a.max_new;
    int& top_probs = a.top_probs;
    int& ngram_match = a.ngram_match;
    int& mtp_guesses = a.mtp_guesses;
    int& ngram_guesses = a.ngram_guesses;
    int& image_pad = a.image_pad;
    int& check = a.check;
    bool& mtp_on = a.mtp_on;
    bool& draft_head_on = a.draft_head_on;
    bool& ngram_on = a.ngram_on;
    std::string& images = a.images;
    std::string& pinned = a.pinned;
    std::string& cpu_cores = a.cpu_cores;
    std::string& cpu_threads = a.cpu_threads;
    std::vector<int32_t>& ids = a.ids;
    std::vector<int32_t>& eos = a.eos;
    std::vector<int32_t>& follow = a.follow;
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
    // o.batch is the extra sequences, so the owner's cap of 8 answers is batch 0..7.  --concurrency N
    // arrives here as batch N-1, so this is also the --concurrency/--parallel 1..8 refusal.
    if (o.batch < 0 || o.batch > 7 || check < 0 || check > o.batch || (check > 0 && (int) ids.size() <= check)) {
        std::fprintf(stderr, "hyper: --batch takes 0 to 7 extra sequences (at most 8 answers at once), and "
                             "--check-batch at most --batch prompts, each with tokens left of --tokens\n");
        return 2;
    }
    apply_env(a);
    // b75c4e75b2: the sm_86 --draft-conf default, mapped to this engine's draft-confidence knob (--mtp-min-p).
    // Compiled OFF; when on, only the Ampere consumer lane moves, and only while the flag still holds its
    // compiled default.  An explicit --mtp-min-p is therefore never overwritten.
    if constexpr (hyper::qwen4::kMtpSm86DraftConfDefault) {
        if (a.o.mtp_min_p == hyper::qwen4::kMtpDraftMinP) {
            const int lane_cc = hyper::core::device_cc(hyper::core::primary_device());
            a.o.mtp_min_p = hyper::cli::mtp_min_p_default_for_lane(lane_cc);
        }
    }
    // --check-batch: K sequences growing together would take VRAM from the expert cache that the single runs had,
    // and an expert moved to the CPU rounds differently (issue 55).  Their attention rows get VRAM at load instead.
    if (check > 0) o.kv_grow = false;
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
            std::fprintf(stderr, "hyper %s (%s), built for sm_%s; this card is sm_%d (%s)\n", HYPER_VERSION, HYPER_LANE,
                         built, card, dev.name.c_str());
        else
            std::fprintf(stderr, "hyper %s (%s), built for an unrecorded architecture; this card is sm_%d (%s)\n",
                         HYPER_VERSION, HYPER_LANE, card, dev.name.c_str());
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
            std::fprintf(stderr, "hyper: expert swaps floor 0: the swap table starts at its seed entry and "
                                 "grows on demand; the cache still follows the answer\n");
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
            // The stop condition is the file's.  A file that names none of the three keys is refused by name: a
            // reply that can never stop is worse than a load that says so.
            const hyper::qwen4_meta::StopIds stop =
                hyper::qwen4_meta::stop_ids(engine.meta("tokenizer.ggml.eos_token_id"),
                                                   engine.meta("tokenizer.ggml.eot_token_id"),
                                                   engine.meta("tokenizer.ggml.eom_token_id"));
            if (!stop.refusal.empty()) throw std::runtime_error(o.model + ": " + stop.refusal);
            eos = stop.ids;
            std::fprintf(stderr, "hyper: %s: %s\n", o.model.c_str(), stop.note.c_str());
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
        const char* idx_fmt = std::getenv("HYPER_QWEN4_IDX_KV");
        env_in.idx_kv = (idx_fmt != nullptr && *idx_fmt != '\0') ? idx_fmt : "q4_0";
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
