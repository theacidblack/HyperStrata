// src/hyper/arch/qwen4/runtime/engine/load/weights.cpp - the shape read, the weight upload and the page warming of the Qwen4 engine, split out of load.cpp.
#include "runtime/engine.hpp"
#include "runtime/draft_sync.hpp"
#include "runtime/env_policy.hpp"
#include "runtime/net_load/report.hpp"
#include "runtime/halves_policy.hpp"
#include "runtime/read_policy.hpp"
#include "runtime/router_ahead.hpp"
#include "runtime/net_load/policy.hpp"
#include "experts/stage_copy.hpp"
#include "experts/stage_plan.hpp"
#include "experts/moe_group.hpp"
#include "experts/qwen4_row_table.hpp"
#include "experts/brain/heat_map.hpp"

#include "vision/vision_registry.hpp"
#include "kernels/mmq/mmq.hpp"
#include "qwen4.hpp"
#include "model/qwen4_profile.hpp"
#include "runtime/runtime.hpp"
#include "kernels/misc/kernels.hpp"
#include "runtime/batch_rows.hpp"
#include "runtime/family_split.hpp"
#include "runtime/hold_quota.hpp"
#include "runtime/tail_policy.hpp"
#include "runtime/window_budget.hpp"
#include "kernels/native/native_mmvq.hpp"
#include "platform/memory.hpp"
#include "platform/utf8_path.hpp"

#include "ggml.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <platform/cpu_relax.hpp>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

#ifdef __linux__
#include <sched.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>
#include <psapi.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#endif

namespace hyper {

static_assert(kMaxUsed == kQwen4MaxUsed, "runtime.hpp kMaxUsed must equal the shape reader's kQwen4MaxUsed");

namespace {

// A byte of every page of a span of the mapped files, read: its pages come into this process.
void touch_pages(const uint8_t* p, size_t n);

// One span's bytes, read and then their pages touched, a window at a time: the
// drive fills the cache while this thread takes the window it just read into its
// page table, so the read time and the fault time overlap instead of adding.
// A span is one expert's gate, up and down or a run of experts, never a hole, so
// one window is inside one file.
//
// The handle carries no cache hint on purpose. FILE_FLAG_SEQUENTIAL_SCAN tells
// the cache manager to discard pages behind the reader, and those pages are the
// ones the mapping reads while a prompt runs.
void warm_stream(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
                 const std::atomic<bool>& quit, WarmProgress* prog, size_t first, size_t last,
                 bool prefetch) {
    constexpr size_t kChunk = size_t(32) << 20;   // one request, and the window touched after it
    constexpr size_t kBatch = size_t(64) << 20;   // a prefetch range
#ifdef _WIN32
    std::vector<HANDLE> files(prefetch ? 0 : model.paths().size(), INVALID_HANDLE_VALUE);
    std::vector<uint8_t> buf(prefetch ? 0 : kChunk);
#elif defined(__linux__)
    // Linux reads every window with pread before it touches the pages, so the buffer is
    // always made: the prefetch branch below uses madvise and never fills it.
    std::vector<int> files(prefetch ? 0 : model.paths().size(), -1);
    std::vector<uint8_t> buf(kChunk);
    struct FdCloser {
        std::vector<int>& fds;
        ~FdCloser() { for (int fd : fds) if (fd >= 0) ::close(fd); }
    } closer{files};
#else
    // No read-ahead on this system: touch the pages the mapping will read.
    (void) prefetch;
    (void) model;
    for (size_t si = first; si < last && !quit.load(std::memory_order_relaxed); ++si) {
        const auto& s = spans[si];
        touch_pages(s.first, s.second);
        if (prog) prog->add(s.second);
    }
    return;
#endif
    for (size_t si = first; si < last && !quit.load(std::memory_order_relaxed); ++si) {
        const auto& s = spans[si];
#ifdef _WIN32
        if (prefetch) {
            for (size_t at = 0; at < s.second; at += kBatch) {
                if (quit.load(std::memory_order_relaxed)) return;
                const size_t n = std::min(kBatch, s.second - at);
                WIN32_MEMORY_RANGE_ENTRY e{};
                e.VirtualAddress = (PVOID) (s.first + at);
                e.NumberOfBytes = (SIZE_T) n;
                PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0);
                touch_pages(s.first + at, n);
                if (prog) prog->add(n);
            }
            continue;
        }
        const auto [file, off] = model.place(s.first);
        HANDLE* h = nullptr;
        if (file >= 0) {
            h = &files[(size_t) file];
            if (*h == INVALID_HANDLE_VALUE)
                *h = CreateFileA(model.paths()[(size_t) file].c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
            if (*h == INVALID_HANDLE_VALUE) h = nullptr;
        }
        for (size_t at = 0; at < s.second; at += kChunk) {
            if (quit.load(std::memory_order_relaxed)) goto done;
            const size_t n = std::min(kChunk, s.second - at);
            if (h) {
                OVERLAPPED o{};
                o.Offset = (DWORD) (off + at);
                o.OffsetHigh = (DWORD) ((off + at) >> 32);
                DWORD got = 0;
                if (!ReadFile(*h, buf.data(), (DWORD) n, &got, &o)) h = nullptr;   // the touch below reads it
            }
            touch_pages(s.first + at, n);
            if (prog) prog->add(n);
        }
#elif defined(__linux__)
        if (prefetch) {
            // madvise wants a page boundary; the span's first page is mapped already.
            static const size_t page = (size_t) ::sysconf(_SC_PAGESIZE);
            for (size_t at = 0; at < s.second; at += kBatch) {
                if (quit.load(std::memory_order_relaxed)) return;
                const size_t n = std::min(kBatch, s.second - at);
                const size_t p = (size_t) (s.first + at);
                const size_t base = p & ~(page - 1);
                ::madvise((void*) base, (p - base) + n, MADV_WILLNEED);
                touch_pages(s.first + at, n);
                if (prog) prog->add(n);
            }
            continue;
        }
        // The Windows read-then-touch, through pread: the drive fills the cache while this thread
        // takes the window it just read into its page table.  A span stays inside one file.
        const auto [file, off] = model.place(s.first);
        int* fd = nullptr;
        if (file >= 0) {
            fd = &files[(size_t) file];
            if (*fd < 0) *fd = ::open(model.paths()[(size_t) file].c_str(), O_RDONLY | O_CLOEXEC);
            if (*fd < 0) fd = nullptr;
        }
        for (size_t at = 0; at < s.second; at += kChunk) {
            if (quit.load(std::memory_order_relaxed)) return;
            const size_t n = std::min(kChunk, s.second - at);
            if (fd != nullptr) {
                if (::pread(*fd, buf.data(), n, (off_t) (off + at)) < 0) fd = nullptr;   // the touch below reads it
            }
            touch_pages(s.first + at, n);
            if (prog) prog->add(n);
        }
#else
        for (size_t at = 0; at < s.second; at += kChunk) {
            if (quit.load(std::memory_order_relaxed)) return;
            const size_t n = std::min(kChunk, s.second - at);
            touch_pages(s.first + at, n);
            if (prog) prog->add(n);
        }
#endif
    }
#ifdef _WIN32
done:
    for (HANDLE fh : files)
        if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
#endif
}

#ifdef _WIN32
void read_cached(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
                 const std::atomic<bool>& quit, size_t first, size_t last) {
    constexpr size_t kPiece = size_t(32) << 20;
    std::vector<HANDLE> files(model.paths().size(), INVALID_HANDLE_VALUE);
    std::vector<uint8_t> buf(kPiece);
    for (size_t si = first; si < last && si < spans.size(); ++si) {
        const auto& s = spans[si];
        const auto [file, off] = model.place(s.first);
        if (file < 0) continue;
        HANDLE& h = files[(size_t) file];
        if (h == INVALID_HANDLE_VALUE)
            h = CreateFileA(model.paths()[(size_t) file].c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        for (size_t at = 0; at < s.second && !quit.load(std::memory_order_relaxed); at += kPiece) {
            OVERLAPPED o{};
            o.Offset = (DWORD) (off + at);
            o.OffsetHigh = (DWORD) ((off + at) >> 32);
            DWORD got = 0;
            if (!ReadFile(h, buf.data(), (DWORD) std::min(kPiece, s.second - at), &got, &o)) break;
        }
    }
    for (HANDLE h : files)
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
}
#endif

// A byte of every page of a span of the mapped files, read: its pages come into this process.
void touch_pages(const uint8_t* p, size_t n) {
    volatile uint8_t seen = 0;
    for (size_t at = 0; at < n; at += 4096) seen = (uint8_t) (seen + p[at]);
    if (n > 0) seen = (uint8_t) (seen + p[n - 1]);   // its last page, when it starts in one
}

// The mapped file's pages come into this process's page table as they are first read, a fault every few pages,
// and an expert read through those faults arrives at half the speed: 21.0 against 11.0 ms a token for one recorded model
// on the two-socket Xeon, while every expert a token meets is new to the process.  So the
// spans are read once, beside whatever the engine is doing: the 100 GiB of a model that the file cache holds take
// it 4 s.  What the cache does not hold is read from the disk here, not while a token waits.
//
// On Windows a fault reads only a few pages from the disk: 1.3 GB/s from a laptop's SSD, so the 10 GiB of experts
// the file cache did not hold took 10 s, and an answer asked meanwhile came at half speed.  The same bytes read
// through the file cache come at 3.2 GB/s (it reads ahead in large requests), and the mapping shares the cache's
// pages, so the spans are read from the file and then touched.  Four streams took 16.8 s off a cold 15.9 GiB
// load on the lab's NVMe: the drive serves several queues better than one, and the touch pass then finds the
// pages in memory.  PrefetchVirtualMemory() returns at once and brings nothing in.
void warm_span(const std::pair<const uint8_t*, size_t>& s, const std::atomic<bool>& quit, WarmProgress* prog) {
    constexpr size_t kLook = size_t(16) << 20;
    for (size_t at = 0; at < s.second; at += kLook) {
        if (quit.load(std::memory_order_relaxed)) return;
        const size_t n = std::min(kLook, s.second - at);
        touch_pages(s.first + at, n);
        if (prog) prog->add(n);
    }
}

void map_pages(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
               const std::atomic<bool>& quit, WarmProgress* prog = nullptr) {
    if (spans.empty()) return;
    // A thread per stream, each its own range of spans. One stream leaves the drive idle
    // between requests; four keep its queues full and halve a cold load.
    constexpr int kStreams = 4;
    // HYPER_WARM=prefetch reads the windows with PrefetchVirtualMemory instead of
    // ReadFile: same pages, one syscall a window. Default: read and touch a window
    // at a time. HYPER_WARM=twopass keeps the old whole-range read, then touch.
    static const char* const mode = std::getenv("HYPER_WARM");
    const bool prefetch = mode && std::strcmp(mode, "prefetch") == 0;
    const bool twopass = mode && std::strcmp(mode, "twopass") == 0;
    const int n = (int) std::min<size_t>(kStreams, spans.size());
    std::vector<std::thread> threads;
    threads.reserve((size_t) n);
    for (int t = 0; t < n; ++t) {
        const size_t first = spans.size() * (size_t) t / (size_t) n;
        const size_t last = spans.size() * (size_t) (t + 1) / (size_t) n;
        threads.emplace_back([&, first, last] {
#ifdef _WIN32
            if (twopass) {
                read_cached(spans, model, quit, first, last);
                for (size_t si = first; si < last && !quit.load(std::memory_order_relaxed); ++si)
                    warm_span(spans[si], quit, prog);
                return;
            }
            warm_stream(spans, model, quit, prog, first, last, prefetch);
#else
            (void) twopass;
            if (prefetch) {
                for (size_t si = first; si < last && !quit.load(std::memory_order_relaxed); ++si)
                    warm_span(spans[si], quit, prog);
                return;
            }
            warm_stream(spans, model, quit, prog, first, last, false);
#endif
        });
    }
    for (std::thread& th : threads) th.join();
}

// Experts [e0, e1) of L in the mapped file, to f(start, bytes): their gates and ups (one span where the file keeps
// an expert's two in one tensor), and their downs.
template <class F> void expert_bytes(const Layer& L, int e0, int e1, F&& f) {
    const size_t n = (size_t) (e1 - e0);
    f(L.exp_gate + (size_t) e0 * L.gu_stride, n * L.gu_stride);
    if (L.gu_stride == L.gu_bytes) f(L.exp_up + (size_t) e0 * L.u_stride, n * L.u_stride);
    f(L.exp_down + (size_t) e0 * L.d_bytes, n * L.d_bytes);
}

// expert_bytes() of each run of L's experts that take() takes, a run of neighbours in one call
template <class P, class F> void expert_runs(const Layer& L, int n_expert, P&& take, F&& f) {
    for (int e = 0; e < n_expert;) {
        if (!take(e)) {
            ++e;
            continue;
        }
        int g = e + 1;
        while (g < n_expert && take(g)) ++g;
        expert_bytes(L, e, g, f);
        e = g;
    }
}

#ifdef __linux__
// A cgroup's memory limit is not in /proc/meminfo: a container, or a systemd scope, with one shows the host's RAM.
// The room under the tightest limit on the way to the root: each limit less what its group holds that the kernel
// cannot drop (its file pages it can).  SIZE_MAX when no group has a limit.
size_t cgroup_room() {
    std::string path;
    if (FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), f))
            if (std::strncmp(line, "0::", 3) == 0) {
                path = line + 3;
                break;
            }
        std::fclose(f);
    }
    while (!path.empty() && path.back() == '\n') path.pop_back();
    if (path.empty() || path[0] != '/') return SIZE_MAX;   // cgroup v1 only
    size_t room = SIZE_MAX;
    for (;;) {
        const std::string dir = "/sys/fs/cgroup" + (path == "/" ? std::string() : path);
        unsigned long long max = 0, cur = 0, file = 0;
        bool limited = false;   // "max" when there is no limit
        if (FILE* f = std::fopen((dir + "/memory.max").c_str(), "r")) {
            limited = std::fscanf(f, "%llu", &max) == 1;
            std::fclose(f);
        }
        if (limited) {
            if (FILE* f = std::fopen((dir + "/memory.current").c_str(), "r")) {
                if (std::fscanf(f, "%llu", &cur) != 1) cur = 0;
                std::fclose(f);
            }
            if (FILE* f = std::fopen((dir + "/memory.stat").c_str(), "r")) {
                char key[64];
                unsigned long long v = 0;
                while (std::fscanf(f, "%63s %llu", key, &v) == 2)
                    if (std::strcmp(key, "file") == 0) {
                        file = v;
                        break;
                    }
                std::fclose(f);
            }
            const unsigned long long held = cur > file ? cur - file : 0;
            room = std::min(room, max > held ? (size_t) (max - held) : 0);
        }
        if (path == "/") break;
        const size_t cut = path.find_last_of('/');
        path = cut == 0 ? "/" : path.substr(0, cut);
    }
    return room;
}
#endif

// The RAM the machine has free for the model's file, or 0 when it cannot tell: under a cgroup's limit, what that
// leaves if it is less.
size_t ram_available() {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    size_t kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), f))
            if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
        std::fclose(f);
    }
#ifdef __linux__
    return std::min(kb << 10, cgroup_room());
#else
    return kb << 10;
#endif
#endif
}
}  // namespace

// What every architecture's file says of the model: its layers, its width, its vocabulary and its experts.
//
// The block that guesses a second token after the model's own is one more block after the model's.  It is the
// model's and not a file's: a file that leaves it out can take it from another file of the model (draft_model).
// One converter gives the block a token table or an output matrix of its own, which this engine does not run.
void Engine::load_shape() {
    // The nextn/MTP block is optional: a file that does not name it ships only its trunk blocks, so it loads with
    // the drafter off instead of being refused.  A value that is not a number is still refused by name.
    const qwen4_meta::Decision nextn = qwen4_meta::nextn_layers(meta_in(*gg_, "nextn_predict_layers"));
    if (nextn.refused) throw std::runtime_error("qwen4exp: " + nextn.text);
    if (nextn.value > 1)
        throw std::runtime_error(opt_.model + " carries " + std::to_string(nextn.value) +
                                 " nextn blocks (nextn_predict_layers); this engine guesses with one");
    n_layer_ = shape_i("block_count") - (int) nextn.value;
    // Whether the block is there, partly there, or absent is one host rule (plan_nextn).  A partial block is
    // refused naming the tensor; a flag that asked for a head and finds none is refused naming the flag.  Only a
    // complete block, in the model or the draft file, becomes the drafter.
    const std::string block_prefix = "blk." + std::to_string(n_layer_) + ".";
    auto has_nextn = [&](const std::string& full) {
        return (nextn.value == 1 && gg_->find(full) != nullptr) || (dg_ && dg_->find(full) != nullptr);
    };
    const bool draft_asked = opt_.draft && opt_.window != 1;
    const hyper::NextnPlan plan =
        hyper::plan_nextn(has_nextn, block_prefix, draft_asked && !opt_.draft_model.empty(), "--draft-model");
    if (!plan.refusal.empty()) throw std::runtime_error(plan.refusal);
    if (!plan.note.empty()) std::fprintf(stderr, "hyper: %s\n", plan.note.c_str());
    block_ = nullptr;   // a second load on this Engine must not keep a block from the first
    if (plan.draft && draft_asked) {
        const std::string probe = blk(n_layer_, "nextn.eh_proj.weight");
        if (nextn.value == 1 && gg_->find(probe)) block_ = gg_.get();
        else if (dg_ && dg_->find(probe)) block_ = dg_.get();
    }
    draft_ = block_ && !tensor(n_layer_, "nextn.embed_tokens.weight") &&
             !tensor(n_layer_, "nextn.shared_head_head.weight");
    if (!draft_) block_ = nullptr;
    block_layer_ = draft_;
    n_embd_ = shape_i("embedding_length");
    // a file without the key has as many tokens as its token table; the assumption is named once, never silent
    const TensorInfo* te = gg_->find("token_embd.weight");
    const qwen4_meta::Decision vocab =
        qwen4_meta::vocab_size(meta_in(*gg_, "vocab_size"), te && te->shape.size() == 2 ? (int64_t) te->shape[1] : 0);
    if (!vocab.text.empty()) std::fprintf(stderr, "hyper: qwen4exp: %s\n", vocab.text.c_str());
    n_vocab_ = (int) vocab.value;
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    n_expert_ = shape_i("expert_count");
    n_used_ = shape_i("expert_used_count");
    n_ff_exp_ = shape_i("expert_feed_forward_length");
    // absent, the shared expert is as wide as a routed one; the assumption is named once, never silent
    const qwen4_meta::Decision shexp =
        qwen4_meta::shared_feed_forward(meta_in(*gg_, "expert_shared_feed_forward_length"), n_ff_exp_);
    if (!shexp.text.empty()) std::fprintf(stderr, "hyper: qwen4exp: %s\n", shexp.text.c_str());
    n_ff_shexp_ = (int) shexp.value;

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    need(n_layer_ > 0 && n_embd_ > 0 && n_embd_ % 32 == 0 && n_vocab_ > 0, "bad block_count or embedding_length");
    need(n_used_ >= 1 && n_used_ <= kMaxUsed && n_used_ <= n_expert_, "bad expert_used_count");

    // a block from another file must be this model's: a pruned model's has fewer experts to choose among
    if (block_ && block_ != gg_.get()) {
        const TensorInfo* gate = tensor(n_layer_, "ffn_gate_inp.weight");
        if (!gate || gate->shape.size() != 2 || (int64_t) gate->shape[0] != n_embd_ ||
            (int64_t) gate->shape[1] != n_expert_)
            throw std::runtime_error(opt_.draft_model + " is not a file of this model: its block's router is " +
                                     (gate ? shape_of(*gate) : std::string("missing")) + ", the model's layers have [" +
                                     std::to_string(n_embd_) + ", " + std::to_string(n_expert_) + "]");
    }
}

// A MoE layer: its router and shared expert to VRAM, and its routed experts' places in the file, where they
// stay; fill_expert_cache() copies the ones VRAM has room for.  A file may keep an expert's gate and up in one
// tensor, the gate's rows first.
void Engine::load_moe(int il, bool shared) {
    Layer& L = layers_[(size_t) il];
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    L.moe = true;
    L.gate_inp = mat("ffn_gate_inp.weight", n_embd_, n_expert_);
    if (shared) {
        // The shared expert has no cpu_expert_types_ok() gate of its own, and a finetune may now change
        // n_ff_shexp_. Check its down row is whole blocks of its own type here, by tensor name, instead of
        // letting native_mmvq throw in the middle of an answer.
        if (const TensorInfo* td = tensor(il, "ffn_down_shexp.weight")) {
            const int block = (int) ggml_blck_size((ggml_type) td->type);
            if (block <= 0 || n_ff_shexp_ % block != 0)
                throw std::runtime_error(td->name + " is " + shape_of(*td) + ", and its " +
                                         std::to_string(n_ff_shexp_) + "-value rows are not whole blocks of type " +
                                         std::to_string((int) td->type));
        }
        L.sh_gate = mat("ffn_gate_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
    }

    auto exps = [&](const char* n, int64_t n_in, int64_t rows) -> const TensorInfo& {
        const TensorInfo* t = tensor(il, n);
        if (!t) throw std::runtime_error("the GGUF has no tensor " + blk(il, n));
        if (t->shape.size() != 3 || (int64_t) t->shape[0] != n_in || (int64_t) t->shape[1] != rows ||
            (int64_t) t->shape[2] != n_expert_)
            throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                     std::to_string(rows) + ", " + std::to_string(n_expert_) + "]");
        return *t;
    };
    const TensorInfo& td = exps("ffn_down_exps.weight", n_ff_exp_, n_embd_);
    L.d_type = td.type;
    L.d_bytes = home(td).payload(td) / (size_t) n_expert_;
    L.exp_down = home(td).data(td);
    if (tensor(il, "ffn_gate_up_exps.weight")) {
        const TensorInfo& gu = exps("ffn_gate_up_exps.weight", n_embd_, 2 * n_ff_exp_);
        L.gu_type = gu.type;
        L.gu_stride = home(gu).payload(gu) / (size_t) n_expert_;
        L.gu_bytes = L.gu_stride / 2;
        L.exp_gate = home(gu).data(gu);
        L.exp_up = L.exp_gate + L.gu_bytes;
        L.u_type = L.gu_type;
        L.u_bytes = L.gu_bytes;
        L.u_stride = L.gu_stride;
    } else {
        const TensorInfo& tg = exps("ffn_gate_exps.weight", n_embd_, n_ff_exp_);
        const TensorInfo& tu = exps("ffn_up_exps.weight", n_embd_, n_ff_exp_);
        L.gu_type = tg.type;
        L.gu_stride = L.gu_bytes = home(tg).payload(tg) / (size_t) n_expert_;
        L.u_type = tu.type;
        L.u_stride = L.u_bytes = home(tu).payload(tu) / (size_t) n_expert_;
        L.exp_gate = home(tg).data(tg);
        L.exp_up = home(tu).data(tu);
        // up starts gu_bytes into a slot, which keeps every slot's blocks at 8 bytes (see the slot sizes)
        if (L.mixed() && L.gu_bytes % 8 != 0)
            throw std::runtime_error(tg.name + " and " + tu.name + " have different types and the gate of an expert is "
                                     + std::to_string(L.gu_bytes) + " bytes, not a multiple of 8");
    }
    L.gu_step = L.gu2();
    if (L.mixed()) {   // a layer with two expert types: the step is a whole block of each, e.g. 335,872 + 270,336 bytes
        // 16 like a slot stride (experts_fill.cpp's slot unit): Q6_K + IQ4_XS lcm to 14,280, an 8-only multiple
        // that would leave every other staged expert off the 16-byte copies (mul_at/cp.async).
        const size_t unit = std::lcm(std::lcm(ggml_type_size((ggml_type) L.gu_type), ggml_type_size((ggml_type) L.u_type)),
                                     size_t(16));
        L.gu_step = (L.gu_step + unit - 1) / unit * unit;
    }
    // NVFP4 experts converted from NVIDIA's checkpoints carry each expert's global scale of gate, up and down
    // (llama.cpp's ffn_*_exps_s).  Gate's and up's go on their products ahead of the activation (ExpertScales),
    // down's on the expert's weight in its token's sum.  Only NVFP4's: a companion scale tensor is its own.
    const bool nv = L.gu_type == GGML_TYPE_NVFP4 || L.u_type == GGML_TYPE_NVFP4 || L.d_type == GGML_TYPE_NVFP4;
    // A file may keep gate and up in one tensor: then it has one scale an expert for both halves, and the same
    // factor goes on each product.  Read after the separate scales below, so that their absence cannot clear it.
    const TensorInfo* joined_s = nv ? tensor(il, "ffn_gate_up_exps.scale") : nullptr;
    // A projection of another type in the same layer has none (an NVFP4 quant with some ups as Q4_K).
    const auto one = [&](const char* n, uint32_t type, Dev& d, std::vector<float>& h) {
        const TensorInfo* t = tensor(il, n);
        h.clear();
        if (type != GGML_TYPE_NVFP4 || !t) return;
        if (t->type != kTypeF32) throw std::runtime_error(t->name + " is not F32");
        d = upload(t, blk(il, n), n_expert_, 1, kF32);
        h.resize((size_t) n_expert_);
        std::memcpy(h.data(), home(*t).data(*t), h.size() * sizeof(float));
    };
    one("ffn_gate_exps.scale", L.gu_type, L.s_gate, L.h_s_gate);
    one("ffn_up_exps.scale", L.u_type, L.s_up, L.h_s_up);
    one("ffn_down_exps.scale", L.d_type, L.s_down, L.h_s_down);
    if (joined_s) {
        if (L.gu_type != GGML_TYPE_NVFP4 || L.u_type != L.gu_type)
            throw std::runtime_error(joined_s->name + " is the scale of a joined gate and up, but this layer's are not");
        if (joined_s->type != kTypeF32 || (int64_t) joined_s->elements() != n_expert_)
            throw std::runtime_error(joined_s->name + " is " + shape_of(*joined_s) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        L.s_gate = upload(joined_s, blk(il, "ffn_gate_up_exps.scale"), n_expert_, 1, kF32);
        L.s_up = L.s_gate;
        L.h_s_gate.resize((size_t) n_expert_);
        std::memcpy(L.h_s_gate.data(), home(*joined_s).data(*joined_s), L.h_s_gate.size() * sizeof(float));
        L.h_s_up = L.h_s_gate;
    }
    std::string err;
    if (!cpu_expert_types_ok((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_, err) ||
        !cpu_expert_types_ok((int) L.u_type, (int) L.d_type, n_embd_, n_ff_exp_, err))
        throw std::runtime_error(blk(il, "ffn_*_exps.weight: ") + err);
    L.slot.assign((size_t) n_expert_, nullptr);
    ++n_moe_;
}

// The file a tensor is in.
const Shards& Engine::home(const TensorInfo& t) const {
    return block_ && gg_->find(t.name) != &t ? *block_ : *gg_;
}

// A tensor to VRAM.  It goes as the file has it when the kernels compute with that type.  Otherwise it is
// converted on the way: to F32 where a kernel reads floats, to BF16 for a matrix.  `fix` is applied to every
// value, which also takes the float path.  While dense_ is null the call only adds up the arena (load() runs the
// model's tensors through twice).
Dev Engine::upload(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                   float (*fix)(float)) {
    Dev d = upload_as(t, name, n_in, n_out, want, fix);
    d.scale = global_scale(*t);
    return d;
}

// An NVFP4 matrix converted from NVIDIA's checkpoints has its global scale beside it, "<name>.scale" for
// "<name>.weight" (llama.cpp's *_s tensors, which multiply the product): about 1e-4, so it cannot go into the
// blocks' E4M3 scales.  1 for any other matrix.
float Engine::global_scale(const TensorInfo& t) const {
    static const std::string w = ".weight";
    if (t.type != GGML_TYPE_NVFP4 || t.name.size() <= w.size() ||
        t.name.compare(t.name.size() - w.size(), w.size(), w) != 0)
        return 1.0f;
    const TensorInfo* s = home(t).find(t.name.substr(0, t.name.size() - w.size()) + ".scale");
    if (!s || s->type != kTypeF32 || s->elements() != 1) return 1.0f;
    // The one tensor read that is not a row: bounds-check it first, so a truncated file fails with the reader's
    // "does not fit its file" instead of reading past the mapping.
    const Shards& sh = home(*s);
    const size_t bytes = sh.payload(*s);
    if (bytes < sizeof(float)) return 1.0f;
    float v;
    std::memcpy(&v, sh.data(*s), sizeof v);
    return v;
}

Dev Engine::upload_as(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                      float (*fix)(float)) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    const uint64_t rest = t->elements() / std::max<uint64_t>(t->shape[0], 1);
    if ((int64_t) t->shape[0] != n_in || (int64_t) rest != n_out)
        throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                 std::to_string(n_out) + "]");
    const size_t bytes = home(*t).payload(*t), count = (size_t) t->elements();
    if (dense_) uploaded_.emplace_back(home(*t).data(*t), bytes);
    if (want == kGuessMat && !fix && n_in % ggml_blck_size((ggml_type) guess_type_) == 0 &&
        ggml_get_type_traits((ggml_type) t->type)->to_float) {
        const size_t row = ggml_row_size((ggml_type) guess_type_, n_in), out = row * (size_t) n_out;
        const Dev d{dense_ ? dense_ + dense_at_ : nullptr, guess_type_, (int) n_in, (int) n_out};
        dense_at_ += pad(out) + kTail;
        if (!dense_) return d;
        if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
        // a few thousand rows at a time, to floats and to the type, on threads of their own: the engine's are not
        // started yet
        const size_t in_row = bytes / (size_t) n_out, rows = 4096;
        std::vector<uint8_t> q(out);
        std::vector<float> f(rows * (size_t) n_in);
        const ggml_to_float_t to_float = ggml_get_type_traits((ggml_type) t->type)->to_float;
        const uint8_t* src = (const uint8_t*) home(*t).data(*t);
        Workers pool(std::max(1u, std::thread::hardware_concurrency() / 2));
        for (size_t r0 = 0; r0 < (size_t) n_out; r0 += rows) {
            const size_t m = std::min(rows, (size_t) n_out - r0);
            pool.run((int) ((m + 255) / 256), [&](int k) {
                const size_t a = (size_t) k * 256, b = std::min(m, a + 256);
                to_float(src + (r0 + a) * in_row, f.data() + a * n_in, (int64_t) ((b - a) * n_in));
                ggml_quantize_chunk((ggml_type) guess_type_, f.data() + a * n_in, q.data() + (r0 + a) * row, 0,
                                    (int64_t) (b - a), n_in, nullptr);
            });
        }
        h2d(d.p, q.data(), out);
        return d;
    }
    const bool as_is = !fix && (t->type == kTypeF32 || (want != kF32 && t->type == kTypeBF16) ||
                                (want == kAnyMat && kernels::native_mmvq_supported((int) t->type)));
    const uint32_t type = as_is ? t->type : want == kF32 ? kTypeF32 : kTypeBF16;
    // A matrix whose type no kernel here reads is REFUSED, not requantized. A silent BF16 conversion changes the
    // shipped precision (and doubles an F16/F32 file's bytes) with no line saying so. Only an explicit request
    // converts - kF32 (a float matrix), kGuessMat (the drafter's guess matrix) or `fix` (a value transform) - and
    // each of those is named at its call site. Everything else names the tensor and its type id.
    if (!as_is && !fix && want != kF32 && want != kGuessMat)
        throw std::runtime_error(t->name + " is " + shape_of(*t) + " (ggml type " + std::to_string((int) t->type) +
                                 "), a quant this engine has no kernel for; convert the file to a native type "
                                 "(SUPPORT.md) rather than run it at another precision");
    const size_t out = as_is ? bytes : count * (type == kTypeF32 ? sizeof(float) : sizeof(uint16_t));
    if (type == kTypeBF16) bf16_max_ = std::max(bf16_max_, count);
    const Dev d{dense_ ? dense_ + dense_at_ : nullptr, type, (int) n_in, (int) n_out};
    dense_at_ += pad(out) + kTail;
    if (!dense_) return d;
    if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
    if (as_is) {
        h2d(d.p, home(*t).data(*t), bytes);
        return d;
    }

    std::vector<float> f(count);
    const ggml_type_traits* traits = ggml_get_type_traits((ggml_type) t->type);
    if (t->type == kTypeF32) std::memcpy(f.data(), home(*t).data(*t), bytes);
    else if (traits && traits->to_float) traits->to_float(home(*t).data(*t), f.data(), (int64_t) count);
    else throw std::runtime_error(t->name + " is " + shape_of(*t) + ", a type this engine cannot read");
    if (fix)
        for (float& v : f) v = fix(v);
    if (type == kTypeF32) {
        h2d(d.p, f.data(), out);
        return d;
    }
    std::vector<ggml_bf16_t> h(count);
    ggml_fp32_to_bf16_row(f.data(), h.data(), (int64_t) count);
    h2d(d.p, h.data(), out);
    return d;
}

void Engine::start_warm(bool sync) {
    warm_spans_.clear();
    if (!warm_on_load_ || layers_.empty() || cached_ >= total_experts()) return;
    refresh_scores();
    refresh_partners();
    struct CandW {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<CandW> out;
    size_t all = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            const size_t bytes = L.gu2() + L.d_bytes;
            const size_t i = il * (size_t) n_expert_ + (size_t) e;
            const double used = expert_rating((int) il, i);
            out.push_back({(int) il, e, bytes, used});
            all += bytes;
        }
    }
    if (!out.empty()) {
        // One GiB stays free while the file is read, so the load itself never
        // pushes the PC into its own paging. The model's own pages are the
        // only copy: they are the mapped file, not a second buffer.
        const size_t avail = ram_available();
        constexpr size_t kReserve = size_t(1) << 30;
        size_t budget = avail ? (avail > kReserve ? avail - kReserve : 0) : all;
        if (budget > all) budget = all;
        std::sort(out.begin(), out.end(), [](const CandW& a, const CandW& b) {
            return a.value != b.value ? a.value > b.value : (a.il != b.il ? a.il < b.il : a.e < b.e);
        });
        std::vector<uint8_t> take(layers_.size() * (size_t) n_expert_, 0);
        size_t got = 0;
        for (const CandW& c : out) {
            if (got >= budget) break;
            if (c.bytes > budget - got) continue;   // a smaller expert may still fit
            take[(size_t) c.il * n_expert_ + (size_t) c.e] = 1;
            got += c.bytes;
        }
        std::vector<std::pair<const uint8_t*, size_t>> spans;
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            expert_runs(L, n_expert_,
                        [&](int e) { return !L.slot[(size_t) e] && take[il * (size_t) n_expert_ + (size_t) e]; },
                        [&](const uint8_t* p, size_t n) { spans.emplace_back(p, n); });
        }
        size_t bytes = 0;
        for (const auto& s : spans) bytes += s.second;
        if (bytes) {
            warm_spans_ = std::move(spans);
            warm_.done.store(0);
            warm_.total = bytes;
            warm_.shown.store(-1);
            warm_started_ = std::chrono::steady_clock::now();
            std::fprintf(stderr, "hyper: load: warming %.1f of %.1f GiB of experts into RAM%s\n",
                         (double) bytes / (1 << 30), (double) all / (1 << 30),
                         bytes < all ? "; the least used stay in the mapped file" : "");
            if (sync) {
                map_pages(warm_spans_, *gg_, map_quit_, &warm_);
            } else {
                warm_thread_ = std::thread([this] { map_pages(warm_spans_, *gg_, map_quit_, &warm_); });
            }
        }
    }
}

// The census: one row a memory class, from the member each class maps to (CENSUS-MAP.md).  A class
// with no owner member yet keeps its row at 0 - a zero row is honest, an absent row is not.  O(classes):
// one add() a class, no allocation, no card, no clock; it runs at load and once an answer, never a token.
// Tier and reclaimable follow the census: Dense/GlobalDense/SharedExpert/MtpWeights are must-residencies,
// the routed experts, KV, indexer halves, staging and PLE row cache are reclaimable, and every class with
// no engine owner (Vision, Tokenizer, Process, PageCache, CudaContext, PinnedHost) is reported, not guessed.
void Engine::census_classes() {
    // The Qwen4 owners the Engine base cannot name.  This census is built into the Qwen4 unit only, so
    // the downcast is exact and the accessors below are const and card-free.
    const Qwen4& q4 = *static_cast<const Qwen4*>(this);
    net_load_.n = 0;
    net_load_.add(net_load::ClassId::Dense, net_load::Tier::Vram, dense_bytes_, false);
    net_load_.add(net_load::ClassId::GlobalDense, net_load::Tier::Vram, 0, false);        // no owner field yet (census): inside dense_bytes_
    net_load_.add(net_load::ClassId::RoutedExpert, net_load::Tier::Vram, exp_at_, true);  // the resident arena
    net_load_.add(net_load::ClassId::SharedExpert, net_load::Tier::Vram, 0, false);       // no owner field yet (census): inside dense_bytes_
    // The PLE shard is a read-only file mapping: its extent is rows * stride from PleTable::meta(), not
    // the resident row cache, and it lives on the file (Nvme), never in private RAM.
    net_load_.add(net_load::ClassId::Ple, net_load::Tier::Nvme, q4.ple_mapped_census_bytes(), true);
    // The PLE row cache is heap RAM, bounded by the cache budget: net_ple_cache_bytes() is PleTable::cache_bytes().
    // The positioned-read path's I/O slab (HYPER_PLE_MMAP=0) has no byte accessor on PleTable, so it is not counted.
    net_load_.add(net_load::ClassId::PleCache, net_load::Tier::Ram, net_ple_cache_bytes(), true);
    unsigned long long kv_mapped = 0;
    for (const Kv& k : kv_) kv_mapped += k.mapped;   // what cover() has mapped now, not the reservation
    net_load_.add(net_load::ClassId::KvMain, net_load::Tier::Vram, kv_mapped, true);
    // The host KV tier: host_bytes() is max_sequences * layers * max_blocks * slot_bytes, the WHOLE tier
    // (every sequence's planes), plus each sequence's page table (one per layer): BlockState per block,
    // a Slot and an in-use byte per slab slot.  All host RAM.
    unsigned long long kv_host_ram = 0, kv_row_table = 0;
    if (kv_host_.on()) {
        kv_host_ram = (unsigned long long) kv_host_.host_bytes();
        const unsigned long long seqs = (unsigned long long) kv_host_.max_sequences();
        const unsigned long long layers = (unsigned long long) kv_host_.layers();
        const unsigned long long blocks = (unsigned long long) kv_host_.max_blocks();
        const unsigned long long quota = (unsigned long long) kv_host_.slots_per_sequence();
        kv_host_ram += seqs * layers * (blocks * (unsigned long long) sizeof(kv_host::BlockState) +
                                        quota * (unsigned long long) sizeof(kv_host::Slot) + quota);
        // The pinned row-slot tables are max_rows int32 each, one sequence, one layer.
        kv_row_table = seqs * layers * (unsigned long long) kv_host_.max_rows() * sizeof(int32_t);
    }
    net_load_.add(net_load::ClassId::KvHostRam, net_load::Tier::Ram, kv_host_ram, true);
    // Raw indexer keys: the sum of each attention block's raw array, or the host RawStore's rows at the
    // indexer key width when HYPER_QWEN4_IDX_TIER moved them off the card (then the row is host RAM).
    const net_load::Tier idx_raw_tier = q4.idx_raw_tiered() ? net_load::Tier::Ram : net_load::Tier::Vram;
    net_load_.add(net_load::ClassId::KvIndexerRaw, idx_raw_tier, q4.idx_raw_census_bytes(), true);
    // Pooled indexer keys: each block's seq_alloc pool, (idx_pool_rows - 1) keys, the layout's n_blocks.
    net_load_.add(net_load::ClassId::KvIndexerPooled, net_load::Tier::Vram, q4.idx_pooled_census_bytes(), true);
    net_load_.add(net_load::ClassId::KvDraft, net_load::Tier::Vram, 0, true);             // no owner field yet (census): in kv_
    net_load_.add(net_load::ClassId::MtpWeights, net_load::Tier::Vram, 0, false);         // no owner field yet (census): inside dense_bytes_
    net_load_.add(net_load::ClassId::Vision, net_load::Tier::Ram, 0, true);               // no owner field yet (census): main.cpp owns it
    net_load_.add(net_load::ClassId::GdnState, net_load::Tier::Vram, state_n_ * sizeof(float), false);
    net_load_.add(net_load::ClassId::Scratch, net_load::Tier::Vram, scratch_at_ * sizeof(float), false);
    net_load_.add(net_load::ClassId::Staging, net_load::Tier::Vram, stage_bytes_, true);
    // Zero on purpose: ExpertStaging is the same buffer stage_bytes_ counts in Staging, so counting it
    // here would report one allocation twice.
    net_load_.add(net_load::ClassId::ExpertStaging, net_load::Tier::Vram, 0, true);
    net_load_.add(net_load::ClassId::CudaContext, net_load::Tier::Vram, 0, false);        // no owner field yet (census): the driver owns it
    // Pinned host memory with a byte member: the KV store stage (kv_stage_bytes_), the prompt read's host
    // residual (h_res_rows_ * streams() * n_embd_ floats, hmalloc'd pinned), and the host KV tier's row-slot
    // tables (kv_row_table, int32 max_rows each).  Other pinned buffers have no census accessor and stay out.
    const unsigned long long h_res = (unsigned long long) h_res_rows_ * (unsigned long long) streams() *
                                     (unsigned long long) n_embd_ * sizeof(float);
    net_load_.add(net_load::ClassId::PinnedHost, net_load::Tier::Ram,
                  (unsigned long long) kv_stage_bytes_ + h_res + kv_row_table, false);
    net_load_.add(net_load::ClassId::PageCache, net_load::Tier::Ram, 0, true);            // no owner field yet (census): the OS owns it
    // The Conversations store is owned by the server session (cli/session.hpp), not the engine, so the
    // census has no handle to its parked_bytes(); the row stays 0 rather than guessing (park_mib is a cap).
    net_load_.add(net_load::ClassId::ParkedConversation, net_load::Tier::Ram, 0, true);
    net_load_.add(net_load::ClassId::Process, net_load::Tier::Ram, 0, false);             // no owner field yet (census): no RSS query
    net_load_.add(net_load::ClassId::Tokenizer, net_load::Tier::Ram, 0, true);            // no owner field yet (census): the server owns it
}

void Engine::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", n_embd_, 1, kF32);
    // without a norm of its own, the block's output goes through the model's
    d_head_ = tensor(n_layer_, "nextn.shared_head_norm.weight")
                  ? part("nextn.shared_head_norm.weight", n_embd_, 1, kF32)
                  : out_norm_;
}

}  // namespace hyper
