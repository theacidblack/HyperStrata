// src/hyper/arch/qwen4/runtime/engine/load.cpp - the load path of the Qwen4 engine, split out of engine.cpp.
#include "runtime/engine.hpp"
#include "runtime/draft_sync.hpp"
#include "runtime/env_policy.hpp"
#include "runtime/net_load/report.hpp"
#include "runtime/halves_policy.hpp"
#include "runtime/read_policy.hpp"
#include "runtime/router_ahead.hpp"
#include "runtime/net_load/policy.hpp"
#include "runtime/engine/keepwarm.hpp"
#include "runtime/engine/experts/prefill_cpu_share.hpp"
#include "experts/stage_copy.hpp"
#include "experts/stage_plan.hpp"
#include "experts/moe_group.hpp"
#include "experts/qwen4_row_table.hpp"
#include "experts/brain/heat_map.hpp"

#include "vision/vision_registry.hpp"
#include "kernels/mmq/mmq.hpp"
#include "qwen4.hpp"
#include "drafter/qwen4_mtp.hpp"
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

// after windows.h: its near/far macros must not reach the engine's headers above
#include "runtime/cpu_pin_list.hpp"

namespace hyper {

static_assert(kMaxUsed == kQwen4MaxUsed, "runtime.hpp kMaxUsed must equal the shape reader's kQwen4MaxUsed");

namespace {

constexpr int kMaxStagedTiles = 8;   // the most size classes HYPER_STAGED_TILE_KINDS makes of the staged experts

// The profile's hot term is a uint16 scaled by kHotScale; hot above 65535/16 saturates.
constexpr double kHotScale = 16.0;

// The profile's two wall-clock half-lives, in seconds: hot resumes the last task, used ages out slowly.
constexpr double kHotHalfLife = 30.0 * 60.0;

constexpr double kUsedHalfLife = 7.0 * 24.0 * 3600.0;

// The env flag, read once, as HYPER_FATTN_Q4 is.  Unset or any value but 1: the path without the lane.
bool split_moe_env() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_SPLIT_MOE");
        return v && std::atoi(v) == 1;
    }();
    return on;
}

// A container's CPU quota is not in the affinity mask: a 25-CPU pod on a 208-thread host shows 208.
// `quota` is set when there is one.
int usable_cpus(bool* quota_set = nullptr) {
    long long n = (long long) std::thread::hardware_concurrency();
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) n = CPU_COUNT(&set);
    long long quota = -1, period = 0;
    if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {   // "max 100000" when there is no quota
        if (std::fscanf(f, "%lld %lld", &quota, &period) != 2) quota = -1;
        std::fclose(f);
    } else if (FILE* q = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
        if (std::fscanf(q, "%lld", &quota) != 1) quota = -1;
        std::fclose(q);
        if (FILE* p = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
            if (std::fscanf(p, "%lld", &period) != 1) period = 0;
            std::fclose(p);
        }
    }
    if (quota > 0 && period > 0) {
        n = std::min(n, std::max(1LL, quota / period));
        if (quota_set) *quota_set = true;
    }
#else
    // A pin is an operator's reservation, the same way a container quota is: the CPUs this process may use are the
    // ones to count, not the machine's.  Process Lasso on the reference rig pins the engine to 6 of 16 logical
    // processors; without this the default would start 11 threads on 6 and every layer would wait for a thread that
    // shares its CPU.  An unpinned process keeps the machine's count.
    DWORD_PTR allowed = 0, system = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) && allowed != 0 && allowed != system) {
        int used = 0;
        for (DWORD_PTR m = allowed; m != 0; m &= m - 1) ++used;
        if (used > 0) {
            n = used;
            if (quota_set) *quota_set = true;
        }
    }
#endif
    return (int) std::max(n, 1LL);
}

// The CPU threads when --threads names none: one worker a physical core the process may use.  The pool is sized
// by cores because two hyperthreads of one core are one execution unit: a count taken from the logical processors
// starts two workers on the siblings of cores already carrying one, and a layer waits for its slowest task while
// the other cores sit idle.  A container with a real CPU quota has no mask narrowing to read cores from, so it
// keeps the quota's count: that is a server with no desktop to leave CPU to, and a recorded model's CPU experts
// there take 15 ms a token with 18 threads where 12.8 with 24.  The owner pins the engine himself, so every core
// the mask holds is the pool's budget: the count is the mask's physical cores, and the engine reserves none of
// them for the CUDA driver's threads or the serve host thread (cpu_pool::workers_for is the one rule).
int default_threads() {
    bool quota = false;
    const int n = usable_cpus(&quota);
#ifdef __linux__
    if (quota) return n;   // a cgroup quota, not a pin: the count is the quota's
#endif
    const std::vector<int> available = hyper::hostcli::process_logical();
    std::vector<int> core_of;
    const bool real = hyper::hostcli::topology_core_of(available, core_of);
    if (!real) {   // one core a processor: the count is the mask's processors, as the assumed topology says
        core_of.resize(available.size());
        for (size_t i = 0; i < available.size(); ++i) core_of[i] = (int) i;
    }
    std::vector<std::vector<int>> groups;
    if (!hyper::hostcli::core_groups_of(available, core_of, groups) || groups.empty()) return std::max(1, n);
    return cpu_pool::workers_for((int) groups.size(), (int) groups.size());
}

// On a machine with several NUMA nodes the file cache's pages are on the node whose CPU read them first, and the
// CPU reads the experts at the speed of memory: from the other node that is slower (29.4 against 22.5 ms of CPU
// experts a token on a two-socket Xeon).  `spans` are the experts in the mapped files.  When most of their pages
// are on one node, and the process may use `threads` CPUs of it, this thread is kept on that node's CPUs, and so
// are the threads it starts from then on.  Returns the node, or -1 when nothing was changed.
int stay_near(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const std::vector<std::string>& files,
              int threads, double& share) {
#ifdef __linux__
    if (access("/sys/devices/system/node/node1", F_OK) != 0) return -1;   // one node
    // A page shows in numa_maps once it is mapped: touch a few thousand, spread over the experts.
    size_t total = 0;
    for (const auto& s : spans) total += s.second;
    const size_t step = std::max<size_t>(total / 4096, 4096);
    volatile uint8_t seen = 0;
    for (const auto& s : spans)
        for (size_t at = 0; at < s.second; at += step) seen = (uint8_t) (seen + s.first[at]);

    std::vector<std::string> real;
    for (const std::string& f : files)
        if (char* r = realpath(f.c_str(), nullptr)) {
            real.emplace_back(r);
            std::free(r);
        }
    std::vector<long long> pages;   // per node, of the model's files
    if (FILE* f = std::fopen("/proc/self/numa_maps", "r")) {
        char* line = nullptr;
        size_t cap = 0;
        while (getline(&line, &cap, f) > 0) {
            const char* file = std::strstr(line, " file=");
            if (!file) continue;
            file += 6;
            const size_t len = std::strcspn(file, " \n");
            bool ours = false;
            for (const std::string& r : real) ours = ours || (r.size() == len && r.compare(0, len, file, len) == 0);
            for (const char* p = file + len; ours && (p = std::strstr(p, " N")) != nullptr; ++p) {
                int node = 0;
                long long n = 0;
                if (std::sscanf(p, " N%d=%lld", &node, &n) != 2 || node < 0 || node > 1023) continue;
                if ((size_t) node >= pages.size()) pages.resize((size_t) node + 1, 0);
                pages[(size_t) node] += n;
            }
        }
        std::free(line);
        std::fclose(f);
    }
    long long all = 0;
    for (long long n : pages) all += n;
    if (all == 0) return -1;
    const int best = (int) (std::max_element(pages.begin(), pages.end()) - pages.begin());
    share = (double) pages[(size_t) best] / (double) all;
    if (share < 0.6) return -1;   // split between the nodes: one is as good as another

    cpu_set_t may, node;
    CPU_ZERO(&node);
    const std::string list = "/sys/devices/system/node/node" + std::to_string(best) + "/cpulist";
    if (FILE* f = std::fopen(list.c_str(), "r")) {   // "52-103,156-207"
        int a = 0, b = 0;
        while (std::fscanf(f, "%d", &a) == 1) {
            b = a;
            int c = std::fgetc(f);
            if (c == '-' && std::fscanf(f, "%d", &b) == 1) c = std::fgetc(f);
            for (int i = a; i <= b && i < CPU_SETSIZE; ++i) CPU_SET(i, &node);
            if (c != ',') break;
        }
        std::fclose(f);
    }
    if (sched_getaffinity(0, sizeof(may), &may) != 0) return -1;
    CPU_AND(&node, &node, &may);
    if (CPU_COUNT(&node) < threads || sched_setaffinity(0, sizeof(node), &node) != 0) return -1;
    return best;
#else
    (void) spans, (void) files, (void) threads, (void) share;
    return -1;
#endif
}

// The whole pages of a span of the mapped files leave this process's memory, for what the card has a copy of and
// the CPU does not read.  The file cache keeps them (the standby list on Windows, the page cache on Linux): the
// machine counts them as available and takes them for whatever needs memory, and a read that comes after finds
// them there without the disk.  After a 32K prompt on the laptop the engine held all 15.9 GiB of the file,
// 4.2 GiB of it dense weights and experts the card had; with those dropped, the 11.7 GiB of experts the CPU reads.
size_t page_bytes() {
    static const size_t page = [] {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
#else
        return (size_t) sysconf(_SC_PAGESIZE);
#endif
    }();
    return page;
}

void drop_pages(const uint8_t* p, size_t n) {
    const size_t page = page_bytes();
    const uintptr_t a = ((uintptr_t) p + page - 1) / page * page, b = ((uintptr_t) p + n) / page * page;
    if (!p || b <= a) return;
#ifdef _WIN32
    VirtualUnlock((void*) a, b - a);   // pages that are not locked leave the working set (and it returns FALSE)
#else
    madvise((void*) a, b - a, MADV_DONTNEED);   // a private mapping that is never written reads the file again
#endif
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

// A small SHA-256, for the profile's model sample (format 2).  Public-domain style: 64-byte blocks, big-endian words.
struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu,
                     0x5be0cd19u};
    uint8_t buf[64] = {};
    size_t n = 0;            // bytes in buf
    uint64_t total = 0;      // bytes fed
    static uint32_t rol(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }
    static uint32_t be(const uint8_t* p) {
        return ((uint32_t) p[0] << 24) | ((uint32_t) p[1] << 16) | ((uint32_t) p[2] << 8) | p[3];
    }
    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = be(p + 4 * i);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rol(w[i - 15], 7) ^ rol(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rol(w[i - 2], 17) ^ rol(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rol(e, 6) ^ rol(e, 11) ^ rol(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rol(a, 2) ^ rol(a, 13) ^ rol(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + mj;
            hh = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
    }
    void add(const uint8_t* p, size_t len) {
        total += len;
        while (len > 0) {
            const size_t m = std::min(len, sizeof buf - n);
            std::memcpy(buf + n, p, m);
            n += m, p += m, len -= m;
            if (n == sizeof buf) block(buf), n = 0;
        }
    }
    void add(const char* s) { add((const uint8_t*) s, std::strlen(s)); }
    std::string hex() {
        const uint64_t bits = total * 8;
        const uint8_t one = 0x80, zero = 0;
        add(&one, 1);
        while (n != 56) add(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = (uint8_t) (bits >> (56 - 8 * i));
        add(len, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", (unsigned) h[i]);
        return std::string(out, 64);
    }
};

// The sample in a format 2 header: sha256 of the model's byte count and three 4 MiB windows, the first, the middle
// and the last, read from the mapped files' views (which are the model's bytes, in order).  About 12 MiB read.
std::string model_sample(const std::vector<std::pair<const uint8_t*, size_t>>& views, uint64_t bytes) {
    Sha256 sha;
    sha.add(std::to_string(bytes).c_str());
    constexpr size_t kWin = size_t(4) << 20;
    const auto feed = [&](uint64_t off, size_t len) {
        for (const auto& [base, size] : views) {
            if (!base) continue;
            if (off >= size) {
                off -= size;
                continue;
            }
            const size_t take = (size_t) std::min<uint64_t>(len, size - off);
            sha.add(base + off, take);
            len -= take;
            off = 0;
            if (len == 0) return;
        }
    };
    if (bytes > 0) {
        feed(0, (size_t) std::min<uint64_t>(kWin, bytes));
        if (bytes > 2 * kWin) feed(bytes / 2 - kWin / 2, kWin);
        if (bytes > kWin) feed(bytes - kWin, (size_t) std::min<uint64_t>(kWin, bytes));
    }
    return sha.hex();
}

// A format 2 profile's identity and its records.  get/read are separate: the identity is checked before any record is
// used, so a mismatched file never seeds the cache.
struct ProfileId {
    uint64_t bytes = 0;
    std::string arch;
    int layer = 0, expert = 0, routed = 0;
    std::string sample;
};

// Lines of "layer expert count".  A missing file is not an error: the first run writes it.
void read_profile(const std::string& path, int n_layer, int n_expert, std::vector<int64_t>& out) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return;
    out.assign((size_t) n_layer * n_expert, 0);
    int il = 0, e = 0;
    long long n = 0;
    while (std::fscanf(f, "%d %d %lld", &il, &e, &n) == 3)
        if (il >= 0 && il < n_layer && e >= 0 && e < n_expert && n > 0) out[(size_t) il * n_expert + e] = n;
    std::fclose(f);
}

// Trim a line's CR and LF.
std::string trim_line(char* line) {
    size_t n = std::strlen(line);
    while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
    return std::string(line);
}

// Reads a format 2 profile.  Returns true when the file is version 2 (whether or not its identity matched); false when
// it is absent or version 1, which read_profile() then reads.  A matched file fills `prior` with used decayed by
// kUsedHalfLife and `recent` with hot decayed by kHotHalfLife, both by the elapsed wall time since `saved`.  A record
// with no hot field reads hot 0; unknown lines are skipped.
bool read_profile2(const std::string& path, const ProfileId& want, int n_layer, int n_expert,
                   std::vector<int64_t>& prior, std::vector<float>& recent, bool& match, int64_t& saved,
                   ProfileId& seen, bool& records_ok) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char line[512];
    if (!std::fgets(line, sizeof line, f)) {
        std::fclose(f);
        return false;
    }
    const std::string first = trim_line(line);
    // Not a format-2 file at all: the old "layer expert count" format (or junk), which read_profile() reads.
    if (first.rfind("hyper-expert-profile", 0) != 0) {
        std::fclose(f);
        return false;
    }
    // A format this build does not know: never read its fields as version 1's.
    if (first != "hyper-expert-profile 2") {
        std::fclose(f);
        match = false;
        records_ok = false;
        seen = ProfileId{};
        return true;
    }
    ProfileId got;
    bool records = false;
    while (std::fgets(line, sizeof line, f)) {
        const std::string s = trim_line(line);
        if (s.rfind("model-bytes ", 0) == 0) got.bytes = std::strtoull(s.c_str() + 12, nullptr, 10);
        else if (s.rfind("model-arch ", 0) == 0) got.arch = s.substr(11);
        else if (s.rfind("model-layer ", 0) == 0) got.layer = std::atoi(s.c_str() + 12);
        else if (s.rfind("model-expert ", 0) == 0) got.expert = std::atoi(s.c_str() + 13);
        else if (s.rfind("model-routed ", 0) == 0) got.routed = std::atoi(s.c_str() + 13);
        else if (s.rfind("model-sample ", 0) == 0) got.sample = s.substr(13);
        else if (s.rfind("saved ", 0) == 0) saved = std::strtoll(s.c_str() + 6, nullptr, 10);
        else if (s == "layer expert used hot") {
            records = true;
            break;
        }
    }
    seen = got;
    records_ok = records;
    match = records && got.bytes == want.bytes && got.arch == want.arch && got.layer == want.layer &&
            got.expert == want.expert && got.routed == want.routed && got.sample == want.sample;
    if (!match) {
        std::fclose(f);
        return true;   // version 2, but not this model: never seed from it
    }
    prior.assign((size_t) n_layer * n_expert, 0);
    recent.assign((size_t) n_layer * n_expert, 0.f);
    const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const double elapsed = saved > 0 && now > saved ? (double) (now - saved) : 0.0;
    const double used_keep = std::exp2(-elapsed / kUsedHalfLife);
    const double hot_keep = std::exp2(-elapsed / kHotHalfLife);
    int il = 0, e = 0;
    unsigned long long used = 0;
    unsigned hot = 0;
    while (std::fgets(line, sizeof line, f)) {
        const int n = std::sscanf(line, "%d %d %llu %u", &il, &e, &used, &hot);
        if (n < 3) continue;
        if (il < 0 || il >= n_layer || e < 0 || e >= n_expert) continue;
        const size_t i = (size_t) il * n_expert + (size_t) e;
        // an untrusted file: a wrapped or absurd count is clamped, never allowed to overflow the rounding
        const double u = std::min((double) used * used_keep, 4294967295.0);
        prior[i] = (int64_t) std::llround(std::max(0.0, u));
        if (n >= 4) recent[i] = (float) ((double) hot / kHotScale * hot_keep);
        hot = 0;   // a 3-field record's hot reads 0
    }
    std::fclose(f);
    return true;
}

size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }

// The host KV tier's pinned bytes for one token: the same slot arithmetic model/qwen4.cpp's alloc_caches()
// uses for slot_row (K and V planes only; the indexer cache is its own VRAM, not pinned host KV), times the
// attention layers.  This is what the tier pins, so it is what the fit guard must size, not the indexer's.
size_t kv_host_bytes_per_token(const Qwen4Shape& s, KvFmt fmt) {
    if (s.n_attn <= 0 || s.n_kv <= 0 || s.head_dim <= 0) return 0;
    const size_t k = (size_t) s.n_kv * (size_t) s.head_dim;
    size_t per_layer = 0;
    if (fmt == KvFmt::kQ4_0) {
        per_layer = 2 * (size_t) qwen4::q4_0_row_bytes((int64_t) k);
    } else if (fmt == KvFmt::kQ8_0) {
        const size_t scales = (size_t) s.n_kv * ((size_t) s.head_dim / 32) * sizeof(uint16_t);
        per_layer = 2 * (k + scales);
    } else if (fmt == KvFmt::kFp16) {
        per_layer = (size_t) 2 * k * sizeof(uint16_t);   // K and V, fp16 each
    } else {
        return 0;   // an unknown format is refused by alloc_caches(), never guessed here
    }
    return per_layer * (size_t) s.n_attn;
}

// The RAM the OS reports it can give out now.  0 means it did not answer: the guard then leaves the load to
// its own allocation and never refuses on a guess.
size_t available_physical_memory() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (size_t) ms.ullAvailPhys : 0;
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (size_t) pages * (size_t) page : 0;
#endif
}

// The reserve when none is asked for: a sixty-fourth of the card, 128 to 768 MiB.  An 8 GB card keeps 128 MiB,
// which is the standard the owner set on 2026-11-29: the expert cache takes every other byte, and the measured
// runs hold 36-38 t/s decode at 129 MiB free without paging.  When the machine's RAM is tight for the model, a
// thirty-second, 128 to 1,024: on an 8 GB laptop with 32 GB, Ornith's APEX-I-Quality (23 GB) read a
// 24,000-token prompt at 1,392 and 1,138 tokens/s with 256 MiB kept free and at 1,532 and 1,451 with 512.
// Under Windows what the card is short of moves to the system's RAM, which the file then has less of.
int default_reserve_mib(size_t total_b, bool ram_tight) {
    if (ram_tight) return (int) std::clamp<size_t>(total_b >> 25, 128, 1024);
    return (int) std::clamp<size_t>(total_b >> 26, 128, 768);
}
}  // namespace

std::vector<std::pair<const uint8_t*, size_t>> Engine::model_views() const {
    return gg_ ? gg_->views() : std::vector<std::pair<const uint8_t*, size_t>>{};
}

void Engine::load(const Options& o) {
    const auto t_load = std::chrono::steady_clock::now();
    const auto since = [&t_load] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
    };
    // A second load() on this Engine replaces the mapping and the layer set: the prefetch thread from the first
    // load must stop before anything it reads moves, and its job, warm marks and views go with it.  A pool load
    // leaves prefetch_k_ set without a thread.  The block near the end of load() starts a fresh thread if the new
    // load asks for prefetch.
    if (pre_ready_ || prefetch_k_ > 0) {
        {
            std::lock_guard<std::mutex> l(pre_m_);
            pre_quit_ = true;
            pre_have_ = false;
        }
        pre_cv_.notify_all();
        if (pre_thread_.joinable()) pre_thread_.join();
        pre_job_.clear();
        pre_job_warm_.clear();
        pre_done_.clear();
        pre_warmed_.clear();
        views_.clear();
        pre_ready_ = false;
        prefetch_k_ = 0;
        hfree(h_ahead_);
        h_ahead_ = nullptr;
        ahead_dev_ = nullptr;   // the old buffer stays in dev_allocs_ and is freed at destruction
    }
    opt_ = o;
    cache_gen_ = opt_.expert_cache >= 2 ? 2 : 1;   // v2 is opt-in; anything else is today's v1
    if (const char* v = std::getenv("HYPER_CARD_ROUTING")) card_route_learn_ = std::atoi(v) == 1;
    card_seen_ = 0;        // a second load's card counters start over
    card_pending_ = 0;
    if (card_route_learn_)
        std::fprintf(stderr, "hyper: card routing is reported to the expert policy every 128 tokens\n");
    // Each family ships the swap its card work needs (kFamilies); --phase-swap overrides it, and 0,0 turns it off.
    if (opt_.phase_prefill_mib < 0) opt_.phase_prefill_mib = family_swap_prefill_mib_;
    if (opt_.phase_decode_mib < 0) opt_.phase_decode_mib = family_swap_decode_mib_;
    asked_reserve_mib_ = o.vram_reserve_mib;
    if (opt_.max_context < 16) throw std::runtime_error("the context must be at least 16 tokens");
    if (opt_.prompt_batch < 1 || opt_.prompt_batch > 4096)
        throw std::runtime_error("a prompt batch is 1 to 4096 tokens");
    if (opt_.stage_mib < 0) throw std::runtime_error("the staging buffer must be at least 1 MiB (0: the default)");
    if (opt_.stage_ahead < 0) throw std::runtime_error("the batch size to stage ahead from cannot be negative");
    if (opt_.expert_swaps < -1)
        throw std::runtime_error("--expert-swaps is -1 (unset: the derived preallocation floor) or more; "
                                 "the swap table itself is uncapped and grows on demand past any floor");
    if (opt_.window < 0 || opt_.window > 8)
        throw std::runtime_error("a window is 1 to 8 tokens, or 0 for the model's own");
    if (opt_.lock_experts && opt_.ram_experts_mib >= 0)
        throw std::runtime_error("--lock-experts locks every expert outside VRAM in RAM, so it does not go with "
                                 "--ram-experts-mib");
    if (opt_.tail_skip < 0) throw std::runtime_error("--tail-skip (HYPER_ROUTE_TAIL_SKIP) cannot be negative");
    if (!(opt_.skip_weight >= 0.f && opt_.skip_weight < 1.f))
        throw std::runtime_error("--skip-weight is a share of a token's experts' weight: 0 (off) up to below 1");
    if (!(opt_.cache_bias >= 0.f && opt_.cache_bias <= 16.f))
        throw std::runtime_error("--cache-bias is added to a router score: 0 (off) up to 16");
    if (opt_.dump || std::min(opt_.prompt_batch, opt_.max_context) == 1) opt_.window = 1;
    // HYPER_QWEN4_ROUTER_AHEAD names an arm that would score layer L's router during layer L-1.
    // Its input is not there yet: layer_head() builds the router's xn_ from the residual after
    // L's own attention, so the only router L-1 could score is L-1's own.  Refuse the arm by
    // name rather than route every layer from the layer below's input (runtime/router_ahead.hpp).
    if (const char* va = std::getenv("HYPER_QWEN4_ROUTER_AHEAD"); va && va[0] == '1' && va[1] == '\0') {
        if (qwen4::router_ahead_step(0).next < 0)
            throw std::runtime_error(std::string("HYPER_QWEN4_ROUTER_AHEAD is refused: ") +
                                     qwen4::router_ahead_refusal());
    }
    stage_ab_ = stage_ab_enabled();   // the staging path's control arm, read once here and not on the hot path
    const char* stream_stage = std::getenv("HYPER_STREAM_STAGE_KINDS");
    const bool requested_stream_stage = stream_stage && std::atoi(stream_stage) == 1;
    stream_stage_ = requested_stream_stage && stage_copy_streaming_available();
    if (requested_stream_stage)
        std::fprintf(stderr, "hyper: HYPER_STREAM_STAGE_KINDS: %s\n",
                     stream_stage_ ? "streaming CPU stores for expert staging" : "unsupported CPU build; stock copies");
    gg_ = std::make_unique<Shards>(opt_.model);
    // The first load of a Windows session pays for what every later load finds warm: the 16-23 GiB file opened and
    // its pages faulted in, the CUDA driver's context, and cuBLAS.  These lines name which one takes the time, so a
    // slow first start is a measured step and not a guess.
    std::fprintf(stderr, "hyper: load: model file opened in %.1f s\n", since());
    // The engine rotates with the file's rope.freq_base only.  A file that asks for a scaled rotation is refused by
    // name, with the key it carries: loading it unscaled would degrade past its training context with no message.
    const MetaValue* rope_orig = meta_in(*gg_, "rope.scaling.original_context_length");
    const std::string rope_scale = qwen4_meta::rope_refusal(
        meta_in(*gg_, "rope.scaling.type"), meta_in(*gg_, "rope.scaling.factor"), rope_orig,
        meta_in(*gg_, "context_length") ? (int64_t) meta_in(*gg_, "context_length")->u : 0);
    if (!rope_scale.empty()) throw std::runtime_error(opt_.model + ": " + rope_scale);
    if (!opt_.draft_model.empty() && opt_.draft && opt_.window != 1) dg_ = std::make_unique<Shards>(opt_.draft_model);
    // DFlash2 slice 2b: beside dg_, and only on the exact-1 arm.  The path is --dflash2-model
    // (opt_.dflash2_model, mirroring --draft-model), falling back to the environment seam
    // (HYPER_QWEN4_DFLASH2_MODEL); the flag wins, and the env is read only when armed and no flag is set.
    // Arm off, or neither set, opens nothing and df2_ stays reset.  GGUF only: a .pack/safetensors
    // name is refused by name before Shards can probe it as GGUF.  No weight upload in slice 2.
    df2_.reset();
    if (qwen4::dflash2_enabled()) {
        std::string sidecar = opt_.dflash2_model;
        if (sidecar.empty()) {
            if (const char* df2_path = std::getenv("HYPER_QWEN4_DFLASH2_MODEL"); df2_path != nullptr && df2_path[0] != '\0')
                sidecar = df2_path;
        }
        if (!sidecar.empty()) {
            if (!dflash2_gguf_sidecar_name(sidecar))
                throw std::runtime_error(sidecar + " is not a GGUF DFlash2 sidecar: slice 2 reads GGUF only (.gguf); "
                                         "DF2P .pack and safetensors inputs are refused by name (conversion slice owed)");
            df2_ = std::make_unique<Shards>(sidecar);
        }
    }
    // q4_0 is the format this fork tests and ships, and no --kv means it for Qwen4.
    if (!opt_.kv_given && opt_.kv_format == KvFmt::kQ4_0)
        std::fprintf(stderr, "hyper: --kv not given, using q4_0, the tested cache format\n");
    if (opt_.kv_rotate)
        std::fprintf(stderr, "hyper: --kv-rotate: every KV head is held in the orthonormal Hadamard basis\n");
    load_geometry();
    if (block_ != dg_.get()) dg_.reset();
    hi_ = end_ < 0 ? n_layer_ : end_;

    // HYPER_STAGED_TILE_KINDS=8,16,32: a prompt batch's staged experts go to llama.cpp's MMQ in size classes, the
    // experts of up to 8 rows in one launch, up to 16 in the next, up to 32 in the next, the rest in the last.  One
    // launch takes its tile width from its largest expert, and a tile computes that many columns whatever rows
    // are in them: with the median staged expert at 15 rows, a 64-column tile is 43% full.  The numbers are
    // ascending row counts.  The results are one launch's to the bit, except where llama.cpp's MMQ uses stream-k
    // (Mmq::split_exact()), which adds a row's partial sums in an order set by the launch's tile count.
    if (const char* v = std::getenv("HYPER_STAGED_TILE_KINDS"); v && *v) {
        std::vector<int> t;
        bool ok = true;
        for (const char* p = v; *p && ok;) {
            char* end = nullptr;
            const long x = std::strtol(p, &end, 10);
            ok = end != p && x > 0 && x < 100000 && (t.empty() || x > t.back()) && (*end == ',' || !*end) &&
                 (int) t.size() < kMaxStagedTiles - 1;
            t.push_back((int) x);
            p = *end ? end + 1 : end;
        }
        if (ok) {
            staged_tiles_ = t;
        } else {
            std::fprintf(stderr, "hyper: HYPER_STAGED_TILE_KINDS=%s is not ascending row counts a comma apart: "
                                 "ignored\n", v);
        }
    }
    // HYPER_FREEZE_EXPERTS=1: an answer's experts are the cache's as it was at the request's first token.  The
    // split between the card's experts and the CPU's (moe()) decides a layer's sums to the last bit - the two
    // paths add in different orders - so a greedy answer is a function of the request alone only while the split
    // is.  A freeze holds it still from the request's first token to its last: the followers' uploads are still
    // made and still arrive, but their slots are claimed only between requests, where nothing reads the cache.
    // What it costs: an expert the answer keeps using but that arrived after its first token is computed on the
    // CPU instead (the cache holds it, but the split is the first token's).  What it buys: greedy answers that
    // repeat bit for bit, which is what a test, a benchmark of quality or a comparison with another engine needs.
    freeze_experts_ = freeze_experts_asked_ = std::getenv("HYPER_FREEZE_EXPERTS") != nullptr;
    // The draft guard (runtime/draft_sync.hpp) is ON by default (2026-12-10 audit): a guess's launches are
    // on the same stream, which already orders the previous guess's KV write before this one's read, so
    // the pre-step drain orders only cover()'s host-side cache moves — and draft_pre_drain_skippable()
    // still drains whenever cover() moved memory or a read is in flight.  HYPER_QWEN4_DRAFT_SYNC=0 is
    // the old one-drain-a-guess control arm.
    draft_sync_guard_ = true;
    if (const char* v = std::getenv("HYPER_QWEN4_DRAFT_SYNC")) draft_sync_guard_ = !(v[0] == '0' && v[1] == '\0');
    if (freeze_experts_)
        std::fprintf(stderr, "hyper: the experts' split is frozen for the engine's whole run "
                             "(HYPER_FREEZE_EXPERTS): greedy answers are a function of the request alone, "
                             "and the only cache change after load is the serve VRAM resize\n");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate");
    st_ = st;
    for (void*& row : ev_row_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        row = ev;
    }
    ev_ = ev_row_[0];
    blas_ = blas_create(st_);
    // TRIM_STACK (94c421f4cb): explicit 4 MiB workspace + :16:8 config instead of cuBLAS's default pool,
    // which is VRAM the expert cache could hold slots in.  HYPER_QWEN4_TRIM_STACK=0 rolls back byte for byte.
    {
        const char* v = std::getenv("HYPER_QWEN4_TRIM_STACK");
        trim_stack_ = !(v && v[0] == '0');
        if (trim_stack_) {
            blas_ws_ = blas_workspace_alloc(size_t(4) << 20);
            blas_set_workspace(blas_, blas_ws_, size_t(4) << 20);
        }
    }
    std::fprintf(stderr, "hyper: load: CUDA and cuBLAS ready in %.1f s\n", since());
    // The card maps VRAM onto reserved addresses a piece at a time: the attention caches grow with the sequence,
    // and the expert cache has what a short one leaves (cover()).  With --kv-whole the attention caches are one
    // allocation each (kv_alloc()) and the expert cache still gives VRAM to other programs and takes it back
    // (mind_vram()): refilled in one allocation instead, it only ever got smaller.
    ck(cudaGetDevice(&device_), "cudaGetDevice");
    CUdevice dev = 0;
    int vmm = 0;
    if (cuDeviceGet(&dev, device_) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS && vmm) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        vmm_ = cuMemGetAllocationGranularity(&grain_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS &&
               grain_ > 0;
    }
    pool_on_ = opt_.vram_pool && vmm_ && opt_.kv_grow;
    if (opt_.vram_pool && !pool_on_)
        std::fprintf(stderr, "hyper: --vram-pool needs VMM and growing attention caches: off\n");
    if (pool_on_) pg_ = up_to(size_t(2) << 20, grain_);
    // HYPER_SPLIT_MOE=1: a bounded share of a decode call's misses is staged to VRAM and computed on the card
    // beside the CPU's (moe()).  Read once, as HYPER_FATTN_Q4 is; unset or any other value is the path without the
    // lane.  Off under the RAM pool, which owns the miss path, and when the card's experts are off.
    split_moe_ = split_moe_env() && opt_.gpu_experts && opt_.ram_experts_mib < 0;
    if (split_moe_)
        std::fprintf(stderr, "hyper: HYPER_SPLIT_MOE=1: up to %.0f%% of a decode call's experts outside VRAM "
                             "on the card\n", (double) split_share_ * 100.0);


    // the token table stays in the file, a row a token, and embed() reads a row in whatever type it has
    const TensorInfo* te = gg_->find("token_embd.weight");
    const ggml_type_traits* tt = te ? ggml_get_type_traits((ggml_type) te->type) : nullptr;
    if (!te || te->shape.size() != 2 || (int64_t) te->shape[0] != n_embd_ || (int64_t) te->shape[1] != n_vocab_ ||
        !tt || tt->blck_size <= 0 || n_embd_ % tt->blck_size != 0 || (te->type != kTypeF32 && !tt->to_float))
        throw std::runtime_error("token_embd.weight must be [" + std::to_string(n_embd_) + ", " +
                                 std::to_string(n_vocab_) + "] in a type ggml converts to floats, it is " +
                                 (te ? shape_of(*te) : "missing"));
    tok_row_ = gg_->payload(*te) / (size_t) n_vocab_;
    tok_type_ = te->type;
    tok_embd_ = gg_->data(*te);

    // twice: the first pass adds up the arena, the second fills it
    for (int pass = 0; pass < 2; ++pass) {
        const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
        layers_.assign((size_t) n_all, Layer{});
        n_moe_ = 0;
        dense_at_ = 0;
        begin_pass();
        for (int il = 0; il < n_all; ++il) {
            if (runs(il)) load_layer(il);
            // The lab's load screen reads this line. Pass 0 only sizes the
            // arena, so the weights' own progress is pass 1 over the layers.
            if (pass == 1 && (il + 1 == n_all || ((il + 1) * 10) / n_all != (il * 10) / n_all))
                std::fprintf(stderr, "hyper: load: %d%% (weights)\n", ((il + 1) * 10 / n_all) * 10);
        }
        if (hi_ == n_layer_) {
            const char* norm_name = output_norm_name();
            const TensorInfo* norm = gg_->find(norm_name);
            if (const Names* a = norm ? nullptr : tensor_alias(norm_name))
                for (const char* other : a->other)
                    if (other && !norm) norm = gg_->find(other);
            out_norm_ = upload(norm, norm_name, output_norm_width(), 1, kF32);
            // a file without an output matrix ties the output to the token table
            const TensorInfo* head = gg_->find("output.weight");
            output_ = upload(head ? head : gg_->find("token_embd.weight"), "output.weight", n_embd_, n_vocab_,
                             kAnyMat);
        }
        if (draft_) load_drafter();
        if (pass == 0) {
            dense_bytes_ = dense_at_;
            dense_ = (uint8_t*) dmalloc(dense_bytes_ + 256, "the dense weights");
            zero_vram(dense_, dense_bytes_ + 256);   // between the tensors: kTail
        }
    }
    std::fprintf(stderr, "hyper: load: weights mapped in %.1f s\n", since());
    fill_cold_weight();   // the rating's per-layer visit count, once, before any ordering reads it

    // The KV-to-host trade, decided here because alloc() below is where the attention caches take VRAM: a KV
    // that only fits by growing out of the expert cache is what leaves 12.5% of the experts resident at 131072.
    // The live sizing policy (net_load::plan_memory, the same rules autotune.hpp binds) already answers whether
    // every sequence's whole context's KV fits in VRAM beside the dense floor and the reserve; when it does not,
    // the KV moves to the host tier and the VRAM it would have mapped stays with the expert cache in the same
    // load.  The fit is per (context, sequences): sequences = Options::batch + 1, the value --defaults prints as
    // "concurrency" (main.cpp refuses batch > 7, so 1..8).  The hardware is the measured card and machine, never
    // a constant: cudaMemGetInfo below and hyper::platform::total_physical_memory().  The operator always wins:
    // a reserve, a RAM pool or a host-KV value asked for by hand is left exactly as asked, and
    // HYPER_AUTOTUNE_EXPERTS=0 restores the sizing without the trade.
    {
        const char* arm = std::getenv("HYPER_AUTOTUNE_EXPERTS");
        const bool arm_off = arm && arm[0] == '0' && arm[1] == '\0';
        const bool hand_kv = opt_.kv_host_mib > 0 || std::getenv("HYPER_KV_HOST") != nullptr ||
                             std::getenv("HYPER_KV_HOST_MIB") != nullptr;
        if (!arm_off && !hand_kv && opt_.gpu_experts && opt_.vram_reserve_mib < 0 &&
            opt_.ram_experts_mib == -2 && n_moe_ > 0) {
            // Every sequence's whole context's KV as the host tier sizes it (kv_host_bytes_per_token: K and V
            // only; the indexer cache is its own VRAM), not the mapped rows: the question is whether the run's
            // context fits, and cover() maps it as it grows.  seqs is the run's concurrency, batch + 1.
            int seqs = opt_.batch + 1;
            if (seqs < 1) seqs = 1;
            if (seqs > 8) seqs = 8;   // qwen4.cpp refuses more by name; clamp so the fit is not oversized
            hyper::Qwen4Shape kv_shape;
            std::string kv_err;
            auto get = [&](const char* key) { return gg_->get(key); };
            unsigned long long kv_bytes = 0;
            if (read_qwen4_shape(get, kv_shape, kv_err))
                kv_bytes = (unsigned long long) kv_host_bytes_per_token(kv_shape, opt_.kv_format) *
                           (unsigned long long) opt_.max_context * (unsigned long long) seqs;
            unsigned long long expert_bytes = 0;
            for (const Layer& L : layers_)
                if (L.moe) expert_bytes += (unsigned long long) n_expert_ * (unsigned long long) (L.gu2() + L.d_bytes);
            size_t free_b = 0, total_b = 0;
            ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
            net_load::Hardware hw;
            hw.vram_total = total_b;
            hw.vram_free = free_b;
            hw.ram_total = hyper::platform::total_physical_memory();
            hw.ram_avail = 0;   // unknown here: the trade is a VRAM decision, and 0 is "not measured", not free
            net_load::ModelNeeds needs;
            needs.dense_bytes = dense_bytes_;
            needs.expert_bytes = expert_bytes;
            needs.kv_bytes = kv_bytes;
            const net_load::Plan plan = net_load::plan_memory(hw, needs);
            // The fit is Roomy only when every routed expert is in VRAM (the class that streams, fit.hpp).  Anything
            // less is Tight or Degraded.  That alone is not a reason to move the KV: experts stream, the KV does
            // not.  Every KV byte read from the host is a resolve on the attention critical path, in prefill and in
            // decode, and a same-binary run measured 835 t/s with the KV in VRAM against 396 t/s with it on the
            // host.  So the trade now fires only when the policy itself says the context cannot fit beside the
            // dense floor (plan.kv_host > 0).  HYPER_KV_HOST_PREFER_EXPERTS=1 restores the old arm, where any fit
            // below Roomy moved the whole context to the host so the expert cache kept the VRAM.
            const char* prefer = std::getenv("HYPER_KV_HOST_PREFER_EXPERTS");
            const bool prefer_experts = prefer && prefer[0] == '1' && prefer[1] == '\0';
            if (plan.kv_host > 0 || (prefer_experts && plan.vram_experts < needs.expert_bytes)) {
                opt_.kv_host_mib = 1;   // the tier's default slab; every sequence's context lives in pinned host RAM
                std::fprintf(stderr,
                             "hyper: autotune: the fit is not roomy (%llu of %llu MiB of experts in VRAM, %d "
                             "sequence(s) at context %d), so the %llu MiB KV moves to the host and the expert cache "
                             "keeps the VRAM (HYPER_KV_HOST wins; HYPER_AUTOTUNE_EXPERTS=0 restores the old "
                             "sizing)\n",
                             plan.vram_experts >> 20, needs.expert_bytes >> 20, seqs, opt_.max_context,
                             kv_bytes >> 20);
            }
        }
    }

    // A guess needs the recurrent layers' state as it was before it.  The window scratch keeps at most kSnapPlaces
    // records whatever --window is (window_budget.hpp), so a longer window costs no more VRAM than four.  The
    // default is still four for a model whose every guess keeps a copy: that is a decode-speed choice now, not a
    // VRAM one.  A model without such layers pays nothing for a longer one.  The layers are counted by now.
    if (opt_.window == 0) opt_.window = 4;   // tuned 2026-12-11: explicit/auto 8-row windows measured corrupt output on the RTS prompt (word salad, drafts ~0); 4 is coherent. 8 stays available by explicit --window.
    opt_.window = std::min({opt_.window, opt_.prompt_batch, opt_.max_context});
    // A model that guesses its own block runs every layer for it, so on one card.  Off unless HYPER_BLOCK_GUESS=1:
    // a call of a few tokens costs about as much more as it has tokens, each with experts of its own, and the block is
    // one more such call a round, so the policy asks for few (docs/BACKENDS.md).
    const char* bg = std::getenv("HYPER_BLOCK_GUESS");
    block_guess_ = bg && std::atoi(bg) == 1 && !draft_ && opt_.draft && opt_.window > 1 && block_mask() >= 0 &&
                   !split_;
    if (block_guess_) std::fprintf(stderr, "hyper: HYPER_BLOCK_GUESS: the model guesses its own blocks\n");
    // The host KV tier pins every sequence's whole context at load: max_sequences x layers x max_blocks x
    // slot_bytes, or per_token x context x sequences.  Nothing checked that the machine had the RAM before the
    // arenas were built, so an over-asked run failed or swapped after load.  Refuse it here, before alloc()
    // opens the tier, naming the shortfall and the largest context that still fits at this sequence count.
    if (opt_.kv_host_mib > 0) {
        hyper::Qwen4Shape kv_shape;
        std::string kv_err;
        auto get = [&](const char* key) { return gg_->get(key); };
        if (read_qwen4_shape(get, kv_shape, kv_err)) {
            const size_t per_token = kv_host_bytes_per_token(kv_shape, opt_.kv_format);
            int seqs = opt_.batch + 1;
            if (seqs < 1) seqs = 1;
            if (seqs > 8) seqs = 8;   // alloc_caches() refuses more than the concurrency cap by name
            if (per_token > 0) {
                const unsigned long long wanted = (unsigned long long) per_token *
                                                  (unsigned long long) opt_.max_context *
                                                  (unsigned long long) seqs;
                const size_t avail = available_physical_memory();
                if (avail > 0) {
                    const size_t margin = size_t(2) << 30;   // room for everything that is not the KV
                    const size_t free_ram = avail > margin ? avail - margin : 0;
                    // The ladder reads this same figure.  Measuring again after alloc() would count the
                    // tier's freshly pinned arenas and the load's expert warm (reclaimable file pages that
                    // are active in the working set) as unavailable, and refuse a run this guard accepted.
                    kv_host_free_ram_ = free_ram;
                    kv_host_free_ram_measured_ = true;
                    const unsigned long long fit =
                        free_ram / ((unsigned long long) per_token * (unsigned long long) seqs);
                    if (wanted > (unsigned long long) free_ram)
                        throw std::runtime_error(
                            "the host KV tier: " + std::to_string(seqs) + " sequences at context " +
                            std::to_string(opt_.max_context) + " need " + std::to_string(wanted) +
                            " bytes of pinned host KV, but only " + std::to_string(free_ram) +
                            " bytes of RAM are free after a 2048 MiB margin; the largest context that fits at " +
                            std::to_string(seqs) + " sequences is " + std::to_string(fit) +
                            " tokens (lower --max-context or --concurrency)");
                    std::fprintf(stderr,
                                 "hyper: host KV: %d sequences at context %d pin %llu bytes of host RAM "
                                 "(%llu MiB free after a 2048 MiB margin)\n",
                                 seqs, opt_.max_context, wanted, (unsigned long long) (free_ram >> 20));
                }
            }
        }
    }
    alloc();
    std::fprintf(stderr, "hyper: load: caches in %.1f s\n", since());
    // The partner memory, once the layer shape is known.  A model too large for the fixed table leaves it empty, and
    // the partner term is zero; the rating still runs on hot and used.
    {
        uint16_t counts[ExpertHint::kMaxLayers];
        const int nl = std::min<int>((int) layers_.size(), ExpertHint::kMaxLayers);
        for (int l = 0; l < nl; ++l) counts[l] = layers_[(size_t) l].moe ? (uint16_t) n_expert_ : 0;
        hint_.init(nl, counts);
        // A model above the table's cap leaves it empty: no partner share, so the policy's prediction term is zero
        // and --expert-stage-mib has no candidate.  Say so once, rather than let a stage arm look inert.
        int hint_total = 0;
        for (int l = 0; l < nl; ++l) hint_total += (int) counts[l];
        if (hint_.layers() == 0 && hint_total > 0)
            std::fprintf(stderr,
                         "hyper: partner table: %d experts in %d layers is above the %d it holds; co-activation "
                         "prediction and expert staging are off for this model\n",
                         hint_total, nl, ExpertHint::kMaxExpertsTotal);
    }
    // The profile: format 2 carries the task rating (hot) and the lifetime rating (used); version 1 carries the counts
    // only and loads as used with hot 0.  A format 2 file whose identity is another model is refused, cold start.
    // Start from nothing every load: a reused Engine must never carry another model's seeds into this one.
    profile_state_ = 0;
    profile_saved_ = 0;
    prior_.clear();
    recent_.clear();
    // The heat map, on by default (owner order 2026-12-08): the tiered brain's decayed heat, persisted beside the
    // profile under the same identity.  HYPER_HEATMAP=0 is the control arm and changes no byte and no number;
    // HYPER_HEATMAP=<path> keeps it on at another file; HYPER_HEATMAP_EVERY=<written tokens> writes it during a long
    // run too (unset or 0: at unload only).  Read once, here, so every branch below sees one setting.
    heat_prior_.clear();
    heat_runs_ = 0;
    heat_at_ = 0;
    {
        const char* arm = std::getenv("HYPER_HEATMAP");
        heat_on_ = !(arm && arm[0] == '0' && arm[1] == '\0');
        heat_path_ = opt_.profile.empty() ? std::string() : opt_.profile + ".heat";
        if (heat_on_ && arm && arm[0] != '\0' && !(arm[0] == '1' && arm[1] == '\0')) heat_path_ = arm;
        heat_on_ = heat_on_ && !heat_path_.empty() && gg_ != nullptr;
        const char* every = std::getenv("HYPER_HEATMAP_EVERY");
        const long long n = every ? std::atoll(every) : 0;
        heat_every_ = n > 0 ? (size_t) n : 0;
    }
    // The one identity both expert files are keyed by: bytes, arch, shape and the 12 MiB sample.  Taken once, so the
    // profile and the heat map can never disagree about which GGUF they belong to.
    const bool have_id = gg_ != nullptr && (!opt_.profile.empty() || heat_on_);
    model_sample_ = have_id ? model_sample(gg_->views(), gg_->bytes()) : std::string();
    if (!opt_.profile.empty()) {
        std::error_code ec;
        if (!std::filesystem::exists(opt_.profile, ec)) {
            profile_state_ = 0;   // no file
        } else {
            ProfileId want;
            want.bytes = gg_->bytes();
            want.arch = family_log_ ? family_log_ : "";
            want.layer = n_moe_;
            want.expert = n_expert_;
            want.routed = n_used_;
            want.sample = model_sample_;
            bool match = false, records_ok = false;
            int64_t saved = 0;
            ProfileId seen;
            if (read_profile2(opt_.profile, want, (int) layers_.size(), n_expert_, prior_, recent_, match, saved, seen,
                              records_ok)) {
                profile_saved_ = saved;
                if (!records_ok) {   // a version 2 header with no usable records
                    profile_state_ = 3;
                    prior_.clear();
                    recent_.clear();
                } else if (match) {
                    profile_state_ = 1;
                } else {
                    profile_state_ = 2;   // another build's: never seed from it
                    prior_.clear();
                    recent_.clear();
                }
            } else {
                // version 1 ("layer expert count"): it loads as used with hot 0, and upgrades on the next save.
                read_profile(opt_.profile, (int) layers_.size(), n_expert_, prior_);
                const bool any = std::any_of(prior_.begin(), prior_.end(), [](int64_t v) { return v > 0; });
                profile_state_ = any ? 1 : 3;
                if (!any) {
                    prior_.clear();
                    recent_.clear();
                }
            }
        }
    }
    // Bundled expert profile, on by default (2026-12-10 speed pass): only
    // HYPER_QWEN4_AUTO_EXPERT_PROFILE=0 keeps the cold start, and no explicit --expert-profile asked
    // for one.  The shape gate
    // is the file's own name (40 or 41 layers here, 256 experts): a finetune outside it, a missing
    // file, or an unreadable one is a silent cold start, never a refusal.  The bundled path stays a
    // local: assigning opt_.profile would make save_profile() overwrite the bundle (format 2) on
    // unload and would derive heat_path_ from it (above), planting a .heat beside the bundle.
    if (opt_.profile.empty()) {
        const char* auto_arm = std::getenv("HYPER_QWEN4_AUTO_EXPERT_PROFILE");
        const bool auto_on = !(auto_arm != nullptr && auto_arm[0] == '0' && auto_arm[1] == '\0');
        const bool shape_ok =
            ((int) layers_.size() == 40 || (int) layers_.size() == 41) && n_expert_ == 256;
        if (auto_on && shape_ok) {
            std::string exe_dir;
#if defined(_WIN32)
            wchar_t exe_buf[MAX_PATH];
            const DWORD exe_n = GetModuleFileNameW(nullptr, exe_buf, MAX_PATH);
            if (exe_n > 0 && exe_n < MAX_PATH) {
                exe_dir = std::filesystem::path(std::wstring(exe_buf, exe_n)).parent_path().string();
            }
#elif defined(__linux__)
            char exe_buf[4096];
            const ssize_t exe_n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
            if (exe_n > 0) {
                exe_buf[exe_n] = '\0';
                exe_dir = std::filesystem::path(exe_buf).parent_path().string();
            }
#endif
            const char* bundled_name = "qwen4exp-40x256.prof";
            std::string bundled_profile;
            const auto readable = [](const std::string& p) {
                FILE* f = std::fopen(p.c_str(), "r");
                if (!f) return false;
                std::fclose(f);
                return true;
            };
            if (!exe_dir.empty()) {
                const std::string cand =
                    (std::filesystem::path(exe_dir) / "profiles" / bundled_name).string();
                if (readable(cand)) bundled_profile = cand;
            }
            if (bundled_profile.empty()) {
                std::error_code cwd_ec;
                const std::filesystem::path cwd = std::filesystem::current_path(cwd_ec);
                if (!cwd_ec) {
                    const std::string cand = (cwd / "profiles" / bundled_name).string();
                    if (readable(cand)) bundled_profile = cand;
                }
            }
            if (!bundled_profile.empty()) {
                read_profile(bundled_profile, (int) layers_.size(), n_expert_, prior_);
                const bool any = std::any_of(prior_.begin(), prior_.end(), [](int64_t v) { return v > 0; });
                profile_state_ = any ? 1 : 3;
                if (!any) {
                    prior_.clear();
                    recent_.clear();
                } else {
                    std::fprintf(stderr, "hyper: load: auto-loaded built-in expert profile %s\n",
                                 bundled_profile.c_str());
                }
            }
        }
    }
    // The heat map, read before the cache is filled so its hot rows seed the policy the fill orders by (init_policy(),
    // reached from fill_expert_cache() below).  A file for another model is one line and nothing else; a missing one
    // is silent, because the first unload writes it.  The identity is the profile's, so the two files cannot drift.
    if (heat_on_ && have_id) load_heat_map(heat_path_, gg_->bytes(), family_log_ ? family_log_ : "", model_sample_);
    // Seed recent_ (hot) from the profile so the load order, the warm and the hold follow the last task; start_swaps()
    // keeps a sized recent_ instead of zeroing it.
    std::fprintf(stderr, "hyper: load: profile read in %.1f s\n", since());
    {
        const size_t ne_all = layers_.size() * (size_t) n_expert_;
        if (recent_.size() != ne_all) recent_.assign(ne_all, 0.f);
        // HYPER_EXPERT_PRELOAD: put the persisted heat map into the hot term the cache fill orders by
        // (expert_rating()), so fill_expert_cache() gives its slots to the experts the last run actually used,
        // hottest first, before the first token.  The fill is the existing admission and placement path; this only
        // supplies the ordering, it copies nothing.  The heat is divided by the profile's own hot scale, exactly as
        // init_policy() compares the two, and the hotter of profile and heat wins per expert, so the seed never
        // drops what the profile already knew.  A heat map that was absent, malformed or for another GGUF left
        // heat_prior_ empty (load_heat_map() decides that), so the arm is then a no-op, not a second identity
        // check.  HYPER_EXPERT_PRELOAD=0 is the control arm and leaves recent_ exactly as it was, costing one
        // compare.  An adaptive policy (opt_.expert_policy) already seeds itself from heat_prior_ in init_policy(),
        // so the classic fill is the only one that needs this and the adaptive path is untouched.
        const char* arm = std::getenv("HYPER_EXPERT_PRELOAD");
        const bool arm_off = arm != nullptr && (std::strcmp(arm, "0") == 0 || std::strcmp(arm, "off") == 0 ||
                                                std::strcmp(arm, "false") == 0 || std::strcmp(arm, "no") == 0);
        if (!arm_off && opt_.expert_policy == 0 && heat_prior_.size() == ne_all) {
            size_t rows = 0;
            for (size_t i = 0; i < ne_all; ++i) {
                if (!(heat_prior_[i] > 0.f)) continue;
                const float hot = heat_prior_[i] / (float) kHotScale;
                if (i < recent_.size() && recent_[i] < hot) recent_[i] = hot;
                ++rows;
            }
            if (rows > 0)
                std::fprintf(stderr, "hyper: expert preload: %zu heat rows order the cache fill\n", rows);
        }
    }
    warm_on_load_ = true;
    fill_expert_cache();
    std::fprintf(stderr, "hyper: load: expert cache in %.1f s\n", since());
    ensure_stage();
    // HYPER_QWEN4_DOORBELL: on unless =0: arm the router doorbell once, here, after the shape is known and the streams exist.
    // A card that cannot map host memory, or a failed allocation, leaves the flag off and copy2 + ev_ runs as it
    // always did.  The flag is read once; no later path reads the environment again.
    doorbell_.armed = doorbell::parse_armed(std::getenv("HYPER_QWEN4_DOORBELL"));
    if (doorbell_.armed &&
        !doorbell::create(doorbell_block_, doorbell::kMaxRows, n_expert_, n_embd_, n_used_))
        doorbell_.armed = false;
    // The weights and the expert cache are written on st_ now (h2d(), zero_vram()): the load is not over until
    // those are done, so that everything after it - a read of what the cache holds, the first request's cover()
    // mapping the attention caches - finds what it expects.
    ck(cudaStreamSynchronize(cs(st_)), "the load");
    // The card has the dense weights now, and the CPU does not read them again.
    for (const auto& [p, n] : uploaded_) drop_pages(p, n);
    uploaded_ = {};
    // The Heat Map starts from the cache as the load left it, not from the file of the last session.
    write_live_heat();
    // A card of a split that has less free beside its layers than the reserve it keeps by default runs out of VRAM
    // in a later request, where one card alone can do nothing else.  It may be that another program held VRAM when
    // the split was made.  A larger reserve asked for (--vram-reserve-mib) only leaves the card without experts.
    if (split_ && !exp_) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const int need = default_reserve_mib(total_b, ram_tight_);
        if (free_b <= (size_t(need) << 20))
            throw std::runtime_error("layers " + std::to_string(lo_) + " to " + std::to_string(hi_ - 1) + " leave " +
                                     std::to_string(free_b >> 20) + " MiB of VRAM free, less than the " +
                                     std::to_string(need) + " MiB the card needs beside them: give it fewer layers "
                                     "(--layer-split), or free VRAM another program holds");
    }
    // A card that holds every expert has VRAM to spare, and the attention caches take the whole context's rows
    // there now when they fit: VRAM left free is what another program takes, and the caches would then grow out of
    // the expert cache (cover()), which does not get it back when that program ends.  A piece of the expert cache
    // (kArenaPiece) is the margin, so that cover() cuts nothing.
    if (!kv_.empty() && all_cached()) {
        size_t more = 0;
        for (const Kv& k : kv_) more += k.reserved - k.mapped;
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) more += k.reserved - k.mapped;
        if ((int64_t) ((more + kArenaPiece) >> 20) + reserve_mib_ <= vram_free_mib()) {
            for (int s = sequences() - 1; s >= 0; --s) {   // ends with the first one bound
                if (s != bound_) {
                    park_bound();
                    take_bound(s);
                }
                cover(opt_.max_context);
            }
        }
    }
    // HYPER_QWEN4_PREFILL_CPU_SHARE: a ceiling on the one CPU pool this engine has, not the width rule.
    // The reference's per-expert token width (prefill_share_width.hpp), and its sm_89
    // pair's -26% 3K follow-up TTFT belongs to that rule, not to a thread count.  This engine builds one CPU
    // pool, shared by prompts and answers, so the arm is a ceiling on that pool and never a second one: the
    // clamp holds it at the machine's processors and at the pool's own size, and "=0" is the control arm
    // (today's auto count).  An explicit --threads is taken as it is.  The rule itself is
    // runtime/engine/experts/prefill_cpu_share.hpp.
    const char* share_env = std::getenv(prefill_cpu_share::kEnv);
    const int auto_threads = opt_.threads > 0 ? opt_.threads : default_threads();
    const int threads =
        opt_.threads > 0 ? auto_threads
                         : prefill_cpu_share::workers(prefill_cpu_share::parse(share_env), auto_threads,
                                                     (int) std::thread::hardware_concurrency());
    if (share_env != nullptr && share_env[0] != '\0')
        std::fprintf(stderr, "hyper: HYPER_QWEN4_PREFILL_CPU_SHARE=%s: the CPU pool runs %d workers (auto %d)\n",
                     share_env, threads, auto_threads);
    mind_memory();
    // The card's expert set is final now (mind_memory() grows the cache): warm the RAM side, the experts it does not
    // hold, and only those.  The thread is joined below, before READY.
    start_warm(false);
    // the routed experts in the mapped files, and of them the ones the CPU reads through the mapping: those the
    // card does not have, as many as Options::ram_experts_mib keeps
    std::vector<std::pair<const uint8_t*, size_t>> spans;
    const auto to = [](auto& v) { return [&v](const uint8_t* p, size_t n) { v.emplace_back(p, n); }; };
    outside_bytes_ = 0;
    for (const Layer& L : layers_)
        if (L.moe)
            expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e]; },
                        [&](const uint8_t*, size_t n) { outside_bytes_ += n; });
    // Options::ram_experts_mib below -1, the default: every expert outside VRAM in RAM when they fit in what is free,
    // with kRamHeadroom left for the rest of the process; else a budget of what is free less that.  Through the
    // mapping, experts that do not fit are read back a fault at a time: on the lab's machine held to 12 GB, a
    // UD-Q3_K_M wrote 51, 73 and 99 tokens/s (a chat, after a 24,000-token prompt, a chat again) with every expert
    // mapped and 61, 88 and 120 with a budget of 6 GiB.
    // The pool the engine builds: an explicit --ram-experts-mib wins, -1 stays the mapping path the operator's A/B
    // uses, and -2 (the default adaptive hold) takes the pool plan_memory() sized in fill_expert_cache(); when the
    // plan finds no pool, the file stays mapped as it always was: VRAM takes the experts that fit and the CPU reads
    // the rest through the mapping, with no second copy in RAM.
    const bool policy_pool = opt_.ram_experts_mib == -2 && policy_ram_pool_mib_ > 0;
    const int64_t ram_pool_mib = opt_.ram_experts_mib >= 0 ? opt_.ram_experts_mib
                                : policy_pool ? policy_ram_pool_mib_ : opt_.ram_experts_mib;
    // ram_keep() and hold_experts() read Options::ram_experts_mib, so the plan's pool is settled into it here - what
    // ram_experts_mib() documents as "as load() settled it" - and the RAM outside the slots splits the same budget.
    if (ram_pool_mib >= 0) opt_.ram_experts_mib = ram_pool_mib;
    if (ram_pool_mib >= 0) {
        // each size of slot takes the share of the budget its experts outside VRAM have of all of those
        pool_size_of_.assign(layers_.size(), 0);
        std::vector<size_t> outside;   // by size
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t b = (L.gu2() + L.d_bytes + 63) / 64 * 64;
            size_t c = 0;
            while (c < pool_sizes_.size() && pool_sizes_[c].bytes != b) ++c;
            if (c == pool_sizes_.size()) {
                pool_sizes_.push_back({b, 0, 0, 0, 0});
                outside.push_back(0);
            }
            pool_size_of_[il] = (uint8_t) c;
            for (int e = 0; e < n_expert_; ++e) outside[c] += L.slot[(size_t) e] ? 0 : b;
        }
        const size_t want = ((size_t) ram_pool_mib << 20) / 4;   // a quarter of the budget; kept_ has the rest
        size_t all = 0, slots = 0;
        for (size_t b : outside) all += b;
        for (size_t c = 0; c < pool_sizes_.size(); ++c) {
            // a call's experts are of one layer, so one size; one that finds every slot of its size held by this
            // call and the next goes through the mapping (pool_take())
            PoolSize& z = pool_sizes_[c];
            const double part = all ? (double) outside[c] / (double) all : 0.0;
            z.n = std::max<size_t>((size_t) ((double) want * part) / z.bytes, 64);
            const size_t turn = std::min(z.n, (size_t) 2 * kCpuRows * kMaxUsed);   // a call's and the next one's
            z.prot_max = z.n - std::max(turn, z.n / 4);
            z.first = slots;
            z.at = pool_bytes_;
            slots += z.n;
            pool_bytes_ += z.n * z.bytes;
        }
        pool_.reset(new uint8_t[pool_bytes_]);
        pool_of_.assign(layers_.size() * (size_t) n_expert_, -1);
        pool_who_.assign(slots, -1);
        pool_tick_.assign(slots, 0);
        pool_ref_.assign(slots, 0);
        pool_prot_.assign(slots, 0);
        pool_pin_.assign(slots, 0);
        // HYPER_QWEN4_LAYER_BANDS=1: partition each size class over the layers that use it.  The counts come from
        // the slots just sized and the expert-carrying layers the loader found; nothing is hardcoded.
        band_setup();
        prompt_use_.assign(layers_.size() * (size_t) n_expert_, 0.f);
        pool_pending_.reset(new std::atomic<int>[slots]);
        pool_failed_.reset(new std::atomic<uint8_t>[slots]);
        for (size_t v = 0; v < slots; ++v) pool_pending_[v].store(0), pool_failed_[v].store(0);
        // 8: on the laptop 4 left a call waiting for its reads 8% longer; 12 were no better than 8
        for (int t = 0; t < 8; ++t) pool_threads_.emplace_back([this] { pool_loop(); });
        pool_state_.reset(new std::atomic<uint8_t>[slots]);
        for (size_t s = 0; s < slots; ++s) pool_state_[s].store(0);
        // The next layer's top 8: the best of 0, 8, 12 and 16, and of 8 with the layer after's top 8 as well.  When
        // the pool is the plan's (the operator named no budget), the plan's own depth applies, clamped to the 1..4
        // the lookahead was measured for; the buffers below stay sized for 8 parts, as they always were.
        prefetch_k_ = policy_pool && policy_prefetch_depth_ > 0
                          ? std::clamp(policy_prefetch_depth_, 1, 4) : 8;
        const size_t part = 16 * (size_t) n_expert_;   // a part's rows: up to 16
        ahead_dev_ = (float*) dmalloc(8 * part * sizeof(float), "scratch");
        h_ahead_ = (float*) hmalloc(8 * part * sizeof(float), "pinned memory");
    }
    const std::vector<uint8_t> keep = ram_keep();
    if (ram_pool_mib >= 0) {
        kept_ = keep;
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
    }
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        expert_bytes(L, 0, n_expert_, to(spans));
    }
    if (!workers_) {   // a later card's engine has the first one's
        if (opt_.stay_near) {   // before any thread that reads the experts is started
            std::vector<std::string> files = gg_->paths();
            if (dg_) files.insert(files.end(), dg_->paths().begin(), dg_->paths().end());
            node_ = stay_near(spans, files, threads, node_share_);
        }
        workers_ = std::make_shared<Workers>(threads);
    }
    route_tmp_.assign((size_t) workers_->threads() * 2 * n_expert_, 0.f);
    if (opt_.cache_bias > 0.f) bias_rl_.assign((size_t) n_expert_, 0.f);
    start_swaps();
    reset();
    std::vector<std::pair<int, int>> outside;
    if (opt_.lock_experts) {
        locked_.assign(layers_.size() * (size_t) n_expert_, 0);
        for (size_t il = 0; il < layers_.size(); ++il)
            for (int e = 0; layers_[il].moe && e < n_expert_; ++e)
                if (!layers_[il].slot[(size_t) e]) outside.emplace_back((int) il, e);
    }
    // nothing is read from the files when every expert is in VRAM
    if (warm_thread_.joinable()) {
        warm_thread_.join();
        warm_on_load_ = false;
        const double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_started_).count();
        std::fprintf(stderr, "hyper: load: 100%% (warm)\n");
        std::fprintf(stderr, "hyper: load: %.1f GiB warm in %.1f s\n", (double) warm_.total / (1 << 30), ws);
        warm_spans_.clear();
        if (!outside.empty()) lock_outside(outside, " (--lock-experts)");
        else hold_experts();
    } else if (!all_cached()) {
        // No thread ran (the card had no room to fill, or a resize): read the
        // same chosen set on this thread. One copy, the file's own pages.
        start_warm(true);
        if (!warm_spans_.empty()) {
            std::fprintf(stderr, "hyper: load: 100%% (warm)\n");
            std::fprintf(stderr, "hyper: load: %.1f GiB warm in %.1f s\n", (double) warm_.total / (1 << 30),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_started_).count());
            warm_spans_.clear();
        }
        if (!outside.empty()) lock_outside(outside, " (--lock-experts)");
        else hold_experts();
    } else {
        hold_experts();
    }
    warm_on_load_ = false;
    refresh_scores();
    refresh_partners();
    report_rating();
    // HYPER_PREFETCH=1: with no RAM pool, moe_router() also scores the next MoE layer's router, and a thread of
    // the engine's reads that layer's likeliest experts through the file cache while this layer is computed. The
    // CPU's read of them then finds the pages warm. No slot, no lock, no copy kept: the thread holds one buffer
    // and drops it. Unset, prefetch_k_ stays 0 and none of this runs.
    if (!pool_ && !all_cached() && prefetch_wanted() && !pre_ready_) {
        prefetch_k_ = 4;                              // the next layer's best four experts of each token
        const size_t part = 16 * (size_t) n_expert_;  // a part's rows: up to 16
        ahead_dev_ = (float*) dmalloc(8 * part * sizeof(float), "scratch");
        h_ahead_ = (float*) hmalloc(8 * part * sizeof(float), "pinned memory");
        pre_warmed_.assign(layers_.size() * (size_t) n_expert_, 0);
        // read_file() reads through the view it is given: the files' bytes, as read_file() has them for a pool
        views_.clear();
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
        pre_quit_ = false;   // a prior load() left it true when it stopped that load's thread
        pre_thread_ = std::thread([this] { prefetch_loop(); });
        pre_ready_ = true;
    }
    // HYPER_BRAIN: the conductor, built only where its actions can land - a pool with slots, and the lookahead
    // buffers that carry the prediction.  OFF by default since 2026-12-11 (owner rig A/B: brain on rotted
    // output progressively across requests in one process - REQ1 coherent, REQ3 numeric salad - while
    // brain off stayed coherent; the VRAM-fill claim path is the suspect, hunt owed): only the exact
    // word "1" arms it now.
    // The recorded harm is kept, not erased: flipped on inside a five-default bundle it measured decode
    // 38.8 -> 26.2 t/s (remediation 2026-12-10, b25 A/B).  That record is the re-ask: the F1 record-truth fix
    // (adaptive-systems-audit) is in flight, and the isolated same-binary A/B is owed there before any speed
    // claim, not here.  Without either of those resources brain_on_ stays false and every branch in this file
    // is one bool test.  The cadence is the tier machine's own: moe() steps the conductor once
    // per routed layer, the conductor advances its clock and decays heat once per token group
    // (layers_per_token), and it runs adapt() once every brain_every_ written tokens.
    {
        const char* v = std::getenv("HYPER_BRAIN");
        const bool arm = v != nullptr && v[0] == '1' && v[1] == '\0';
        if (arm && pool_ && prefetch_k_ > 0 && h_ahead_ && ahead_dev_ && n_used_ <= kMaxUsed) {
            conductor_ = std::make_unique<hyper::expert_brain::Conductor>(n_layer_, n_expert_);
            brain_resident_.assign((size_t) n_layer_ * (size_t) n_expert_, 0);
            brain_cand_.assign((size_t) 16 * (size_t) kMaxUsed, 0);
            brain_score_.assign((size_t) 16 * (size_t) kMaxUsed, 0.f);
            const char* e = std::getenv("HYPER_BRAIN_EVERY");
            const int every = e ? std::atoi(e) : 0;
            brain_every_ = every > 0 ? every : 256;
            conductor_->set_layer_cadence(n_moe_ > 0 ? n_moe_ : 1, brain_every_);
            // HYPER_QWEN4_BRAIN_READERS=1 prices budget() at the pool's real reader count.  The count is the
            // pool_threads_ vector this load started a few hundred lines above (the loop that emplaces 8), never
            // a second constant.  Unset/anything else leaves the conductor at its one-reader default, so
            // budget() is today's arithmetic byte for byte; only the arm can move it.
            const char* rd = std::getenv("HYPER_QWEN4_BRAIN_READERS");
            if (rd && rd[0] == '1' && rd[1] == '\0')
                conductor_->set_reader_threads((int) pool_threads_.size());
            brain_on_ = true;
        }
    }
    // The census, once, after every class is sized: this is the one-shot site (CENSUS-MAP.md (a)).
    // One std::string, no card, no clock; the detail flag is read here and never again.
    net_detail_ = std::getenv("HYPER_NETLOAD_DETAIL") != nullptr;
    census_classes();
    std::fprintf(stderr, "%s\n", net_load::Report().line(net_load_).c_str());
    // Coverage is the decode bar, so the card's split must be visible at load: one line adding the census
    // rows up against the card, with the expert cache's own counts. A class with no registered bytes prints 0.
    {
        const auto held = [this](net_load::ClassId id) -> unsigned long long {
            const net_load::Class* c = net_load_.find(id);
            return c ? c->bytes : 0ull;
        };
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const int resident = cached_experts();
        const int routed = total_experts();
        const double percent = routed > 0 ? 100.0 * (double) resident / (double) routed : 0.0;
        std::fprintf(stderr,
                     "hyper: vram budget: card %llu MiB, dense %llu, kv slab %llu, experts %llu, scratch %llu, "
                     "staging %llu, cuda %llu, reserve %d, free %llu MiB; experts hold %d of %d routed (%.1f%%)\n",
                     (unsigned long long) (total_b >> 20), held(net_load::ClassId::Dense) >> 20,
                     held(net_load::ClassId::KvMain) >> 20, held(net_load::ClassId::RoutedExpert) >> 20,
                     held(net_load::ClassId::Scratch) >> 20, held(net_load::ClassId::Staging) >> 20,
                     held(net_load::ClassId::CudaContext) >> 20, reserve_mib_,
                     (unsigned long long) (free_b >> 20), resident, routed, percent);
    }
    // How many runners the card fits for the KV tier and context this load settled, printed beside the budget
    // above, and refused when the run asked for more.  A runner's VRAM is the KV it really allocates, its
    // indexer cache and its recurrent state.  The KV term is read from the allocation, never from the shape:
    // with the host tier on, VRAM holds one slab and the tier partitions it into a contiguous range per
    // sequence, so a runner owns vram_bytes() / max_sequences(); the rest of its context is pinned host RAM
    // and costs no VRAM.  With the tier off, the attention cache is one allocation a sequence and holds the
    // whole context at this format, which the cache allocation already recorded in bufs_.  The fixed floor is
    // the dense weights, the shared scratch, the staging buffer and the reserve: the routed expert cache is the
    // elastic part the count trades against (it shrinks as runners are added), so it is not a floor and is
    // counted by the budget line above, not here.  The slab sits only in the per-runner KV term below, not in
    // the floor: counting it twice would charge every runner for a pool it shares.  The indexer term is the
    // arithmetic model/qwen4.cpp allocated it with: a split that runs only part of the layers, or a raw-key
    // tier that moves the indexer's raw rows to the host, would change that figure.  Two terms are real VRAM
    // but not folded in here because their size needs the unit's own private constants: the PLE conv history
    // and its position ring per sequence (about 1.5 + 1 MiB a runner, under the 1024 MiB reserve); they are
    // named PENDING below rather than guessed.  The host tier's row table and page table are page-locked host
    // memory (cudaHostAlloc mapped), not VRAM, so they are excluded from the VRAM sum; the host sum below also
    // excludes them because no member reports their bytes, and says so.
    {
        hyper::Qwen4Shape cs;
        std::string cs_err;
        auto get = [&](const char* key) { return gg_->get(key); };
        if (read_qwen4_shape(get, cs, cs_err) && cs.n_attn > 0) {
            const int requested = std::min(8, std::max(1, opt_.batch + 1));
            // The indexer format and raw-key tier from the same environment the loader reads (a CLI --idx-kv
            // writes this variable): q4_0 by default, the tier's pooled-only arm when it is on.
            qwen4::QsaCacheFmt ifmt = qwen4::QsaCacheFmt::kQ4_0;
            if (const char* f = std::getenv("HYPER_QWEN4_IDX_KV")) {
                const std::string v(f);
                if (v == "q8_0") ifmt = qwen4::QsaCacheFmt::kQ8_0;
                else if (v == "f16" || v == "fp16") ifmt = qwen4::QsaCacheFmt::kF16;
            }
            const bool idx_tier = [] {
                const char* v = std::getenv("HYPER_QWEN4_IDX_TIER");
                return v != nullptr && std::atoi(v) == 1;
            }();
            unsigned long long idx_bytes = 0;
            for (int il = 0; il < cs.n_layer; ++il) {
                if (cs.recurrent_at(il)) continue;
                const int ratio = cs.compress_at(il) > 0 ? cs.compress_at(il) : qwen4::kQsaRatio;
                const qwen4::QsaCacheLayout lay = qwen4::qsa_cache_layout_fmt(opt_.max_context, ratio, ifmt);
                idx_bytes += idx_tier ? lay.pooled_bytes : lay.total_bytes;
            }
            // The KV term from what the allocation holds in VRAM, not from the shape: a tier on reports its
            // one slab, a pool partitioned per sequence, so a runner's share is vram_bytes() / max_sequences();
            // a tier off records one whole-context attention cache a sequence in bufs_ (per > 0 is a kv_alloc()
            // buffer, per == 0 is the indexer's, whose term is computed below), so the sum is one runner's KV.
            unsigned long long kv_bytes = 0;
            int nseq = 1;   // one per runner either way; the host term below divides the same count
            if (kv_host_.on()) {
                nseq = kv_host_.max_sequences() > 0 ? kv_host_.max_sequences() : 1;
                kv_bytes = (unsigned long long) (kv_host_.vram_bytes() / (size_t) nseq);
            } else {
                for (const Buf& b : bufs_)
                    if (b.per > 0)
                        kv_bytes += (unsigned long long) ((opt_.max_context + b.per - 1) / b.per) * b.bytes;
            }
            const char* kv_term = kv_host_.on() ? "kv slab" : "kv cache";
            // The host tier pins a sequence's whole context in host RAM, not VRAM, so a runner's true cost has a
            // side the VRAM sum never saw.  At 1M context q4_0 that is about 6.6 GB a runner: four runners fit
            // the card and do not fit the machine, and the guard above refuses the same run.  host_bytes() is the
            // tier's own authoritative figure; the row and page tables are pinned too but no member reports their
            // bytes, so they are named PENDING on the line below, never guessed here.  Tier off: no host side,
            // and the KV stays the VRAM term it already is.
            unsigned long long host_per_runner = 0;
            unsigned long long host_pinned = 0;
            if (kv_host_.on()) {
                host_pinned = (unsigned long long) kv_host_.host_bytes();
                host_per_runner = host_pinned / (unsigned long long) nseq;
            }
            // The recurrent state one sequence keeps, as alloc() sized it: state_n_ plus the draft rows.
            const unsigned long long state_bytes =
                (unsigned long long) (state_n_ + (draft_ ? (size_t) rows_ * (size_t) n_embd_ : 0)) * sizeof(float);
            const unsigned long long per_runner = kv_bytes + idx_bytes + state_bytes;
            // The largest per-runner VRAM term names what bounds the count when the card does.
            const char* vram_term = kv_bytes >= idx_bytes && kv_bytes >= state_bytes ? kv_term
                                    : idx_bytes >= state_bytes                      ? "indexer cache"
                                                                                    : "recurrent state";
            size_t free_b = 0, total_b = 0;
            ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
            const int rsv = reserve_mib() > 0 ? reserve_mib() : 1024;   // the slab code's own default
            const unsigned long long reserve = (unsigned long long) rsv << 20;
            const unsigned long long cap = (unsigned long long) total_b > reserve ? total_b - reserve : 0;
            // The floor: dense weights, the shared scratch (one arena for every sequence) and the staging
            // buffer.  The routed expert cache is elastic and left out on purpose (see the block comment).  The
            // KV slab is not here: it is the per-runner term above, and a floor entry would count it twice.
            const unsigned long long fixed = (unsigned long long) dense_bytes_ +
                                             (unsigned long long) scratch_at_ * sizeof(float) +
                                             (unsigned long long) stage_bytes_;
            int fit_vram = 0;
            for (int n = 1; n <= 8; ++n) {
                if (per_runner == 0 || fixed + (unsigned long long) n * per_runner <= cap)
                    fit_vram = n;
                else
                    break;
            }
            // The host budget is the guard's own: the RAM the OS reports now, less the same 2 GiB margin.  The
            // tier was opened by alloc() above, so its already-pinned planes are no longer in that figure; they
            // are added back, which restores the pre-pin budget the guard measured, so the two checks agree
            // instead of the ladder double-charging the KV.  0 from the OS is "not measured": the host side is
            // PENDING and the fit is VRAM-only, said on the line below, never guessed.
            int fit_host = 8;
            bool host_measured = false;
            unsigned long long host_free = 0;
            if (host_per_runner > 0) {
                if (kv_host_free_ram_measured_) {
                    // The guard's own figure, taken before the pin and before the warm.  A second measurement
                    // here is wrong: the load just pulled ~17 GiB of expert pages into the working set, and
                    // the OS reports those reclaimable pages as unavailable until it trims them, so the
                    // ladder refused 3 x 131,072 as "fits 2" while the guard had accepted the same pin.
                    host_free = (unsigned long long) kv_host_free_ram_;
                    host_measured = true;
                } else if (const size_t avail = available_physical_memory(); avail > 0) {
                    const size_t margin = size_t(2) << 30;
                    const unsigned long long reinstated = (unsigned long long) avail + host_pinned;
                    host_free = reinstated > margin ? reinstated - margin : 0;
                    host_measured = true;
                }
                if (host_measured) {
                    fit_host = 0;
                    for (int n = 1; n <= 8; ++n) {
                        if ((unsigned long long) n * host_per_runner <= host_free)
                            fit_host = n;
                        else
                            break;
                    }
                }
            }
            const int fit = std::min(fit_vram, fit_host);
            const bool all_fit = fit >= 8;
            const bool host_binds = host_measured && fit_host < fit_vram;
            const char* term = host_binds ? "host kv RAM" : vram_term;
            std::fprintf(stderr,
                         "hyper: concurrency ladder: %d runners fit (%s first over) ; requested %d\n", fit,
                         all_fit ? "none over through 8" : term, requested);
            if (host_per_runner > 0 && !host_measured)
                std::fprintf(stderr,
                             "hyper: concurrency ladder: host RAM PENDING (available_physical_memory() returned "
                             "0), the fit is VRAM-only\n");
            if (kv_host_.on())
                std::fprintf(stderr,
                             "hyper: concurrency ladder: host row/page tables PENDING (pinned, but the tier "
                             "reports only host_bytes(), so they are excluded from the per-runner host sum)\n");
            // The two per-sequence PLE buffers are real VRAM but their size needs the unit's private constants;
            // they are named here rather than guessed, and the 1024 MiB reserve covers them.
            if (!cs.ple_layers.empty())
                std::fprintf(stderr,
                             "hyper: concurrency ladder: PLE history/ring PENDING (per-sequence card buffers, "
                             "excluded from the per-runner sum)\n");
            if (requested > fit && fit >= 1) {
                // Auto mode (owner order 2026-12-10): the ladder prints the fit and the run proceeds on the
                // machine's own memory - a shortfall is the user's estimate to read, never a refusal
                // (AGENTS.md section 8). Only fit==0 below refuses: not one runner fits anywhere.
                std::fprintf(stderr,
                             "hyper: concurrency ladder: auto: requested %d runners, %d fit at context %d "
                             "(%s first over); running as asked, the host/NVMe tiers spill the rest\n",
                             requested, fit, opt_.max_context, term);
            } else if (requested > fit) {
                // One fit, two wordings: the owner must never see the line and the refusal disagree.
                std::string msg = "the concurrency ladder: this run asked for " + std::to_string(requested) +
                                  " runners, but ";
                if (host_binds) {
                    msg += "host RAM fits " + std::to_string(fit) + " at context " +
                           std::to_string(opt_.max_context) + " (the host kv RAM term bounds it: " +
                           std::to_string(host_per_runner) +
                           " bytes of pinned host KV a runner, after the same 2048 MiB margin)";
                    if (opt_.max_context > 0) {
                        // The actionable number at 1M is the context that would fit at the asked count.
                        const unsigned long long per_token_host =
                            std::max<unsigned long long>(1, host_per_runner / (unsigned long long) opt_.max_context);
                        const unsigned long long ctx =
                            host_free / (per_token_host * (unsigned long long) requested);
                        msg += "; the largest context that fits at " + std::to_string(requested) +
                               " runners is " + std::to_string(ctx) +
                               " tokens (lower --max-context or --concurrency)";
                    } else {
                        msg += "; lower --concurrency to " + std::to_string(fit);
                    }
                } else {
                    msg += "the card fits " + std::to_string(fit) + " at context " +
                           std::to_string(opt_.max_context) + " (the " + term +
                           " term bounds it); lower --concurrency to " + std::to_string(fit);
                }
                throw std::runtime_error(msg);
            }
        } else {
            std::fprintf(stderr,
                         "hyper: concurrency ladder: PENDING (the model shape could not be read, no terms summed)\n");
        }
    }
    // HYPER_SCHEDULE=1: the transfer scheduler, read once, here, with the rest of the load-time arms.  Off,
    // schedule_on_ stays false and every site below takes the path it already had.  The three sub-knobs are
    // tuning values with the module's own defaults behind them, never a claim: the lane is bytes a
    // millisecond measured by nobody yet (ESTIMATE), and a layer's time is the conductor's ESTIMATE.
    schedule_on_ = [] {
        const char* v = std::getenv("HYPER_SCHEDULE");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    if (schedule_on_) {
        sched_t0_ = std::chrono::steady_clock::now();   // the arm's clock origin; read only when it is on
        if (const char* b = std::getenv("HYPER_SCHEDULE_BW")) {
            const double bw = std::atof(b);
            if (bw > 0.0) sched_.set_bandwidth(bw);
        }
        if (const char* m = std::getenv("HYPER_SCHEDULE_LAYER_MS")) {
            const double ms = std::atof(m);
            if (ms > 0.0) sched_layer_ms_ = ms;
        }
        if (const char* f = std::getenv("HYPER_SCHEDULE_SAFETY")) {
            const double safety = std::atof(f);
            if (safety >= 0.0) sched_.set_safety_fraction(safety);
        }
    }

    // HYPER_QWEN4_KEEPWARM: the idle touch of what is resident on the card (runtime/engine/keepwarm.hpp).
    // Windows' display driver demotes an idle process's VRAM allocations, and the first request after a
    // long idle spell pays to re-commit them: seconds of 0 t/s on a load that answered at full speed a
    // moment earlier.  This engine drops none of its own card memory (the trims in experts/residency.cpp
    // and drop_pages() give HOST pages back), so there is nothing of its own to undo: one page read from
    // each resident allocation every few seconds is enough for the driver to keep counting them warm.
    // Nothing is written, allocated or copied in: the answers are the same bytes either way, and the
    // control arm (HYPER_QWEN4_KEEPWARM=0) creates no thread and no stream at all.
    {
        keepwarm::stop(this);   // a second load() replaces the addresses the first one watched
        std::vector<keepwarm::Region> keep;
        const auto add = [&keep](unsigned long long base, size_t bytes) {
            if (base != 0 && bytes != 0) keep.emplace_back(keepwarm::Region{base, bytes});
        };
        add((unsigned long long) (std::uintptr_t) dense_, dense_bytes_);   // the dense weights: one allocation
        size_t at = 0;   // a piece of a Mapped sits at base + the bytes already mapped before it
        for (const auto& pc : arena_.pieces) {
            add(arena_.base + at, pc.second);
            at += pc.second;
        }
        for (const Kv& k : kv_) {
            at = 0;
            for (const auto& pc : k.pieces) {
                add(k.base + at, pc.second);
                at += pc.second;
            }
        }
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) {
                at = 0;
                for (const auto& pc : k.pieces) {
                    add(k.base + at, pc.second);
                    at += pc.second;
                }
            }
        if (split_)
            std::fprintf(stderr, "hyper: keep-warm: off on a layer split (one engine a process watches the card)\n");
        else
            keepwarm::start(this, keep, st_, device_);
    }
}

}  // namespace hyper
