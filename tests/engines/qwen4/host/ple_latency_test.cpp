// tests/engines/qwen4/host/ple_latency_test.cpp - HYPER_QWEN4_PLE_LATENCY=1: the PLE prefill stops stalling
// on the n-gram table's row reads, by warming rows on the prefault pool instead of reading them on the
// compute thread.  This file pins the three facts the arm rests on:
//
//   1. The flag is read once at open, on by default.  Unset and "1" arm the overlapped arm; "0" (or off/no)
//      leaves today's path, and a later environment change does not move it (open is the only reader).
//   2. The overlap order is issue-before-consume: the prefault pool warms a block's rows right after it
//      faults that block's pages, and the unit's chunk loop warms the chunk after next one iteration before
//      the chunk is gathered.  Both read model/qwen4.cpp and ple/prefetch/qwen4_ple_prefetch.cpp as text.
//   3. The fallback when the read is due now is still gather(): the first prompt chunk and every
//      HYPER_PLE_MMAP=0 run keep today's gather()/ahead() calls.  The advisory warm passes are proven not to
//      change a single decoded float through the real reader on a synthetic table.
//
// Host only: synthetic 72-byte-row table in the system temp dir, no GPU, no model, no 10.7 GiB download.
// Needs the four ple sources to link: ple/qwen4_ple.cpp, ple/reader/, ple/block/, ple/prefetch/ (register the
// target from the orchestrator; this file is not added to CMake by the worker).
#include "ple/qwen4_ple.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace hyper::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

bool before(const std::string& text, const std::string& a, const std::string& b) {
    const size_t ia = text.find(a), ib = text.find(b);
    return ia != std::string::npos && ib != std::string::npos && ia < ib;
}

int count(const std::string& text, const std::string& needle) {
    if (needle.empty()) return 0;
    int n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

struct EnvGuard {
    std::string name;
    std::string old;
    bool had = false;
    EnvGuard(const char* n, const char* v) : name(n) {
        const char* cur = std::getenv(n);
        had = cur != nullptr;
        old = cur != nullptr ? cur : "";
        set_env(n, v);
    }
    ~EnvGuard() { set_env(name.c_str(), had ? old.c_str() : nullptr); }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("hyper-qwen4-ple-latency-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

std::string read_source(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// dev/src/hyper/arch/qwen4, found by walking up from this file: no author's path is baked in.
fs::path engine_dir() {
    fs::path p = __FILE__;
    for (int i = 0; i < 8; ++i) {
        p = p.parent_path();
        const fs::path cand = p / "src" / "hyper" / "arch" / "qwen4";
        if (fs::exists(cand)) return cand;
    }
    return {};
}

// The synthetic table: 16 heads of 64 rows end at 1024, plus 32 padding rows.
constexpr int64_t kSyntheticRows = 1056;
constexpr int64_t kPrefix = 4096;

uint8_t row_byte(int64_t row, int j) { return (uint8_t) ((row * 131 + j * 7 + 13) & 0xFF); }

PleTableMeta synthetic_meta(int64_t data_start) {
    PleTableMeta m;
    m.data_start = data_start;
    m.tensor_offset = 0;
    m.rows = kSyntheticRows;
    m.head_dim = kPleHeadDim;
    m.n_head = kPleHeads;
    for (int h = 0; h < kPleHeads; ++h) {
        m.head_vocab[h] = 64;
        m.head_offset[h] = (int64_t) h * 64;
    }
    return m;
}

std::string write_table(const fs::path& path, int64_t prefix) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    for (int64_t i = 0; i < prefix; ++i) f.put((char) 0);
    for (int64_t r = 0; r < kSyntheticRows; ++r)
        for (int j = 0; j < kPleRowBytes; ++j) f.put((char) row_byte(r, j));
    f.close();
    return path.string();
}

void expected_row(int64_t row, float* out) {
    uint8_t raw[kPleRowBytes];
    for (int j = 0; j < kPleRowBytes; ++j) raw[j] = row_byte(row, j);
    ple_dequant_row(kPleIQ4_NL, raw, kPleHeadDim, out);
}

bool open_table(PleTable& t, const std::string& file, std::string& err) {
    return t.open_synthetic(file, synthetic_meta(kPrefix), size_t(1) << 20, err);
}

}  // namespace

int main() {
    std::printf("ple_latency_test\n");
    TempDir td;
    const std::string file = write_table(td.path / "shard2.bin", kPrefix);

    const uint32_t rows[4] = {3, 100, 500, 1000};
    const int n = 4;
    std::vector<float> want((size_t) n * kPleHeadDim);
    for (int r = 0; r < n; ++r) expected_row(rows[r], want.data() + (size_t) r * kPleHeadDim);
    std::vector<float> got((size_t) n * kPleHeadDim);

    // ---- 1. The flag: on by default, "0" is off, "1" is on, and open is the only reader.
    {
        EnvGuard arm("HYPER_QWEN4_PLE_LATENCY", nullptr);
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (default arm): %s\n", err.c_str());
            return 1;
        }
        check(t.latency_armed(), "unset HYPER_QWEN4_PLE_LATENCY -> the overlapped arm (default on)");
    }
    {
        EnvGuard arm("HYPER_QWEN4_PLE_LATENCY", "0");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (zero arm): %s\n", err.c_str());
            return 1;
        }
        check(!t.latency_armed(), "HYPER_QWEN4_PLE_LATENCY=0 -> today's path");
    }
    {
        EnvGuard arm("HYPER_QWEN4_PLE_LATENCY", "off");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (off arm): %s\n", err.c_str());
            return 1;
        }
        check(!t.latency_armed(), "HYPER_QWEN4_PLE_LATENCY=off -> today's path");
    }
    {
        EnvGuard arm("HYPER_QWEN4_PLE_LATENCY", "1");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (armed arm): %s\n", err.c_str());
            return 1;
        }
        check(t.latency_armed(), "HYPER_QWEN4_PLE_LATENCY=1 -> the overlapped arm");
        set_env("HYPER_QWEN4_PLE_LATENCY", "0");   // the flag was read at open; this must not move it
        check(t.latency_armed(), "the flag is read once at open, never on a read path");
        set_env("HYPER_QWEN4_PLE_LATENCY", "1");
    }

    // ---- 2. The advisory passes never change a decoded row: warm, prefault and prefault_async all run
    //      first, then gather returns exactly the same floats as the cold read.
    {
        EnvGuard arm("HYPER_QWEN4_PLE_LATENCY", "1");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (warm arm): %s\n", err.c_str());
            return 1;
        }
        t.prefault(rows, n, 2);
        t.prefault_async(rows, n);
        t.warm_rows_async(rows, n);
        t.prefault_wait();
        check(t.gather(rows, n, got.data()), "armed: gather() after the warm passes succeeds");
        check(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
              "armed: the warm passes change no decoded row");
    }
    {
        EnvGuard arm("HYPER_QWEN4_PLE_LATENCY", "0");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (cold arm): %s\n", err.c_str());
            return 1;
        }
        check(t.gather(rows, n, got.data()), "control: the cold gather succeeds");
        check(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
              "control: the cold gather is the same bytes as the armed one");
    }

    // ---- 3. The source order: the pool warms a block right after it touches that block's pages, and the
    //      chunk loop warms the chunk after next before the gather that needs it.  Reverting either edit
    //      drops the substring this file needs.
    const fs::path engine = engine_dir();
    check(!engine.empty(), "source: the Qwen4 engine directory is found from this file");
    if (!engine.empty()) {
        const std::string model = read_source(engine / "model" / "qwen4.cpp");
        const std::string prefetch = read_source(engine / "ple" / "prefetch" / "qwen4_ple_prefetch.cpp");
        check(has(model, "ple_.latency_armed()"), "model: the chunk loop reads the latency arm");
        check(has(model, "const auto warm_ahead = [&]("), "model: warm_ahead owns the lookahead hash");
        check(before(model, "warm_ahead(m, std::min(kChunk, n - m));", "for (;;)"),
              "model: the first next chunk is warmed before the loop");
        check(before(model, "warm_ahead(t1 + m2,", "ple_.gather(next_rows"),
              "model: the chunk after next is warmed before the gather that needs the next chunk");
        check(count(model, "ple_.gather(next_rows") == 1,
              "model: the chunk needed now still takes exactly one gather()");
        check(has(model, "ple_.ahead(next_rows"),
              "model: HYPER_PLE_MMAP=0 keeps the positioned ahead() arm");
        check(has(model, "ple_.gather(rows.data(), m * nhead"),
              "model: the first prompt chunk keeps today's gather (it is due now)");
        check(before(prefetch, "for (uint64_t page : pages) touch_page(page);", "if (latency_armed) warm_block"),
              "prefetch: the pool warms a block's rows after faulting its pages");
        check(count(prefetch, "if (latency_armed) warm_block") == 1,
              "prefetch: exactly one gated warm, no change off the arm");
    }

    if (g_fail != 0) {
        std::printf("ple_latency_test: %d FAIL\n", g_fail);
        return 1;
    }
    std::printf("ple_latency_test: %d checks passed\n", g_checks);
    return 0;
}
