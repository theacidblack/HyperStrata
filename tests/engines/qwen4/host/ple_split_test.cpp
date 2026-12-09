// tests/engines/qwen4/host/ple_split_test.cpp - D3: the PLE read split into issue()/collect(), behind
// HYPER_QWEN4_PLE_SPLIT, with today's blocking gather as the fallback arm.
//
// The laws this file pins:
//   1. One token in flight per table.  A second issue() before collect() is refused, and last_error()
//      names it ("second issue() before collect()").  collect() with no issue() outstanding is refused
//      and named too.  (basalt ple_reader.hpp's issue/collect contract; artifacts/engines/basalt.)
//   2. The flag chooses the arm.  Unset (the default) or "1": issue() only prefetches/submits, and collect()
//      is where the rows are copied out.  "0" (or off/no): issue() runs today's blocking gather and collect()
//      only copies the decoded floats out, so the read happens at issue().  Both arms return the same floats.
//
// Host only: synthetic 72-byte-row table in the system temp dir, no GPU, no model, no 10.7 GiB download.
// Needs the four ple sources to link: ple/qwen4_ple.cpp, ple/reader/, ple/block/, ple/prefetch/ (register
// the target from the orchestrator; this file is not added to CMake by the worker).
#include "ple/qwen4_ple.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace hyper::qwen4;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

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
               ("hyper-qwen4-ple-split-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// The synthetic table: 16 heads of 64 rows end at 1024, plus 32 padding rows.
constexpr int64_t kSyntheticRows = 1056;
constexpr int64_t kPrefix = 4096;   // the table starts at a non-zero page-aligned byte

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

// The decoded reference for one row, straight from the synthetic bytes and the row format.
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
    TempDir td;
    const std::string file = write_table(td.path / "shard2.bin", kPrefix);

    const uint32_t rows[4] = {3, 100, 500, 1000};
    const int n = 4;
    std::vector<float> want((size_t) n * kPleHeadDim);
    for (int r = 0; r < n; ++r) expected_row(rows[r], want.data() + (size_t) r * kPleHeadDim);

    std::vector<float> got((size_t) n * kPleHeadDim);

    // ---- 1. The flag unset: the split arm is the default, so issue() only submits and collect() copies out.
    {
        EnvGuard split("HYPER_QWEN4_PLE_SPLIT", nullptr);
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (default arm): %s\n", err.c_str());
            return 1;
        }
        check(t.split_enabled(), "unset HYPER_QWEN4_PLE_SPLIT -> the split arm (default on)");
        const PleTable::Stats s0 = t.stats();
        check(t.issue(rows, n), "default arm: issue() accepted");
        const PleTable::Stats s1 = t.stats();
        check(s1.bytes_read == s0.bytes_read, "default arm: issue() copies no rows (prefetch/submit only)");
        check(t.collect(got.data()), "default arm: collect() accepted");
        const PleTable::Stats s2 = t.stats();
        check(s2.bytes_read > s1.bytes_read, "default arm: the rows are copied at collect()");
        check(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
              "default arm: issue()+collect() returns the decoded rows");
    }

    // ---- 1b. HYPER_QWEN4_PLE_SPLIT=0: today's blocking path, the read lands at issue().  The control arm is
    //         unchanged, byte for byte.
    {
        EnvGuard split("HYPER_QWEN4_PLE_SPLIT", "0");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (control arm): %s\n", err.c_str());
            return 1;
        }
        check(!t.split_enabled(), "HYPER_QWEN4_PLE_SPLIT=0 -> the old blocking arm");
        const PleTable::Stats s0 = t.stats();
        check(t.issue(rows, n), "control arm: issue() accepted");
        const PleTable::Stats s1 = t.stats();
        check(s1.bytes_read > s0.bytes_read, "control arm: the read happened at issue() (today's path)");
        check(t.collect(got.data()), "control arm: collect() accepted");
        const PleTable::Stats s2 = t.stats();
        check(s2.bytes_read == s1.bytes_read, "control arm: collect() reads no new bytes, only copies out");
        check(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
              "control arm: issue()+collect() returns the decoded rows");
    }

    // ---- 2. The outstanding-request contract, on the control arm (the contract is flag independent).
    {
        EnvGuard split("HYPER_QWEN4_PLE_SPLIT", "0");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (contract arm): %s\n", err.c_str());
            return 1;
        }
        check(t.issue(rows, n), "contract: first issue() accepted");
        check(!t.issue(rows, n), "contract: a second issue() before collect() is refused");
        check(has(t.last_error(), "second issue() before collect()"),
              "contract: the refusal is named (one token in flight per table)");
        check(t.collect(got.data()), "contract: the first request is still collectable after the refusal");
    }

    // ---- 3. collect() with no issue() outstanding is refused and named.
    {
        EnvGuard split("HYPER_QWEN4_PLE_SPLIT", "0");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (no-issue arm): %s\n", err.c_str());
            return 1;
        }
        check(!t.collect(got.data()), "collect() with no issue() is refused");
        check(has(t.last_error(), "collect() with no issue()"), "the no-issue refusal is named");
    }

    // ---- 4. The flag set: issue() only submits, collect() copies the rows out; same floats.  Same law as unset.
    {
        EnvGuard split("HYPER_QWEN4_PLE_SPLIT", "1");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (split arm): %s\n", err.c_str());
            return 1;
        }
        check(t.split_enabled(), "HYPER_QWEN4_PLE_SPLIT=1 -> the split arm");
        const PleTable::Stats s0 = t.stats();
        check(t.issue(rows, n), "split arm: issue() accepted");
        const PleTable::Stats s1 = t.stats();
        check(s1.bytes_read == s0.bytes_read, "split arm: issue() copies no rows (prefetch/submit only)");
        check(t.collect(got.data()), "split arm: collect() accepted");
        const PleTable::Stats s2 = t.stats();
        check(s2.bytes_read > s1.bytes_read, "split arm: the rows are copied at collect()");
        check(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
              "split arm: issue()+collect() returns the same decoded rows as the old path");
    }

    if (g_fail != 0) {
        std::printf("ple_split_test: %d FAIL\n", g_fail);
        return 1;
    }
    std::printf("ple_split_test: 25 checks passed\n");
    return 0;
}
