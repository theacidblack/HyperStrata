// dev/tests/engines/qwen4/host/ple_ahead_test.cpp - PLE ahead: issue now, collect later, behind
// HYPER_QWEN4_PLE_AHEAD (default OFF), over the mapped streaming reader.
//
// What this pins, in cache_slot_size_test's shape (one law per check, source pins at the end):
//   1. The arm: unset/empty/0/off/unknown are OFF (the default OFF); only an explicit truthy word
//      arms, sampled once at issue into the handle. Reverting the parse or the default fails here.
//   2. The refusals, by name: table not open, table not mapped, streaming off (arm off), and
//      collect() with no issue outstanding / twice. A silent no-op handle fails here.
//   3. Issue-then-collect order for 4 positions, as a pure host list check plus the floats: the
//      handle's rows are positions pos..pos+3 in token order, heads head-slowest, exactly
//      ple_rows_for_context's list, and its pages are that list's first-touch pages. collect()
//      returns the same floats gather() returns for that list, position segment by segment.
//   4. The header's two invariants as text: it forbids a resident copy of the table and states
//      the token order collect() must keep.
//   5. The non-blocking poll's three states: kEmpty, kPending, kReady - checked on hand-built
//      handles and on the functional empty -> ready -> empty walk. No waiting, no sleeping.
//
// Host only: synthetic 72-byte-row table in the system temp dir, no GPU, no model.
// Needs the ple sources to link: ple/qwen4_ple.cpp, ple/reader/, ple/block/, ple/prefetch/
// (including ple_ahead.cpp) - register the target from the orchestrator; this file is not added
// to CMake by the worker.
//
//   CMake target: qwen4_ple_ahead_test (the add_executable lines are the orchestrator's to add).

#include "ple/prefetch/ple_ahead.hpp"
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

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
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
               ("hyper-qwen4-ple-ahead-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// The synthetic table (ple_split_test's shape): 16 heads of 64 rows end at 1024, plus 32 padding.
constexpr int64_t kSyntheticRows = 1056;
constexpr int64_t kPrefix = 4096;  // the table starts at a non-zero page-aligned byte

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

bool open_table(PleTable& t, const std::string& file, std::string& err) {
    return t.open_synthetic(file, synthetic_meta(kPrefix), size_t(1) << 20, err);
}

std::string read_source(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    // ---- 1. The arm: default OFF, only an explicit truthy word arms -----------------------------
    check(!ple_ahead_arm_enabled(nullptr), "arm: unset is OFF (the default OFF)");
    check(!ple_ahead_arm_enabled(""), "arm: empty is OFF");
    check(!ple_ahead_arm_enabled("0"), "arm: 0 is OFF");
    check(!ple_ahead_arm_enabled("off"), "arm: off is OFF");
    check(!ple_ahead_arm_enabled("no"), "arm: no is OFF");
    check(!ple_ahead_arm_enabled("bogus"), "arm: an unknown word stays OFF");
    check(ple_ahead_arm_enabled("1"), "arm: 1 arms");
    check(ple_ahead_arm_enabled("on"), "arm: on arms");
    check(ple_ahead_arm_enabled("YES"), "arm: yes (any case) arms");
    check(ple_ahead_arm_enabled("true"), "arm: true arms");
    {
        EnvGuard arm("HYPER_QWEN4_PLE_AHEAD", nullptr);
        check(!ple_ahead_armed(), "armed(): unset env is OFF");
    }
    {
        EnvGuard arm("HYPER_QWEN4_PLE_AHEAD", "1");
        check(ple_ahead_armed(), "armed(): =1 is sampled at the call");
    }

    // ---- 5a. The poll's three states on hand-built handles (no waiting anywhere) ----------------
    {
        PleAheadIssue empty;
        check(ple_ahead_ready(empty) == PleAheadPoll::kEmpty, "poll: a fresh handle is kEmpty");
        float sink[4] = {};
        check(!ple_ahead_collect(empty, sink), "poll: collect on an empty handle is refused");
        check(has(empty.error, "no issue() outstanding"), "poll: the empty-collect refusal is named");

        PleAheadIssue pending;
        pending.issued = true;
        pending.queued = false;
        check(ple_ahead_ready(pending) == PleAheadPoll::kPending,
              "poll: issued but not queued is kPending");
        pending.queued = true;
        check(ple_ahead_ready(pending) == PleAheadPoll::kReady, "poll: queued is kReady");
        pending.collected = true;
        check(ple_ahead_ready(pending) == PleAheadPoll::kEmpty, "poll: collected is kEmpty again");

        PleAheadIssue failed;
        failed.issued = true;
        failed.queued = true;
        failed.failed = true;
        check(ple_ahead_ready(failed) == PleAheadPoll::kEmpty, "poll: a failed handle is kEmpty");
    }

    const int32_t toks[4] = {11, 22, 33, 44};

    // ---- 2a. Refusal: the table is not open ------------------------------------------------------
    {
        EnvGuard arm("HYPER_QWEN4_PLE_AHEAD", "1");
        PleTable closed;
        PleAheadIssue h = ple_ahead_issue(closed, toks, 1, 0);
        check(!h.issued && h.failed, "refusal: an unopened table issues nothing");
        check(has(h.error, "the table is not open"), "refusal: not-open is named");
        check(ple_ahead_ready(h) == PleAheadPoll::kEmpty, "refusal: a refused handle polls kEmpty");
    }

    TempDir td;
    const std::string file = write_table(td.path / "shard2.bin", kPrefix);

    // ---- 2b. Refusal: streaming is off (the arm's default) on a mapped table --------------------
    {
        EnvGuard mmap("HYPER_PLE_MMAP", nullptr);
        EnvGuard arm("HYPER_QWEN4_PLE_AHEAD", nullptr);
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (streaming-off arm): %s\n", err.c_str());
            return 1;
        }
        check(t.is_mapped(), "premise: the synthetic table opened mapped (streaming)");
        PleAheadIssue h = ple_ahead_issue(t, toks, 1, 0);
        check(!h.issued && h.failed, "refusal: arm off issues nothing");
        check(has(h.error, "HYPER_QWEN4_PLE_AHEAD is off"), "refusal: streaming-off names the arm");
        check(has(h.error, "streaming is off"), "refusal: streaming-off says streaming is off");
    }

    // ---- 2c. Refusal: the table is not mapped (positioned backing) ------------------------------
    {
        EnvGuard mmap("HYPER_PLE_MMAP", "0");
        EnvGuard arm("HYPER_QWEN4_PLE_AHEAD", "1");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (positioned arm): %s\n", err.c_str());
            return 1;
        }
        check(!t.is_mapped(), "premise: HYPER_PLE_MMAP=0 opened positioned (not mapped)");
        PleAheadIssue h = ple_ahead_issue(t, toks, 1, 0);
        check(!h.issued && h.failed, "refusal: an unmapped table issues nothing");
        check(has(h.error, "the table is not mapped"), "refusal: not-mapped is named");
    }

    // ---- 3 + 5b. Issue-then-collect order for 4 positions, and the poll walk --------------------
    {
        EnvGuard mmap("HYPER_PLE_MMAP", nullptr);
        EnvGuard arm("HYPER_QWEN4_PLE_AHEAD", "1");
        PleTable t;
        std::string err;
        if (!open_table(t, file, err)) {
            std::printf("FAIL: open (ahead arm): %s\n", err.c_str());
            return 1;
        }
        const PleTableMeta& meta = t.meta();
        const int32_t tokens[6] = {11, 22, 33, 44, 55, 66};  // indexed by absolute position
        const int rows = 4;
        const int64_t pos = 2;  // positions 2,3,4,5; predecessors from tokens[pos-2..]
        const int nhead = meta.n_head;

        std::vector<uint32_t> expected((size_t) rows * (size_t) nhead);
        for (int i = 0; i < rows; ++i) {
            const int64_t p = pos + i;
            ple_rows_for_context(meta, tokens[(size_t) p], tokens[(size_t) (p - 1)],
                                 tokens[(size_t) (p - 2)],
                                 expected.data() + (size_t) i * (size_t) nhead);
        }
        std::vector<uint32_t> built;
        check(ple_ahead_rows_for(meta, tokens, rows, pos, built),
              "list: the pure builder accepts 4 positions at pos 2");
        check(built == expected, "list: the builder's rows are ple_rows_for_context's list, in order");

        PleAheadIssue h = ple_ahead_issue(t, tokens, rows, pos);
        check(h.issued && h.queued && !h.failed, "issue: armed on a mapped table queues the work");
        check(h.positions == rows && h.pos == pos, "issue: the handle carries the span it was given");
        check(h.rows == expected, "issue: rows are the 4 positions in token order, heads head-slowest");
        std::vector<uint64_t> want_pages;
        ple_first_touch_pages(meta, expected.data(), expected.size(), want_pages);
        check(h.pages == want_pages, "issue: pages are the row list's unique first-touch pages");
        check(ple_ahead_ready(h) == PleAheadPoll::kReady, "poll walk: after issue the handle is kReady");

        std::vector<float> got((size_t) rows * (size_t) nhead * (size_t) meta.head_dim);
        check(ple_ahead_collect(h, got.data()), "collect: the issued handle gathers");
        check(ple_ahead_ready(h) == PleAheadPoll::kEmpty, "poll walk: after collect the handle is kEmpty");
        check(!ple_ahead_collect(h, got.data()), "collect: a second collect is refused");
        check(has(h.error, "already collected"), "collect: the twice-collect refusal is named");

        std::vector<float> want(got.size());
        check(t.gather(expected.data(), (int) expected.size(), want.data()),
              "reference: gather() of the same list succeeds");
        check(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
              "order: collect() returns gather()'s floats for the issued list");
        bool segments_ok = true;
        const size_t seg = (size_t) nhead * (size_t) meta.head_dim;
        for (int i = 0; i < rows; ++i)
            segments_ok = segments_ok &&
                          std::memcmp(got.data() + (size_t) i * seg, want.data() + (size_t) i * seg,
                                      seg * sizeof(float)) == 0;
        check(segments_ok, "order: each position's floats land in its own token-order segment");
    }

    // ---- 4. The source this test protects ---------------------------------------------------------
    // The shadow of the tests/engines/qwen4/host folder: five parents up is dev/.
    const fs::path here = __FILE__;
    const fs::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    const std::string hpp = read_source(dev / "src/hyper/arch/qwen4/ple/prefetch/ple_ahead.hpp");
    const std::string cpp = read_source(dev / "src/hyper/arch/qwen4/ple/prefetch/ple_ahead.cpp");

    check(!hpp.empty(), "source: ple_ahead.hpp was read");
    check(!cpp.empty(), "source: ple_ahead.cpp was read");
    check(has(hpp, "must never hold a resident copy of the table"),
          "source: the header forbids a resident copy of the table");
    check(has(hpp, "a read-only mapping is not residency"),
          "source: the header states a read-only mapping is not residency");
    check(has(hpp, "Rows are stored in token order: position pos first"),
          "source: the header states the token order");
    check(has(hpp, "collect() never reorders"), "source: the header states collect never reorders");
    check(has(hpp, "HYPER_QWEN4_PLE_AHEAD") && has(hpp, "default OFF"),
          "source: the header names the arm and its OFF default");
    check(has(hpp, "PleAheadIssue ple_ahead_issue(PleTable& table, const int32_t* tokens, int rows, int64_t pos);"),
          "source: the issue signature stands as specified");
    check(has(hpp, "bool ple_ahead_collect(PleAheadIssue& issue, float* out);"),
          "source: the collect signature stands as specified");
    check(has(hpp, "PleAheadPoll ple_ahead_ready(const PleAheadIssue& issue);"),
          "source: the non-blocking poll signature stands as specified");
    check(has(cpp, "the table is not open"), "source: the not-open refusal text stands");
    check(has(cpp, "the table is not mapped"), "source: the not-mapped refusal text stands");
    check(has(cpp, "HYPER_QWEN4_PLE_AHEAD is off"), "source: the streaming-off refusal text stands");
    check(has(cpp, "ple_rows_for_context(meta"), "source: issue hashes with rows_for_context");
    check(has(cpp, "ple_first_touch_pages(meta"), "source: issue lists first-touch pages");
    check(has(cpp, "prefault_async(h.rows.data()"), "source: issue queues the page prefetch");
    check(has(cpp, "warm_rows_async(h.rows.data()"), "source: issue queues the row copies");
    check(!has(cpp, "std::thread") && !has(cpp, "cuda"),
          "source: no worker thread and no CUDA spelling in the host handle");

    std::printf("ple_ahead_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
