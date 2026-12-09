// tests/core/qwen4_selection_test.cpp - Qwen4's mask selection, dense fallback and load refusals.  Host only.
//
// H2: the selector writes rows kQsaTopBlocks wide and the mask must read that same width.  A --qsa-top override
// only limits how many blocks the selector keeps; when the kernel was handed the override as its stride, row 1
// was read out of row 0's padding.  This test walks a synthetic two-row selection both ways.
// M4: below one complete block (n = 0..3) mode 2 still picks the mask path, so the dense selection must be
// written on the early return rather than left stale.
// M6: --batch-mtp is accepted and block_attend runs block 40 for n rows (the refusal is gone).
#include "attention/qwen4_attend_mask.hpp"
#include "model/qwen4_layout.hpp"
#include "attention/qwen4_qsa.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::string source_dir() {
    const std::filesystem::path here = __FILE__;
    return (here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4").string();
}

std::string read_source(const char* name) {
    std::ifstream in(source_dir() + "/" + name, std::ios::binary);
    if (!in) {
        std::printf("  FAIL: cannot open %s\n", name);
        ++g_fail;
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

std::vector<int64_t> expected(int32_t here, const std::vector<int32_t>& blocks, int32_t tail_first,
                              int32_t tail_last) {
    std::vector<int64_t> out;
    for (int32_t b : blocks)
        for (int32_t p = b * 4; p < b * 4 + 4; ++p)
            if (p <= here) out.push_back(p);
    for (int32_t p = tail_first; p <= tail_last && p <= here; ++p) out.push_back(p);
    return out;
}

std::vector<int64_t> walk(const int32_t* sel, int stride, int64_t here, int32_t tail_first, int32_t tail_last) {
    hyper::qwen4::AttendMaskWalk w;
    w.init(sel, stride, here, tail_first, tail_last);
    std::vector<int64_t> out;
    int64_t p = 0;
    while (w.next(p)) out.push_back(p);
    return out;
}

}  // namespace

int main() {
    using namespace hyper;

    std::printf("qwen4_selection_test\n");

    // --------------------------------------------------------------------------------------------- H2
    {
        constexpr int kStride = qwen4::kQsaTopBlocks;
        constexpr int kTop = 4;   // --qsa-top 4, a multiple of the compress ratio
        std::vector<int32_t> sel((size_t) (2 * kStride), -1);
        const std::vector<int32_t> row0 = {1, 5, 9, 13};
        const std::vector<int32_t> row1 = {2, 6, 10, 14};
        for (int i = 0; i < kTop; ++i) {
            sel[(size_t) i] = row0[(size_t) i];
            sel[(size_t) (kStride + i)] = row1[(size_t) i];
        }
        const int64_t here = 4 * 14 + 3;
        const std::vector<int64_t> want0 = expected((int32_t) here, {1, 5, 9, 13}, (int32_t) (here + 1), (int32_t) (here + 4));
        const std::vector<int64_t> want1 = expected((int32_t) here, {2, 6, 10, 14}, (int32_t) (here + 1), (int32_t) (here + 4));
        check(walk(sel.data(), kStride, here, (int32_t) (here + 1), (int32_t) (here + 4)) == want0,
              "H2: row 0 walks the ids the selector wrote");
        check(walk(sel.data() + kStride, kStride, here, (int32_t) (here + 1), (int32_t) (here + 4)) == want1,
              "H2: row 1 read at the written stride walks its own ids");
        // The defect: the override as the stride reads row 1 from inside row 0's padding (all -1), so the walk
        // sees a dense selection.
        const std::vector<int64_t> wrong =
            walk(sel.data() + kTop, kTop, here, (int32_t) (here + 1), (int32_t) (here + 4));
        check(wrong != want1, "H2: the override as the stride reads a different selection");

        // The attention layer moved to model/attend.cpp and the load checks to model/loader.cpp when
        // model/qwen4.cpp was split (2026-12-09).
        const std::string attend = read_source("model/attend.cpp");
        const std::string loader = read_source("model/loader.cpp");
        check(has(attend, "qwen4::kQsaTopBlocks, ctail") &&
                  !has(attend, "qopt_.qsa_top_blocks, ctail") &&
                  !has(attend, "qopt_.qsa_top_blocks, idx_tail_"),
              "H2: the mask is launched with the written width, never the override");
        check(has(loader, "qwen4::top_blocks_problem("), "H2: the load validates a --qsa-top override");

        check(qwen4::top_blocks_problem(512, 512, 4).empty(), "H2: the full 512 blocks are honour-able");
        check(qwen4::top_blocks_problem(508, 512, 4).empty(), "H2: a multiple of 4 below 512 is honour-able");
        check(!qwen4::top_blocks_problem(0, 512, 4).empty(),
              "H2: zero is not an override of its own; load_geometry() treats it as the default");
        check(!qwen4::top_blocks_problem(6, 512, 4).empty(), "H2: a top off the compress ratio is refused");
        check(!qwen4::top_blocks_problem(516, 512, 4).empty(), "H2: a top above the buffer is refused");
        check(qwen4::top_blocks_problem(6, 512, 4).find("--qsa-top") != std::string::npos,
              "H2: the refusal names the flag");
    }

    // --------------------------------------------------------------------------------------------- M4
    {
        constexpr int kStride = qwen4::kQsaTopBlocks;
        bool ok = true;
        for (int n = 0; n <= 3; ++n) {
            std::vector<int32_t> sel((size_t) (n * kStride), 12345);   // stale bytes
            std::vector<int32_t> tail((size_t) (n * 2), 777);
            qwen4::dense_selection(n, sel.data(), kStride, tail.data());
            for (int r = 0; r < n; ++r) {
                for (int i = 0; i < kStride; ++i)
                    if (sel[(size_t) (r * kStride + i)] != -1) ok = false;
                if (tail[(size_t) (r * 2)] != 0 || tail[(size_t) (r * 2 + 1)] != -1) ok = false;
            }
        }
        check(ok, "M4: n = 0..3 writes the dense selection (no blocks, tail 0..-1)");

        // idx_run() moved to model/attend.cpp when model/qwen4.cpp was split (2026-12-09).
        const std::string cpp = read_source("model/attend.cpp");
        check(has(cpp, "if (nblk <= 0) {") && has(cpp, "qwen4::dense_selection(n, idx_hsel_.data()"),
              "M4: the early return in idx_run writes the dense selection");
    }

    // --------------------------------------------------------------------------------------------- M6
    {
        check(qwen4::batch_mtp_problem(false).empty(), "M6: no refusal without --batch-mtp");
        check(qwen4::batch_mtp_problem(true).empty(),
              "M6: --batch-mtp is no longer refused; block 40 attends a batch");
        // load_geometry() moved to model/loader.cpp and block_attend() to model/mtp.cpp when
        // model/qwen4.cpp was split (2026-12-09).
        const std::string loader = read_source("model/loader.cpp");
        const std::string mtp = read_source("model/mtp.cpp");
        check(has(loader, "qwen4::batch_mtp_problem(opt_.batch_mtp)"),
              "M6: load_geometry() keeps one gate for a later batched guess hook");
        check(!has(loader, "throw std::runtime_error(qwen4::batch_mtp_problem(true))") &&
                  has(mtp, "void Qwen4::block_attend(int64_t pos, int n)"),
              "M6: block_attend runs block 40 for n rows instead of throwing");
        const std::string hpp = read_source("qwen4.hpp");
        check(!has(mtp, "Qwen4::block_rows") && !has(hpp, "void block_rows("),
              "M6: the unreachable block-guess row writer is deleted");
    }

    // --------------------------------------------------------------------------------------------- P1/P2
    {
        // idx_run() moved to model/attend.cpp, the env arm to model/loader.cpp, and the PLE read stays
        // in model/qwen4.cpp after the split (2026-12-09).
        const std::string attend = read_source("model/attend.cpp");
        const std::string loader = read_source("model/loader.cpp");
        const std::string cpp = read_source("model/qwen4.cpp");
        check(has(attend, "qwen4::qsa_select_device("), "P1: idx_run() calls the device selector");
        check(has(attend, "cudaMemcpy2DAsync(") && has(attend, "offsetof(qwen4::QsaSelection, block)"),
              "P1: the selection rows are packed on the card, not copied to the host");
        check(has(loader, "HYPER_QWEN4_QSA_SELECT") && has(attend, "idx_host_select_") &&
                  has(attend, "qwen4::qsa_select("),
              "P1: the host selector remains as the control arm (HYPER_QWEN4_QSA_SELECT=0)");
        check(has(cpp, "ple_.ahead("), "P2: the next PLE chunk is prefetched");
        check(has(cpp, "for (int t0 = 0; t0 < n; t0 += chunk)") || has(cpp, "rows.swap(next_rows)"),
              "P2: the PLE hash and gather run a chunk at a time");
    }

    // --------------------------------------------------------------------------------------------- host KV tier
    {
        // The host KV tier resolves every selected block on the host.  It used to force the CPU selector for
        // that reason: a card selection left idx_hsel_ empty and the tier's first row read was the null pointer
        // of the 2026-12-09 crash.  The card selector now runs and idx_run() copies its rows back before the
        // tier walks them, so the host tier keeps the fast arm.  The CPU selector is the control arm.
        check(qwen4::qsa_device_select(true, false, true, true),
              "host tier: the card selector still runs; its rows are copied back for the resolve");
        check(!qwen4::qsa_device_select(false, true, true, true),
              "host selector flag: the card selector is refused, the CPU arm runs");
        check(qwen4::qsa_device_select(false, false, true, true),
              "no host reason: the card selector still runs");
        check(!qwen4::qsa_device_select(false, false, false, true) &&
                  !qwen4::qsa_device_select(false, false, true, false),
              "no workspace or no slot buffer: the CPU selector runs");
        const std::string attend = read_source("model/attend.cpp");
        check(has(attend, "idx_run(B, pos, n, host_arm)"),
              "attn() hands the host tier's reason to idx_run");
        check(has(attend, "cudaMemcpyAsync(idx_hsel_.data(), idx_sel_") &&
                  has(attend, "cudaStreamSynchronize(cs(st_)), \"qwen4 indexer selection to the host\""),
              "idx_run copies the card's rows to the host and waits before the tier resolves them");
        check(has(attend, "if (host_selection) {"),
              "the copy-back is the host tier's own path, not every call");
    }

    if (g_fail) {
        std::printf("qwen4_selection_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_selection_test: %d checks, all passed\n", g_checks);
    return 0;
}
