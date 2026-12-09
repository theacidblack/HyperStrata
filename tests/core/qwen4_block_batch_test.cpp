// tests/core/qwen4_block_batch_test.cpp - block 40's batched attention is wired, and no guess is claimed until
// the engine can batch one.  Host only: no card, no model.
//
// The drafter's fixed-cost pass is the lever (Qwen4 decode is rows per pass x 11.9 t/s), so block 40 must attend
// n rows in one pass.  This test pins three facts that fail if the change is reverted:
//   1. --batch-mtp is no longer refused by the layout, and load_geometry() keeps a single gate for a later hook.
//   2. Qwen4::block_attend runs the four-stream read, the block's own QSA attention and the write-back for n
//      rows; the one-row draft_step() goes through the same call, not a second copy.
//   3. guesses_at_once() still comes from the engine's block-guess path only: the unit does not advertise a
//      batched guess before the engine's batch draft hook (draft_rows_of) can feed block 40's four-stream input.
// The card half (n = 1 and n = 3 at the same positions, row for row) is qwen4_block_batch_test.cu.
#include "model/qwen4_layout.hpp"

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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

// The body of one function, from its definition to the closing brace at column 0.  Enough to keep a check from
// passing on a string that lives in another function (the one-row draft_step() and block_attend() share names).
std::string body_of(const std::string& src, const char* signature) {
    const size_t at = src.find(signature);
    if (at == std::string::npos) return {};
    const size_t end = src.find("\n}", at);   // a nested close is indented, so column 0 is the function's
    return end == std::string::npos ? src.substr(at) : src.substr(at, end - at + 2);
}

}  // namespace

int main() {
    std::printf("qwen4_block_batch_test\n");

    // 1. The refusal is gone; the gate stays in one place.
    check(hyper::qwen4::batch_mtp_problem(false).empty(), "no refusal without --batch-mtp");
    check(hyper::qwen4::batch_mtp_problem(true).empty(),
          "--batch-mtp is accepted: block 40's attention takes n rows");
    // The model was split (2026-12-09): load_geometry() is in model/loader.cpp, block 40 in model/mtp.cpp.
    const std::string cpp = read_source("model/qwen4.cpp");
    const std::string loader = read_source("model/loader.cpp");
    const std::string mtp = read_source("model/mtp.cpp");
    const std::string hpp = read_source("qwen4.hpp");
    const std::string engine = read_source("runtime/engine.hpp");
    check(has(loader, "qwen4::batch_mtp_problem(opt_.batch_mtp)"),
          "load_geometry() keeps the one gate a later batched-guess hook fills in");
    check(has(loader, "--batch-mtp accepted; block 40 attends a batch"),
          "load says the flag is accepted and that the engine hook is what is still missing");

    // 2. block_attend() is the batched form, and draft_step() goes through it for one row.
    const std::string attend =
        body_of(mtp, "void Qwen4::block_attend(int64_t pos, int n)");
    check(!attend.empty(), "Qwen4::block_attend(int64_t pos, int n) is defined");
    check(has(attend, "hc_mix(mtp_x_, B.hc_attn_norm") && has(attend, "xn_, n, xq_)"),
          "block_attend reads the block's four-stream input for n rows");
    check(has(attend, "attn(B, pos, n)") && has(attend, "mtp_dense_ = true"),
          "block_attend runs block 40's own QSA attention over n rows");
    check(has(attend, "qwen4::hc_combine(mtp_x_, ao_, hc_b_attn_, hc, e, n, st_)"),
          "block_attend writes the attention branch back into all n rows");
    check(!has(attend, "batch_mtp_problem"),
          "block_attend does not throw the old batch refusal");
    check(has(mtp, "    block_attend(pos, 1);"),
          "draft_step() runs its one row through block_attend(pos, 1), one code path");
    check(has(hpp, "void block_attend(int64_t pos, int n) override;"),
          "qwen4.hpp still declares the interface override");

    // 3. No batched guess is claimed.  guesses_at_once() is the engine's block-guess path; this unit has none,
    // and advertising one before draft_rows_of() feeds the four-stream input would ask for guesses it cannot
    // batch.  When the engine hook lands, this block changes with the wiring and the test with it.
    check(has(engine, "bool guesses_at_once() const"),
          "guesses_at_once() is still the engine's own decision");
    check(!has(cpp, "guesses_at_once") && !has(mtp, "guesses_at_once") && !has(hpp, "guesses_at_once"),
          "Qwen4 does not advertise a batched guess before the engine hook can batch one");

    if (g_fail) {
        std::printf("qwen4_block_batch_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_block_batch_test: %d checks, all passed\n", g_checks);
    return 0;
}
