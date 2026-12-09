// tests/core/qwen4_prefill_rules_test.cpp - the two sizing rules a Qwen4 prefill call applies to its
// attention and indexer launches, and the wiring that puts them on the call.
//
// The law:
//   * the dense attention row chunk is the rows that fill the score buffer at this call's positions,
//     not the whole-context chunk the buffer was sized for, and never below one or above the cap;
//   * the QSA score launch scores the call's own complete blocks, not the rounded room() band the
//     recorded launch needs as its stride;
//   * load_layer() hands the PLE flag to the replay rule, and the dead GDN scratch is gone.
//
// Host only: no card, no model, no GPU.
#include "../lib/check.hpp"

#include "hyper_connections/qwen4_hc.hpp"
#include "model/qwen4_math.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace fs = std::filesystem;
using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_lacks;

namespace {

/// The engine source beside this test: tests/core/../../src/hyper, from the compiler's own __FILE__.
fs::path source_dir() {
    const fs::path here = __FILE__;
    return here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4";
}

std::string read_source(const char* name) {
    const std::string path = (source_dir() / name).string();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "FAIL cannot open %s\n", path.c_str());
        hyper::test::failures += 1;
        hyper::test::checks += 1;
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

int count_of(const std::string& text, const std::string& part) {
    int n = 0;
    for (std::string::size_type p = text.find(part); p != std::string::npos; p = text.find(part, p + 1)) ++n;
    return n;
}

}  // namespace

int main() {
    using hyper::qwen4::dense_row_chunk;
    using hyper::qwen4::qsa_score_blocks;

    // Qwen4's shape: 16 attention heads, 131072 context.  The score buffer holds 16 << 20 floats,
    // which is exactly 8 rows over the whole context.
    const long long kScores = (long long) (size_t(16) << 20);
    check_eq(dense_row_chunk(16, 131072, 0, 131072, kScores, 1024), 8,
             "a whole-context call takes 8 rows, the buffer's own count");
    check(dense_row_chunk(16, 131072, 0, 1024, kScores, 1024) > 8,
          "a 1k call fits more rows than a 131k call");
    check_eq(dense_row_chunk(16, 131072, 0, 1024, kScores, 64), 64,
             "the row chunk is capped at the cap");
    check_eq(dense_row_chunk(16, 131072, 0, 1, 1, 1024), 1,
             "a score budget too small to fill a row still takes 1, never 0");
    check_eq(dense_row_chunk(16, 131072, 0, 0, kScores, 8), 8,
             "a zero-row call takes the cap");
    check_eq(dense_row_chunk(16, 131072, 0, -5, kScores, 8), 8,
             "a negative-row call takes the cap");

    // The QSA score band: the call's own complete blocks, ceil((pos + n) / ratio), clamped to room.
    check_eq(qsa_score_blocks(0, 1, 4, 32768), 1, "one token at position 0 is one block");
    check_eq(qsa_score_blocks(0, 12270, 4, 32768), 3068, "a 12270-token call is 3068 blocks at ratio 4");
    check_eq(qsa_score_blocks(0, 12270, 4, 1000), 1000, "the block count is clamped to the room band");
    check_eq(qsa_score_blocks(-10, 1, 4, 32768), 1, "a negative position still scores one block");

    // The hyper-connection read's launch plan, a prompt chunk against a decode row.  A decode window fuses the
    // grouped norm and the epilogue with their Q8_1 images and its products are native GEMVs, one launch each:
    // five a read.  A prompt chunk's products are MMQ tiles that quantize their own image (runtime/engine.cpp,
    // lin_raw's mmq branch returns before the `if (!xq)` path), so the caller's image would be a dead write and
    // the prompt read stays seven.  That difference is the law: a change that claims to fuse the prompt norm
    // has to make the MMQ product read the image first.
    check_eq(hyper::qwen4::hc_read_launches(1), 5, "one row: the fused read is five launches");
    check_eq(hyper::qwen4::hc_read_launches(8), 5, "eight rows: the fused read is five launches");
    check_eq(hyper::qwen4::hc_read_launches(9), 7, "nine rows: the chain is seven launches");
    check_eq(hyper::qwen4::hc_read_launches(31), 7, "31 rows: the chain is seven launches");
    check_eq(hyper::qwen4::hc_read_launches(32), 7, "32 rows: the prompt chunk keeps the chain");
    check_eq(hyper::qwen4::hc_read_launches(1024), 7, "1024 rows: the prompt read is seven launches");
    check_eq(hyper::qwen4::hc_block_launches(1), 10, "one row: a block is ten launches");
    check_eq(hyper::qwen4::hc_block_launches(1024), 14, "1024 rows: a block is fourteen launches");
    check(hyper::qwen4::hc_read_launches(1024) > hyper::qwen4::hc_read_launches(1),
          "the prompt read is not the decode read: its products own the quantize");

    // The wiring the helpers alone cannot see: the PLE flag reaches the replay rule, the dead GDN
    // scratch is gone, and all three dense attention arms pass the per-call row chunk.
    // The model split (2026-12-09): the block forward is model/block.cpp, the attention arms are
    // model/attend.cpp and load_layer() is model/loader.cpp.
    const std::string block = read_source("model/block.cpp");
    const std::string attend = read_source("model/attend.cpp");
    const std::string loader = read_source("model/loader.cpp");
    check_has(block, "qwen4::hc_read_fused_q8(n)", "the read's fused arm asks the header's row rule");
    check_has(block, "qwen4::hc_read_fused_enabled()", "the fused read is behind HYPER_QWEN4_HC_FUSED");
    // The fused arm's guard is the header's own rule, not a row bound written beside the call.  Scope the
    // check to the two calls that take the fused read: the tail arms elsewhere in the file keep their own
    // row bound and are not this rule.
    {
        const std::string call = "if (qwen4::hc_read_fused_q8(n)";
        int calls = 0;
        bool all_clean = true;
        for (std::string::size_type p = block.find(call); p != std::string::npos; p = block.find(call, p + 1)) {
            ++calls;
            const std::string::size_type end = block.find('\n', p);
            const std::string line = block.substr(p, end == std::string::npos ? std::string::npos : end - p);
            if (line.find("kHcFastRows") != std::string::npos) all_clean = false;
        }
        check(calls >= 1 && all_clean, "the fused arm takes no hardcoded row bound");
    }
    // The blocker, pinned where it lives: a prompt product's MMQ branch quantizes its own activation and
    // returns before the caller's Q8_1 image is consulted, so that image is unread at 1024 rows.
    const std::string engine = read_source("runtime/engine.cpp");
    const std::string::size_type mmq_at = engine.find("if (mmq_ && n >= kStageRows");
    const std::string::size_type xq_at = engine.find("if (!xq)");
    check(mmq_at != std::string::npos && xq_at != std::string::npos && mmq_at < xq_at,
          "lin(): the MMQ branch precedes the caller's Q8_1 image, so a prompt chunk never reads it");
    check_has(loader, "layer_replays(B.gdn, il, qsa_mode_, ple_on_)",
              "load_layer hands the PLE flag to the replay rule");
    check_lacks(block, "gdn_scratch_", "the dead GDN scratch is deleted");
    check_eq(count_of(attend, "std::min(chunk_, qwen4::dense_row_chunk("), 3,
             "the three dense attention arms pass the per-call row chunk");

    return hyper::test::report("qwen4_prefill_rules_test");
}
