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

#include "model/qwen4_math.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace fs = std::filesystem;
using strata::test::check;
using strata::test::check_eq;
using strata::test::check_has;
using strata::test::check_lacks;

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
        strata::test::failures += 1;
        strata::test::checks += 1;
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
    using strata::poly::qwen4::dense_row_chunk;
    using strata::poly::qwen4::qsa_score_blocks;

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

    // The wiring the helpers alone cannot see: the PLE flag reaches the replay rule, the dead GDN
    // scratch is gone, and all three dense attention arms pass the per-call row chunk.
    const std::string qwen4 = read_source("model/qwen4.cpp");
    check_has(qwen4, "layer_replays(B.gdn, il, qsa_mode_, ple_on_)",
              "load_layer hands the PLE flag to the replay rule");
    check_lacks(qwen4, "gdn_scratch_", "the dead GDN scratch is deleted");
    check_eq(count_of(qwen4, "std::min(chunk_, qwen4::dense_row_chunk("), 3,
             "the three dense attention arms pass the per-call row chunk");

    return strata::test::report("qwen4_prefill_rules_test");
}
