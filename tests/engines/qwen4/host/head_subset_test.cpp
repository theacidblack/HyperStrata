// tests/engines/qwen4/host/head_subset_test.cpp - the draft head's candidate row set (HYPER_QWEN4_HEAD_SUBSET).
//
// The drafter may score a bounded set of the conversation's own rows instead of the whole 248,320-row head.  The
// laws: the set carries the token the full head would choose when that token is in the set, an untouched row is
// -INFINITY and therefore can never be sampled over a finite candidate, a set below the minimum falls back to the
// full head, and the flag unset is the fast path (on); 0/off/no keep today's full head.  Host only: the candidate
// builder and the mask are pure functions;
// the device kernels mirror them and are read here as source so a revert is caught without a card.
#include "drafter/qwen4_mtp.hpp"

#include "../../../lib/check.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::string read_source(const char* name) {
    // tests/engines/qwen4/host -> dev, then the engine's own root.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    std::ifstream in((dev / "src" / "hyper" / "arch" / "qwen4" / name).string(), std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "head_subset_test: cannot open %s\n", name);
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using hyper::qwen4::head_subset_argmax;
    using hyper::qwen4::head_subset_build;
    using hyper::qwen4::head_subset_keep;
    using hyper::qwen4::head_subset_on;
    using hyper::qwen4::head_subset_ready;
    using hyper::qwen4::kHeadSubsetCap;
    using hyper::qwen4::kHeadSubsetMin;
    using hyper::test::check;
    using hyper::test::check_eq;

    // 1. The flag is on unless an explicit off word: unset, empty and "1" arm the subset; "0", "off" and "no"
    //    keep today's full head.
    check(head_subset_on(nullptr), "unset arms: the fast path is the default");
    check(head_subset_on(""), "empty arms: the fast path is the default");
    check(!head_subset_on("0"), "0 keeps the full head");
    check(!head_subset_on("off"), "off keeps the full head");
    check(!head_subset_on("no"), "no keeps the full head");
    check(head_subset_on("yes"), "a word that is not an off word arms the candidate set");
    check(head_subset_on("10"), "a value that is not an off word arms the candidate set");
    check(head_subset_on("1"), "1 arms the candidate set");

    // 2. The builder is newest first, drops duplicates and ids outside the matrix, and honours the cap.
    {
        const int32_t recent[] = {7, 3, 7, 9, -1, 10};
        int32_t got[8] = {};
        int n = head_subset_build(recent, 6, 7, 10, 8, got);
        check_eq(n, 3, "the builder keeps the fed token and the distinct in-range recent tokens");
        check_eq(got[0], 7, "the fed token is first");
        check_eq(got[1], 3, "then the newest recent token");
        check_eq(got[2], 9, "then the next");
        n = head_subset_build(recent, 6, 7, 10, 2, got);
        check_eq(n, 2, "the cap bounds the set");
        check_eq(got[1], 3, "the capped set keeps the newest rows");
    }

    // 3. The minimum: a set under it is not a candidate set, so the step takes the full head.
    check(!head_subset_ready(kHeadSubsetMin - 1), "a set below the minimum takes the full head");
    check(head_subset_ready(kHeadSubsetMin), "the minimum is enough to take the subset");
    check(head_subset_ready(kHeadSubsetCap), "the cap is enough");
    check(!head_subset_ready(kHeadSubsetCap + 1), "a set above the cap takes the full head");

    // 4. The token the full head would choose is the one the subset head chooses, when it is a candidate.  A row
    //    outside the set, even the largest in the full distribution, is -INFINITY and cannot win.
    {
        constexpr int kOut = 64;
        std::vector<float> full(kOut, -50.0f);
        full[17] = 10.0f;    // the full head's argmax, and a candidate
        full[40] = 100.0f;   // the largest untouched row: it must never be sampled
        const int32_t recent[] = {17};
        int32_t rows[kHeadSubsetCap] = {};
        const int n = head_subset_build(recent, 1, 3, kOut, kHeadSubsetCap, rows);
        check_eq(n, 2, "the set holds the fed token and the recent one");
        std::vector<float> marked(kOut, 0.0f);
        head_subset_keep(full.data(), marked.data(), kOut, rows, n);
        check_eq(head_subset_argmax(marked.data(), kOut), 17, "the subset head finds the full head's argmax");
        check(std::isinf(marked[40]) && marked[40] < 0.0f, "an untouched row is -INFINITY");
        check(marked[17] == full[17], "a candidate row keeps the full head's score");
        // Every row outside the set is -INFINITY, so no sample can land there whatever its full score.
        for (int i = 0; i < kOut; ++i) {
            bool in = false;
            for (int c = 0; c < n; ++c) in = in || rows[c] == i;
            if (!in) check(std::isinf(marked[i]) && marked[i] < 0.0f, "every untouched row is marked -INFINITY");
        }
    }

    // 5. The flag unset is the fast path: the engine source keeps the full-head arm for an explicit off and only
    //    reaches the subset behind the flag and the minimum.  Both files are read so a revert fails here without a
    //    card.
    {
        const std::string mtp = read_source("model/mtp.cpp");
        check(!mtp.empty(), "the draft step source is readable");
        hyper::test::check_has(mtp, "head_subset_enabled()", "the draft step asks the flag");
        hyper::test::check_has(mtp, "head_subset_ready(n_cand)", "the draft step checks the minimum");
        hyper::test::check_has(mtp, "mtp_head_mask(", "the untouched rows are masked before scoring");
        hyper::test::check_has(mtp, "mtp_head_subset(", "the candidate rows are scored by the subset kernel");
        hyper::test::check_has(mtp, "if (!subset) lin(head, xn_, logits_, 1);",
                               "an unarmed or too-small step takes the full head");
        const std::string cu = read_source("drafter/qwen4_mtp.cu");
        check(!cu.empty(), "the drafter source is readable");
        hyper::test::check_has(cu, "head_subset_kernel", "the row-indexed head kernel is shipped");
        hyper::test::check_has(cu, "-INFINITY", "the mask writes -INFINITY");
    }

    return hyper::test::report("head_subset_test");
}
