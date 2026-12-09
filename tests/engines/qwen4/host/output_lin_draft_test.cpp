// tests/engines/qwen4/host/output_lin_draft_test.cpp - the output head's draft/sample seam.
//
// Qwen4::output_lin() cannot tell a drafter's proposal row from the trunk's final sample, so the three draft
// output sites and the trunk's step() used to reach the one full head.  The seam Qwen4::output_head(..., draft)
// now carries that distinction: a draft row may score the bounded candidate set (HYPER_QWEN4_HEAD_SUBSET), a
// final sample always takes the full head, and the flag unset is the old call to the bit.  Host only: the law is
// the seam's shape and its call sites, read as source, so a revert fails without a card.
#include "drafter/qwen4_mtp.hpp"

#include "../../../lib/check.hpp"

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

std::string read_source(const char* name) {
    // tests/engines/qwen4/host -> dev, then the engine's own root.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    std::ifstream in((dev / "src" / "hyper" / "arch" / "qwen4" / name).string(), std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "output_lin_draft_test: cannot open %s\n", name);
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

int count_of(const std::string& hay, const std::string& needle) {
    int n = 0;
    for (size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + needle.size())) ++n;
    return n;
}

}  // namespace

int main() {
    using hyper::test::check;
    using hyper::test::check_eq;
    using hyper::test::check_has;

    // 1. The seam exists in the unit's header: a draft entry and a static final/draft selector.
    {
        const std::string hpp = read_source("qwen4.hpp");
        check(!hpp.empty(), "the unit header is readable");
        check_has(hpp, "void output_lin_draft(", "the header declares the draft head");
        check_has(hpp, "static void output_head(", "the header declares the one entry the engine calls");
        check_has(hpp, "bool draft", "the entry names the draft/final distinction");
    }

    // 2. The draft head is gated on the subset arm and falls back to the full head on every refusal.  The flag
    //    unset path is the old output_lin() call, so an unarmed run is byte for byte today's.
    {
        const std::string block = read_source("model/block.cpp");
        check(!block.empty(), "the block source is readable");
        check_has(block, "void Qwen4::output_lin_draft(", "the draft head is defined");
        check_has(block, "!qwen4::head_subset_enabled()", "the draft head asks the subset arm");
        check_has(block, "qwen4::head_subset_ready(n_cand)", "a set below the minimum takes the full head");
        check_has(block, "mtp_head_mask(", "the untouched rows are masked");
        check_has(block, "mtp_head_subset(", "the candidate rows are scored by the subset kernel");
        check(block.find("output_lin(w, x, y, n);") != std::string::npos,
              "an unarmed or too-small step calls the full head");
        check_has(block, "void Qwen4::output_head(", "the engine entry is defined");
        check_has(block, "q.output_lin_draft(w, x, y, n);", "a draft head routes to the draft entry");
        check_has(block, "q.output_lin(w, x, y, n);", "a final sample routes to the full head");
    }

    // 3. The three drafter output sites say the rows are drafts; each is the only change on its line.
    {
        const std::string dec = read_source("runtime/engine/decode.cpp");
        check(!dec.empty(), "the decode source is readable");
        check_has(dec, "Qwen4::output_head(*this, head, step_h_, wlogits_, n, true);",
                  "draft_rows_of scores its rows as drafts");
        check_has(dec, "Qwen4::output_head(*this, head, own, logits_, 1, true);",
                  "draft_step scores its row as a draft");
        check_has(dec, "Qwen4::output_head(*this, head, xn_, wlogits_, n - 1, true);",
                  "guess_block scores its rows as drafts");
        check_eq(count_of(dec, "output_head(*this, head,"), 3, "all three drafter sites use the seam");
    }

    // 4. The trunk's step() is a final sample: every row it scores may become a written token (the guess row's
    //    logits sample the token after an accepted guess), so it must stay on the full head even when armed.
    {
        const std::string graphs = read_source("runtime/engine/graphs.cpp");
        check(!graphs.empty(), "the graphs source is readable");
        check_has(graphs, "Qwen4::output_head(*this, output_, xn_, wlogits_, R, false);",
                  "step() passes false and keeps the final sample on the full head");
    }

    // 5. The flag's own law, held by the drafter header: unset and "1" arm it, an off word does not.
    check(hyper::qwen4::head_subset_on(nullptr), "unset arms the bounded draft head");
    check(hyper::qwen4::head_subset_on("1"), "1 arms the draft head");
    check(!hyper::qwen4::head_subset_on("0"), "0 keeps the full head");
    check(!hyper::qwen4::head_subset_on("off"), "off keeps the full head");

    return hyper::test::report("output_lin_draft_test");
}
