// tests/core/qwen4_attend_mask_walk_test.cpp - Qwen4's sparse-mask visibility walk against a brute-force scan.
//
// The mask kernel used to decide every position p = 0..here with a binary search of the selected block list
// (qwen4_attend_mask.cu:65-73 before the walk).  It now walks the selection.  This test is the gate: the walk
// must emit exactly the positions that scan emitted, in the same ascending order, for every selection.  It is
// host only: no card, no model.
//
// usage: qwen4_attend_mask_walk_test   (exit 0: every case identical)
#include "attention/qwen4_attend_mask.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using strata::poly::qwen4::AttendMaskWalk;
using strata::poly::qwen4::attend_mask_block_selected;

// The pre-walk rule, verbatim: scan every position 0..here, take it when the row is dense, when it is in the
// trailing block, or when its complete block (p >> 2) binary-searches into the selection.
std::vector<int64_t> brute(const int32_t* sel, int stride, int64_t here, int64_t tail_first,
                           int64_t tail_last) {
    int n_sel = 0;
    while (n_sel < stride && sel[n_sel] >= 0) ++n_sel;
    const bool dense = n_sel == 0;
    std::vector<int64_t> out;
    for (int64_t p = 0; p <= here; ++p) {
        const bool take = dense || (p >= tail_first && p <= tail_last) ||
                          attend_mask_block_selected(sel, n_sel, (int32_t) (p >> 2));
        if (take) out.push_back(p);
    }
    return out;
}

std::vector<int64_t> walked(const int32_t* sel, int stride, int64_t here, int64_t tail_first,
                            int64_t tail_last) {
    AttendMaskWalk w;
    w.init(sel, stride, here, tail_first, tail_last);
    std::vector<int64_t> out;
    int64_t p = -1;
    while (w.next(p)) out.push_back(p);
    return out;
}

int failures = 0;
int checks = 0;

void compare(const char* what, const std::vector<int32_t>& sel, int stride, int64_t here, int64_t tail_first,
             int64_t tail_last) {
    const std::vector<int64_t> ref = brute(sel.data(), stride, here, tail_first, tail_last);
    const std::vector<int64_t> got = walked(sel.data(), stride, here, tail_first, tail_last);
    ++checks;
    if (ref != got) {
        ++failures;
        std::printf("FAIL %s: here %lld tail [%lld,%lld] sel %zu, ref %zu positions, walk %zu\n", what,
                    (long long) here, (long long) tail_first, (long long) tail_last, sel.size(), ref.size(),
                    got.size());
        const size_t n = std::min(ref.size(), got.size());
        for (size_t i = 0; i < n; ++i) {
            if (ref[i] != got[i]) {
                std::printf("     first difference at %zu: ref %lld walk %lld\n", i, (long long) ref[i],
                            (long long) got[i]);
                break;
            }
        }
    }
    // Ascending and unique, so the online softmax sees the same order the old scan gave it.
    for (size_t i = 1; i < got.size(); ++i) {
        if (got[i] <= got[i - 1]) {
            ++failures;
            std::printf("FAIL %s: walk not strictly ascending at %zu\n", what, i);
            break;
        }
    }
}

std::vector<int32_t> selection(const std::vector<int32_t>& blocks, int stride) {
    std::vector<int32_t> sel((size_t) stride, -1);
    for (size_t i = 0; i < blocks.size() && i < (size_t) stride; ++i) sel[i] = blocks[i];
    return sel;
}

void edges() {
    const int stride = 512;
    // No selection at all, and a selection that a negative index cuts short.
    compare("empty", selection({}, stride), stride, 7, 8, 7);
    compare("empty dense", selection({}, stride), stride, 63, 0, -1);
    compare("terminated", selection({0, 1, -1, 5}, stride), stride, 31, 32, 31);
    // A single block, at the front, the middle and the last complete block before here.
    compare("block 0", selection({0}, stride), stride, 3, 4, 3);
    compare("block mid", selection({4}, stride), stride, 27, 28, 27);
    compare("block last", selection({6}, stride), stride, 27, 28, 27);
    // A block whose tokens cross here: only the causal part is visible.
    compare("block clamped", selection({3}, stride), stride, 13, 16, 15);
    // A tail with no complete block, a tail that ends on the boundary, a tail past here.
    compare("tail only", selection({}, stride), stride, 6, 4, 6);
    compare("tail past here", selection({}, stride), stride, 6, 4, 40);
    compare("tail empty", selection({2}, stride), stride, 11, 12, 11);
    // Selections the direct walk cannot reproduce; each falls back to the scan and must still match.
    compare("unsorted", selection({9, 2, 5}, stride), stride, 63, 64, 63);
    compare("duplicate", selection({4, 4, 4}, stride), stride, 31, 32, 31);
    compare("tail before blocks", selection({9}, stride), stride, 63, 8, 11);
    compare("tail overlaps", selection({9}, stride), stride, 63, 30, 44);
    compare("huge block", selection({1000000}, stride), stride, 63, 64, 63);
    compare("huge block and tail", selection({1000000}, stride), stride, 63, 64, 63);
    // Stride zero and a null selection must both read as dense, as the old n_sel loop did.
    {
        std::vector<int32_t> none(4, -1);
        compare("stride 0", none, 0, 5, 0, -1);
        compare("null", none, 512, 5, 0, -1);
        AttendMaskWalk w;
        w.init(nullptr, 512, 5, 0, -1);
        if (!w.dense || w.n_sel != 0) {
            ++failures;
            std::printf("FAIL null selection is not dense\n");
        }
    }
}

void random_cases() {
    std::mt19937 rng(20261204u);
    const int stride = 512;
    const int ns[] = {1, 3, 5, 64, 300};
    for (int n : ns) {
        for (int c = 0; c < 200; ++c) {
            const int64_t pos = (int64_t) (rng() % 200);
            // Two heads, each with its own selection, as the kernel gives every (row, head) its own mask.
            for (int head = 0; head < 2; ++head) {
                (void) head;
                for (int r = 0; r < n; ++r) {
                    const int64_t here = pos + r;
                    const int64_t complete = (here + 1) / 4;
                    const int want = (int) (rng() % 13);  // 0..12 complete blocks
                    std::vector<int32_t> blocks;
                    const int k = (int) std::min<int64_t>(complete, want);
                    for (int i = 0; i < k; ++i) {
                        int32_t b = (int32_t) (rng() % (uint32_t) std::max<int64_t>(complete, 1));
                        if (std::find(blocks.begin(), blocks.end(), b) == blocks.end()) blocks.push_back(b);
                    }
                    std::sort(blocks.begin(), blocks.end());
                    // Mostly the selector's tail; sometimes empty, past here, or before the blocks, which
                    // forces the fallback path.
                    const int64_t first = complete * 4;
                    int64_t tf = first, tl = here;
                    const uint32_t kind = rng() % 8;
                    if (kind == 0) {
                        tf = first;
                        tl = first - 1;  // no tail
                    } else if (kind == 1) {
                        tf = first;
                        tl = here + 5;  // tail past here
                    } else if (kind == 2) {
                        tf = (int64_t) (rng() % 8);
                        tl = tf + 3;  // tail that may precede or overlap the blocks
                    }
                    const std::vector<int32_t> sel = selection(blocks, stride);
                    compare("random", sel, stride, here, tf, tl);
                }
            }
        }
    }
}

}  // namespace

int main() {
    edges();
    random_cases();
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
