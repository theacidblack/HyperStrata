// tests/engines/qwen4/host/mmvq_slots_wide_stride_test.cpp - the wide slots kernel walks every block of a row.
//
// HYPER_SLOTS_WARP=1 takes native_mmvq_slots_warp_kernel and its planned and planned-down twins.  Each warp
// (or half warp, G = 2) owns its own output rows, so it must walk EVERY block of the row itself.  The stride
// used to be F::BPI, which is the whole 128-thread block's coverage (WARPS * WARP / F::T); a warp only holds
// WARP / F::T blocks, so blocks past its first pass were skipped.  On the owner rig that read as word salad:
// IQ4_XS gate/up is 8 blocks a row with T = 8 and BPI = 16, so blocks 4..7 were never read.  The same stride
// also reaches launch_rows_down's block kernel, which is not a warp kernel at all (a row is split across
// WARPS warps through `partial`), so its wide arm launched the wrong grid; that arm is gone.
//
// Host only: native_mmvq.cu is read as text, plus the coverage arithmetic.  No card, no driver.  Fails when a
// warp kernel goes back to F::BPI, when its group is armed for a format whose block does not fit the group's
// lanes, when launch_rows_down is handed a warp-kernel grid again, or when the wide path becomes the default.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string s = ss.str();
    out.clear();
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') continue;
        out.push_back(s[i]);
    }
    return true;
}

bool has(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

// From a definition marker to the end marker; empty when either is missing.
std::string span(const std::string& text, const std::string& start, const std::string& end) {
    const size_t a = text.find(start);
    if (a == std::string::npos) return {};
    const size_t b = text.find(end, a + start.size());
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

// Blocks of a row a set of `lanes` lanes touches for one stride: lane l starts at l / T and steps by `stride`.
int blocks_touched(int stride, int lanes, int T, int bpr) {
    if (stride < 1) return 0;
    bool hit[512] = {};
    for (int l = 0; l < lanes; ++l) {
        for (int kbx = l / T; kbx < bpr && kbx < 512; kbx += stride) hit[kbx] = true;
    }
    int n = 0;
    for (int i = 0; i < bpr && i < 512; ++i) n += hit[i] ? 1 : 0;
    return n;
}

// ---- the association law the wide twin must keep ------------------------------------------------
//
// A floating sum is an association tree, so "the same bits" means "the same tree": the same terms, per
// lane in the same order, combined by the same reduction.  These helpers build that tree as text, so two
// kernels whose trees differ in one step compare unequal.  The two kernels are:
//
//   block (narrow): `warps` warps a row; lane l of warp w starts at block (32w + l) / T and steps by F::BPI;
//                   the row is  sum over w of partial[w]  (in warp order), then warp_sum over 32 lanes.
//   warp (wide):    one warp a row (G = 1) or half a warp a row (G = 2); lane l starts at (l % L) / T and
//                   steps by L / T = BPIW; then the same 32-lane warp tree (G = 1), or the shared 16-lane
//                   half of it (G = 2).
//
// With L / T = BPIW = (32 / T) / G, warp w's lane l in the narrow kernel owns block (32w + l) / T =
// l / T + w * BPIW, which is exactly the wide lane's w-th block.  The narrow tree's first step
// (offset 32 / 2 = 16, i.e. lane l + lane l + 16) adds block l/T and block l/T + 1: for T = 16 that is
// 2 * BPIW... it is BPIW, and 16 / T = BPIW for T = 16, so the half-warp tree is the 32-lane tree's own
// first step.  That is why the wide twin is bitwise equal with no tolerance, and why a stride that skips
// blocks is not.
std::string leaf(int kbx, int t) { return "b" + std::to_string(kbx) + "t" + std::to_string(t); }

std::string add(const std::string& a, const std::string& b) { return "(" + a + "+" + b + ")"; }

// A lane's blocks in the order it accumulates them.  Its term set inside a block is its kqs rank in the
// block, `lane % T`, which is the same function of the lane index in both kernels.
std::string lane_blocks(int start, int stride, int bpr, int T, int lane) {
    std::string e;
    for (int kbx = start; stride > 0 && kbx < bpr && kbx < 4096; kbx += stride) {
        const std::string l = leaf(kbx, lane % T);
        e = e.empty() ? l : add(e, l);
    }
    return e.empty() ? std::string("0") : e;
}

// warp_sum over a contiguous window of `lanes` lanes: offsets lanes/2 .. 1, all lanes in place.
std::string lane_tree(std::vector<std::string> v, int lanes) {
    for (int off = lanes / 2; off > 0; off >>= 1) {
        std::vector<std::string> next = v;
        for (int l = 0; l < lanes; ++l) {
            const int p = l ^ off;
            next[l] = p < lanes ? add(v[l], v[p]) : v[l];
        }
        v.swap(next);
    }
    return v[0];
}

// The block kernel's row value: warps warps, each lane starting at tid / T, stepping by BPI, the per-lane
// partials added warp by warp, then the 32-lane tree.
std::string narrow_row(int T, int BPI, int bpr, int warps) {
    std::vector<std::string> lane(32);
    for (int l = 0; l < 32; ++l) {
        std::string e;
        for (int w = 0; w < warps; ++w) {
            const std::string part = lane_blocks((32 * w + l) / T, BPI, bpr, T, l);
            e = e.empty() ? part : add(e, part);
        }
        lane[l] = e.empty() ? std::string("0") : e;
    }
    return lane_tree(lane, 32);
}

// The warp kernel's row value for one group: L lanes, local lane l, its own coverage.
std::string wide_row(int T, int BPIW, int bpr, int G) {
    const int L = 32 / G;
    std::vector<std::string> lane(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) lane[l] = lane_blocks(l / T, BPIW, bpr, T, l);
    return lane_tree(lane, L);
}

// Distinct blocks a tree names.
int blocks_named(const std::string& tree, int bpr) {
    bool seen[4096] = {};
    for (size_t i = 0; i + 1 < tree.size(); ++i) {
        if (tree[i] != 'b') continue;
        int v = 0;
        size_t j = i + 1;
        for (; j < tree.size() && tree[j] >= '0' && tree[j] <= '9'; ++j) v = v * 10 + (tree[j] - '0');
        if (v < bpr && v < 4096) seen[v] = true;
    }
    int n = 0;
    for (int i = 0; i < bpr; ++i) n += seen[i] ? 1 : 0;
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("mmvq_slots_wide_stride_test\n");
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    std::filesystem::path cu = dev / "src/hyper/arch/qwen4/kernels/native/native_mmvq.cu";
    if (argc > 1) cu = argv[1];   // a scratch copy, so the revert is provable outside the tree

    std::string src;
    check(read_file(cu, src), "kernels/native/native_mmvq.cu is readable");
    if (src.empty()) {
        std::printf("mmvq_slots_wide_stride_test: %d checks, %d FAIL\n", g_checks, g_fail);
        return 1;
    }

    // 1. Each warp kernel steps by its own group's coverage, never by the block's F::BPI.
    struct Kernel {
        const char* start;
        const char* end;
        const char* name;
    };
    const Kernel warp_kernels[] = {
        {"void native_mmvq_slots_warp_kernel(", "template<typename F, typename S>\nvoid launch_slots(",
         "slots warp kernel"},
        {"void native_mmvq_slots_planned_warp_kernel(", "template<typename F>\nvoid launch_slots_planned(",
         "planned warp kernel"},
        {"void native_mmvq_slots_planned_down_warp_kernel(", "template<typename F>\nvoid launch_slots_planned_down(",
         "planned-down warp kernel"},
    };
    for (const Kernel& k : warp_kernels) {
        const std::string body = span(src, k.start, k.end);
        check(!body.empty(), std::string(k.name) + " is present");
        if (body.empty()) continue;
        check(has(body, "constexpr int BPIW = L / F::T;"),
              std::string(k.name) + " strides by its own group's coverage (BPIW = L / F::T)");
        check(has(body, "kbx += BPIW"), std::string(k.name) + " advances kbx by BPIW");
        check(!has(body, "kbx += F::BPI"),
              std::string(k.name) + " never advances kbx by the whole block's F::BPI");
        check(has(body, "static_assert(BPIW >= 1"),
              std::string(k.name) + " refuses at compile time a group too small to host one block");
    }

    // 2. The G = 2 arm (16 lanes a group) is taken only when a block's T terms fit 16 lanes.
    struct Launch {
        const char* start;
        const char* end;
        const char* name;
    };
    const Launch launches[] = {
        {"void launch_slots(", "// C-2b consumer", "launch_slots"},
        {"void launch_slots_planned(", "// T2-2 planned down", "launch_slots_planned"},
        {"void launch_slots_planned_down(", "// F2 rows-down", "launch_slots_planned_down"},
    };
    for (const Launch& l : launches) {
        const std::string body = span(src, l.start, l.end);
        check(!body.empty(), std::string(l.name) + " is present");
        if (body.empty()) continue;
        check(has(body, "if constexpr (2 * F::T <= WARP)"),
              std::string(l.name) + " arms G = 2 only at compile time, while 2 * F::T <= WARP");
        check(has(body, "if (work <= WARP)"),
              std::string(l.name) + " gives a row two groups only inside that arm");
    }

    // 3. launch_rows_down's kernel is a block kernel: no warp-kernel grid may be handed to it.
    check(!has(src, "native_mmvq_rows_down_kernel<F, ROWS, 2><<<blocks"),
          "launch_rows_down does not pass a warp-kernel `blocks` grid to the block kernel");
    check(has(src, "case 2: native_mmvq_rows_down_kernel<F, ROWS, 2><<<grid"),
          "launch_rows_down keeps the block kernel's grid arm, W matching the warps it launches");

    // 4. The wide path stays opt-in: the default-off form is the only armed form.
    check(has(src, "v[0] == '1' && v[1] == '\\0'"),
          "HYPER_SLOTS_WARP is armed only by the exact value 1");

    // 5. The arithmetic the fix rests on.  A warp's lanes are contiguous block starts; the old stride skipped.
    const int widths[] = {2, 4, 8, 16, 32};
    for (int T : widths) {
        const int lanes = 32;                 // G = 1: a full warp owns its rows
        const int bpr = 128 / T;              // the widest row a block's coverage can reach under work <= 4 * WARP
        char what[160];
        std::snprintf(what, sizeof(what), "G = 1, T = %d: BPIW = %d covers all %d blocks", T, lanes / T, bpr);
        check(blocks_touched(lanes / T, lanes, T, bpr) == bpr, what);
        std::snprintf(what, sizeof(what), "G = 1, T = %d: the old F::BPI stride (%d) covers only %d of %d",
                      T, 128 / T, 128 / T ? blocks_touched(128 / T, lanes, T, bpr) : 0, bpr);
        check(blocks_touched(128 / T, lanes, T, bpr) == bpr / 4, what);
        if (2 * T <= 32) {
            const int lanes2 = 16;            // G = 2: half a warp owns its rows
            const int bpr2 = 32 / T;          // work <= WARP with G = 2
            std::snprintf(what, sizeof(what), "G = 2, T = %d: BPIW = %d covers all %d blocks", T, lanes2 / T, bpr2);
            check(blocks_touched(lanes2 / T, lanes2, T, bpr2) == bpr2, what);
            std::snprintf(what, sizeof(what), "G = 2, T = %d: the old F::BPI stride covers only half the row", T);
            check(blocks_touched(128 / T, lanes2, T, bpr2) == bpr2 / 2, what);
        }
    }

    // 6. The association law: the wide twin's sum is the block kernel's sum, tree for tree (bitwise equal,
    //    no tolerance).  The two card shapes first, then every T the arms can take.  A stride that skips a
    //    block, or a warp_count that does not match the wide kernel's passes, changes the tree and fails.
    struct Shape {
        const char* name;
        int DIV, T, BPI, bpr, n_out;
    };
    const Shape card[] = {
        {"IQ4_XS gate/up (2048->1024)", 256, 8, 16, 2048 / 256, 1024},
        {"Q5_K down (512->2048)", 256, 16, 8, 512 / 256, 2048},
        {"Q4_K gate/up (2048->1024)", 256, 16, 8, 2048 / 256, 1024},
    };
    for (const Shape& sh : card) {
        const int work = sh.bpr * sh.T;
        const bool wide = work <= 4 * 32 && sh.DIV > 0;
        check(wide, std::string(sh.name) + " takes the wide arm (work <= 4 * WARP)");
        const int G = (2 * sh.T <= 32 && work <= 32) ? 2 : 1;
        const int BPIW = (32 / G) / sh.T;
        // The launcher's own warp count for the block kernel: need = ceil(bpr * T / WARP), capped at WARPS.
        const int need = (sh.bpr * sh.T + 31) / 32;
        const int warps = need < 1 ? 1 : (need < 4 ? need : 4);
        const std::string n = narrow_row(sh.T, sh.BPI, sh.bpr, warps);
        const std::string w = wide_row(sh.T, BPIW, sh.bpr, G);
        char what[200];
        std::snprintf(what, sizeof(what), "%s: G = %d, BPIW = %d, narrow warps = %d: the wide tree is the narrow tree",
                      sh.name, G, BPIW, warps);
        check(n == w, what);
        std::snprintf(what, sizeof(what), "%s: every block of the row is in the sum (%d of %d)",
                      sh.name, blocks_named(w, sh.bpr), sh.bpr);
        check(blocks_named(w, sh.bpr) == sh.bpr, what);
        // The control: the pre-fix stride (the whole block's coverage) drops blocks and breaks the tree.
        if (BPIW < sh.BPI) {
            const std::string old = wide_row(sh.T, sh.BPI, sh.bpr, G);
            std::snprintf(what, sizeof(what), "%s: the pre-fix F::BPI stride changes the tree (revert fails here)",
                          sh.name);
            check(old != n, what);
            std::snprintf(what, sizeof(what), "%s: the pre-fix stride reads only %d of %d blocks",
                          sh.name, blocks_named(old, sh.bpr), sh.bpr);
            check(blocks_named(old, sh.bpr) < sh.bpr, what);
        }
    }
    // Every T a traits struct can carry, at the widest row each arm admits (G = 1: work up to 4 * WARP;
    // G = 2: work up to WARP, the half-warp arm).
    for (int T : {2, 4, 8, 16, 32}) {
        for (int G : {1, 2}) {
            if (G == 2 && 2 * T > 32) continue;  // the compile-time gate
            const int bpr = (G == 2 ? 32 : 128) / T;
            if (bpr < 1) continue;
            const int L = 32 / G;
            const int BPIW = L / T;
            if (BPIW < 1) continue;
            const int need = (bpr * T + 31) / 32;
            const int warps = need < 1 ? 1 : (need < 4 ? need : 4);
            const std::string n = narrow_row(T, 128 / T, bpr, warps);
            const std::string w = wide_row(T, BPIW, bpr, G);
            char what[200];
            std::snprintf(what, sizeof(what), "T = %d, G = %d: BPIW = %d, %d blocks: same tree as %d narrow warps",
                          T, G, BPIW, bpr, warps);
            check(n == w, what);
        }
    }

    if (g_fail == 0) {
        std::printf("mmvq_slots_wide_stride_test: %d checks\n", g_checks);
        return 0;
    }
    std::printf("mmvq_slots_wide_stride_test: %d checks, %d FAIL\n", g_checks, g_fail);
    return 1;
}
