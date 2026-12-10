// dev/tests/engines/qwen4/host/gdn_wide64_test.cpp - the wide64 GDN tile plan, its arm and lane fallback, and
// the two model traits the port must keep (AGENTS.md section 2, traits 1 and 2).
//
// What this pins.  gdn/qwen4_gdn_wide64.{hpp,cu} is the chunked tensor-core scan retiled to 64 value columns a
// block over Qwen4's 32V/16QK head-128 geometry.  Host only, no card:
//
//   * the index map: (value head, lane, column) to block/slice/key head, and its inverse, checked at every
//     boundary (heads 0/15/16/31, columns 0/63/64/127, lanes 0/31/32/255) and exhaustively over all 4096
//     (head, column) pairs, so a wrong tile is a failing test here rather than a wrong answer in the engine;
//   * the shared-memory image of the 16x64 tile, recomputed from member sizes, against the listed lanes'
//     opt-in floor, and the 64-block grid against the 46-SM rig;
//   * the arm HYPER_QWEN4_GDN_WIDE64 and its OFF default, the resolver lane gate, and the refusal order in
//     gdn_wide64_step (every refusal returns false before the first launch mutates anything, so the caller
//     falls back to today's qwen4_gdn.cu path);
//   * trait 1 read out of the source: the epilogue calls sigmoid on z (loaded as zg) exactly once in product
//     position, and neither file contains the z-times-sigmoid product form or a silu call;
//   * trait 2 read out of the source: ssm_a is multiplied in exactly one place (the log-gates line, pinned
//     verbatim), never negated, and never passed to expf - it arrives already -exp(A_log).
//
//   g++ -std=c++20 -I src/hyper/arch/qwen4 tests/engines/qwen4/host/gdn_wide64_test.cpp -o gdn_wide64_test
//   ./gdn_wide64_test
//
// CMake target: qwen4_gdn_wide64_test (hyper_add_suite_test in dev/CMakeLists.txt, include dir
// src/hyper/arch/qwen4).  Not registered yet; the orchestrator owns that line.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gdn/qwen4_gdn_wide64.hpp"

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

std::string read_source(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

int count_of(const std::string& text, const std::string& needle) {
    int        n = 0;
    std::size_t at = 0;
    while ((at = text.find(needle, at)) != std::string::npos) {
        ++n;
        at += needle.size();
    }
    return n;
}

bool contains(const std::string& text, const std::string& needle) { return text.find(needle) != std::string::npos; }

}  // namespace

int main() {
    using namespace hyper::qwen4;

    // ---- the pinned geometry -------------------------------------------------------------------------------
    check(kGdnWide64Dim == 128, "head width is 128");
    check(kGdnWide64VHeads == 32, "32 value heads");
    check(kGdnWide64KHeads == 16, "16 key heads");
    check(kGdnWide64TileV == 64, "the tile is 64 value columns wide");
    check(kGdnWide64Chunk == 16, "the scan step is 16 tokens");
    check(kGdnWide64Slices == 2, "two slices a head");
    check(kGdnWide64Blocks == 64, "64 blocks a call: 32 heads x 2 slices");
    check(kGdnWide64Blocks > 46, "64 blocks fill the 46-SM owner rig in the first wave (whole-head's 32 would not)");

    // ---- the index map at the boundaries -------------------------------------------------------------------
    const auto a = gdn_wide64_index(0, 0, 0);
    check(a.block == 0 && a.slice == 0 && a.col0 == 0 && a.key_head == 0 && a.tile_column == 0 && a.warp == 0 &&
              a.warp_lane == 0,
          "head 0, lane 0, column 0 is block 0, tile column 0");
    const auto b = gdn_wide64_index(0, 31, 63);
    check(b.block == 0 && b.slice == 0 && b.tile_column == 63 && b.warp == 0 && b.warp_lane == 31,
          "column 63 stays in slice 0 at tile column 63");
    const auto c = gdn_wide64_index(0, 32, 64);
    check(c.block == 1 && c.slice == 1 && c.col0 == 64 && c.tile_column == 0 && c.warp == 1 && c.warp_lane == 0,
          "column 64 opens slice 1 (block 1, tile column 0); lane 32 is warp 1");
    const auto d = gdn_wide64_index(15, 255, 127);
    check(d.block == 31 && d.slice == 1 && d.col0 == 64 && d.key_head == 15 && d.tile_column == 63 && d.warp == 7 &&
              d.warp_lane == 31,
          "head 15, lane 255, column 127 is the last element of block 31, key head 15");
    const auto e = gdn_wide64_index(16, 0, 64);
    check(e.block == 33 && e.key_head == 0 && e.tile_column == 0, "head 16 wraps to key head 0 (16 % 16) at block 33");
    const auto f = gdn_wide64_index(31, 255, 127);
    check(f.block == 63 && f.slice == 1 && f.col0 == 64 && f.key_head == 15 && f.tile_column == 63,
          "head 31, column 127 is block 63, tile column 63, key head 15: the far corner of the grid");

    check(gdn_wide64_index(32, 0, 0).block == -1, "value head 32 is refused, not wrapped");
    check(gdn_wide64_index(0, 256, 0).block == -1, "lane 256 is refused (the block is 256 threads)");
    check(gdn_wide64_index(0, 0, 128).block == -1, "column 128 is refused (the head is 128 wide)");
    check(gdn_wide64_index(-1, 0, 0).block == -1 && gdn_wide64_index(0, -1, 0).block == -1 &&
              gdn_wide64_index(0, 0, -1).block == -1,
          "negative head, lane or column is refused");

    const auto p0 = gdn_wide64_plan(0);
    check(p0.head == 0 && p0.slice == 0 && p0.col0 == 0 && p0.key_head == 0, "plan(0) is head 0, slice 0");
    const auto p63 = gdn_wide64_plan(63);
    check(p63.head == 31 && p63.slice == 1 && p63.col0 == 64 && p63.key_head == 15,
          "plan(63) is head 31, slice 1, key head 15");
    check(gdn_wide64_plan(64).head == -1 && gdn_wide64_plan(-1).head == -1, "plan refuses block 64 and block -1");

    // Exhaustive: every (head, column) lands in exactly one (block, tile column), and plan inverts index.
    bool        seen[64][64] = {};
    bool        exhaustive_ok = true;
    std::string exhaustive_why;
    for (int h = 0; h < kGdnWide64VHeads && exhaustive_ok; ++h) {
        for (int col = 0; col < kGdnWide64Dim; ++col) {
            const auto idx = gdn_wide64_index(h, 0, col);
            const auto plan = gdn_wide64_plan(idx.block);
            if (idx.block < 0 || idx.key_head != h % kGdnWide64KHeads || idx.tile_column != col % kGdnWide64TileV ||
                plan.head != h || plan.slice != idx.slice || plan.col0 != idx.col0 || plan.key_head != idx.key_head) {
                exhaustive_ok = false;
                exhaustive_why = "index/plan disagree";
                break;
            }
            if (seen[idx.block][idx.tile_column]) {
                exhaustive_ok = false;
                exhaustive_why = "two columns claim one tile slot";
                break;
            }
            seen[idx.block][idx.tile_column] = true;
        }
    }
    check(exhaustive_ok, std::string("all 32x128 (head, column) pairs map once and invert: ") + exhaustive_why);
    bool all_covered = true;
    for (const auto& row : seen)
        for (const bool hit : row) all_covered = all_covered && hit;
    check(all_covered, "the 64 blocks cover all 4096 (head, column) pairs exactly");

    int r0 = -1, c0 = -1;
    gdn_wide64_state_tile(0, 0, r0, c0);
    check(r0 == 0 && c0 == 0, "warp 0, tile 0 is state rows 0, columns 0");
    gdn_wide64_state_tile(1, 0, r0, c0);
    check(r0 == 0 && c0 == 8, "warp 1, tile 0 is state rows 0, columns 8");
    gdn_wide64_state_tile(7, 7, r0, c0);
    check(r0 == 112 && c0 == 56, "warp 7, tile 7 is the last state tile: rows 112, columns 56");

    // ---- the shape, the arm, the lane gate -----------------------------------------------------------------
    check(gdn_wide64_shape_ok(128, 32, 16, 16), "shape: 128 / 32V / 16QK at 16 rows runs");
    check(gdn_wide64_shape_ok(128, 32, 16, 1024), "shape: a long prompt call runs");
    check(!gdn_wide64_shape_ok(128, 32, 16, 15), "shape: fewer than one chunk (16 rows) keeps today's fused path");
    check(!gdn_wide64_shape_ok(64, 32, 16, 64), "shape: head width other than 128 is refused");
    check(!gdn_wide64_shape_ok(128, 16, 16, 64), "shape: 16 value heads is refused (this port is Qwen4's 32V)");
    check(!gdn_wide64_shape_ok(128, 32, 32, 64), "shape: 32 key heads is refused (Qwen4 is 16QK)");

    check(!gdn_wide64_arm_on(nullptr), "arm: unset is off (the compiled default)");
    check(!gdn_wide64_arm_on("0"), "arm: 0 is off");
    check(!gdn_wide64_arm_on(""), "arm: empty is off");
    check(gdn_wide64_arm_on("1"), "arm: 1 is on");

    check(gdn_wide64_lane_ok(86) && gdn_wide64_lane_ok(89) && gdn_wide64_lane_ok(120),
          "lanes 86, 89 and 120 carry the resolver's gdn_mma feature and may run the tile");
    check(!gdn_wide64_lane_ok(60) && !gdn_wide64_lane_ok(61) && !gdn_wide64_lane_ok(70) &&
              !gdn_wide64_lane_ok(75) && !gdn_wide64_lane_ok(80) && !gdn_wide64_lane_ok(90) &&
              !gdn_wide64_lane_ok(100) && !gdn_wide64_lane_ok(103) && !gdn_wide64_lane_ok(121) &&
              !gdn_wide64_lane_ok(999),
          "every other lane (Pascal, Volta, Turing, sm_80, Hopper, Blackwell server, unknown) falls back");

    // ---- the tile's shared image, from member sizes ---------------------------------------------------------
    // BF16 is 2 bytes; hi and lo are both stored.  C=16, D=128, V=64.
    constexpr int64_t kQk = 16 * 128 * 2 * 2;       // one of q, k: 8,192 B
    constexpr int64_t kP = 16 * 16 * 2 * 2;         // p and inverse, 1,024 B each
    constexpr int64_t kDelta = 16 * 64 * 2 * 2;     // 4,096 B
    constexpr int64_t kScratch = 128 * 64 * 2 * 2;  // state/solved union, 32,768 B
    constexpr int64_t kLower = 16 * 16 * 4;         // FP32 lower triangle, 1,024 B
    constexpr int64_t kPrefixBeta = 2 * 16 * 4;     // prefix and beta, 64 B each
    constexpr int64_t kShared = 2 * kQk + 2 * kP + kDelta + kScratch + kLower + kPrefixBeta;
    check(kShared == 56448, "the 16x64 shared image is 56,448 bytes by member sizes");
    check(kShared % 128 == 0, "the image is a whole number of 128-byte alignments (alignas(128) tail is free)");
    check(kShared < 101376, "the image fits the listed lanes' 101,376 B shared opt-in floor (gpu_tier lanes)");

    // ---- the source this test protects ----------------------------------------------------------------------
    const std::string here = __FILE__;
    const size_t      cut = here.find_last_of("/\\");
    std::string       dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {  // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string hpp = read_source(dev + "/src/hyper/arch/qwen4/gdn/qwen4_gdn_wide64.hpp");
    const std::string cu = read_source(dev + "/src/hyper/arch/qwen4/gdn/qwen4_gdn_wide64.cu");
    check(!hpp.empty() && !cu.empty(), "wide64 header and source were read");

    // Arm, read once, default off.
    check(contains(cu, "std::getenv(\"HYPER_QWEN4_GDN_WIDE64\")"), "source: the arm reads HYPER_QWEN4_GDN_WIDE64");
    check(contains(cu, "gdn_wide64_arm_on(v)"), "source: the arm's value goes through the pure form this test pins");
    check(contains(cu, "static const bool on"), "source: the arm is read once");
    check(contains(hpp, "OFF by default"), "source: the header states the OFF default");

    // Fallback rule: every refusal precedes the first mutating launch, in the step body.
    const size_t p_arm = cu.find("if (!gdn_wide64_on()) return false;");
    const size_t p_lane = cu.find("if (!gdn_wide64_lane_ok(cc)) return false;");
    const size_t p_prep = cu.find("wide64_prepare(device");
    const size_t p_norm = cu.find("wide64_norm_kernel<<<");
    check(p_arm != std::string::npos && p_lane != std::string::npos && p_prep != std::string::npos &&
              p_norm != std::string::npos && p_arm < p_norm && p_lane < p_norm && p_prep < p_norm,
          "source: arm, lane and shared-room refusals all return false before the norm launch mutates qkv");
    check(contains(hpp, "return false before anything is mutated"),
          "source: the header states the no-mutation fallback contract");
    check(contains(hpp, "qwen4_gdn.cu"), "source: the fallback is today's qwen4_gdn.cu path, named in the header");
    check(contains(cu, "kGdnWide64Blocks, dim3(32, 8)"), "source: the launch is the pinned 64-block, 8-warp grid");
    check(contains(cu, "blockIdx.x % (kGdnWide64Dim / V)"),
          "source: the kernel's slice math is the plan's (block % 2)");

    // Trait 1: sigmoid(z) on the last 4096 columns, never the product form.
    check(contains(cu, "zg = z[at]"), "trait 1: the epilogue loads the gate input from z");
    check(count_of(cu, "* sigmoid(zg)") == 1, "trait 1: the epilogue multiplies by sigmoid(zg) exactly once");
    check(!contains(cu, "z * sigmoid") && !contains(hpp, "z * sigmoid") &&
              !contains(cu, "gate * sigmoid") && !contains(hpp, "gate * sigmoid"),
          "trait 1: neither file forms the z-times-sigmoid product");
    check(!contains(cu, "silu(") && !contains(hpp, "silu("), "trait 1: neither file calls the silu form");
    check(contains(hpp, "sigmoid(z)") && contains(hpp, "4096"),
          "trait 1: the header states sigmoid(z) on the last 4096 columns of attn_qkv_gate");

    // Trait 2: ssm_a multiplied once, never negated, never re-exponentiated.
    check(count_of(cu, "* ah") == 1, "trait 2: exactly one multiplication by the stored decay value in the source");
    check(contains(cu, "alpha[at] = (g > 20.0f ? g : logf(1.0f + expf(g))) * ah;"),
          "trait 2: the log-gates line is the softplus product, verbatim");
    check(!contains(cu, "-ah") && !contains(cu, "-a[") && !contains(cu, "expf(ah") && !contains(cu, "expf(a["),
          "trait 2: the decay value is never negated and never exponentiated again");
    check(contains(hpp, "-exp(A_log)") && contains(hpp, "never negates"),
          "trait 2: the header states ssm_a is already -exp(A_log) and is never negated");

    // The tensor-core form itself: BF16 hi/lo operands, three products a tile (not an F16 path).
    check(contains(cu, "__float22bfloat162_rn") && contains(cu, "__bfloat162float"),
          "source: operands split BF16 hi/lo, as the source kernel does");
    check(contains(cu, "mma(c, al, bh);") && contains(cu, "mma(c, ah, bl);") && contains(cu, "mma(c, ah, bh);"),
          "source: a tile product is the three hi/lo tensor-core products");

    std::printf("gdn_wide64_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
