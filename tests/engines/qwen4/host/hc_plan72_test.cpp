// dev/tests/engines/qwen4/host/hc_plan72_test.cpp - the plan72 form hyper-connection read's host laws:
// the arm and its off default, the refusal order before the first launch, traps 4/5 as written, the folded
// gated mean, and the 4 x 2048 x 256 tile boundary.
//
// What this pins. hyper_connections/qwen4_hc_plan72.cu serves one shape (hc 4, e 2048, lr 256) under
// HYPER_QWEN4_HC_PLAN72, off unless the exact word "1" arms it, and refuses before any launch so the caller
// keeps today's path. Its arithmetic differs from qwen4_hc2.cu's where the header says (R' folded in, rs on
// the partials, one divide at the end); this test holds the refusal order and the pure gated-mean function,
// not a device result. Host only: no card, no model, no engine, no sleep.
//
//   g++ -std=c++20 -I src/hyper/arch/qwen4 tests/engines/qwen4/host/hc_plan72_test.cpp -o hc_plan72_test
//   ./hc_plan72_test
//
// CMake target: qwen4_hc_plan72_test (registered by one add_executable line in dev/CMakeLists.txt).

#include "hyper_connections/qwen4_hc_plan72.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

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

bool near(float a, float b) { return std::fabs(a - b) <= 1e-4f; }

// The arm's own word rule, mirrored so the host test can hold it without linking the .cu (the string pins
// below hold the .cu to the same rule): only the exact word "1" arms it.
bool plan72_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// The folded gated mean over the four streams, the plan72 form's order: terms summed unscaled, divided once.
float plan72_mixed(const float* gate, const float* xh) {
    float acc = 0.f;
    for (int s = 0; s < 4; ++s) acc = hyper::qwen4::hc_plan72_gate_mean_add(acc, gate[s], xh[s]);
    return hyper::qwen4::hc_plan72_mixed_divide(acc, 4);
}

std::string read_source(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

int main() {
    using namespace hyper::qwen4;

    // ---- the arm and its off default ------------------------------------------------------------------
    check(!plan72_armed(nullptr), "arm: unset HYPER_QWEN4_HC_PLAN72 keeps the plan72 read off (default OFF)");
    check(!plan72_armed(""), "arm: an empty word keeps it off");
    check(!plan72_armed("0"), "arm: \"0\" keeps it off");
    check(plan72_armed("1"), "arm: the exact word \"1\" is the only word that arms it");
    check(!plan72_armed("10"), "arm: \"10\" does not arm it");
    check(!plan72_armed(" 1"), "arm: \" 1\" does not arm it");

    // ---- the pinned shape and the 4 x 2048 x 256 boundary ---------------------------------------------
    check(kHcPlan72Hc == 4 && kHcPlan72E == 2048 && kHcPlan72Lr == 256, "shape: hc 4, e 2048, lr 256");
    check(hc_plan72_matches(4, 2048, 256), "shape: the pinned shape matches");
    check(!hc_plan72_matches(3, 2048, 256), "shape: 3 streams refused");
    check(!hc_plan72_matches(5, 2048, 256), "shape: 5 streams refused");
    check(!hc_plan72_matches(4, 1024, 256), "shape: width 1024 refused");
    check(!hc_plan72_matches(4, 4096, 256), "shape: width 4096 refused");
    check(!hc_plan72_matches(4, 2048, 255), "shape: rank 255 refused");
    check(!hc_plan72_matches(4, 2048, 257), "shape: rank 257 refused");
    check(kHcPlan72HalfWidth == 1024 && kHcPlan72HalfStreams == 8, "tiles: 8 half-streams of 1024");
    check(kHcPlan72DownGroups == 8 && kHcPlan72DownItems == 72, "tiles: 72 cn items (64 down + 8 inject)");
    check(kHcPlan72StoredRows == 260, "tiles: 260 stored rows (256 rank + 4 inject)");
    check(4 * 2048 == 8192, "boundary: one token is 8192 values, 4 streams of 2048");
    check(260 * 8192 == 2129920, "boundary: the down/inject matrix is 260 x 8192 values");
    check(8192 * 256 == 2097152, "boundary: the up matrix is 8192 x 256 values");
    check(7 * 1024 + 1024 == 8192, "boundary: the last half-stream ends exactly at the token's last value");
    check(hc_plan72_launch_groups(260) == 9, "tiles: launch A groups are ceil(260 / 32) = 9");
    check(hc_plan72_up_blocks(2048) == 16, "tiles: launch B blocks are 2048 / 128 = 16");

    // The cn item map's edges: first down item, group edge, last down item, first and last inject items.
    check(hc_plan72_item_hs(0) == 0 && hc_plan72_item_row0(0) == 0 && hc_plan72_item_nrows(0) == 32 &&
              !hc_plan72_item_is_inject(0),
          "item map: item 0 is down rows [0, 32) over half-stream 0");
    check(hc_plan72_item_hs(7) == 7 && hc_plan72_item_row0(7) == 0 && hc_plan72_item_stream(7) == 3 &&
              hc_plan72_item_half(7) == 1,
          "item map: item 7 closes group 0 on stream 3's second half");
    check(hc_plan72_item_hs(8) == 0 && hc_plan72_item_row0(8) == 32, "item map: item 8 opens group 1 at row 32");
    check(hc_plan72_item_hs(63) == 7 && hc_plan72_item_row0(63) == 224 && hc_plan72_item_nrows(63) == 32,
          "item map: item 63 is the last down item, rows [224, 256) over half-stream 7");
    check(hc_plan72_item_hs(64) == 0 && hc_plan72_item_row0(64) == 256 && hc_plan72_item_nrows(64) == 4 &&
              hc_plan72_item_is_inject(64),
          "item map: item 64 is the first inject item, its 4 rows over half-stream 0");
    check(hc_plan72_item_hs(71) == 7 && hc_plan72_item_row0(71) == 256 && hc_plan72_item_stream(71) == 3 &&
              hc_plan72_item_half(71) == 1 && hc_plan72_item_is_inject(71),
          "item map: item 71 is the last inject item, stream 3's second half");
    check(hc_plan72_item_hs(72) == -1 && hc_plan72_item_row0(72) == -1 && hc_plan72_item_nrows(-1) == -1 &&
              hc_plan72_item_stream(72) == -1,
          "item map: items outside 0..71 are refused");

    // ---- traps 4 and 5, pinned as strings --------------------------------------------------------------
    // (Source reads happen below; the exact statements live in the header's trait block.)

    // ---- the pure folded gated mean at three hand-computed points ---------------------------------------
    // Point 1: every gate 0 (sigmoid 1/2), xh = {2, 4, 6, 8}: terms 1, 2, 3, 4; sum 10; over 4 is 2.5.
    {
        const float gate[4] = {0.f, 0.f, 0.f, 0.f};
        const float xh[4] = {2.f, 4.f, 6.f, 8.f};
        check(near(plan72_mixed(gate, xh), 2.5f), "gated mean: gates 0 over {2,4,6,8} give 2.5");
    }
    // Point 2: every gate 0, xh = {-2, 0, 2, 4}: terms -1, 0, 1, 2; sum 2; over 4 is 0.5.
    {
        const float gate[4] = {0.f, 0.f, 0.f, 0.f};
        const float xh[4] = {-2.f, 0.f, 2.f, 4.f};
        check(near(plan72_mixed(gate, xh), 0.5f), "gated mean: gates 0 over {-2,0,2,4} give 0.5");
    }
    // Point 3: sigmoid(ln 3) = 3/4 and sigmoid(-ln 3) = 1/4, xh = {8, 8, 4, 4}: terms 6, 2, 3, 1; sum 12;
    // over 4 is 3.0. One term alone: add(1.5, 0, 2.0) = 1.5 + 2 * 1/2 = 2.5 exactly.
    {
        const float ln3 = std::log(3.f);
        const float gate[4] = {ln3, -ln3, ln3, -ln3};
        const float xh[4] = {8.f, 8.f, 4.f, 4.f};
        check(near(plan72_mixed(gate, xh), 3.0f), "gated mean: +/-ln 3 gates over {8,8,4,4} give 3.0");
        check(hc_plan72_gate_mean_add(1.5f, 0.f, 2.f) == 2.5f, "gated mean: one zero-gate term is exact");
        check(hc_plan72_mixed_divide(10.f, 4) == 2.5f, "gated mean: the one division at the end");
    }
    // The folded previous write-back's pure form: fma(2, 3, 1) = 7.
    check(hc_plan72_apply_prev(1.f, 2.f, 3.f) == 7.f, "apply: R' = fma(h_prev, b_prev, R)");

    // ---- the sources this test protects -------------------------------------------------------------------
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string hpp =
        read_source(dev + "/src/hyper/arch/qwen4/hyper_connections/qwen4_hc_plan72.hpp");
    const std::string cu =
        read_source(dev + "/src/hyper/arch/qwen4/hyper_connections/qwen4_hc_plan72.cu");

    check(!hpp.empty() && !cu.empty(), "source: both plan72 HC files were read");

    // Trap 4: folded gamma used as-is.
    check(hpp.find("stored folded as 1 + w") != std::string::npos,
          "source: trait 4 states the gamma is stored folded as 1 + w");
    check(hpp.find("do not add 1") != std::string::npos, "source: trait 4 forbids adding 1 to gamma");
    // Trap 5: collapse and write-back, exactly.
    check(hpp.find("h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]") != std::string::npos,
          "source: trait 5 states the collapse h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]");
    check(hpp.find("b = 2*sigmoid(z/4)") != std::string::npos,
          "source: trait 5 states the write-back weight b = 2*sigmoid(z/4)");
    check(hpp.find("X + b*h") != std::string::npos, "source: trait 5 states the write-back X + b*h");
    // The kernel uses the gamma as stored (px = rp * gs, no +1) and the unit's inject weight.
    check(cu.find("const float px = rp * gs[i];") != std::string::npos,
          "source: px is R' * gamma as stored, no added 1");
    check(cu.find("hc_inject_weight(v, hc)") != std::string::npos,
          "source: b comes from hc_inject_weight (2*sigmoid(z/hc))");

    // The arm: read once in the .cu, exact word "1", default OFF.
    check(cu.find("std::getenv(\"HYPER_QWEN4_HC_PLAN72\")") != std::string::npos,
          "source: the arm reads HYPER_QWEN4_HC_PLAN72");
    check(cu.find("v != nullptr && v[0] == '1' && v[1] == '\\0'") != std::string::npos,
          "source: only the exact word \"1\" arms it (default OFF)");

    // Refusal order before the first launch: arm, rows, shape, null buffers, apply pair, then launches.
    const size_t p_arm = cu.find("if (!hc_plan72_enabled()) return false;");
    const size_t p_rows = cu.find("if (rows <= 0) return true;");
    const size_t p_shape = cu.find("if (!hc_plan72_matches(hc, e, lr)) return false;");
    const size_t p_null = cu.find("resid == nullptr");
    const size_t p_apply = cu.find("if (apply_r != nullptr && apply_h == nullptr) return false;");
    const size_t p_launch = cu.find("<<<");
    check(p_arm != std::string::npos && p_rows != std::string::npos && p_shape != std::string::npos &&
              p_null != std::string::npos && p_apply != std::string::npos && p_launch != std::string::npos,
          "source: every refusal and the first launch are present in qwen4_hc_plan72.cu");
    check(p_arm < p_rows && p_rows < p_shape && p_shape < p_null && p_null < p_apply && p_apply < p_launch,
          "source: refusals run arm -> rows -> shape -> null -> apply, all before the first launch");

    std::printf("hc_plan72_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
