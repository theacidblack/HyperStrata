// dev/tests/engines/qwen4/host/hc_gr_fused_test.cpp - the fused GR read's arm, fold precondition and
// folded-mean formula, host only.
//
// What this pins.  qwen4_hc_gr.{hpp,cu} (hyper_connections) is the fused GR read: launch A folds the
// grouped norm into the down dot, launch B folds the up projection into the gated mean.  The fold is
// shipped only where it cannot change a bit: per stream, when the stored norm scale is exactly 1.0f
// the staged value is xs * gamma (the multiply by 1.0f dropped); otherwise it is xs * scale * gamma,
// today's expression.  This test pins, without a card:
//   - the arm HYPER_QWEN4_HC_GR_FUSED and its compiled OFF default (only the exact word "1" arms it,
//     read once in hc_gr_fused_enabled(); arm off means hc_read_gr_fused returns false without
//     launching and the caller keeps today's path);
//   - the scale == 1.0f precondition and the fallback branch, in the source and in the arithmetic
//     (multiplying by exactly 1.0f is bit-exact, including a signed zero; at any other scale the
//     folded expression is a different number, so the precondition is load-bearing);
//   - trait 4 (gamma stored folded as 1 + w, used as-is) and trait 5 (collapse
//     h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]; write-back X + b*h, b = 2*sigmoid(z/4)), declared in
//     the fused path's header;
//   - the folded formula h[c][d] += y[d] * 2*sigmoid(raw/hc) as a pure host function, checked
//     against hand-computed values at three points, and the gated-mean fold at its own points.
//
// Host only: no card, no model, no engine, no sleep.  The mirrors below are the header's pure
// functions written out in the test (cache_slot_size_test's style); the source pins tie them to
// qwen4_hc_gr.hpp/.cu, so a change to the shipped expressions fails here.
//
//   g++ -std=c++20 tests/engines/qwen4/host/hc_gr_fused_test.cpp -o hc_gr_fused_test
//   ./hc_gr_fused_test
//
// CMake target: qwen4_hc_gr_fused_test (registered by one hyper_add_suite_test line in
// dev/CMakeLists.txt, with the qwen4 include directories; not added by the change that wrote this
// test, so the lines are named in its report).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol * (1.0f + std::fabs(b)); }

std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

// ---- the mirrors: qwen4_hc_gr.hpp's pure functions and qwen4_hc_gr.cu's arm/plan -------------------

bool gr_scale_is_unit(float scale) { return scale == 1.0f; }

// h[c][d] += y[d] * 2*sigmoid(raw/hc), one channel.  2*sigmoid(z) is written 2/(1+exp(-z)).
float gr_folded_mean_add(float acc, float y, float raw, int hc) {
    return acc + y * (2.0f / (1.0f + std::exp(-raw / (float) hc)));
}

// The gated mean with the up projection folded in: acc + (1/hc) * sigmoid(gate) * xh (trait 5).
float gr_gate_mean_add(float acc, float gate, float xh, int hc) {
    return acc + (1.0f / (float) hc) * (1.0f / (1.0f + std::exp(-gate))) * xh;
}

// Launch A's staged value, both branches: the exact fold at scale == 1.0f, today's expression else.
float gr_staged(float x, float scale, float gamma) {
    return gr_scale_is_unit(scale) ? x * gamma : x * scale * gamma;
}

// The arm's word rule: only the exact word "1" arms it (compiled default OFF).
bool gr_arm_on(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// The entry plan: arm on and the pinned shape (hc 4, e 2048, lr 256); anything else returns false
// without launching, so the caller keeps today's path.
bool gr_plan(bool arm, int hc, int e, int lr) { return arm && hc == 4 && e == 2048 && lr == 256; }

std::string read_source(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

int main() {
    // ---- the arm: compiled default OFF, only "1" arms it -------------------------------------------
    check(!gr_arm_on(nullptr), "arm: unset (null) is off, the compiled default");
    check(!gr_arm_on(""), "arm: empty word is off");
    check(!gr_arm_on("0"), "arm: \"0\" is off");
    check(gr_arm_on("1"), "arm: the exact word \"1\" is on");
    check(!gr_arm_on("true"), "arm: \"true\" is off (only \"1\" arms it)");
    check(!gr_arm_on("10"), "arm: \"10\" is off (the word must end at the 1)");
    check(!gr_arm_on(" 1"), "arm: a leading space is off");

    // ---- the entry plan and the fallback -----------------------------------------------------------
    check(gr_plan(true, 4, 2048, 256), "plan: arm on, hc 4 e 2048 lr 256 launches");
    check(!gr_plan(false, 4, 2048, 256), "plan: arm off falls back (false, no launch, outputs untouched)");
    check(!gr_plan(true, 4, 2048, 255), "plan: lr 255 is refused");
    check(!gr_plan(true, 4, 1024, 256), "plan: e 1024 is refused");
    check(!gr_plan(true, 8, 2048, 256), "plan: hc 8 is refused (four streams only)");

    // ---- the precondition: scale == 1.0f, exactly ----------------------------------------------------
    check(gr_scale_is_unit(1.0f), "precondition: 1.0f is unit");
    check(!gr_scale_is_unit(0.0f), "precondition: 0.0f is not unit");
    check(!gr_scale_is_unit(-1.0f), "precondition: -1.0f is not unit");
    check(!gr_scale_is_unit(std::nextafter(1.0f, 2.0f)), "precondition: one ulp above 1.0f is not unit");
    check(!gr_scale_is_unit(std::nextafter(1.0f, 0.0f)), "precondition: one ulp below 1.0f is not unit");

    // ---- bit exactness of the fold at scale == 1.0f, and its necessity elsewhere ---------------------
    const float xs[] = {0.0f, -0.0f, 1.0f, -1.0f, 2.5f, -3.75f, 1e30f, -1e-30f, 1e-40f, 65504.0f};
    const float gs[] = {1.0f, 2.0f, 0.5f, -3.0f};
    for (float x : xs)
        for (float g : gs)
            check(bits(gr_staged(x, 1.0f, g)) == bits(x * 1.0f * g),
                  "fold: staged at scale 1.0f is the unfused value bit for bit");
    check(std::signbit(gr_staged(-0.0f, 1.0f, 2.0f)) && bits(gr_staged(-0.0f, 1.0f, 2.0f)) == bits(-0.0f * 1.0f * 2.0f),
          "fold: a signed zero survives the dropped multiply");
    check(bits(gr_staged(2.0f, 0.5f, 3.0f)) == bits(2.0f * 0.5f * 3.0f) && gr_staged(2.0f, 0.5f, 3.0f) == 3.0f,
          "fallback: at scale 0.5f the staged value is today's xs * scale * gamma");
    check(gr_staged(2.0f, 0.5f, 3.0f) != 2.0f * 3.0f,
          "fallback: the folded value at scale 0.5f would be a different number (6, not 3)");

    // ---- the folded formula h[c][d] += y[d] * 2*sigmoid(raw/hc), three hand-computed points ---------
    // Point 1: raw/hc = 0, sigmoid = 1/2, 2*sigmoid = 1: 1.5 + 2.0 * 1 = 3.5.
    check(near(gr_folded_mean_add(1.5f, 2.0f, 0.0f, 4), 3.5f, 1e-6f), "folded mean, point 1: raw 0 gives acc + y");
    // Point 2: raw/hc = ln 3, sigmoid = 3/4, 2*sigmoid = 3/2: 0.25 + (-0.5) * 1.5 = -0.5.
    const float ln3 = std::log(3.0f);
    check(near(gr_folded_mean_add(0.25f, -0.5f, 4.0f * ln3, 4), -0.5f, 1e-5f),
          "folded mean, point 2: raw/hc = ln3 gives acc + y * 3/2");
    // Point 3: raw/hc = -ln 3, sigmoid = 1/4, 2*sigmoid = 1/2: -1 + 4 * 0.5 = 1.
    check(near(gr_folded_mean_add(-1.0f, 4.0f, -4.0f * ln3, 4), 1.0f, 1e-5f),
          "folded mean, point 3: raw/hc = -ln3 gives acc + y * 1/2");
    // The same three points through the definition, so the exp form itself is what is checked.
    check(near(gr_folded_mean_add(0.0f, 3.0f, 8.0f, 4), 3.0f * 2.0f / (1.0f + std::exp(-2.0f)), 1e-6f),
          "folded mean: raw/hc = 2 is y * 2/(1+exp(-2))");

    // ---- the gated mean the up projection folds into (trait 5) ---------------------------------------
    check(near(gr_gate_mean_add(0.0f, 0.0f, 8.0f, 4), 1.0f, 1e-6f),
          "gated mean: (1/4) * sigmoid(0) * 8 = 1");
    const float chained = gr_gate_mean_add(gr_gate_mean_add(0.0f, 0.0f, 8.0f, 4), 0.0f, -4.0f, 4);
    check(near(chained, 0.5f, 1e-6f), "gated mean: a second stream adds (1/4) * (1/2) * (-4) = -1/2");

    // ---- the source this test protects ---------------------------------------------------------------
    // The shadow of the tests/engines/qwen4/host folder: four parents up is dev/.
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string hpp = read_source(dir + "/src/hyper/arch/qwen4/hyper_connections/qwen4_hc_gr.hpp");
    const std::string cu = read_source(dir + "/src/hyper/arch/qwen4/hyper_connections/qwen4_hc_gr.cu");

    check(!hpp.empty(), "qwen4_hc_gr.hpp was read");
    check(!cu.empty(), "qwen4_hc_gr.cu was read");

    // The arm and its OFF default, in the kernel source.
    check(cu.find("HYPER_QWEN4_HC_GR_FUSED") != std::string::npos, "source: the arm name is read in the .cu");
    check(cu.find("v[0] == '1' && v[1] == '\\0'") != std::string::npos,
          "source: only the exact word \"1\" arms it (compiled default OFF)");
    check(cu.find("if (!hc_gr_fused_enabled()) return false;") != std::string::npos,
          "source (fallback): arm off returns false without launching, caller keeps today's path");
    check(hpp.find("compiled default OFF") != std::string::npos, "source: the header declares the OFF default");

    // The precondition and both branches, in the kernel source.
    check(cu.find("scale == 1.0f") != std::string::npos, "source: the scale == 1.0f precondition is in launch A");
    check(cu.find("(scale == 1.0f) ? xs[i] * gs[i] : xs[i] * scale * gs[i]") != std::string::npos,
          "source: folded branch xs * gamma at unit scale, unfused xs * scale * gamma otherwise");
    check(hpp.find("scale == 1.0f") != std::string::npos, "source: the header's hc_gr_scale_is_unit states the precondition");
    check(cu.find("hc_gate_mean_add(acc, gate") != std::string::npos,
          "source: launch B folds the up projection into the gated mean in stream order");
    check(cu.find("hc_read_gr_fused") != std::string::npos, "source: the fused entry point is exported");
    check(hpp.find("hc == kHcGrHc && e == kHcGrE && lr == kHcGrLr") != std::string::npos,
          "source: the pinned shape is hc 4, e 2048, lr 256");

    // Trait 4 and trait 5, declared by name in the fused path's header.
    check(hpp.find("trait 4") != std::string::npos, "source: trait 4 is named in the fused header");
    check(hpp.find("1 + w") != std::string::npos, "source: trait 4, gamma stored folded as 1 + w, used as-is");
    check(hpp.find("trait 5") != std::string::npos, "source: trait 5 is named in the fused header");
    check(hpp.find("h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]") != std::string::npos,
          "source: trait 5, the collapse h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]");
    check(hpp.find("2*sigmoid(z/4)") != std::string::npos, "source: trait 5, the write-back weight b = 2*sigmoid(z/4)");

    // The folded formula, in the header the kernel compiles against.
    check(hpp.find("h[c][d] += y[d] * 2*sigmoid(raw/hc)") != std::string::npos,
          "source: the folded formula h[c][d] += y[d] * 2*sigmoid(raw/hc) is declared");
    check(hpp.find("hc_gr_folded_mean_add") != std::string::npos, "source: the pure folded-mean function is exported");

    std::printf("hc_gr_fused_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
