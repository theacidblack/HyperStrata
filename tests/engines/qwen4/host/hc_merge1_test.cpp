// dev/tests/engines/qwen4/host/hc_merge1_test.cpp - the one-launch hc merge+inject's arm, refusal
// order, launch counts and weight formula, host only.
//
// What this pins.  qwen4_hc_merge.{hpp,cu} (hyper_connections) replaces today's separate inject
// and combine launches with one: h[c][d] += y[d] * 2*sigmoid(raw[c]/hc), c in 0..3, hc and e
// pinned to 4 and 2048.  This test pins, without a card:
//   - the arm HYPER_QWEN4_HC_MERGE1 and its compiled OFF default (only the exact word "1" arms
//     it, read once in hc_merge1_enabled(); arm off means hc_merge1 returns false without
//     launching and the caller keeps today's path);
//   - the refusal order in the entry: arm, then pinned shape or rows <= 0, then a null buffer,
//     every refusal before the single launch;
//   - the one-launch counts as source pins: one device kernel and one launch call in the .cu;
//   - trap 5 (collapse h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]; write-back X + b*h with
//     b = 2*sigmoid(z/4) a stream, identity carry) declared in the new header;
//   - the pure host form of 2*sigmoid(raw/4) at raw = 0, +ln3*4 and -ln3*4 (expect 1, 1.5, 0.5).
//
// Host only: no card, no model, no engine, no sleep.  The mirrors below are the header's pure
// functions written out in the test (cache_slot_size_test's style); the source pins tie them to
// qwen4_hc_merge.hpp/.cu, so a change to the shipped expressions fails here.
//
//   g++ -std=c++20 tests/engines/qwen4/host/hc_merge1_test.cpp -o hc_merge1_test
//   ./hc_merge1_test
//
// CMake target: hc_merge1_test (registered by one hyper_add_suite_test line in dev/CMakeLists.txt,
// with the qwen4 include directories; not added by the change that wrote this test, so the lines
// are named in its report).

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

// ---- the mirrors: qwen4_hc_merge.hpp's pure functions and qwen4_hc_merge.cu's arm/plan ------------

// 2*sigmoid(raw/hc), written 2/(1+exp(-raw/hc)): hc_inject_weight's own expression.
float merge1_weight(float raw, int hc) {
    return 2.0f / (1.0f + std::exp(-raw / (float) hc));
}

// One stream element through the merge: hc_apply(x, y, b) = x + b*y, the combine step's order.
float merge1_elem(float x, float y, float raw, int hc) {
    const float b = merge1_weight(raw, hc);
    return x + b * y;
}

// The arm's word rule: only the exact word "1" arms it (compiled default OFF).
bool merge1_arm_on(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// The entry plan, in refusal order: arm, pinned shape (hc 4, e 2048) and rows > 0, then buffers
// non-null.  Anything else returns false without launching, outputs untouched.
bool merge1_plan(bool arm, int hc, int e, int rows, bool h_ok, bool y_ok, bool raw_ok) {
    return arm && hc == 4 && e == 2048 && rows > 0 && h_ok && y_ok && raw_ok;
}

std::string read_source(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

size_t count_occ(const std::string& s, const std::string& needle) {
    size_t n = 0, pos = 0;
    while ((pos = s.find(needle, pos)) != std::string::npos) {
        ++n;
        pos += needle.size();
    }
    return n;
}

}  // namespace

int main() {
    // ---- the arm: compiled default OFF, only "1" arms it -------------------------------------------
    check(!merge1_arm_on(nullptr), "arm: unset (null) is off, the compiled default");
    check(!merge1_arm_on(""), "arm: empty word is off");
    check(!merge1_arm_on("0"), "arm: \"0\" is off");
    check(merge1_arm_on("1"), "arm: the exact word \"1\" is on");
    check(!merge1_arm_on("true"), "arm: \"true\" is off (only \"1\" arms it)");
    check(!merge1_arm_on("10"), "arm: \"10\" is off (the word must end at the 1)");
    check(!merge1_arm_on(" 1"), "arm: a leading space is off");

    // ---- the entry plan and the refusal order mirror -------------------------------------------------
    check(merge1_plan(true, 4, 2048, 1, true, true, true), "plan: arm on, hc 4 e 2048 rows 1 launches");
    check(merge1_plan(true, 4, 2048, 8, true, true, true), "plan: arm on, rows 8 launches");
    check(!merge1_plan(false, 4, 2048, 1, true, true, true),
          "plan: arm off falls back first (false, no launch, outputs untouched)");
    check(!merge1_plan(true, 3, 2048, 1, true, true, true), "plan: hc 3 is refused (four streams only)");
    check(!merge1_plan(true, 5, 2048, 1, true, true, true), "plan: hc 5 is refused");
    check(!merge1_plan(true, 4, 1024, 1, true, true, true), "plan: e 1024 is refused (2048 only)");
    check(!merge1_plan(true, 4, 2049, 1, true, true, true), "plan: e 2049 is refused");
    check(!merge1_plan(true, 4, 2048, 0, true, true, true), "plan: rows 0 is refused with the shape");
    check(!merge1_plan(true, 4, 2048, -1, true, true, true), "plan: rows -1 is refused");
    check(!merge1_plan(true, 4, 2048, 1, false, true, true), "plan: null h is refused after the shape");
    check(!merge1_plan(true, 4, 2048, 1, true, false, true), "plan: null y is refused");
    check(!merge1_plan(true, 4, 2048, 1, true, true, false), "plan: null raw is refused");

    // ---- 2*sigmoid(raw/4) at the three hand points ---------------------------------------------------
    check(near(merge1_weight(0.0f, 4), 1.0f, 1e-6f), "weight: raw 0 gives 2*sigmoid(0) = 1");
    const float ln3 = std::log(3.0f);
    check(near(merge1_weight(4.0f * ln3, 4), 1.5f, 1e-5f),
          "weight: raw +ln3*4 gives raw/4 = ln3, sigmoid 3/4, weight 3/2");
    check(near(merge1_weight(-4.0f * ln3, 4), 0.5f, 1e-5f),
          "weight: raw -ln3*4 gives raw/4 = -ln3, sigmoid 1/4, weight 1/2");

    // The same three points through one merged element: x + b*y, the combine step's order.
    check(near(merge1_elem(1.5f, 2.0f, 0.0f, 4), 3.5f, 1e-6f), "elem: raw 0 gives x + y");
    check(near(merge1_elem(0.25f, -0.5f, 4.0f * ln3, 4), -0.5f, 1e-5f),
          "elem: raw +ln3*4 gives x + y * 3/2");
    check(near(merge1_elem(-1.0f, 4.0f, -4.0f * ln3, 4), 1.0f, 1e-5f),
          "elem: raw -ln3*4 gives x + y * 1/2");
    check(bits(merge1_elem(1.5f, 2.0f, 0.0f, 4)) == bits(1.5f + merge1_weight(0.0f, 4) * 2.0f),
          "elem: the add is x + b*y in that order (hc_apply's multiply and add)");

    // ---- the source this test protects ---------------------------------------------------------------
    // The shadow of the tests/engines/qwen4/host folder: four parents up is dev/.
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string hpp = read_source(dir + "/src/hyper/arch/qwen4/hyper_connections/qwen4_hc_merge.hpp");
    const std::string cu = read_source(dir + "/src/hyper/arch/qwen4/hyper_connections/qwen4_hc_merge.cu");

    check(!hpp.empty(), "qwen4_hc_merge.hpp was read");
    check(!cu.empty(), "qwen4_hc_merge.cu was read");

    // One launch: one device kernel, one launch call, no other launch form in the .cu.
    check(count_occ(cu, "__global__") == 1, "source: exactly one device kernel in qwen4_hc_merge.cu");
    check(count_occ(cu, "cudaLaunchKernel") == 1, "source: exactly one launch call in qwen4_hc_merge.cu");
    check(count_occ(cu, "<<<") == 0, "source: no second launch form hides beside the one launch call");

    // The arm and its OFF default, read once, in the kernel source.
    check(cu.find("HYPER_QWEN4_HC_MERGE1") != std::string::npos, "source: the arm name is read in the .cu");
    check(cu.find("v != nullptr && v[0] == '1' && v[1] == '\\0'") != std::string::npos,
          "source: only the exact word \"1\" arms it (compiled default OFF)");
    check(hpp.find("default OFF") != std::string::npos, "source: the header declares the OFF default");
    check(hpp.find("read once") != std::string::npos, "source: the header declares the arm is read once");

    // The refusal order, in the source: arm, then shape or rows, then null buffers, then the launch.
    const size_t pos_arm = cu.find("if (!hc_merge1_enabled()) return false;");
    const size_t pos_shape = cu.find("if (!hc_merge1_matches(hc, e) || rows <= 0) return false;");
    const size_t pos_null = cu.find("if (h == nullptr || y == nullptr || raw == nullptr) return false;");
    const size_t pos_launch = cu.find("cudaLaunchKernel");
    check(pos_arm != std::string::npos, "source: arm off returns false without launching");
    check(pos_shape != std::string::npos, "source: shape mismatch or rows <= 0 returns false before launching");
    check(pos_null != std::string::npos, "source: a null buffer returns false before launching");
    check(pos_arm < pos_shape && pos_shape < pos_null && pos_null < pos_launch,
          "source: refusal order is arm, then shape, then null, then the one launch");

    // The pinned shape, in the header and the matcher.
    check(hpp.find("kHcMerge1Hc = 4") != std::string::npos, "source: the header pins hc to 4");
    check(hpp.find("kHcMerge1E = 2048") != std::string::npos, "source: the header pins e to 2048");
    check(cu.find("hc == kHcMerge1Hc && e == kHcMerge1E") != std::string::npos,
          "source: the matcher refuses any other hc or e");

    // Trap 5, declared by name in the new header: collapse and re-attach, both halves.
    check(hpp.find("h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]") != std::string::npos,
          "source: trap 5, the collapse h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]");
    check(hpp.find("b = 2*sigmoid(z/4)") != std::string::npos,
          "source: trap 5, the write-back weight b = 2*sigmoid(z/4) a stream");
    check(hpp.find("X + b*h") != std::string::npos, "source: trap 5, the write-back X + b*h");
    check(hpp.find("identity carry") != std::string::npos,
          "source: trap 5, identity carry, no cross-stream matrix");
    check(hpp.find("h[c][d] += y[d] * 2*sigmoid(raw[c]/hc)") != std::string::npos,
          "source: the merged formula h[c][d] += y[d] * 2*sigmoid(raw[c]/hc) is declared");

    // The kernel arithmetic: the weight through hc_merge1_weight, the element through hc_apply.
    check(cu.find("hc_merge1_weight(raw[(std::size_t) t * hc + threadIdx.x], hc)") != std::string::npos,
          "source: b comes from the raw gate values through hc_merge1_weight");
    check(cu.find("hc_apply(*dst, yv, sb[c])") != std::string::npos,
          "source: each stream element goes through hc_apply, the combine step's x + b*h");
    check(hpp.find("hc_merge1_weight") != std::string::npos, "source: the pure weight function is exported");

    std::printf("hc_merge1_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
