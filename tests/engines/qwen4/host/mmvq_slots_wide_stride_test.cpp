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

    if (g_fail == 0) {
        std::printf("mmvq_slots_wide_stride_test: %d checks\n", g_checks);
        return 0;
    }
    std::printf("mmvq_slots_wide_stride_test: %d checks, %d FAIL\n", g_checks, g_fail);
    return 1;
}
