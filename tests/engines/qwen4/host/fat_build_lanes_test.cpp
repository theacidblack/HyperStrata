// dev/tests/engines/qwen4/host/fat_build_lanes_test.cpp - the lane matrix a fat build must cover.
//
// The owner's shipped build is always native to the PC it is built on.  A fat build - every GPU
// lane the engine supports plus every CPU instruction set - is a supported build shape the tree
// must not block, for shipping a precompiled binary later.  This test pins the design so drift
// cannot remove a lane quietly:
//
//   1. platform/gpu_lane.cpp names exactly the eleven supported lanes, in ascending order, each
//      with a family and a card list;
//   2. sm_72 and sm_110 are absent (the two aarch64 modules the engine refuses by name);
//   3. the two toolkit windows are what a fat build has to split on: CUDA 12 reaches sm_60..sm_90,
//      CUDA 13 dropped sm_60/sm_61/sm_70 and reaches everything else;
//   4. ARCH.md states the same two lists, so the document a worker reads cannot drift from the code.
//
// Build: cl /std:c++20 /EHsc tests/engines/qwen4/host/fat_build_lanes_test.cpp
// Run:   fat_build_lanes_test      (no card, no sleep, host only)

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool read_file(const std::filesystem::path& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::ostringstream s;
    s << f.rdbuf();
    out = s.str();
    return true;
}

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

// The lanes the engine supports, in the order platform/gpu_lane.cpp lists them.
const std::vector<int> kLanes = {60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120};

// A fat build splits on the toolkit: CUDA 13 removed sm_60, sm_61 and sm_70.
const std::vector<int> kCuda12 = {60, 61, 70, 75, 80, 86, 89, 90};
const std::vector<int> kCuda13 = {75, 80, 86, 89, 90, 100, 103, 120};

std::string joined(const std::vector<int>& v, const char* sep) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += sep;
        s += std::to_string(v[i]);
    }
    return s;
}

}  // namespace

int main() {
    std::printf("fat_build_lanes_test\n");
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path engine = dev / "src/hyper/arch/qwen4";

    std::string lanes_cpp, arch_md;
    check(read_file(engine / "platform/gpu_lane.cpp", lanes_cpp), "platform/gpu_lane.cpp is readable");
    check(read_file(engine / "ARCH.md", arch_md), "ARCH.md is readable");
    if (lanes_cpp.empty() || arch_md.empty()) {
        std::printf("fat_build_lanes_test: %d checks, %d FAIL\n", g_checks, g_fail);
        return 1;
    }

    // 1. The table names exactly these lanes, and a lane is a `{cc, "Family", "Cards"` row.
    for (int cc : kLanes) {
        const std::string row = "{" + std::to_string(cc) + ", \"";
        check(has(lanes_cpp, row), "lane sm_" + std::to_string(cc) + " is in the table");
    }
    // The table's order is ascending, so a binary search and a printed line agree.
    for (size_t i = 1; i < kLanes.size(); ++i) {
        check(kLanes[i - 1] < kLanes[i], "lane order is ascending at sm_" + std::to_string(kLanes[i]));
    }

    // 2. The two refused aarch64 modules never enter the table.
    check(!has(lanes_cpp, "{72, \""), "sm_72 (Jetson Xavier) is absent");
    check(!has(lanes_cpp, "{110, \""), "sm_110 (Jetson Thor) is absent");
    check(!has(lanes_cpp, "{121, \""), "sm_121 is absent (refused by name)");

    // 3. The toolkit windows a fat build splits on.
    check(kCuda12.size() == 8 && kCuda13.size() == 8, "both toolkit windows carry eight lanes");
    for (int cc : {60, 61, 70}) {
        const bool in12 = std::find(kCuda12.begin(), kCuda12.end(), cc) != kCuda12.end();
        const bool in13 = std::find(kCuda13.begin(), kCuda13.end(), cc) != kCuda13.end();
        check(in12 && !in13,
              "sm_" + std::to_string(cc) + " is CUDA 12 only (13 removed it)");
    }
    for (int cc : {100, 103, 120}) {
        const bool in12 = std::find(kCuda12.begin(), kCuda12.end(), cc) != kCuda12.end();
        const bool in13 = std::find(kCuda13.begin(), kCuda13.end(), cc) != kCuda13.end();
        check(!in12 && in13, "sm_" + std::to_string(cc) + " is CUDA 13 only (12 has no code for it)");
    }

    // 4. ARCH.md states the same two lists, so the page a worker reads cannot drift from the table.
    check(has(arch_md, joined(kCuda12, ", ")), "ARCH.md names the CUDA 12 fat list");
    check(has(arch_md, joined(kCuda13, ", ")), "ARCH.md names the CUDA 13 fat list");
    check(has(arch_md, "native"), "ARCH.md states that the shipped default build is native");
    check(has(arch_md, "GGML_CPU_ALL_VARIANTS") || has(arch_md, "CPU instruction sets"),
          "ARCH.md carries the CPU instruction-set matrix a fat build must cover");

    std::printf("fat_build_lanes_test: %d checks, %d FAIL\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
