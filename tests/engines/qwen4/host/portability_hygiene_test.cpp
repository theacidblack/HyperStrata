// tests/engines/qwen4/host/portability_hygiene_test.cpp - the Qwen4 unit reads the card only through
// platform/, writes an opt-in kernel tier only as a row with a portable fallback, and keeps no dead
// build switch.
//
// Why this law: a `major >= 8` or a cudaGetDeviceProperties call scattered through a kernel is how a
// fast path reaches a lane it cannot run, and a #ifdef no build defines is a second code path nobody
// has compiled.  The 2026-12-09 audit found three residual reads (qsa score, dev_env, kv) and two
// undefended VMM macros.  Reverting any of them, or adding a qsa_tc row with no fallback, fails this
// test.
//
// Host only: no card, no driver.  The tier checks read the header; the hygiene checks read the source
// tree the test was compiled in.
#include "platform/gpu_tier.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// The unit folder, found from the test's own path first (CMake passes an absolute source path), then
// from HYPER_SOURCE_DIR, then by walking up from the working directory.  Empty when none is found.
std::filesystem::path find_unit() {
    std::vector<std::filesystem::path> roots;
    roots.push_back(std::filesystem::path(__FILE__));
    const char* env = std::getenv("HYPER_SOURCE_DIR");
    if (env != nullptr && *env != '\0') roots.push_back(std::filesystem::path(env) / "src/hyper/arch/qwen4");
    roots.push_back(std::filesystem::current_path());
    for (std::filesystem::path p : roots) {
        std::error_code ec;
        p = std::filesystem::absolute(p, ec);
        if (ec) continue;
        if (std::filesystem::is_regular_file(p, ec)) p = p.parent_path();   // the test file itself
        // Walk up until the unit marker is found; never assume a fixed depth.
        for (int up = 0; up < 12 && !p.empty(); ++up) {
            const std::filesystem::path candidate = p / "platform/gpu_tier.hpp";
            if (std::filesystem::is_regular_file(candidate, ec)) return p;
            const std::filesystem::path nested = p / "src/hyper/arch/qwen4/platform/gpu_tier.hpp";
            if (std::filesystem::is_regular_file(nested, ec)) return p / "src/hyper/arch/qwen4";
            if (p == p.parent_path()) break;
            p = p.parent_path();
        }
    }
    return {};
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

std::string rel_to(const std::filesystem::path& base, const std::filesystem::path& file) {
    std::error_code ec;
    const std::filesystem::path rel = std::filesystem::relative(file, base, ec);
    return ec ? file.generic_string() : rel.generic_string();
}

// One token that must not appear outside platform/.  Each entry names the read or the dead switch it
// forbids; the scanner reports the file and line so a revert is obvious.
struct Ban {
    const char* token;
    const char* why;
};

}  // namespace

int main() {
    using hyper::core::Feature;
    using hyper::core::LaneRules;
    using hyper::core::TierFlags;
    using hyper::core::feature_on;
    using hyper::core::lane_rules;

    std::printf("portability_hygiene_test\n");

    // --- the tier table: qsa_tc is sm_80 and up, and every lane below it falls back to the fp32 score.
    for (int cc : {60, 61, 70, 75}) {
        const LaneRules* r = lane_rules(cc);
        check(r != nullptr, "lane " + std::to_string(cc) + " has a tier row");
        check(r != nullptr && !feature_on(Feature::qsa_tc, r, TierFlags{}),
              "lane " + std::to_string(cc) + " falls back (qsa_tc off)");
    }
    for (int cc : {80, 86, 89, 90, 100, 103, 120}) {
        const LaneRules* r = lane_rules(cc);
        check(r != nullptr, "lane " + std::to_string(cc) + " has a tier row");
        check(r != nullptr && feature_on(Feature::qsa_tc, r, TierFlags{}),
              "lane " + std::to_string(cc) + " has qsa_tc");
    }
    // An unlisted lane and a forced-off switch both take the portable arm: no row, no fast path.
    check(lane_rules(121) == nullptr && !feature_on(Feature::qsa_tc, lane_rules(121), TierFlags{}),
          "lane 121 is outside the table and falls back");
    {
        TierFlags forced;
        forced.forced_off = true;
        check(!feature_on(Feature::qsa_tc, lane_rules(86), forced), "forced_off pins qsa_tc to the fallback");
    }

    // --- the source hygiene: no card read outside platform/, no AMD names, no dead build switch.
    const std::filesystem::path unit = find_unit();
    if (unit.empty()) {
        std::printf("  source tree not found; hygiene checks skipped (set HYPER_SOURCE_DIR)\n");
    } else {
        static const Ban kBans[] = {
            {"cudaGetDeviceProperties(", "a cudaDeviceProp read belongs in platform/device.cu"},
            {"cudaDeviceProp p", "a cudaDeviceProp declaration belongs in platform/device.cu"},
            {"cudaDevAttrComputeCapabilityMajor", "a lane read belongs in platform/device.cu"},
            {"gcnArchName", "an AMD architecture name is dead on a CUDA-only tree"},
            {"gfx_arch", "the AMD gfx_arch header is deleted"},
            {"HYPER_VMM_MAP_SETTLES", "no build defines this macro"},
            {"HYPER_VMM_RELEASE_WITH_ADDRESSES", "no build defines this macro"},
        };
        int files = 0;
        std::error_code ec;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(
                 unit, std::filesystem::directory_options::skip_permission_denied, ec)) {
            if (ec || !entry.is_regular_file(ec)) continue;
            const std::filesystem::path file = entry.path();
            const std::string rel = rel_to(unit, file);
            if (rel.rfind("platform/", 0) == 0) continue;   // the one door: card reads live here
            const std::string ext = file.extension().string();
            if (ext != ".cpp" && ext != ".cu" && ext != ".hpp" && ext != ".cuh" && ext != ".h") continue;
            ++files;
            std::string text;
            if (!read_file(file, text)) {
                check(false, "read " + rel);
                continue;
            }
            for (const Ban& ban : kBans) {
                const std::size_t at = text.find(ban.token);
                if (at == std::string::npos) continue;
                const int line = 1 + (int) std::count(text.begin(), text.begin() + (std::ptrdiff_t) at, '\n');
                check(false, rel + ":" + std::to_string(line) + " uses `" + ban.token + "`: " + ban.why);
            }
        }
        // The kv pool's budget arm reads a card identity, not a lane, so no tier row can hold it: it must
        // use the narrow LUID call and keep the non-Windows free-VRAM fallback.  A raw property read there
        // trips the ban above; these pin the replacement and its portable arm.
        {
            std::string kv;
            const std::filesystem::path kv_file = unit / "runtime" / "engine" / "kv.cpp";
            if (read_file(kv_file, kv)) {
                const bool luid = kv.find("cuDeviceGetLuid(") != std::string::npos;
                check(luid, "runtime/engine/kv.cpp reads the adapter LUID, not the card's properties");
                check(luid && kv.find("_WIN32") != std::string::npos && kv.find("return false;") != std::string::npos,
                      "runtime/engine/kv.cpp keeps the non-Windows budget fallback");
            } else {
                check(false, "read runtime/engine/kv.cpp");
            }
        }
        check(files > 0, "scanned the unit's sources outside platform/");
    }

    if (g_fail) {
        std::printf("portability_hygiene_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("portability_hygiene_test: %d checks, all passed\n", g_checks);
    return 0;
}
