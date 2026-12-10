// tests/engines/qwen4/host/mtp_sm86_default_test.cpp - b75c4e75b2's sm_86 draft-confidence default, reduced.
//
// Niko1221/Strata b75c4e75b2 defaults --draft-conf to 0.35 on the Ampere consumer lane.  This engine's knob is
// --mtp-min-p, and the constant that would take the value is off in the shipped build.  This test pins four facts:
//   1. the compiled constant is off, so the printed and parsed default stays kMtpDraftMinP;
//   2. the parser reads the constant (a source check on runtime/cli/main.cpp);
//   3. a lane that is not sm_86 keeps the old value;
//   4. with the arm off, the helper's answer is byte-identical to Options::mtp_min_p for every lane.
//
// Host only: no card, no model, no subprocess.  The helper takes the lane as an int so the test can ask any lane.
#include "runtime/cli/defaults.hpp"

#include "drafter/qwen4_mtp.hpp"
#include "platform/gpu_tier.hpp"

#include "../../../lib/check.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>

namespace {

using hyper::cli::Args;
using hyper::cli::launcher_defaults;
using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_text;

std::string shortest(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    const Args no_flags{};

    // 1. The arm is compiled off, and the compiled default is still the drafter's own 0.05.
    check(!hyper::qwen4::kMtpSm86DraftConfDefault, "the sm_86 draft-confidence arm is off in this build");
    check_text(shortest((double) hyper::qwen4::kMtpDraftMinP), "0.05", "the old compiled default is 0.05");
    check_text(shortest((double) hyper::qwen4::kMtpDraftConfSm86), "0.35", "the b75c4e75b2 value is 0.35");

    // 2. --defaults prints the arm's compiled default: the same value Options holds with no flags.
    int count = 0;
    const hyper::cli::DefaultRow* rows = launcher_defaults(count);
    std::string printed;
    for (int i = 0; i < count; ++i)
        if (std::string(rows[i].name) == "mtp-min-p") printed = rows[i].value(no_flags);
    check(!printed.empty(), "--defaults has a mtp-min-p row");
    check_text(printed, shortest((double) no_flags.o.mtp_min_p), "--defaults reads Options::mtp_min_p");
    check_text(printed, shortest((double) hyper::qwen4::kMtpDraftMinP), "--defaults prints the drafter constant");

    // 3. A lane without sm_86 gets the old value; the arm's lane is resolved through the compatibility table.
    check_eq((long long) hyper::core::lane_is_ampere_consumer(86), 1, "sm_86 is the Ampere consumer lane");
    for (const int cc : {60, 61, 70, 75, 80, 89, 90, 100, 103, 120, 121, -1}) {
        check(hyper::core::lane_is_ampere_consumer(cc) == false, "a lane other than 86 is not the Ampere consumer lane");
        check(hyper::cli::mtp_min_p_default_for_lane(cc) == hyper::qwen4::kMtpDraftMinP,
              "a lane without sm_86 keeps the old mtp-min-p");
    }

    // 4. Off arm, byte-identical: every lane's answer is the field the engine already had.
    for (const int cc : {60, 75, 80, 86, 89, 120, -1})
        check(hyper::cli::mtp_min_p_default_for_lane(cc) == no_flags.o.mtp_min_p,
              "with the arm off, the lane helper equals Options::mtp_min_p");

    // 2 again, as source: the parser must read the constant, or the helper is a row nobody consumes.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    const std::string main_src = read_source(dev / "src" / "hyper" / "arch" / "qwen4" / "runtime" / "cli" / "main.cpp");
    check(!main_src.empty(), "parser source: runtime/cli/main.cpp is readable");
    check_has(main_src, "kMtpSm86DraftConfDefault", "the parser reads the sm_86 draft-confidence constant");
    check_has(main_src, "mtp_min_p_default_for_lane", "the parser asks the same lane helper --defaults prints");

    return hyper::test::report("mtp_sm86_default_test");
}
