// tests/engines/qwen4/host/arms_defaults_test.cpp - the arms layer is gone; the defaults are literals.
//
// Remediation 2026-12-10: experts/arms.hpp centralized the compiled defaults behind env parsers and
// flipping its constants turned the host KV tier and the expert brain on by default (measured: at
// 262144 context prefill decayed 511 -> 113 t/s and decode 22.0 -> 4.6 t/s as the prompt grew; the
// brain alone cost decode 38.8 -> 26.2 t/s).  The header is a tombstone now.  This test pins the
// restored shapes by reading the sources: plain literals in runtime/engine.hpp, the direct
// HYPER_BRAIN test in load.cpp (on by owner order 2026-12-10, only =0 disarms), and the fused
// pair's own env read in moe.cpp/rows.cpp.  Host only.
#include "../../../lib/check.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_has;
using hyper::test::report;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool lacks(const std::string& text, const std::string& needle) {
    return text.find(needle) == std::string::npos;
}

}  // namespace

int main() {
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    const std::filesystem::path qwen4 = dev / "src" / "hyper" / "arch" / "qwen4";

    const std::string engine = read_source(qwen4 / "runtime" / "engine.hpp");
    check_has(engine, "int kv_host_mib = 0;", "the host KV tier is off by default (VRAM KV)");
    check_has(engine, "int tail_skip = 2;", "places 2+ skipped by default (2026-12-10 speed pass; --tail-skip 0 is the control)");
    check_has(engine, "bool tail_skip_auto = false;", "the tail auto rule is off by default");
    check(lacks(engine, "arms::"), "engine.hpp names no arms constant");

    const std::string load = read_source(qwen4 / "runtime" / "engine" / "load.cpp");
    check_has(load, "std::getenv(\"HYPER_BRAIN\")", "the brain reads its own env var");
    check_has(load, "v[0] == '0'", "only HYPER_BRAIN=0 disarms the brain; unset and 1 arm it");
    check(lacks(load, "brain_armed"), "load.cpp names no arms parser");
    check(lacks(load, "arms.hpp"), "load.cpp does not include the removed header");

    const std::string moe = read_source(qwen4 / "runtime" / "engine" / "experts" / "moe.cpp");
    check_has(moe, "HYPER_QWEN4_MOE_FUSED", "the fused pair reads its own env var (moe.cpp)");
    check(lacks(moe, "arms::moe_fused_armed"), "moe.cpp names no arms parser");

    const std::string rows = read_source(qwen4 / "runtime" / "engine" / "experts" / "rows.cpp");
    check_has(rows, "HYPER_QWEN4_MOE_FUSED", "the fused pair reads its own env var (rows.cpp)");
    check(lacks(rows, "arms::moe_fused_armed"), "rows.cpp names no arms parser");

    const std::string arms = read_source(qwen4 / "experts" / "arms.hpp");
    check(lacks(arms, "kKvHostMibDefault"), "the removed header carries no kv-host constant");
    check(lacks(arms, "kBrainDefault"), "the removed header carries no brain constant");
    check(lacks(arms, "moe_fused_armed"), "the removed header carries no fused-pair parser");

    return report("arms_defaults_test");
}
