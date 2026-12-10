// tests/engines/qwen4/host/cpu_down_test.cpp - the CPU down projection's native arm: HYPER_QWEN4_CPU_DOWN.
//
// The gate/up dots already run on the run-time dispatched iq256_rows; this arm puts the down projection on the
// same kernel with the down geometry (n_ff the reduction width, one Q8_K activation a use).  IQ4_XS is not one
// of iq256_gu_rows_exact_one's formats: the integer sums match ggml-cpu's vec_dot, the float addition order does
// not, so the compiled default is OFF and today's bytes stay.  The fallback stays for a CPU without AVX2, a type
// that is not IQ4_XS and a reduction that is not whole 256-value blocks.
//
// Host only.  The parse rule and the dispatch predicate are called directly; the wiring in cpu_experts.cpp is
// read as source.  No card, no model, no environment.
#include "experts/cpu_experts.hpp"

#include "../../../lib/check.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::size_t count_of(const std::string& text, const std::string& part) {
    std::size_t n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

}  // namespace

int main() {
    using namespace hyper::cpu_down;

    // The arm is off unless the value is an explicit on word.  Unset and empty keep the compiled default, which
    // is off: only "0", "off" and "no" are the named off words, so 1/on/2 arm it.
    check(!parse_armed(nullptr), "unset is off: the compiled default keeps ggml's bytes");
    check(!parse_armed(""), "empty is off");
    check(!parse_armed("0"), "0 is off");
    check(!parse_armed("off"), "off is off");
    check(!parse_armed("no"), "no is off");
    check(parse_armed("1"), "1 arms the native down");
    check(parse_armed("on"), "on arms the native down");
    check(parse_armed("2"), "a value that is not an off word arms it");
    check(parse_armed(" 1"), "a leading space is not an off word: the value is read literally");

    // With no HYPER_QWEN4_CPU_DOWN in the environment the predicate must say no on every machine, AVX2 or not:
    // that is the bit-compatibility promise the default carries.  A type that is not IQ4_XS and a reduction that
    // is not whole 256-value blocks keep ggml's vec_dot too, whatever the arm says.
    check(!hyper::cpu_expert_iq4xs_down(23, 512), "unset arm keeps ggml even for IQ4_XS on AVX2");
    check(!hyper::cpu_expert_iq4xs_down(12, 512), "Q4_K down keeps ggml");
    check(!hyper::cpu_expert_iq4xs_down(20, 512), "IQ4_NL down keeps ggml");
    check(!hyper::cpu_expert_iq4xs_down(23, 500), "a reduction that is not whole 256 blocks keeps ggml");

    // The source wiring, by file.  dev/ is found by walking up until the engine tree is there.
    const std::filesystem::path here = __FILE__;
    std::filesystem::path dev = here.parent_path();
    while (!dev.empty() && !std::filesystem::exists(dev / "src" / "hyper" / "arch" / "qwen4")) dev = dev.parent_path();
    const std::filesystem::path engine = dev / "src" / "hyper" / "arch" / "qwen4";
    const std::string header = read_source(engine / "experts" / "cpu_experts.hpp");
    const std::string cpp = read_source(engine / "experts" / "cpu_experts.cpp");
    check(!header.empty() && !cpp.empty(), "source: the header and the expert path are there");

    check_has(header, "HYPER_QWEN4_CPU_DOWN", "header: the arm is named HYPER_QWEN4_CPU_DOWN");
    check_has(header, "cpu_expert_iq4xs_down", "header: the dispatch predicate is declared");
    check_has(cpp, "bool cpu_expert_iq4xs_down(int d_type, int n_ff) noexcept",
              "source: the predicate is defined here");
    check_has(cpp, "hyper_cpu_avx2_ok()", "source: a CPU without AVX2 keeps ggml's vec_dot");
    check_has(cpp, "d_type == 23", "source: a type that is not IQ4_XS keeps ggml's vec_dot");
    check_has(cpp, "n_ff % 256 == 0", "source: a reduction that is not whole 256 blocks keeps ggml's vec_dot");

    // Both the blocking and the posted down stage take the native arm, and both keep the ggml fallback.  Reverting
    // either stage drops one of each and fails here.
    check_eq((long long) count_of(cpp, "hyper_iq256_rows_c(23, down"), 2,
             "source: both down stages call the native iq256_rows");
    check_eq((long long) count_of(cpp, "if (native_down)"), 2, "source: each down stage branches on the arm");
    check_eq((long long) count_of(cpp, "td->vec_dot(n_ff"), 2,
             "source: each down stage keeps ggml's vec_dot as the fallback");

    return hyper::test::report("cpu_down_test");
}
