// tests/engines/qwen4/host/host_path_test.cpp - the host path between two decode steps.
//
// The decode step was 30 ms and 16 percent of the wall clock was lost between steps, on the host:
// pick() over 248,320 logits, show() and the slot bookkeeping, none of it inside DEV_STEPS.  The
// arm HYPER_QWEN4_HOST_PATH replaces the sampler's heap with one traversal that keeps the k best
// against a float bound, at the same tie rule and in the same order, so the chosen token is the one
// the heap chose.  =0 restores the heap element for element.  This test fails when the arm is
// removed, when the default stops being on, when the one-pass scan grows a second pass or a heap,
// when it copies the vocabulary, or when the token sink is moved off the calling thread.
//
// Host only: the two engine sources are read as text.  No card, no driver, no model.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool has(const std::string& text, const std::string& what) {
    return text.find(what) != std::string::npos;
}

int count_of(const std::string& text, const std::string& what) {
    int n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

// The body of a function, from its definition to `end`; empty when either marker is missing.
std::string body(const std::string& text, const std::string& start, const std::string& end) {
    const size_t a = text.find(start);
    if (a == std::string::npos) return {};
    const size_t b = text.find(end, a + start.size());
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

}  // namespace

int main() {
    std::printf("host_path_test\n");
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path cli = dev / "src/hyper/arch/qwen4/runtime/cli";

    std::string cpp, hpp, defaults;
    check(read_file(cli / "session.cpp", cpp), "session.cpp is readable");
    check(read_file(cli / "session.hpp", hpp), "session.hpp is readable");
    check(read_file(cli / "defaults.hpp", defaults), "defaults.hpp is readable");
    if (cpp.empty() || hpp.empty() || defaults.empty()) {
        std::printf("host_path_test: %d checks, %d FAIL\n", g_checks, g_fail);
        return 1;
    }

    // The arm: one compiled constant, default on, one environment read, and the =0 control.
    check(has(defaults, "kEnvHostPathDefault = true;"),
          "kEnvHostPathDefault is one bool constant, on, in runtime/cli/defaults.hpp");
    check(has(cpp, "hyper::cli::kEnvHostPathDefault"), "session.cpp takes the shared compiled default");
    check(has(cpp, "HYPER_QWEN4_HOST_PATH"), "the arm reads HYPER_QWEN4_HOST_PATH");
    check(has(cpp, "std::strcmp(v, \"0\") == 0") && has(cpp, "std::strcmp(v, \"off\") == 0") &&
              has(cpp, "std::strcmp(v, \"no\") == 0"),
          "=0 (and off/no) restores the heap");
    check(has(cpp, "bool host_path_on()") && has(cpp, "static const bool on = []"),
          "the arm is read once through one function");

    // 1. The one-pass scan: one traversal of the vocabulary, a float bound in the loop, no heap.
    const std::string scan = body(cpp, "bool Sampler::frontier_scan(", "// The heap this unit sampled from");
    check(!scan.empty(), "frontier_scan() is found");
    check(count_of(scan, "for (int i = 0; i < n_vocab; ++i)") == 1,
          "the scan reads the row in exactly one traversal");
    check(has(scan, "if (full && !(v > bound)) continue;"),
          "a token is rejected by one compare with the k-th's logit");
    check(!has(scan, "push_heap") && !has(scan, "pop_heap") && !has(scan, "sort_heap"),
          "the scan keeps no heap");
    check(has(scan, "std::sort(cand_.begin(), cand_.end(), by_logit);"),
          "only the k are ordered, never the vocabulary");
    check(!has(scan, "pen_.assign") && !has(scan, "sel_logits_"),
          "the scan copies no vocabulary-sized row");
    check(has(scan, "std::isnan(v) || v > 0.f"),
          "a NaN or a +inf is still poison and a -inf still no candidate");

    // 2. The control arm keeps the heap, and the whole file has one pass per arm and no more.
    const std::string heap = body(cpp, "bool Sampler::frontier_heap(", "int Sampler::pick(");
    check(!heap.empty(), "frontier_heap() is found");
    check(has(heap, "std::push_heap") && has(heap, "std::sort_heap"),
          "=0 keeps the heap that was sampled from before");
    check(count_of(cpp, "for (int i = 0; i < n_vocab; ++i)") == 2,
          "one traversal an arm: the sampler did not gain a second pass");

    // 3. The tail is shared and unchanged: one dispatch, one draw, the same greedy path.
    const std::string pick = body(cpp, "int Sampler::pick(", "bool Sampler::nonfinite()");
    check(!pick.empty(), "pick() is found");
    check(has(pick, "host_path_on() ? frontier_scan(logits, n_vocab, k) : frontier_heap(logits, n_vocab, k)"),
          "pick() takes the scan by default and the heap on =0");
    check(has(pick, "hyper::most_likely(logits, n_vocab)"),
          "temperature 0 still takes the most likely token");
    check(count_of(cpp, "std::discrete_distribution<size_t>") == 1,
          "one draw path, shared by both arms");
    check(has(hpp, "bool frontier_scan(const float* logits, int n_vocab, std::size_t k);") &&
              has(hpp, "bool frontier_heap(const float* logits, int n_vocab, std::size_t k);"),
          "both frontiers are declared on the Sampler");

    // 4. The sink stays on the calling thread: no worker, no queue, and show() before the next pick.
    check(!has(hpp, "std::thread") && !has(cpp, "std::thread") && !has(hpp, "std::async"),
          "no worker thread carries the token off the step");
    check(has(hpp, "(more = show(t))"), "a verified token is shown in the window's own loop");
    const size_t shown = hpp.find("(more = show(t))");
    const size_t next = hpp.find("t = pick(engine.logits_of(++right));", shown);
    check(shown != std::string::npos && next != std::string::npos,
          "the sink is called before the next row is sampled, in that order");

    std::printf("host_path_test: %d checks, %d FAIL\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
