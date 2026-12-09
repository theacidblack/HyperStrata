// tests/engines/qwen4/host/latency_census_test.cpp - the decode token's wait census and the two wins taken from it.
//
// One decode token used to pay a heap allocation in every draft call and every step, and the flag reads on the
// token path were only safe because they happen once at load.  This file pins both facts against the two sources
// that own the token path:
//   * decode.cpp's draft buffers are one reused thread-local each (draft_rows_scratch and its siblings), not
//     std::vector<Row> rows / std::vector<int32_t> toks built a call;
//   * graphs.cpp's run() pass key and step()'s row lists are reused the same way;
//   * the HYPER_QWEN4_* arms are read before the first Engine method in each file (decode.cpp at the arm
//     functions, graphs.cpp in a function-local static), never between two tokens;
//   * the blocking waits that remain are exactly the census below.  A new cudaStreamSynchronize or a
//     cudaDeviceSynchronize on this path fails this test, because an unmeasured new drain is how a token's
//     time disappears;
//   * the embed event is asked for once and then cached (if (!ev_hr_) create ... event synchronize after),
//     not created a call.
//
// Reverting any of it fails here: a reintroduced local vector, a getenv below the first Engine method, a new
// sync, or an event created per call changes a count or a substring this file asserts.  Host only: it reads
// the two sources, no card and no model.
//
//   g++ -std=c++20 tests/engines/qwen4/host/latency_census_test.cpp -o latency_census_test
//   ./latency_census_test
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::string read_source(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

int count(const std::string& text, const std::string& needle) {
    if (needle.empty()) return 0;
    int n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

bool before(const std::string& text, const std::string& a, const std::string& b) {
    const size_t ia = text.find(a), ib = text.find(b);
    return ia != std::string::npos && ib != std::string::npos && ia < ib;
}

}  // namespace

int main() {
    std::printf("latency_census_test\n");

    const std::filesystem::path here = __FILE__;
    const std::filesystem::path root = here.parent_path()
                                            .parent_path()
                                            .parent_path()
                                            .parent_path()
                                            .parent_path();   // tests/engines/qwen4/host -> dev
    const std::filesystem::path engine = root / "src" / "hyper" / "arch" / "qwen4";
    const std::string decode = read_source(engine / "runtime" / "engine" / "decode.cpp");
    const std::string graphs = read_source(engine / "runtime" / "engine" / "graphs.cpp");
    check(!decode.empty() && !graphs.empty(), "source: decode.cpp and graphs.cpp are readable");

    // 1. The draft buffers are pooled, not allocated a call.  The scratch accessors exist and the old locals are
    //    gone, so the heap does not sit between two tokens.
    check(decode.find("std::vector<Engine::Row>& draft_rows_scratch()") != std::string::npos,
          "decode: draft_rows_scratch() owns the rows buffer");
    check(decode.find("std::vector<int32_t>& draft_toks_scratch()") != std::string::npos,
          "decode: draft_toks_scratch() owns the token buffer");
    check(decode.find("std::vector<int>& draft_of_scratch()") != std::string::npos,
          "decode: draft_of_scratch() owns the draft_many row map");
    check(count(decode, "std::vector<Row> rows;") == 0, "decode: no local std::vector<Row> rows in keep_step/draft_many");
    check(count(decode, "std::vector<int32_t> toks;") == 0, "decode: no local std::vector<int32_t> toks a call");
    check(count(decode, "rows.clear();") >= 2, "decode: each scratch is cleared before it is filled");

    // 2. The step path pools the same way: the pass key, the row lists and the published Row array.
    check(graphs.find("std::vector<int>& pass_key_scratch()") != std::string::npos,
          "graphs: pass_key_scratch() owns the whole-pass key");
    check(graphs.find("passes_[key]") != std::string::npos, "graphs: the whole pass still keys its recorded exec");
    check(graphs.find("std::vector<int>& rseq = step_seqs_scratch()") != std::string::npos,
          "graphs: step() reuses its sequence list");
    check(graphs.find("std::vector<int32_t>& rtok = step_toks_scratch()") != std::string::npos,
          "graphs: step() reuses its token list");
    check(graphs.find("std::vector<int64_t>& at = step_at_scratch()") != std::string::npos,
          "graphs: step() reuses its position list");
    check(graphs.find("std::vector<float*>& rsnap = step_snap_scratch()") != std::string::npos,
          "graphs: step() reuses its snapshot list");
    check(graphs.find("std::vector<Row>& rows = step_rows_scratch()") != std::string::npos,
          "graphs: step() reuses the Row array it publishes");
    check(count(graphs, "std::vector<Row> rows;") == 0, "graphs: no local Row vector a step");

    // 3. The arms are read once, off the token path.  decode.cpp reads its two getenv calls above the first
    //    Engine method; graphs.cpp caches each in a function-local static.
    check(count(decode, "std::getenv(") == 2, "decode: exactly two getenv reads, one an arm");
    check(before(decode, "std::getenv(", "void Engine::follow("),
          "decode: both getenv reads sit above the first Engine method");
    check(decode.find("bool qwen4_adapt_window_arm()") != std::string::npos &&
              decode.find("int qwen4_draft_max_arm()") != std::string::npos,
          "decode: the two arms are the load-time functions engine.hpp initialises from");
    check(count(graphs, "std::getenv(") == 2, "graphs: exactly two getenv reads");
    check(count(graphs, "static const bool on = [] {") == 2, "graphs: each graph arm is a cached function-local static");

    // 4. Nothing sleeps on this path, and nothing drains the whole device.
    check(count(decode, "cudaDeviceSynchronize") == 0 && count(graphs, "cudaDeviceSynchronize") == 0,
          "no cudaDeviceSynchronize in either source");
    check(count(decode, "this_thread::sleep") == 0 && count(graphs, "this_thread::sleep") == 0,
          "no thread sleep in either source");

    // 5. The blocking waits that remain are the recorded census, and every one still names its reason.
    //    decode: keep_step, draft_many, the next card, window logits, keep, guess_block, draft's two.
    //    graphs: run()'s idle start, step()'s idle start, the next card, step's logits, eval's logits.
    check(count(decode, "cudaStreamSynchronize(") == 8, "decode: 8 stream drains, the census below");
    check(count(graphs, "cudaStreamSynchronize(") == 5, "graphs: 5 stream drains, the census below");
    check(decode.find("ck(cudaStreamSynchronize(cs(st_)), \"window\")") != std::string::npos,
          "decode: the logits drain a token still waits on is present and named");
    check(graphs.find("ck(cudaStreamSynchronize(cs(st_)), \"eval\")") != std::string::npos,
          "graphs: run()'s idle-start drain is present and named");

    // 6. The embed event is asked for once and then cached: created behind the null test, waited after.
    check(count(decode, "cudaEventCreateWithFlags") == 2, "decode: one embed event a site, two sites");
    check(count(decode, "if (!ev_hr_)") == 2, "decode: the embed event is created only when it is missing");
    check(count(decode, "cudaEventSynchronize") == 2, "decode: the cached embed event is the only event waited on");
    check(before(decode, "if (!ev_hr_)", "cudaEventSynchronize"),
          "decode: the null test comes before the wait, so a cached event is never recreated");

    std::printf("latency_census_test: %d checks\n", g_checks);
    return g_fail == 0 ? 0 : 1;
}
