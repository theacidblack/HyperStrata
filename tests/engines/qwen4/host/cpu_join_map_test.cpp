// tests/engines/qwen4/host/cpu_join_map_test.cpp - where a Qwen4 layer's CPU expert products are
// joined, and why the join cannot move any later than it already is.
//
// Why this law: the CPU is Qwen4's compensation lane, and its sum lands in fo_, the same buffer the
// card's shared and cached experts already wrote.  The only wait a decode token may take on that job
// is the join that puts it in fo_ before the layer's own tail reads fo_ (hc_combine_norm_q8 / hc_combine
// in model/block.cpp).  Everything the fix for overlap needs to know is an ORDER, not a number:
//
//   1. moe_add() joins the posted job, then queues the H2D copy, then the axpy into fo_.  A join after
//      the copy would read rows the workers are still writing; an axpy before the join would add a
//      partial sum (a wrong answer, not a slow one).
//   2. The card lane (moe_card_seam / moe_card_eager, the decode default: HYPER_QWEN4_MIXED_ROUTE is on)
//      computes its CPU set from this layer's own miss list and starts it after the small `landed` copy
//      alone.  It takes no stream drain: the card's expert launches are queued behind that copy on the
//      same stream and are deliberately never waited for, so the host's products run beside them.  A
//      drain there would serialize the two lanes and is the defect this test exists to catch.
//   3. moe() posts the early job (cpu_experts_post, HYPER_QWEN4_CPU_POST default on) BEFORE the split
//      lane's copy/launch block and before the cached experts' launch(): the products overlap the host's
//      own staging and the card's work.  Moving the post after either would hide nothing.
//   4. layer() calls moe_add() before layer_tail(), and layer_tail() is what consumes fo_.  That pair is
//      the last legal join point in the engine; a deferred join would have to reach past a launch that
//      already reads fo_, so it is refused by construction, not by taste.
//   5. cpu_experts.hpp keeps one posted job at a time ("one batch at a time"), so a second layer cannot
//      be posted before this one is joined: the cross-layer deferral is not merely unwritten, it is
//      forbidden by the pool's contract.
//
// Host only: no card, no driver, no model.  The body reads the unit's own sources.
#include "runtime/engine/experts/cpu_post.hpp"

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
        if (std::filesystem::is_regular_file(p, ec)) p = p.parent_path();
        for (int up = 0; up < 12 && !p.empty(); ++up) {
            const std::filesystem::path candidate = p / "runtime/engine/experts/moe.cpp";
            if (std::filesystem::is_regular_file(candidate, ec)) return p;
            const std::filesystem::path nested = p / "src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp";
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

// The text between two markers, or an empty string when either is missing.  The marker itself is kept.
std::string between(const std::string& text, const std::string& open, const std::string& close) {
    const std::size_t a = text.find(open);
    if (a == std::string::npos) return {};
    const std::size_t b = text.find(close, a + open.size());
    if (b == std::string::npos) return text.substr(a);
    return text.substr(a, b - a);
}

// Where `needle` sits in `body`, or -1.  Two calls in one body are a defect for this file: every law
// below names one occurrence, and a second one would make the position meaningless.
long long at(const std::string& body, const std::string& needle) {
    const std::size_t p = body.find(needle);
    return p == std::string::npos ? -1 : (long long) p;
}

bool has(const std::string& body, const std::string& needle) { return body.find(needle) != std::string::npos; }

}  // namespace

int main() {
    std::printf("cpu_join_map_test\n");

    // --- the posting plan: the early post is the decode default, and its control arm keeps the deferral.
    {
        const auto d = hyper::cpu_post::plan(true, false, false, 1, 8, false, true);
        check(d.defer && d.early, "cpu_post::plan: a 1-row decode layer posts early (defer and early)");
        const auto ctl = hyper::cpu_post::plan(true, false, false, 1, 8, false, false);
        check(ctl.defer && !ctl.early, "cpu_post::plan: =0 keeps the deferred join, drops only the early post");
        const auto block = hyper::cpu_post::plan(true, true, false, 1, 8, false, true);
        check(!block.defer && !block.early, "cpu_post::plan: a block pass keeps the blocking path");
        const auto halves = hyper::cpu_post::plan(true, false, false, 1, 8, true, true);
        check(!halves.defer, "cpu_post::plan: a window's two halves keep the blocking path");
        check(hyper::cpu_post::parse_armed(nullptr) && hyper::cpu_post::parse_armed(""),
              "cpu_post: unset and empty arm the early post");
        check(!hyper::cpu_post::parse_armed("0") && !hyper::cpu_post::parse_armed("off") &&
                  !hyper::cpu_post::parse_armed("no"),
              "cpu_post: only 0/off/no is the control arm");
    }

    const std::filesystem::path unit = find_unit();
    if (unit.empty()) {
        std::printf("  source tree not found; source-shape checks skipped (set HYPER_SOURCE_DIR)\n");
        if (g_fail) {
            std::printf("cpu_join_map_test: %d of %d failed\n", g_fail, g_checks);
            return 1;
        }
        std::printf("cpu_join_map_test: %d checks, all passed\n", g_checks);
        return 0;
    }

    std::string moe, block_src, decode, cpu_hpp;
    const bool read_all = read_file(unit / "runtime/engine/experts/moe.cpp", moe) &&
                          read_file(unit / "model/block.cpp", block_src) &&
                          read_file(unit / "runtime/engine/decode.cpp", decode) &&
                          read_file(unit / "experts/cpu_experts.hpp", cpu_hpp);
    check(read_all, "read moe.cpp, block.cpp, decode.cpp and cpu_experts.hpp");
    if (!read_all) {
        std::printf("cpu_join_map_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }

    // --- 1. moe_add(): join -> H2D copy -> axpy into fo_, and no stream drain.
    {
        const std::string body = between(moe, "void Engine::moe_add(int n) {", "void Engine::moe_pipeline_drain() {");
        check(!body.empty(), "moe_add() body found");
        const long long join = at(body, "cpu_experts_join(");
        const long long copy = at(body, "cudaMemcpyAsync(d_cpu_, src,");
        const long long add = at(body, "axpy(src, 1.f, fo_,");
        check(join >= 0 && copy >= 0 && add >= 0, "moe_add(): the join, the H2D copy and the axpy are all present");
        check(join >= 0 && copy > join, "moe_add(): the H2D copy is queued after the join (never reads live rows)");
        check(copy > join && add > copy, "moe_add(): the axpy into fo_ follows the copy (a whole sum, in order)");
        check(!has(body, "cudaStreamSynchronize(") && !has(body, "cudaDeviceSynchronize("),
              "moe_add(): the sum's add is enqueued, not drained");
        check(has(body, "pipe_job_ != 0") && has(body, "pipe_out_"),
              "moe_add(): a piped job's slot is the source, its own slot 0 is the copy's");
    }

    // --- 2. the card lane: the CPU set is this layer's miss list, behind the landed copy alone.
    {
        const std::string seam = between(moe, "int Engine::moe_card_seam(", "// The captured post half:");
        check(!seam.empty(), "moe_card_seam() body found");
        const long long misses = at(seam, "mixed_pick_misses(");
        const long long landed = at(seam, "cudaEventQuery(g_mixed.landed)");
        const long long cpu = at(seam, "cpu_experts(");
        check(misses >= 0 && landed >= 0 && cpu >= 0,
              "moe_card_seam(): the miss list, the landed poll and the CPU call are all present");
        check(landed >= 0 && misses > landed, "moe_card_seam(): the misses are read from the landed copy");
        check(cpu > misses, "moe_card_seam(): the CPU set is this layer's own miss list");
        check(!has(seam, "cudaStreamSynchronize(") && !has(seam, "cudaDeviceSynchronize("),
              "moe_card_seam(): no stream drain, so the card's experts run beside the CPU work");
        check(!has(seam, "moe_card_post(") && !has(seam, "axpy("),
              "moe_card_seam(): the sum's add is the caller's (moe_card_post), not the seam's");
    }
    {
        const std::string body = between(moe, "bool Engine::moe_card_eager(", "}  // namespace hyper");
        check(!body.empty(), "moe_card_eager() body found");
        const long long landed = at(body, "cudaEventQuery(g_mixed.landed)");
        const long long cpu = at(body, "cpu_experts(");
        const long long add = at(body, "moe_add(n);");
        check(landed >= 0 && cpu > landed && add > cpu,
              "moe_card_eager(): the CPU products start behind the landed copy and are joined in moe_add()");
        check(!has(body, "cudaStreamSynchronize(") && !has(body, "cudaDeviceSynchronize("),
              "moe_card_eager(): no stream drain around the CPU lane");
        check(has(body, "mixed_pick_misses("), "moe_card_eager(): the CPU set is the card's miss list");
    }

    // --- 3. moe(): the early post is issued before the split lane and before the cached launch().
    {
        const std::string body = between(moe, "bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {",
                                         "// The CPU's experts of n tokens into the routed experts' sum");
        check(!body.empty(), "moe() body found");
        const long long post = at(body, "cpu_experts_post(");
        const long long split = at(body, "if (n_split > 0) {");
        const long long launch = at(body, "const std::function<void()> launch = [&]");
        const long long early = at(body, "if (early_post && n_host > 0) do_post(prepare(), Clock::now());");
        check(post >= 0 && early >= 0, "moe(): the posted path and the early post are both present");
        check(split >= 0 && early < split, "moe(): the early post is issued before the split lane's copies and launches");
        check(launch >= 0 && early < launch, "moe(): the early post is issued before the cached experts' launch()");
        check(has(body, "const cpu_post::Plan post_plan = cpu_post::plan(moe_pipeline_, block_pass_,"),
              "moe(): the post's place comes from cpu_post::plan(), not from a second rule");
    }

    // --- 4. layer() joins before layer_tail(), and layer_tail() is what consumes fo_.
    {
        const std::string layer = between(decode, "void Engine::layer(int il, int n) {", "// The tokens of a window of t");
        check(!layer.empty(), "Engine::layer() body found");
        const long long moe_call = at(layer, "if (moe(L, il, n)) moe_add(n);");
        const long long tail = at(layer, "layer_tail(L, il, n);");
        check(moe_call >= 0 && tail > moe_call, "layer(): moe_add() is joined before layer_tail() is called");

        const std::string tail_body = between(block_src, "void Qwen4::layer_tail(", "// The final mixer:");
        check(!tail_body.empty(), "Qwen4::layer_tail() body found");
        const long long fuse = at(tail_body, "hc_merge_inject_norm(r_, fo_");
        const long long combine_norm = at(tail_body, "hc_combine_norm_q8(r_, fo_");
        const long long combine = at(tail_body, "hc_combine(r_, fo_");
        check(combine >= 0, "layer_tail(): the plain write-back reads fo_ (hc_combine(r_, fo_))");
        check(fuse >= 0 && combine_norm >= 0 && fuse < combine_norm && combine_norm < combine,
              "layer_tail(): the fused twins read fo_ first, the plain write-back is the fallback");
        check(tail > moe_call,
              "layer_tail() consumes fo_ in the same layer, so the join cannot move past it");
    }

    // --- 5. the pool's one-job contract: the reason a cross-layer post is forbidden, not merely absent.
    {
        check(has(cpu_hpp, "one batch at a time") &&
                  has(cpu_hpp, "a posted job is not joined, no run() and no other post() may start"),
              "cpu_experts.hpp: one posted job at a time, so a CPU job never outlives one layer's moe_add()");
        const std::string add_body = between(moe, "void Engine::moe_add(int n) {", "void Engine::moe_pipeline_drain() {");
        check(has(add_body, "pipe_job_ = 0;"),
              "moe_add(): a joined job is cleared, so the next layer may post");
    }

    if (g_fail) {
        std::printf("cpu_join_map_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("cpu_join_map_test: %d checks, all passed\n", g_checks);
    return 0;
}
