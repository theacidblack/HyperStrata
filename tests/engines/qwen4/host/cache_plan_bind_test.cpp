// tests/engines/qwen4/host/cache_plan_bind_test.cpp - a sequence bind is a pointer swap, not a re-derivation.
//
// alloc_caches() ran inside the per-layer, per-row loop of a batched call (runtime/engine/graphs.cpp, hold()), and
// it re-derived every layer's cache shape and printed a line a block on every bind.  The shape is now a plan the
// first bind derives and every later bind replays.  These are the laws that fail if that is reverted:
//
//   1. install() points request i at the sequence's granted buffer i, in the plan's order;
//   2. a second bind of the same sequence installs exactly the pointers the first one did, and derives nothing;
//   3. binding A, then B, then A again gives A the same pointers both times;
//   4. a granted list shorter than the plan is refused, never a null pointer in a Block field;
//   5. the arm is off unless HYPER_QWEN4_FAST_BIND=1;
//   6. alloc_caches() derives only when the plan is not ready, and install_caches() never derives.
//
// Host only: one header, one environment rule and two engine sources read as text.  No card, no model.
#include "runtime/cache_plan.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using hyper::qwen4::CachePlan;
using hyper::qwen4::CacheRequest;
using hyper::qwen4::CacheSlot;

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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

// The body of a function, from its definition to `end`.
std::string body(const std::string& text, const std::string& start, const std::string& end) {
    const size_t a = text.find(start);
    if (a == std::string::npos) return {};
    const size_t b = text.find(end, a + start.size());
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

// The shape four layers would ask for, in the order the unit asks: two KV pairs, an indexer pool, the state span
// of a gated delta net, and the per-layer embedding's two sequence buffers.
CachePlan derived_plan() {
    CachePlan plan;
    plan.add(0, CacheSlot::kKQuants, 6336, 1, -1, "the attention cache");
    plan.add(0, CacheSlot::kKQscales, 16, 1, -1, "the attention cache");
    plan.add(0, CacheSlot::kIdxPool, 11534336, 0, -1, "qwen4 indexer cache");
    plan.span(0, 0, 4096);
    plan.add(1, CacheSlot::kKQuants, 6336, 1, -1, "the attention cache");
    plan.add(1, CacheSlot::kKQscales, 16, 1, -1, "the attention cache");
    plan.add(1, CacheSlot::kIdxPool, 11534336, 0, -1, "qwen4 indexer cache");
    plan.add(1, CacheSlot::kPleHist, 294912, 0, -1, "qwen4 ple history");
    plan.add(1, CacheSlot::kPleRing, 1048576, 0, -1, "qwen4 ple ring");
    plan.derived();
    return plan;
}

}  // namespace

int main() {
    std::printf("cache_plan_bind_test\n");

    // Somewhere real to point at: one granted list a sequence, sized as the plan asks.
    static char seq_a[8][64];
    static char seq_b[8][64];
    std::vector<void*> a, b;
    for (int i = 0; i < 8; ++i) {
        a.push_back(seq_a[i]);
        b.push_back(seq_b[i]);
    }

    const CachePlan plan = derived_plan();

    // 5. The arm, and only its own value: unset, 0 and anything but 1 keep the derive-per-bind path.
    check(!hyper::qwen4::fast_bind_armed(nullptr), "HYPER_QWEN4_FAST_BIND unset is the derive-per-bind path");
    check(!hyper::qwen4::fast_bind_armed(""), "an empty HYPER_QWEN4_FAST_BIND keeps the old path");
    check(!hyper::qwen4::fast_bind_armed("0"), "HYPER_QWEN4_FAST_BIND=0 keeps the old path");
    check(hyper::qwen4::fast_bind_armed("1"), "HYPER_QWEN4_FAST_BIND=1 is the pointer-swap bind");

    // The shape: eight requests at the addresses the derive pass asked for, and one state span.
    check(plan.ready(), "a derived plan is ready");
    check(plan.derives() == 1, "the derive path counted exactly one derivation");
    check(plan.requests().size() == 8, "the plan holds one request a buffer the shape asks for");
    check(plan.spans().size() == 1, "the plan holds the gated delta net's state span");
    check(plan.requests()[2].slot == CacheSlot::kIdxPool && plan.requests()[2].per == 0,
          "a seq_alloc request is marked per == 0 (the indexer cache)");
    check(plan.requests()[0].slot == CacheSlot::kKQuants && plan.requests()[0].per == 1 &&
              plan.requests()[0].slab_plane == -1,
          "a kv_alloc request keeps its row bank (per > 0) and names no slab plane");
    check(plan.requests()[6].slot == CacheSlot::kPleHist && plan.requests()[7].slot == CacheSlot::kPleRing,
          "the PLE history and ring are requests of the plan, so a bind replays them too");

    // 1. install(): request i is the sequence's buffer i, in the plan's order, and never another request's.
    const std::vector<void*> first = plan.install(a);
    bool order_kept = first.size() == a.size();
    for (size_t i = 0; i < first.size() && order_kept; ++i) order_kept = first[i] == a[i];
    check(order_kept, "the first bind installs request i at the sequence's buffer i, in the plan's order");

    // 2. A second bind of the same sequence: the same pointers, and no second derivation.
    const std::vector<void*> second = plan.install(a);
    check(second == first, "a second bind of the same sequence installs the pointers the first one did");
    check(plan.derives() == 1, "a second bind performs zero shape derivations");

    // 3. A, then B, then A again: A's pointers are the same both times, and B's are its own.
    const std::vector<void*> other = plan.install(b);
    const std::vector<void*> back = plan.install(a);
    check(other != first, "another sequence gets its own buffers, not the first sequence's");
    check(back == first, "binding A, then B, then A again gives A the same pointers both times");
    check(plan.derives() == 1, "a bind of three switches derives nothing");

    // The replay order is the plan's: no bind can ask the allocator differently from the derive pass.
    check(plan.requests().size() == 8 && plan.requests()[0].slot == CacheSlot::kKQuants &&
              plan.requests()[7].slot == CacheSlot::kPleRing,
          "the request order is the shape's, unchanged by every bind");

    // 4. Fewer buffers than requests is a refusal, never a null pointer in a Block field.
    bool threw = false;
    try {
        plan.install(std::vector<void*>(a.begin(), a.begin() + 3));
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "a granted list shorter than the plan is refused, not installed");

    // 6. The engine's own two halves: alloc_caches() derives only when the plan is not ready, and the bind never
    //    derives.  Read as text, because the bodies need a card.
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path model = dev / "src/hyper/arch/qwen4/model";

    std::string qwen4;
    check(read_file(model / "qwen4.cpp", qwen4), "model/qwen4.cpp is readable");
    if (!qwen4.empty()) {
        const std::string alloc = body(qwen4, "void Qwen4::alloc_caches()", "void Qwen4::derive_caches()");
        check(has(alloc, "!plan_.ready()"), "alloc_caches() derives only when the plan is not ready");
        check(has(alloc, "derive_caches();"), "alloc_caches() still reaches the derive path");
        check(has(alloc, "install_caches();"), "alloc_caches() always installs the sequence's pointers");
        const std::string derive = body(qwen4, "void Qwen4::derive_caches()", "void Qwen4::install_caches()");
        check(has(derive, "plan_.reset()"), "the derive path forgets the last shape before it writes the new one");
        check(has(derive, "plan_.derived()"), "the derive path counts itself");
        const std::string install = body(qwen4, "void Qwen4::install_caches()", "void Qwen4::set_cache(");
        check(!has(install, "derive_caches"), "install_caches() never re-derives the shape");
        check(!has(install, "fprintf"), "install_caches() prints nothing: the report stays on the derive path");
        check(has(derive, "fprintf"), "the derive path keeps the per-block report reachable");
        check(has(install, "plan_.install("), "the bind goes through the one install() the derive path uses");
    }

    std::printf("cache_plan_bind_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
