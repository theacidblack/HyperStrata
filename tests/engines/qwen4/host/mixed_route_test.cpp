// tests/engines/qwen4/host/mixed_route_test.cpp - Qwen4's mixed expert layer: the card takes the resident picks
// and the host receives only the misses.
//
// card_route_layer() asks for a layer whose every routed expert is in VRAM, and on an 8 GB card no layer of this
// model ever is: the cache holds a few dozen of a layer's 256 experts, so that gate was false for every layer and
// the card path never ran - 41 router fences a token at 11.2 ms of route wait.  HYPER_QWEN4_MIXED_ROUTE (the
// compiled default) keeps the router on the card for a layer with any resident expert, dispatches the resident
// picks from the card's own slot table, zeroes each miss's weight on the card, and hands the host only the list of
// picks that are not resident, with the count in its first word.
//
// Two halves, as device_route_test.cpp has:
//   - a truth table over qwen4::mixed_route_layer(), qwen4::mixed_pick_misses(), qwen4::mixed_write_list() and
//     qwen4::mixed_list_words() (experts/card_route.hpp): the card path does not depend on a fully resident layer,
//     the host copy carries only the misses with their count, and the order is the routing's own;
//   - a source half that fails when the lane is reverted: the flag and its compiled default, the mixed mark on the
//     layer, the on-card weight zeroing, the small copy, moe_sum()'s accumulation order and moe_add()'s place.
// Host only: no card, no driver, no model.
#include "runtime/engine/experts/card_route.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

using namespace hyper;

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
    // The sources are CRLF; the markers below are LF, so normalize once here.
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

int count_of(const std::string& text, const std::string& what) {
    int n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

// From a definition marker to the end marker; empty when either is missing.
std::string span(const std::string& text, const std::string& start, const std::string& end) {
    const size_t a = text.find(start);
    if (a == std::string::npos) return {};
    const size_t b = text.find(end, a + start.size());
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

constexpr int kNExpert = 256;
constexpr int kUsed = 8;
constexpr int kResident = 38;   // the cache's share of one layer on the 8 GB card

// A layer's slot table as qwen4::slot reads it: a slot pointer for a resident expert, null for a miss.
struct FakeSlots {
    const uint8_t* p[kNExpert] = {};
    FakeSlots() {
        for (int e = 0; e < kResident; ++e) p[e] = (const uint8_t*) (uintptr_t) (0x1000u + (unsigned) e * 0x100u);
    }
    const uint8_t* const* data() const { return p; }
};

constexpr float kWeights[kUsed] = {0.31f, 0.27f, 0.12f, 0.1f, 0.08f, 0.05f, 0.04f, 0.03f};

}  // namespace

int main() {
    std::printf("mixed_route_test\n");
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path eng = dev / "src/hyper/arch/qwen4";

    // 1. The gate: the card path no longer needs a layer that is wholly resident, and it still needs something.
    {
        FakeSlots s;
        check(!qwen4::card_route_layer(true, kNExpert, s.data(), 1, kUsed, 32, true),
              "the old gate is still false for a layer with 38 of 256 experts in VRAM");
        check(qwen4::mixed_route_layer(true, true, kNExpert, 1, kUsed, 32, kResident),
              "the mixed lane takes that same layer: the card path does not depend on a fully resident layer");
        check(!qwen4::mixed_route_layer(true, true, kNExpert, 1, kUsed, 32, 0),
              "no resident expert is no card work: the mixed lane leaves it to the host");
        check(!qwen4::mixed_route_layer(true, true, kNExpert, 1, kUsed, 32, kNExpert),
              "a wholly resident layer stays the old, whole-layer lane");
        check(!qwen4::mixed_route_layer(false, true, kNExpert, 1, kUsed, 32, kResident),
              "HYPER_QWEN4_MIXED_ROUTE=0 turns the lane off: the host route and its fence, byte for byte");
        check(!qwen4::mixed_route_layer(true, false, kNExpert, 1, kUsed, 32, kResident),
              "no slot table on the card is no mixed lane");
        check(!qwen4::mixed_route_layer(true, true, kNExpert, 8, kUsed, 32, kResident),
              "a call whose picks do not fit the card's sum rows is refused, as the old gate refuses it");
    }

    // 2. The host copy: only the picks that are not resident, in the routing's own order, count in the first word.
    {
        FakeSlots s;
        // A token's picks: 0, 1 resident; 200, 201 a miss; 2 resident; 210 a miss; 3 and 220 a miss.
        const int32_t ids[kUsed] = {0, 200, 1, 201, 2, 210, 3, 220};
        qwen4::MixedMiss miss[kUsed];
        const int n = qwen4::mixed_pick_misses(ids, kWeights, s.data(), kUsed, kUsed, miss, kUsed);
        check(n == 4, "four of the eight picks have no slot: the list holds four");
        check(miss[0].id == 200 && miss[1].id == 201 && miss[2].id == 210 && miss[3].id == 220,
              "the list keeps the routing's order (token, then place) and holds no resident pick");
        check(miss[0].row == 0 && miss[3].row == 0, "a miss carries the token it belongs to");
        check(miss[0].w == kWeights[1] && miss[1].w == kWeights[3] && miss[2].w == kWeights[5] &&
                  miss[3].w == kWeights[7],
              "a miss carries the weight the router gave it, unchanged");
        int32_t words[1 + qwen4::kMixedListPerMiss * kUsed] = {};
        qwen4::mixed_write_list(words, miss, n);
        check(qwen4::mixed_list_words(n) == 1 + 3 * n, "three words a miss after the count");
        check(words[0] == n, "the size is carried in the first word of the copy");
        check(words[1] == 200 && words[4] == 201 && words[7] == 210 && words[10] == 220,
              "the copied list holds the misses' ids in order");
        int32_t want = 0;
        std::memcpy(&want, &kWeights[1], sizeof want);
        check(words[2] == want, "a copied weight is bit-exact");
        check(words[3] == 0, "a copied row is the token's place in the call");
        // The misses of a call of two tokens keep each token's own order.
        const int32_t two[2 * kUsed] = {0, 200, 1, 201, 2, 210, 3, 220, 4, 5, 230, 6, 7, 240, 231, 241};
        const float w2[2 * kUsed] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
                                     1.f, 1.f, 1.f, 1.f};
        qwen4::MixedMiss m2[2 * kUsed];
        const int n2 = qwen4::mixed_pick_misses(two, w2, s.data(), 2 * kUsed, kUsed, m2, 2 * kUsed);
        check(n2 == 8 && m2[4].id == 230 && m2[4].row == 1 && m2[7].id == 241 && m2[7].row == 1,
              "a call of two tokens lists each token's misses in its own order");
    }

    // 3. A layer whose picks are all resident sends nothing to the host, and a repeat gives the same list.
    {
        FakeSlots s;
        const int32_t ids[kUsed] = {0, 1, 2, 3, 4, 5, 6, 7};
        qwen4::MixedMiss miss[kUsed];
        check(qwen4::mixed_pick_misses(ids, kWeights, s.data(), kUsed, kUsed, miss, kUsed) == 0,
              "no miss: the list is empty and the host is handed nothing");
        int32_t words[1 + qwen4::kMixedListPerMiss * kUsed] = {-7};
        qwen4::mixed_write_list(words, miss, 0);
        check(words[0] == 0, "an empty list still carries its count, zero, in the first word");
        const int32_t mixed_ids[kUsed] = {200, 1, 201, 2, 210, 3, 220, 4};
        qwen4::MixedMiss a[kUsed], b[kUsed];
        const int na = qwen4::mixed_pick_misses(mixed_ids, kWeights, s.data(), kUsed, kUsed, a, kUsed);
        const int nb = qwen4::mixed_pick_misses(mixed_ids, kWeights, s.data(), kUsed, kUsed, b, kUsed);
        bool same = na == nb;
        for (int i = 0; i < na && same; ++i) same = a[i].id == b[i].id && a[i].w == b[i].w && a[i].row == b[i].row;
        check(same, "the compaction is deterministic: a repeat gives the same list");
    }

    // 4. Source half: the engine's own copy of the lane is still wired.  Reverting it fails here.
    {
        std::string moe, kernels, defaults;
        check(read_file(eng / "runtime/engine/experts/moe.cpp", moe), "moe.cpp is readable");
        check(read_file(eng / "kernels/misc/kernels.cu", kernels), "kernels.cu is readable");
        check(read_file(eng / "runtime/cli/defaults.hpp", defaults), "defaults.hpp is readable");
        if (moe.empty() || kernels.empty() || defaults.empty()) {
            std::printf("mixed_route_test: %d checks, %d FAIL\n", g_checks, g_fail);
            return 1;
        }
        // The arm, its one compiled default, and the exact off form.
        check(has(defaults, "kEnvMixedRouteDefault = true;"),
              "kEnvMixedRouteDefault is one bool constant, on, in runtime/cli/defaults.hpp");
        check(has(moe, "HYPER_QWEN4_MIXED_ROUTE"), "the lane reads HYPER_QWEN4_MIXED_ROUTE");
        check(has(moe, "v[0] == '0' && v[1] == '\\0'"), "=0 is the exact off form");
        check(has(moe, "return cli::kEnvMixedRouteDefault;"), "unset returns the shared compiled default");
        check(has(moe, "bool mixed_route_arm()") && has(moe, "static const bool on = []"),
              "the arm is read once through one function");
        check(count_of(moe, "getenv(\"HYPER_QWEN4_MIXED_ROUTE\")") == 1,
              "one environment read: no second spelling of the arm");

        // The pass marks a mixed layer, and a mixed layer is not the graph path's layer (L.card == 1).
        const std::string cm = span(moe, "bool Engine::card_moe(int n)", "\n// moe()'s launches");
        check(!cm.empty(), "card_moe() is found");
        check(has(cm, "qwen4::mixed_route_layer(true, d_slots_ != nullptr, n_expert_, n, n_used_,"),
              "card_moe() asks the mixed gate for a layer the whole-layer gate refuses");
        check(has(cm, "moe_card() rebuilds it for this layer"),
              "card_moe() leaves the mixed layer's slot row to moe_card(), which knows the spare slot");
        check(has(cm, "L.card = 2;"), "the mixed lane marks the layer with its own state");

        // moe_card(): the picks and weights on the card, the misses zeroed there, a small copy, the CPU's list.
        // HYPER_QWEN4_GRAPH_SPLIT keeps today's body as moe_card_eager() and splits the lane into plan() (the
        // gates and slot row), pre() (route_card through moe_sum), seam() (the host poll and CPU experts) and
        // post() (moe_add).  The pins below follow the statements to the part that now owns each one.
        const std::string mcp = span(moe, "Engine::CardCut Engine::moe_card_plan(", "\n}\n");
        check(!mcp.empty(), "moe_card_plan() is found");
        check(has(mcp, "!qwen4::card_route_layer(card_route_arm(), n_expert_, L.slot.data(), n, n_used_,"),
              "the whole-layer gate is still asked first, so a resident layer takes its old path");
        check(has(mcp, "qwen4::mixed_route_layer(true, d_slots_ != nullptr, n_expert_, n, n_used_,"),
              "a layer short of VRAM is taken by the mixed gate instead of being demoted");
        check(has(mcp, "g_mixed.h_scale[e] = L.slot[(size_t) e] != nullptr ? 1.f : 0.f;"),
              "the residency row is 1 for a resident expert and 0 for a miss");
        const std::string mc = span(moe, "void Engine::moe_card_pre(", "\n}\n");
        check(!mc.empty(), "moe_card_pre() is found");
        check(has(mc, "route_card(il, n, d_ids_, d_wts_)"), "the router stays on the card for the layer");
        check(has(mc, "copy2(d_ids_, g_mixed.h_ids, rr, d_wts_, g_mixed.h_w, rr, st_)"),
              "the host's copy is the layer's picks alone, enqueued asynchronously");
        check(has(mc, "expert_weights(d_wts_, g_mixed.d_scale, d_ids_, rr, st_)"),
              "each miss's weight is zeroed on the card, by its own pick, against the residency row");
        const std::string ms = span(moe, "int Engine::moe_card_seam(", "\n}\n");
        check(!ms.empty(), "moe_card_seam() is found");
        check(has(ms, "qwen4::mixed_pick_misses(g_mixed.h_ids, g_mixed.h_w, L.slot.data(), rr, n_used_, miss, rr)"),
              "the host compacts the copy into the miss list, in the routing's own order");
        check(has(ms, "qwen4::mixed_write_list(g_mixed.h_list, miss, n_miss)"),
              "the list is written with its count in the first word");
        check(has(ms, "qwen4::kMixedListPerMiss * i"), "the list is read back as the three words a miss");
        check(has(ms, "cpu_experts(*workers_, host, n_host, n, (int) L.gu_type"),
              "the CPU serves the list exactly as moe() does");
        check(has(moe, "void Engine::moe_card_post(int n) { moe_add(n); }"),
              "its sum is added by moe_add(), the post body");
        // The one wait is the small copy's event, polled, never the router's fence or the layer's expert work.
        check(has(ms, "cudaEventQuery(g_mixed.landed)"), "the host polls the small copy's event alone");
        check(!has(ms, "cudaEventSynchronize") && !has(ms, "cudaMemcpy(h_rl_"),
              "the mixed layer takes no router fence and copies no scores");

        // 5. The sum order is unchanged: the misses are exact zeros inside moe_sum()'s own place order, and the
        // CPU's sum joins after it, at the point moe_add() has always been called.
        check(has(kernels, "for (int k = 0; k < n_used; ++k) s += w[first + k] * x[(first + k) * n + i];"),
              "moe_sum() accumulates the picks in ascending place order");
        check(has(kernels, "acc[size_t(blockIdx.y) * n + i] += s;"), "moe_sum() adds a token's sum once");
        const size_t zero = moe.find("expert_weights(d_wts_, g_mixed.d_scale");
        const size_t sum = moe.find("moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_)");
        const size_t add = moe.find("void Engine::moe_card_post(int n) { moe_add(n); }");
        check(zero != std::string::npos && sum != std::string::npos && add != std::string::npos,
              "the zeroing, the sum and the CPU's add are all in the lane");
        check(zero < sum, "a miss's weight is zero before the sum reads the weights, so it lands as an exact zero");
        check(sum < add, "the CPU's contributions are added after the card's sum, as moe() adds them");
        check(count_of(moe, "moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_)") == 2,
              "two call sites: the split's pre body and the retained eager fallback, one each");

        // 6. The fallback is the host route and its fence, kept whole.
        const std::string m = span(moe, "bool Engine::moe(Layer& L, int il, int n", "void Engine::moe_add(");
        check(has(m, "const auto fence = [&]()") && has(m, "const float* scores = h_rl_ + (size_t) (at + t) * n_expert_"),
              "moe() keeps its fence and its host route for every layer the mixed lane does not take");
        check(has(moe, "bool mixed_options_ok(") && has(moe, "if (block || recording || split || split_stage)"),
              "the options the lane cannot reproduce keep today's path instead");
        check(has(ms, "if (const uint8_t* p = pool_has(il, (int) e))"),
              "a miss's bytes come from the pool's slot when it is ready, as the prompt row loop takes them");
        check(has(ms, "pool_ahead(j, n, part, prefetch_k_)"),
              "the next layer's read-ahead is issued under this layer's work, as moe() issues it");
    }

    if (g_fail) {
        std::printf("mixed_route_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("mixed_route_test: %d checks, all passed\n", g_checks);
    return 0;
}
