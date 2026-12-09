// tests/engines/qwen4/model/qwen4_route_card_test.cpp - Qwen4's on-card route must be the host rule.
//
// route_card() has no host-callable instance without a loaded model, so this test holds the two halves the
// override is made of.  Host half: qwen4::route_experts(), the selector Qwen4::route() (moe_router()) runs, is
// checked against the repeated search it replaced on a fixed vector with a tie at the top-8 boundary, on a
// flat scoreboard, and on a non-finite score (which must take the general search, not the fast one).  Source
// half: the override is declared, defined, and passes route_rows() the gate 0 / scale 1 / no-bias / norm /
// no-w_scale argument set that is the same rule.  Reverting the override fails the source half.
//
// The second law is HYPER_QWEN4_CARD_ROUTE's gate, qwen4::card_route_layer() (experts/card_route.hpp): a layer
// whose every routed expert is in VRAM routes on the card and takes no fence, a layer one expert short keeps the
// host route and its fence, and the arm off is today's path exactly.  Held as a truth table over mixed residency,
// with the source half pinning the arm, the old gate and the fence counter.  Host only, no card, no model.
#include "model/qwen4_layout.hpp"
#include "runtime/engine/experts/card_route.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// The repeated search Qwen4::route() used before the one-pass form: every probability, then a full scan a pick.
void general(const float* logits, int n_expert, int n_used, int* ids, float* w, float* probs) {
    float mx = logits[0];
    for (int e = 1; e < n_expert; ++e) mx = std::max(mx, logits[e]);
    double all = 0.0;
    for (int e = 0; e < n_expert; ++e) all += probs[e] = std::exp(logits[e] - mx);
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;
    }
    const float denom = std::max(sum, 6.103515625e-5f);
    for (int k = 0; k < n_used; ++k) w[k] /= denom;
}

// NaN weights are the defined result of a non-finite score through the general search; NaN != NaN, so a plain
// vector compare would call equal results different.
bool same_weights(const float* a, const float* b, int n) {
    for (int k = 0; k < n; ++k) {
        if (std::isnan(a[k]) || std::isnan(b[k])) {
            if (!(std::isnan(a[k]) && std::isnan(b[k]))) return false;
        } else if (a[k] != b[k]) {
            return false;
        }
    }
    return true;
}

bool in_ids(const int* ids, int n, int want) {
    for (int k = 0; k < n; ++k)
        if (ids[k] == want) return true;
    return false;
}

std::string read_source(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using namespace hyper;
    std::printf("qwen4_route_card_test\n");

    constexpr int kNExpert = 256, kNUsed = 8;
    std::vector<float> logits((size_t) kNExpert), probs((size_t) kNExpert);
    std::vector<int> a((size_t) kNUsed), b((size_t) kNUsed);
    std::vector<float> wa((size_t) kNUsed), wb((size_t) kNUsed);

    // A fixed vector whose top 8 are experts 0..7, with expert 8 tied to expert 7 at the boundary: the host
    // rule keeps the lower expert (7) and leaves 8 out.
    for (int e = 0; e < kNExpert; ++e) logits[(size_t) e] = 4.f - 0.5f * (float) e;
    logits[8] = logits[7];
    for (int e = 0; e < kNExpert; ++e) probs[(size_t) e] = 0.f;
    general(logits.data(), kNExpert, kNUsed, b.data(), wb.data(), probs.data());
    qwen4::route_experts(logits.data(), kNExpert, kNUsed, a.data(), wa.data(), probs.data());
    check(a == b, "fixed vector: route_experts ids equal the repeated search");
    check(same_weights(wa.data(), wb.data(), kNUsed), "fixed vector: route_experts weights equal the repeated search");
    check(a[(size_t) 7] == 7 && !in_ids(a.data(), kNUsed, 8),
          "boundary tie: expert 7 wins the last place, expert 8 below the top-8 is out");
    check(std::fabs(wa[(size_t) 7] - wb[(size_t) 7]) == 0.f,
          "boundary tie: the kept weight is identical, not just close");

    // A flat scoreboard is the strongest tie: experts 0..7 in order.
    for (int e = 0; e < kNExpert; ++e) logits[(size_t) e] = 3.f;
    for (int e = 0; e < kNExpert; ++e) probs[(size_t) e] = 0.f;
    general(logits.data(), kNExpert, kNUsed, b.data(), wb.data(), probs.data());
    qwen4::route_experts(logits.data(), kNExpert, kNUsed, a.data(), wa.data(), probs.data());
    bool flat = a == b;
    for (int k = 0; k < kNUsed; ++k) flat = flat && a[(size_t) k] == k;
    check(flat, "flat scoreboard: experts 0..7 in order, as the repeated search chose them");

    // A non-finite score is not ordered by the fast path: it must fall back to the general search, whose ids are
    // the finite top 8 and whose weights are NaN (the sum crosses the NaN).  That is the host rule's answer.
    for (int e = 0; e < kNExpert; ++e) logits[(size_t) e] = 4.f - 0.5f * (float) e;
    logits[100] = std::nanf("");
    for (int e = 0; e < kNExpert; ++e) probs[(size_t) e] = 0.f;
    general(logits.data(), kNExpert, kNUsed, b.data(), wb.data(), probs.data());
    qwen4::route_experts(logits.data(), kNExpert, kNUsed, a.data(), wa.data(), probs.data());
    check(a == b && same_weights(wa.data(), wb.data(), kNUsed),
          "non-finite score: the general search's answer, ids and NaN weights alike");
    check(!in_ids(a.data(), kNUsed, 100), "non-finite score: the NaN expert is never picked");

    // The predicate the counter fix leaves behind: reachable closed form, checked as a truth table.
    const auto all_cached_sim = [](int n_moe, int cached, int eligible) {
        if (n_moe == 0) return true;
        return eligible >= 0 && cached == eligible;
    };
    check(all_cached_sim(0, 0, -1), "predicate: a dense engine has nothing to miss");
    check(!all_cached_sim(40, 0, -1), "predicate: no cache filled is not all-cached");
    check(!all_cached_sim(40, 2047, 2048), "predicate: one eligible expert short is not all-cached");
    check(all_cached_sim(40, 2048, 2048), "predicate: every eligible expert in a slot is all-cached");
    check(all_cached_sim(40, 39 * 256, 39 * 256),
          "predicate: an ineligible layer's experts are outside the denominator");

    // HYPER_QWEN4_CARD_ROUTE: the rule that keeps a decode layer's routing on the card.  A layer whose every
    // routed expert has a VRAM slot cannot send one to the host, so it needs no ids there; a layer one expert
    // short can, so it keeps the host route and the fence.  The arm off is today's path, exactly.
    {
        constexpr int kN = 4;
        std::vector<const uint8_t*> slot((size_t) kN, (const uint8_t*) 1);   // four resident experts
        const auto on_card = [&](bool arm, int rows, int used, int rows_cap, bool table) {
            return qwen4::card_route_layer(arm, kN, slot.data(), rows, used, rows_cap, table);
        };
        check(on_card(true, 2, 8, 32, true), "card route: every expert resident, arm on, room in the sum buffer: card");
        check(!on_card(false, 2, 8, 32, true),
              "card route: arm off is today's path, a resident layer still routes on the host");
        slot[2] = nullptr;
        check(!on_card(true, 2, 8, 32, true),
              "card route: one expert outside VRAM sends the layer back to the host route and its fence");
        slot[2] = (const uint8_t*) 1;
        check(!on_card(true, 2, 8, 8, true), "card route: more rows than the sum buffer holds stays on the host");
        check(!on_card(true, 0, 8, 32, true), "card route: no rows is not a card route");
        check(!on_card(true, 2, 8, 32, false), "card route: no slot table on the card is not a card route");
        check(!qwen4::card_route_layer(true, 0, slot.data(), 2, 8, 32, true), "card route: no experts is not a card route");
        check(!qwen4::card_route_layer(true, kN, nullptr, 2, 8, 32, true), "card route: no slot array is not a card route");
        // A layer at the cap is the card's: 4 tokens x 8 experts is 32 rows, the whole sum buffer.
        check(on_card(true, 4, 8, 32, true), "card route: a layer exactly at the sum buffer's rows routes on the card");
    }

    // Source half: the gate and its counter must still be wired exactly this way.
    {
        const std::filesystem::path here2 = __FILE__;
        const std::filesystem::path root2 =
            here2.parent_path().parent_path().parent_path().parent_path().parent_path();   // -> dev
        const std::filesystem::path engine2 = root2 / "src" / "hyper" / "arch" / "qwen4";
        const std::string moe_cpp = read_source(engine2 / "runtime" / "engine" / "experts" / "moe.cpp");
        const std::string gate_hpp = read_source(engine2 / "runtime" / "engine" / "experts" / "card_route.hpp");
        const std::string engine_hpp2 = read_source(engine2 / "runtime" / "engine.hpp");
        check(!gate_hpp.empty() && gate_hpp.find("inline bool card_route_layer(") != std::string::npos,
              "source: the decision function is the one host header card_route.hpp documents");
        check(moe_cpp.find("HYPER_QWEN4_CARD_ROUTE") != std::string::npos,
              "source: the arm has a name (HYPER_QWEN4_CARD_ROUTE)");
        check(moe_cpp.find("v[0] == '1' && v[1] == '\\0'") != std::string::npos,
              "source: the arm opens only on exactly 1, so unset is today's path");
        check(moe_cpp.find("(!all_cached() && !arm)") != std::string::npos,
              "source: card_moe()'s old gate is all_cached() alone when the arm is off");
        check(moe_cpp.find("qwen4::card_route_layer(card_route_arm(), n_expert_, L.slot.data(), n, n_used_,") !=
                  std::string::npos,
              "source: moe_card() asks the decision function before it launches anything");
        check(moe_cpp.find("++stats_.router_fences;") != std::string::npos,
              "source: every fence taken is counted");
        check(engine_hpp2.find("int64_t router_fences = 0;") != std::string::npos &&
                  engine_hpp2.find("int64_t card_layers = 0;") != std::string::npos,
              "source: the pass's fences and its card-routed layers are both reported");
    }

    // Source half: the override and the counter it wakes must still be wired exactly this way.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path root = here.parent_path().parent_path().parent_path().parent_path().parent_path();   // .../tests/engines/qwen4/model -> dev
    const std::filesystem::path engine = root / "src" / "hyper" / "arch" / "qwen4";
    const std::string model_hpp = read_source(engine / "qwen4.hpp");
    // The model split (2026-12-09): route_card() is in model/block.cpp.
    const std::string model_cpp = read_source(engine / "model" / "block.cpp");
    const std::string engine_hpp = read_source(engine / "runtime" / "engine.hpp");
    // The engine split (2026-12-09): fill_expert_cache() is in runtime/engine/load/experts_fill.cpp.
    const std::string engine_cpp = read_source(engine / "runtime" / "engine" / "load" / "experts_fill.cpp");

    check(model_hpp.find("bool route_card(int il, int n, int32_t* ids, float* w) override;") != std::string::npos,
          "source: Qwen4 declares the route_card() override");
    check(model_cpp.find("bool Qwen4::route_card(") != std::string::npos,
          "source: Qwen4 defines route_card()");
    check(model_cpp.find("route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_)") !=
              std::string::npos,
          "source: route_card() is the host rule (softmax, no bias, normalised, no weight scale)");
    check(engine_hpp.find("cached_ == n_moe_ * n_expert_") == std::string::npos,
          "source: all_cached() no longer divides by every routed expert");
    check(engine_hpp.find("cache_experts_ >= 0 && cached_ == cache_experts_") != std::string::npos,
          "source: all_cached() counts every eligible expert in a slot");
    check(engine_cpp.find("cache_experts_ += n_expert_;") != std::string::npos,
          "source: fill_expert_cache() adds only the layers it can give a slot");

    if (g_fail) {
        std::printf("qwen4_route_card_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_route_card_test: %d checks, all passed\n", g_checks);
    return 0;
}
