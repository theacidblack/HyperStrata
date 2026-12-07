// tests/core/qwen4_route_test.cpp - Qwen4's MoE route: the one-pass form must equal the repeated search it
// replaces, on random logits with ties, and keep the same 6.103515625e-5 floor under the gate sum.  Host only.
#include "model/qwen4_layout.hpp"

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
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// The form Qwen4::route() used before M5: every probability in probs, then a repeated full search.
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

uint32_t next(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

}  // namespace

int main() {
    using namespace hyper;
    std::printf("qwen4_route_test\n");

    constexpr int kNExpert = 256, kNUsed = 8;
    uint32_t seed = 0x1234567u;
    std::vector<float> logits((size_t) kNExpert), probs((size_t) kNExpert);
    std::vector<int> a((size_t) kNUsed), b((size_t) kNUsed);
    std::vector<float> wa((size_t) kNUsed), wb((size_t) kNUsed);

    bool same_rand = true, same_ties = true, weights_ok = true;
    for (int trial = 0; trial < 400; ++trial) {
        for (int e = 0; e < kNExpert; ++e) logits[(size_t) e] = (float) ((int) (next(seed) % 2001) - 1000) * 0.01f;
        for (int e = 0; e < kNExpert; ++e) probs[(size_t) e] = 0.f;
        general(logits.data(), kNExpert, kNUsed, b.data(), wb.data(), probs.data());
        qwen4::route_experts(logits.data(), kNExpert, kNUsed, a.data(), wa.data(), probs.data());
        if (a != b || wa != wb) same_rand = false;
    }
    check(same_rand, "M5: the fast route equals the repeated search on random logits, bit for bit");

    // Integer logits make many ties; the lower expert must win them, as the old search did.
    for (int trial = 0; trial < 200; ++trial) {
        for (int e = 0; e < kNExpert; ++e) logits[(size_t) e] = (float) (int) (next(seed) % 5) - 2.f;
        for (int e = 0; e < kNExpert; ++e) probs[(size_t) e] = 0.f;
        general(logits.data(), kNExpert, kNUsed, b.data(), wb.data(), probs.data());
        qwen4::route_experts(logits.data(), kNExpert, kNUsed, a.data(), wa.data(), probs.data());
        if (a != b || wa != wb) same_ties = false;
    }
    check(same_ties, "M5: ties keep the lower expert first, exactly as the repeated search did");

    // A flat scoreboard is the strongest tie: experts 0..7 in order, equal weights.
    for (int e = 0; e < kNExpert; ++e) logits[(size_t) e] = 3.f;
    qwen4::route_experts(logits.data(), kNExpert, kNUsed, a.data(), wa.data(), probs.data());
    bool flat = true;
    for (int k = 0; k < kNUsed; ++k) flat = flat && a[(size_t) k] == k;
    check(flat, "M5: a flat scoreboard routes experts 0..7 in order");

    // The weights sum to one (the floor is below any reachable finite sum, but the renormalisation is pinned).
    for (int e = 0; e < kNExpert; ++e) logits[(size_t) e] = (float) e * 0.001f;
    qwen4::route_experts(logits.data(), kNExpert, kNUsed, a.data(), wa.data(), probs.data());
    double sum = 0.0;
    for (int k = 0; k < kNUsed; ++k) sum += wa[(size_t) k];
    weights_ok = std::fabs(sum - 1.0) < 1e-6;
    check(weights_ok, "M5: the kept weights are renormalised to sum to one");

    // The floor itself: the unit and this test name the same constant.
    const std::string layout = [] {
        std::ifstream in;
        const std::filesystem::path here = __FILE__;
        in.open((here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4" / "model" / "qwen4_layout.hpp").string(),
                std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }();
    check(layout.find("6.103515625e-5f") != std::string::npos,
          "M5: the gate-sum floor is 6.103515625e-5");

    if (g_fail) {
        std::printf("qwen4_route_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_route_test: %d checks, all passed\n", g_checks);
    return 0;
}
