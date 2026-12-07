// tests/core/qwen4_mtp_test.cpp - block 40's input pack: concatenation order, per-stream residual, row bound.
//
// No GPU and no model.  The reference is llama.cpp's qwen3next graph_mtp, which builds
// ggml_concat(e_norm, h_norm, 0) and feeds nextn.eh_proj; qwen4exp has no MTP graph, so the layout is the
// qwen3next one extended to hc streams, as qwen4.cpp:mtp_input calls rms_norm then hc_norm then this pack.
// The engine's kernel and mtp_pack_ref call the same inline mtp_pack_value/mtp_pack_total, so this pins the
// value mapping and the exact write count against an independent nested-loop oracle.
#include "drafter/qwen4_mtp.hpp"

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace q4 = strata::poly::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// Distinct values so a stream swap, an embedding/residual swap or a token swap cannot pass by accident.
float en_at(int t, int i) { return 1000.f * (float) (t + 1) + 0.5f * (float) i; }
float hn_at(int t, int s, int i) { return -100.f * (float) (t + 1) - 10.f * (float) s - 0.25f * (float) i; }

void run_case(int e, int hc, int rows, const std::string& name) {
    const long long total = q4::mtp_pack_total(e, hc, rows);
    check(total == (long long) rows * hc * 2LL * e, name + ": total is rows*hc*2e");

    std::vector<float> en((size_t) rows * e);
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < e; ++i) en[(size_t) t * e + i] = en_at(t, i);
    std::vector<float> hn((size_t) rows * hc * e);
    for (int t = 0; t < rows; ++t)
        for (int s = 0; s < hc; ++s)
            for (int i = 0; i < e; ++i) hn[((size_t) t * hc + s) * e + i] = hn_at(t, s, i);

    const int guard = 8;
    std::vector<float> cat((size_t) total + guard, 12345.f);
    q4::mtp_pack_ref(en.data(), hn.data(), cat.data(), e, hc, rows);

    bool order = true, per_stream = true, emb_repeat = true;
    for (int t = 0; t < rows; ++t) {
        for (int s = 0; s < hc; ++s) {
            for (int i = 0; i < e; ++i) {
                const size_t base = ((size_t) t * hc + s) * 2 * (size_t) e;
                if (cat[base + i] != en_at(t, i)) order = false;
                if (cat[base + (size_t) e + i] != hn_at(t, s, i)) per_stream = false;
                if (s > 0 && cat[base + i] != cat[(size_t) t * hc * 2 * (size_t) e + i]) emb_repeat = false;
            }
        }
    }
    check(order, name + ": embedding half first, then residual, per row");
    check(per_stream, name + ": residual half is its own stream, no cross-stream mix");
    check(emb_repeat, name + ": embedding half is identical for every stream");

    bool untouched = true;
    for (int g = 0; g < guard; ++g)
        if (cat[(size_t) total + g] != 12345.f) untouched = false;
    check(untouched, name + ": no write past rows*hc*2e");
}

}  // namespace

int main() {
    run_case(4, 4, 2, "e=4 hc=4 rows=2");
    run_case(3, 4, 3, "e=3 hc=4 rows=3");
    run_case(2, 2, 1, "e=2 hc=2 rows=1");

    std::vector<float> cat(4, 7.f);
    q4::mtp_pack_ref(nullptr, nullptr, cat.data(), 4, 4, 0);
    bool zero = true;
    for (float v : cat)
        if (v != 7.f) zero = false;
    check(zero, "rows=0 writes nothing");

    std::printf("qwen4_mtp_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
