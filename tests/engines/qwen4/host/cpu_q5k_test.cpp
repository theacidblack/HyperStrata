// tests/engines/qwen4/host/cpu_q5k_test.cpp - the 8-row Q5_K host expert kernel against a scalar reference dot.
//
//   1. Parity: the AVX2 kernel and the reference (written value by value from the Q5_K layout: low nibble in qs,
//      bit s of qh[k] the fifth bit of sub-block s value k, dy the Q8_K block scale) on random Q5_K rows and
//      random Q8_K activations, 200 rows at 512 and at 2048 values plus 1, 3, 8 and 9 rows: the integer sums are
//      the same, so the only difference is the order of the float additions; relative L2 <= 1e-5.  bsums are
//      zeroed: the kernel recomputes the activation sums, so it must not read them.
//   2. Refusals: n_in 384 (not whole 256-value blocks) and n_rows 0 return false and write nothing.
//   3. Arm: HYPER_QWEN4_CPU_Q5K_AVX2 is on unset and at 1, off at 0/off/no; its compiled default is on.
//   4. Multi-activation down (audit bc38a312b finding 2): q5k_down_multi_avx2 against the same scalar
//      reference per (row, activation) pair at n_act 1, 2, 3, 4, 5, 8 and 9, and bit for bit against
//      q5k_rows_avx2 run on that pair alone (the same dot walk per pair).  Its refusals write nothing.
//
// If q5k_rows_avx2 (or q5k_down_multi_avx2) is reverted to return false, the parity calls fail here (the
// sentinel output never moves).
// Host only: no card, no model.  If the build has no AVX2 translation unit (no /arch:AVX2) or the CPU has no
// AVX2, the kernel reports unsupported and the test prints a skip line and exits 0 after the arm and refusal
// checks - the call site keeps ggml-cpu's vec_dot in that build.
#include "experts/cpu_q5k.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kBlockBytes = 176;  // Q5_K
constexpr int kActBytes = 292;    // Q8_K

struct Q5K {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(Q5K) == kBlockBytes, "");
static_assert(sizeof(Q8K) == kActBytes, "");

uint64_t mix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float fp16_to_float(uint16_t h) {
    const int exp = (h >> 10) & 0x1f;
    const double mant = (double) (h & 0x3ff) / 1024.0;
    const double v = exp == 0 ? std::ldexp(mant, -14) : std::ldexp(1.0 + mant, exp - 15);
    return (float) ((h & 0x8000) ? -v : v);
}

// the 6-bit unpack, from the format: sub-block j's scale byte and min byte.
void scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// A weight row of n values: random bytes, an exact power-of-two super-block scale and min so the reference and
// the kernel see the same arithmetic a real row would.
void fill_row(uint8_t* p, int nblocks, uint64_t& seed) {
    for (int i = 0; i < nblocks; ++i) {
        Q5K* b = (Q5K*) (p + (size_t) i * kBlockBytes);
        for (int k = 0; k < 12; ++k) b->scales[k] = (uint8_t) mix(seed);
        for (int k = 0; k < 32; ++k) b->qh[k] = (uint8_t) mix(seed);
        for (int k = 0; k < 128; ++k) b->qs[k] = (uint8_t) mix(seed);
        b->d = 0x2800;      // fp16 0.03125, exact
        b->dmin = 0x2000;   // fp16 0.0078125, exact
    }
}

void fill_act(uint8_t* p, int nblocks, uint64_t& seed) {
    for (int i = 0; i < nblocks; ++i) {
        Q8K* b = (Q8K*) (p + (size_t) i * kActBytes);
        b->d = 0.01f * (float) (1 + i % 3);   // a different activation scale a block: dropping dy fails parity
        for (int k = 0; k < 256; ++k) b->qs[k] = (int8_t) (int) (mix(seed) & 0xff);
        std::memset(b->bsums, 0, sizeof b->bsums);
    }
}

// The reference dot, one value at a time: value v of a block is sub-block s = v/32, position k = v%32; its low
// nibble is byte 32*(s/2)+k of qs (low half) or its high nibble (high half), its fifth bit is bit s of qh[k].
float ref_dot(const uint8_t* w_row, const uint8_t* act, int n) {
    const int nblocks = n / 256;
    float acc = 0.f;
    for (int i = 0; i < nblocks; ++i) {
        const Q5K* wb = (const Q5K*) (w_row + (size_t) i * kBlockBytes);
        const Q8K* ab = (const Q8K*) (act + (size_t) i * kActBytes);
        const float d = fp16_to_float(wb->d), dmin = fp16_to_float(wb->dmin), dy = ab->d;
        for (int s = 0; s < 8; ++s) {
            uint8_t sc = 0, mn = 0;
            scale_min(s, wb->scales, sc, mn);
            int sumi = 0, sumq = 0;
            for (int k = 0; k < 32; ++k) {
                const uint8_t byte = wb->qs[32 * (s / 2) + k];
                const int low = (s & 1) ? (byte >> 4) & 15 : byte & 15;
                const int q5 = low | (((wb->qh[k] >> s) & 1) << 4);
                const int a = ab->qs[32 * s + k];
                sumi += q5 * a;
                sumq += a;
            }
            acc += (dy * d) * (float) sc * (float) sumi - (dy * dmin) * (float) mn * (float) sumq;
        }
    }
    return acc;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("  FAIL: %s\n", what);
    ++failures;
}

}  // namespace

int main() {
    using namespace hyper::cpu_q5k;

    // ---- arm ----
    check(kEnvCpuQ5kDefault, "the compiled default is on (2026-12-10: the shipped down type is Q5_K)");
    check(parse_armed(nullptr), "unset is on");
    check(parse_armed(""), "empty is on");
    check(!parse_armed("0"), "0 is off");
    check(!parse_armed("off"), "off is off");
    check(!parse_armed("no"), "no is off");
    check(parse_armed("1"), "1 arms the kernel");
    check(parse_armed("on"), "on arms the kernel");
    check(!supported(12), "Q4_K does not select the Q5_K kernel");

    // ---- refusals ----
    {
        uint8_t w[64] = {};
        uint8_t act[64] = {};
        float out[4] = {-99.f, -99.f, -99.f, -99.f};
        check(!q5k_rows_avx2(w, (const int8_t*) act, 384, 4, out), "n_in 384 refuses");
        check(out[0] == -99.f && out[3] == -99.f, "n_in 384 writes nothing");
        check(!q5k_rows_avx2(w, (const int8_t*) act, 512, 0, out), "n_rows 0 refuses");
        check(!q5k_rows_avx2(nullptr, (const int8_t*) act, 512, 4, out), "null weights refuse");
        check(out[0] == -99.f, "a refusal writes nothing");
    }
    {
        uint8_t w[64] = {};
        uint8_t act[64] = {};
        const int8_t* acts_ok[2] = {(const int8_t*) act, (const int8_t*) act};
        const int8_t* acts_null[2] = {(const int8_t*) act, nullptr};
        float out[4] = {-99.f, -99.f, -99.f, -99.f};
        check(!q5k_down_multi_avx2(w, acts_ok, 384, 4, 2, out), "multi n_in 384 refuses");
        check(!q5k_down_multi_avx2(w, acts_ok, 512, 0, 2, out), "multi n_rows 0 refuses");
        check(!q5k_down_multi_avx2(w, acts_ok, 512, 4, 0, out), "multi n_act 0 refuses");
        check(!q5k_down_multi_avx2(w, acts_null, 512, 4, 2, out), "multi null acts[1] refuses");
        check(!q5k_down_multi_avx2(nullptr, acts_ok, 512, 4, 2, out), "multi null weights refuse");
        check(!q5k_down_multi_avx2(w, nullptr, 512, 4, 2, out), "multi null acts refuse");
        check(!q5k_down_multi_avx2(w, acts_ok, 512, 4, 2, nullptr), "multi null out refuses");
        check(out[0] == -99.f && out[3] == -99.f, "a multi refusal writes nothing");
    }

    if (!supported(kTypeQ5K)) {
        std::printf("qwen4_cpu_q5k_test: skip parity, no AVX2 8-row kernel in this build/CPU (ggml vec_dot stays)\n");
        std::printf("qwen4_cpu_q5k_test: %s (%d failures)\n", failures ? "FAIL" : "SKIP", failures);
        return failures ? 1 : 0;
    }

    // ---- parity ----
    uint64_t seed = 0x51ed4a4bull;
    const struct {
        int n_in, n_rows;
    } shapes[] = {{512, 200}, {2048, 200}, {512, 1}, {2048, 3}, {512, 8}, {512, 9}};
    for (const auto& sh : shapes) {
        const int nblocks = sh.n_in / 256;
        const size_t row_bytes = (size_t) nblocks * kBlockBytes;
        std::vector<uint8_t> w(row_bytes * (size_t) sh.n_rows);
        for (int r = 0; r < sh.n_rows; ++r) fill_row(w.data() + (size_t) r * row_bytes, nblocks, seed);
        std::vector<uint8_t> act((size_t) nblocks * kActBytes);
        fill_act(act.data(), nblocks, seed);

        std::vector<float> got((size_t) sh.n_rows, -9999.f), ref((size_t) sh.n_rows, 0.f);
        const bool ok = q5k_rows_avx2(w.data(), (const int8_t*) act.data(), sh.n_in, sh.n_rows, got.data());
        check(ok, "the kernel runs on a qualified shape");
        for (int r = 0; r < sh.n_rows; ++r)
            ref[(size_t) r] = ref_dot(w.data() + (size_t) r * row_bytes, act.data(), sh.n_in);
        // Row order is in the comparison: ref[r] is row r's dot, got[r] must be the same row's.
        const double rel = rel_l2(got, ref);
        std::printf("  n_in=%d rows=%d: rel L2 %.3e  %s\n", sh.n_in, sh.n_rows, rel, rel <= 1e-5 ? "ok" : "FAIL");
        if (!(rel <= 1e-5)) ++failures;
    }

    // ---- multi-activation parity: one weight tile against many activations ----
    {
        const struct {
            int n_in, n_rows, n_act;
        } mshapes[] = {{512, 3, 2}, {2048, 8, 4}, {512, 8, 8}, {2048, 2, 3}, {512, 9, 5}, {512, 1, 1}, {2048, 4, 9}};
        for (const auto& sh : mshapes) {
            const int nblocks = sh.n_in / 256;
            const size_t row_bytes = (size_t) nblocks * kBlockBytes;
            const size_t act_bytes = (size_t) nblocks * kActBytes;
            std::vector<uint8_t> w(row_bytes * (size_t) sh.n_rows);
            for (int r = 0; r < sh.n_rows; ++r) fill_row(w.data() + (size_t) r * row_bytes, nblocks, seed);
            std::vector<uint8_t> acts_store(act_bytes * (size_t) sh.n_act);
            std::vector<const int8_t*> aptrs((size_t) sh.n_act);
            for (int a = 0; a < sh.n_act; ++a) {
                uint8_t* p = acts_store.data() + (size_t) a * act_bytes;
                fill_act(p, nblocks, seed);
                aptrs[(size_t) a] = (const int8_t*) p;
            }
            std::vector<float> gotm((size_t) sh.n_act * (size_t) sh.n_rows, -9999.f);
            std::vector<float> refm((size_t) sh.n_act * (size_t) sh.n_rows, 0.f);
            const bool okm =
                q5k_down_multi_avx2(w.data(), aptrs.data(), sh.n_in, sh.n_rows, sh.n_act, gotm.data());
            check(okm, "the multi kernel runs on a qualified shape");
            for (int a = 0; a < sh.n_act; ++a)
                for (int r = 0; r < sh.n_rows; ++r)
                    refm[(size_t) a * (size_t) sh.n_rows + (size_t) r] = ref_dot(
                        w.data() + (size_t) r * row_bytes, acts_store.data() + (size_t) a * act_bytes, sh.n_in);
            const double relm = rel_l2(gotm, refm);
            std::printf("  multi n_in=%d rows=%d acts=%d: rel L2 %.3e  %s\n", sh.n_in, sh.n_rows, sh.n_act, relm,
                        relm <= 1e-5 ? "ok" : "FAIL");
            if (!(relm <= 1e-5)) ++failures;
            // Bit for bit against the one-activation kernel on the same pair: the multi tile interleaves
            // pairs but each pair's block/sub-block walk and FMA order are rows_avx2's own.
            bool exact = true;
            std::vector<float> one((size_t) sh.n_rows, -9999.f);
            for (int a = 0; a < sh.n_act && exact; ++a) {
                if (!q5k_rows_avx2(w.data(), aptrs[(size_t) a], sh.n_in, sh.n_rows, one.data())) exact = false;
                for (int r = 0; r < sh.n_rows; ++r) {
                    const float gm = gotm[(size_t) a * (size_t) sh.n_rows + (size_t) r];
                    if (std::memcmp(&gm, &one[(size_t) r], sizeof(float)) != 0) exact = false;
                }
            }
            check(exact, "multi equals the one-activation kernel bit for bit, pair by pair");
        }
    }

    std::printf("qwen4_cpu_q5k_test: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
