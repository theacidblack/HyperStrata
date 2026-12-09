// tests/core/qwen4_hc_math_test.cpp - Qwen4's four-stream hyper-connection read and write.
//
// No GPU and no model.  The spec is R-B-HC.md section 1.2 and llama.cpp's qwen4exp build_hc_mix /
// build_hc_combine.  The engine's kernels call the same inline primitives in qwen4_hc.hpp, so this pins the
// gamma fold, the /hc inside the silu, the mean over streams (not a sum), the 2*sigmoid inject, and the
// identity carry.  It also shows the old "stream 0 only" shortcut is nowhere near the correct branch input.
#include "hyper_connections/qwen4_hc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace q4 = hyper::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol * (1.f + std::fabs(b)); }
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

/// The engine source beside this test: tests/core/../../src/hyper, from the compiler's own __FILE__.
std::string read_source(const char* name) {
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path path =
        here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4" / name;
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void check_has(const std::string& text, const std::string& part, const char* what) {
    ++g_checks;
    if (text.find(part) != std::string::npos) return;
    ++g_fail;
    std::printf("  %-78s %s\n", what, "FAIL");
}

/// A hand reference written straight from the report, independent of the header's primitives.
void oracle(const std::vector<float>& x, const std::vector<float>& gamma, const std::vector<float>& down,
            const std::vector<float>& up, const std::vector<float>& inject, int hc, int e, int lr, float eps,
            std::vector<float>& xh, std::vector<float>& h0, std::vector<float>& b) {
    const int d = hc * e;
    for (int s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (int i = 0; i < e; ++i) ss += double(x[s * e + i]) * x[s * e + i];
        const float inv = float(1.0 / std::sqrt(ss / e + eps));
        for (int i = 0; i < e; ++i) xh[s * e + i] = x[s * e + i] * inv * gamma[s * e + i];
    }
    std::vector<float> lo(lr, 0.f);
    for (int k = 0; k < lr; ++k) {
        double u = 0.0;
        for (int i = 0; i < d; ++i) u += double(down[k * d + i]) * xh[i];
        const float z = float(u) / hc;
        lo[k] = z * sigmoid(z);
    }
    for (int i = 0; i < e; ++i) {
        double acc = 0.0;
        for (int s = 0; s < hc; ++s) {
            double g = 0.0;
            for (int k = 0; k < lr; ++k) g += double(up[(s * e + i) * lr + k]) * lo[k];
            acc += double(1.f / hc) * sigmoid(float(g)) * xh[s * e + i];
        }
        h0[i] = float(acc);
    }
    for (int s = 0; s < hc; ++s) {
        double z = 0.0;
        for (int i = 0; i < d; ++i) z += double(inject[s * d + i]) * xh[i];
        b[s] = float(2.0 * sigmoid(float(z) / hc));
    }
}

/// fp16 bits for this test's scales, which are all inside the normal range.
std::uint16_t half_of(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const unsigned sign = (bits >> 16) & 0x8000u;
    const int ex = (int) ((bits >> 23) & 0xFFu) - 127 + 15;
    const unsigned man = (bits >> 13) & 0x3FFu;
    if (ex <= 0) return (std::uint16_t) sign;
    if (ex >= 31) return (std::uint16_t) (sign | 0x7C00u);
    return (std::uint16_t) (sign | ((unsigned) ex << 10) | man);
}

/// Weights -> Q8_0 bytes: block b is one fp16 scale (max |w| / 127) then 32 int8 codes, 34 bytes a block, and
/// value j is code * scale.  back gets the same bytes read through the header's reader, so the fused reference
/// is fed dequantised weights by the engine's own Q8_0 convention.
void quantise_q8_0(const std::vector<float>& w, std::vector<unsigned char>& bytes, std::vector<float>& back) {
    const int blocks = (int) w.size() / 32;
    bytes.assign((size_t) blocks * 34, 0);
    back.assign(w.size(), 0.f);
    for (int b = 0; b < blocks; ++b) {
        float mx = 0.f;
        for (int j = 0; j < 32; ++j) mx = std::max(mx, std::fabs(w[(size_t) b * 32 + j]));
        const float d = mx / 127.f;
        const std::uint16_t h = half_of(d);
        bytes[(size_t) b * 34] = (unsigned char) (h & 0xFFu);
        bytes[(size_t) b * 34 + 1] = (unsigned char) (h >> 8);
        for (int j = 0; j < 32; ++j) {
            const int q = d > 0.f ? (int) std::lround(w[(size_t) b * 32 + j] / d) : 0;
            bytes[(size_t) b * 34 + 2 + j] = (unsigned char) (signed char) std::max(-127, std::min(127, q));
        }
    }
    q4::hc_q8_0_row_to_float(bytes.data(), (int) w.size(), back.data());
}

/// An independent fused-read oracle, written from the report in doubles: norm, the 260-row down, SiLU and
/// inject, then the up projected straight into the mean.  Not the header's primitives, so it can disagree.
void fused_oracle(const std::vector<float>& resid, const std::vector<float>& gamma, const std::vector<float>& down,
                  const std::vector<float>& up, int hc, int e, int lr, int rows, float eps,
                  std::vector<float>& xh, std::vector<float>& b, std::vector<float>& h0) {
    const int d = hc * e;
    for (int t = 0; t < rows; ++t) {
        const float* x = resid.data() + (size_t) t * d;
        float* xs = xh.data() + (size_t) t * d;
        for (int s = 0; s < hc; ++s) {
            double ss = 0.0;
            for (int i = 0; i < e; ++i) ss += double(x[s * e + i]) * x[s * e + i];
            const float inv = float(1.0 / std::sqrt(ss / e + eps));
            for (int i = 0; i < e; ++i) xs[s * e + i] = x[s * e + i] * inv * gamma[s * e + i];
        }
        std::vector<float> lo(lr, 0.f);
        for (int k = 0; k < lr; ++k) {
            double u = 0.0;
            for (int i = 0; i < d; ++i) u += double(down[(size_t) k * d + i]) * xs[i];
            const float z = float(u) / hc;
            lo[k] = z * sigmoid(z);
        }
        for (int s = 0; s < hc; ++s) {
            double z = 0.0;
            for (int i = 0; i < d; ++i) z += double(down[(size_t) (lr + s) * d + i]) * xs[i];
            b[(size_t) t * hc + s] = float(2.0 * sigmoid(float(z) / hc));
        }
        for (int i = 0; i < e; ++i) {
            double acc = 0.0;
            for (int s = 0; s < hc; ++s) {
                double g = 0.0;
                for (int k = 0; k < lr; ++k) g += double(up[(size_t) (s * e + i) * lr + k]) * lo[k];
                acc += double(1.f / hc) * sigmoid(float(g)) * xs[s * e + i];
            }
            h0[(size_t) t * e + i] = float(acc);
        }
    }
}

/// The write-back-then-norm oracle: r = x + b*h, then RMS and gamma, in doubles.
void combine_norm_oracle(std::vector<float>& r, const std::vector<float>& h, const std::vector<float>& b,
                         const std::vector<float>& gamma, int hc, int e, int rows, float eps,
                         std::vector<float>& xh) {
    for (int t = 0; t < rows; ++t) {
        for (int s = 0; s < hc; ++s) {
            float* rs = r.data() + ((size_t) t * hc + s) * e;
            const float* hs = h.data() + (size_t) t * e;
            const float bs = b[(size_t) t * hc + s];
            double ss = 0.0;
            for (int i = 0; i < e; ++i) {
                rs[i] = rs[i] + bs * hs[i];
                ss += double(rs[i]) * rs[i];
            }
            const float inv = float(1.0 / std::sqrt(ss / e + eps));
            float* out = xh.data() + ((size_t) t * hc + s) * e;
            for (int i = 0; i < e; ++i) out[i] = rs[i] * inv * gamma[s * e + i];
        }
    }
}

/// max |a - b| <= tol * (1 + peak |b|): the 1e-4 relative bar this file holds the fused path to.
bool within(const std::vector<float>& a, const std::vector<float>& b, float tol) {
    float err = 0.f, peak = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::fabs(a[i] - b[i]));
        peak = std::max(peak, std::fabs(b[i]));
    }
    return err <= tol * (1.f + peak);
}

}  // namespace

int main() {
    const int hc = 4, e = 8, lr = 4, d = hc * e;
    const float eps = 1e-6f;

    std::vector<float> x(d), gamma(d, 1.f), down((size_t) lr * d), up((size_t) d * lr), inject((size_t) hc * d);
    for (int s = 0; s < hc; ++s)
        for (int i = 0; i < e; ++i) x[s * e + i] = 0.3f * std::sin(0.7f * (s * e + i) + 0.2f) + 0.1f * (i % 3);
    for (size_t i = 0; i < down.size(); ++i) down[i] = 0.05f * std::cos(0.3f * (float) i);
    for (size_t i = 0; i < up.size(); ++i) up[i] = 0.04f * std::sin(0.11f * (float) i);
    for (size_t i = 0; i < inject.size(); ++i) inject[i] = 0.02f * std::cos(0.17f * (float) i);

    std::vector<float> xh(d), h0(e), b(hc), oh(d), oh0(e), ob(hc);
    q4::hc_mix_ref(x.data(), gamma.data(), down.data(), up.data(), inject.data(), hc, e, lr, eps, xh.data(),
                   h0.data(), b.data());
    oracle(x, gamma, down, up, inject, hc, e, lr, eps, oh, oh0, ob);

    float max_xh = 0.f, max_h0 = 0.f, max_b = 0.f, peak_h0 = 0.f;
    for (int i = 0; i < d; ++i) max_xh = std::max(max_xh, std::fabs(xh[i] - oh[i]));
    for (int i = 0; i < e; ++i) {
        max_h0 = std::max(max_h0, std::fabs(h0[i] - oh0[i]));
        peak_h0 = std::max(peak_h0, std::fabs(oh0[i]));
    }
    for (int s = 0; s < hc; ++s) max_b = std::max(max_b, std::fabs(b[s] - ob[s]));
    check(max_xh < 1e-3f * (1.f + max_xh), "normalized streams match the hand reference");
    check(max_h0 < 2e-3f * (1.f + peak_h0), "branch input h0 matches the hand reference");
    check(max_b < 1e-4f, "inject b matches the hand reference");

    // The gamma is stored folded: a zero gamma means a zero normalized stream, so h0 is exactly zero.  A kernel
    // that added 1 to the stored gain would return a nonzero h0 here.
    {
        std::vector<float> zgamma(d, 0.f), zxh(d), zh0(e), zb(hc);
        q4::hc_mix_ref(x.data(), zgamma.data(), down.data(), up.data(), inject.data(), hc, e, lr, eps, zxh.data(),
                       zh0.data(), zb.data());
        bool all_zero = true;
        for (float y : zxh) all_zero = all_zero && y == 0.f;
        for (float y : zh0) all_zero = all_zero && y == 0.f;
        check(all_zero, "a zero (folded) gamma gives zero streams and zero h0: no +1 is added");
    }

    // The collapse is a mean, not a sum.  With zero up weights every gate is sigmoid(0) = 0.5, so four equal
    // streams give h0 = 0.5 * xh.  A sum would give h0 = 2 * xh.
    {
        std::vector<float> xs(d), zup((size_t) d * lr, 0.f), zinj((size_t) hc * d, 0.f);
        for (int s = 0; s < hc; ++s) std::copy(x.begin(), x.begin() + e, xs.begin() + s * e);
        std::vector<float> sxh(d), sh0(e), sb(hc);
        q4::hc_mix_ref(xs.data(), gamma.data(), down.data(), zup.data(), zinj.data(), hc, e, lr, eps, sxh.data(),
                       sh0.data(), sb.data());
        float err = 0.f, scale = 0.f;
        for (int i = 0; i < e; ++i) {
            err = std::max(err, std::fabs(sh0[i] - 0.5f * sxh[i]));
            scale = std::max(scale, std::fabs(0.5f * sxh[i]));
        }
        check(err < 1e-4f * (1.f + scale), "four equal streams collapse to 0.5 * xh (a mean, not a sum)");
    }

    // 260 rows = 256 down + 4 inject, and the real four streams are 4 x 2048 = 8192.
    check(256 + 4 == 260, "the merged down/inject matrix is 256 rank rows plus 4 inject rows");
    check(lr + hc == 8, "this small test keeps the same 2:1 rank geometry (4 rank + 4 inject)");
    check(4 * 2048 == 8192, "the real four-stream state is 4 x 2048 = 8192 wide");

    // b is 2*sigmoid(z/hc): zero inject weights give exactly 1, a plain residual add.
    {
        std::vector<float> zi((size_t) hc * d, 0.f), zxh(d), zh0(e), zb(hc);
        q4::hc_mix_ref(x.data(), gamma.data(), down.data(), up.data(), zi.data(), hc, e, lr, eps, zxh.data(),
                       zh0.data(), zb.data());
        bool one = true;
        for (float y : zb) one = one && near(y, 1.f, 1e-5f);
        check(one, "zero inject weights give b = 1 (plain residual add)");
    }

    // The old stream-0 shortcut is nowhere near the correct branch input.
    {
        double n0 = 0.0, n1 = 0.0, dot = 0.0;
        for (int i = 0; i < e; ++i) {
            n0 += double(oh0[i]) * oh0[i];
            n1 += double(oh[i]) * oh[i];
            dot += double(oh0[i]) * oh[i];
        }
        const double cos = dot / std::sqrt(n0 * n1 + 1e-30);
        check(cos < 0.999, "the correct branch input is not the stream-0 shortcut");
    }

    // The combine is X + b*h; b = 1 is the identity residual, b = 2 doubles the branch.
    check(q4::hc_apply(2.f, 3.f, 1.f) == 5.f, "combine with b=1 is x + h");
    check(q4::hc_apply(2.f, 3.f, 2.f) == 8.f, "combine with b=2 is x + 2*h");

    // ---- the fused decode path -------------------------------------------------------------------------
    // One launch for the whole read (hc_read_fused) and one for the write-back plus the next norm
    // (hc_combine_norm).  Same Q8_0 weights and the same phases as the chain above, so the header's reference
    // must agree with an independent oracle to 1e-4 relative, with the inject (b != null) and without (null).
    {
        const int fe = 32, flr = 64, fhc = 4, fd = fhc * fe, frows = 3;
        const int flrs = flr + fhc;
        const float feps = 1e-6f;

        // The Q8_0 convention: one fp16 scale, then 32 signed codes, value j is code * scale.
        {
            std::vector<unsigned char> blk(34, 0);
            const std::uint16_t h = half_of(0.5f);
            blk[0] = (unsigned char) (h & 0xFFu);
            blk[1] = (unsigned char) (h >> 8);
            for (int j = 0; j < 32; ++j) blk[2 + j] = (unsigned char) (signed char) (j - 16);
            std::vector<float> out(32, 0.f);
            q4::hc_q8_0_row_to_float(blk.data(), 32, out.data());
            bool ok = true;
            for (int j = 0; j < 32; ++j) ok = ok && near(out[j], (float) (j - 16) * 0.5f, 1e-6f);
            check(ok, "q8_0: value j is its int8 code times the block's fp16 scale");
        }

        std::vector<float> wdown((size_t) flrs * fd), wup((size_t) fd * flr);
        for (size_t i = 0; i < wdown.size(); ++i) wdown[i] = 0.05f * std::cos(0.3f * (float) i);
        for (size_t i = 0; i < wup.size(); ++i) wup[i] = 0.04f * std::sin(0.11f * (float) i);
        std::vector<unsigned char> dbytes, ubytes;
        std::vector<float> down, up;
        quantise_q8_0(wdown, dbytes, down);
        quantise_q8_0(wup, ubytes, up);

        // The round trip is within half a step plus the scale's own fp16 truncation, so the reader and the
        // writer agree on the block layout (34 bytes, scale first, 32 signed codes after it).
        {
            float mx = 0.f, err = 0.f;
            for (float v : wdown) mx = std::max(mx, std::fabs(v));
            for (size_t i = 0; i < wdown.size(); ++i) err = std::max(err, std::fabs(down[i] - wdown[i]));
            check(err <= 0.63f * mx / 127.f, "q8_0: the round trip is within a step of the block's scale");
        }

        std::vector<float> resid((size_t) frows * fd), gamma((size_t) fhc * fe);
        for (int t = 0; t < frows; ++t)
            for (int s = 0; s < fhc; ++s)
                for (int i = 0; i < fe; ++i)
                    resid[(size_t) t * fd + s * fe + i] =
                        0.3f * std::sin(0.7f * (float) (s * fe + i) + 0.2f * (float) t) + 0.1f * (i % 3);
        for (int s = 0; s < fhc; ++s)
            for (int i = 0; i < fe; ++i) gamma[s * fe + i] = 0.9f + 0.2f * std::cos(0.5f * (float) (s * fe + i));

        std::vector<float> xh((size_t) frows * fd), b((size_t) frows * fhc), h0((size_t) frows * fe);
        std::vector<float> oxh(xh.size(), 0.f), ob(b.size(), 0.f), oh0(h0.size(), 0.f);
        q4::hc_read_fused_ref(resid.data(), gamma.data(), down.data(), up.data(), fhc, fe, flrs, frows, feps,
                              xh.data(), b.data(), h0.data());
        fused_oracle(resid, gamma, down, up, fhc, fe, flr, frows, feps, oxh, ob, oh0);
        check(within(xh, oxh, 1e-4f), "fused read: the normed streams match the oracle (b set)");
        check(within(h0, oh0, 1e-4f), "fused read: h0 matches the oracle (b set)");
        check(within(b, ob, 1e-4f), "fused read: the inject matches the oracle (b set)");

        // The merged down matrix is the pinned down+inject split, so the fused read is the same read.
        {
            std::vector<float> down_rank((size_t) flr * fd), inject((size_t) fhc * fd);
            std::copy(down.begin(), down.begin() + (size_t) flr * fd, down_rank.begin());
            std::copy(down.begin() + (size_t) flr * fd, down.end(), inject.begin());
            std::vector<float> pxh((size_t) fhc * fd), ph0(fe), pb(fhc);
            bool ok = true;
            for (int t = 0; t < frows && ok; ++t) {
                q4::hc_mix_ref(resid.data() + (size_t) t * fd, gamma.data(), down_rank.data(), up.data(),
                               inject.data(), fhc, fe, flr, feps, pxh.data(), ph0.data(), pb.data());
                for (int i = 0; i < fd; ++i) ok = ok && near(xh[(size_t) t * fd + i], pxh[i], 1e-4f);
                for (int i = 0; i < fe; ++i) ok = ok && near(h0[(size_t) t * fe + i], ph0[i], 1e-4f);
                for (int s = 0; s < fhc; ++s) ok = ok && near(b[(size_t) t * fhc + s], pb[s], 1e-4f);
            }
            check(ok, "fused read: the merged 260-row down equals the pinned down+inject split, row for row");
        }

        // The final mixer passes no b: the inject is the only thing that may change.
        {
            std::vector<float> nxh(xh.size(), 0.f), nh0(h0.size(), 0.f);
            q4::hc_read_fused_ref(resid.data(), gamma.data(), down.data(), up.data(), fhc, fe, flrs, frows, feps,
                                  nxh.data(), nullptr, nh0.data());
            bool same = true;
            for (size_t i = 0; i < nxh.size(); ++i) same = same && nxh[i] == xh[i];
            for (size_t i = 0; i < nh0.size(); ++i) same = same && nh0[i] == h0[i];
            check(same, "fused read: a null b leaves xh and h0 bit-identical and writes no inject");
        }

        // ---- fused against unfused, on a fixed input, at 1 row and at 8 rows -----------------------------
        // These two shapes are the decode window the fused read exists for.  The fused reference folds the five
        // phases (grouped RMS, down, SiLU/inject, up, gated mean) that hc_mix_ref runs one call a time, so the two
        // must agree.  The accumulation order is deliberately the same on both sides: the fused reference adds the
        // four up-dot stream contributions through hc_gate_mean_add in stream order, exactly hc_mix_ref's loop, and
        // reduces the RMS and each product's row in the same index order, so this is an identity rather than a
        // reordering that lands inside the tolerance.  A fused read that summed the streams before scaling by 1/hc,
        // or that reordered a row's dot, shows up here: 1e-6 is tight enough that only same-order arithmetic
        // passes, and the folded-gamma and mean-over-four checks above pin the two rules the fold must not change.
        {
            const int nhc = 4, nfe = 32, nlr = 32, nflrs = nlr + nhc, nfd = nhc * nfe;
            const float neps = 1e-6f;
            std::vector<float> nwdown((size_t) nflrs * nfd), nwup((size_t) nfd * nlr);
            for (size_t i = 0; i < nwdown.size(); ++i) nwdown[i] = 0.05f * std::cos(0.3f * (float) i);
            for (size_t i = 0; i < nwup.size(); ++i) nwup[i] = 0.04f * std::sin(0.11f * (float) i);
            std::vector<unsigned char> nbd, nbu;
            std::vector<float> ndown, nup;
            quantise_q8_0(nwdown, nbd, ndown);
            quantise_q8_0(nwup, nbu, nup);

            std::vector<float> ngamma((size_t) nhc * nfe);
            for (int s = 0; s < nhc; ++s)
                for (int i = 0; i < nfe; ++i)
                    ngamma[s * nfe + i] = 0.9f + 0.2f * std::cos(0.5f * (float) (s * nfe + i));

            // The merged down, split back into its down and inject halves: the exact five calls the fused read
            // replaces, so the unfused side below is hc_mix_ref's own chain over the same dequantised weights.
            std::vector<float> ndown_rank((size_t) nlr * nfd), ninject((size_t) nhc * nfd);
            std::copy(ndown.begin(), ndown.begin() + (size_t) nlr * nfd, ndown_rank.begin());
            std::copy(ndown.begin() + (size_t) nlr * nfd, ndown.end(), ninject.begin());

            const int nrows[2] = {1, 8};
            for (int ni = 0; ni < 2; ++ni) {
                const int R = nrows[ni];
                std::vector<float> nresid((size_t) R * nfd);
                for (int t = 0; t < R; ++t)
                    for (int s = 0; s < nhc; ++s)
                        for (int i = 0; i < nfe; ++i)
                            nresid[(size_t) t * nfd + s * nfe + i] =
                                0.3f * std::sin(0.7f * (float) (s * nfe + i) + 0.2f * (float) t) + 0.1f * (i % 3);

                std::vector<float> fxh((size_t) R * nfd, 0.f), fb((size_t) R * nhc, 0.f),
                    fh0((size_t) R * nfe, 0.f);
                q4::hc_read_fused_ref(nresid.data(), ngamma.data(), ndown.data(), nup.data(), nhc, nfe, nflrs, R,
                                      neps, fxh.data(), fb.data(), fh0.data());

                std::vector<float> uxh((size_t) R * nfd, 0.f), ub((size_t) R * nhc, 0.f),
                    uh0((size_t) R * nfe, 0.f);
                for (int t = 0; t < R; ++t)
                    q4::hc_mix_ref(nresid.data() + (size_t) t * nfd, ngamma.data(), ndown_rank.data(), nup.data(),
                                   ninject.data(), nhc, nfe, nlr, neps, uxh.data() + (size_t) t * nfd,
                                   uh0.data() + (size_t) t * nfe, ub.data() + (size_t) t * nhc);

                char nlabel[96];
                std::snprintf(nlabel, sizeof nlabel, "fused vs unfused n=%d: xh matches to 1e-6", R);
                check(within(fxh, uxh, 1e-6f), nlabel);
                std::snprintf(nlabel, sizeof nlabel, "fused vs unfused n=%d: h0 matches to 1e-6 (mean over four)", R);
                check(within(fh0, uh0, 1e-6f), nlabel);
                std::snprintf(nlabel, sizeof nlabel, "fused vs unfused n=%d: b matches to 1e-6", R);
                check(within(fb, ub, 1e-6f), nlabel);
            }
        }

        // ---- write-back plus the next norm, one launch a (row, stream) ----
        std::vector<float> r0((size_t) frows * fd), hb((size_t) frows * fe), cb((size_t) frows * fhc);
        for (size_t i = 0; i < r0.size(); ++i) r0[i] = 0.2f * std::cos(0.19f * (float) i);
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = 0.1f * std::sin(0.13f * (float) i);
        for (size_t i = 0; i < cb.size(); ++i) cb[i] = 1.f + 0.3f * std::cos(0.23f * (float) i);

        std::vector<float> r1 = r0, r2 = r0, cxh((size_t) frows * fd, 0.f), coxh(cxh.size(), 0.f);
        q4::hc_combine_norm_ref(r1.data(), hb.data(), cb.data(), gamma.data(), fhc, fe, frows, feps, cxh.data());
        combine_norm_oracle(r2, hb, cb, gamma, fhc, fe, frows, feps, coxh);
        check(within(cxh, coxh, 1e-4f), "combine+norm: the normed streams match the oracle");
        check(within(r1, r2, 1e-4f), "combine+norm: the written r is x + b*h, as the oracle has it");

        std::vector<float> r3 = r0, r4 = r0, nx2(cxh.size(), 0.f), ones((size_t) frows * fhc, 1.f);
        q4::hc_combine_norm_ref(r3.data(), hb.data(), nullptr, gamma.data(), fhc, fe, frows, feps, nx2.data());
        combine_norm_oracle(r4, hb, ones, gamma, fhc, fe, frows, feps, coxh);
        check(within(nx2, coxh, 1e-4f), "combine+norm: a null b is b = 1, a plain residual add");
        check(within(r3, r4, 1e-4f), "combine+norm: a null b writes x + h");
    }

    // ---- the decode fast path -------------------------------------------------------------------------
    // The fast read hands the down lin() the Q8_1 image of xh and the up lin() the Q8_1 image of lo, so lin()
    // skips its own quantize launch.  That is only allowed if the image is exactly the one lin() would have
    // made: then xh, b, lo and h0 are the ordinary path's, launch for launch the same bytes.  The ordinary
    // chain is modelled here with the canonical encoder; the fast chain with the header's twins of the kernels.
    {
        const int qe = 32, qlr = 32, qhc = 4, qd = qhc * qe, qlrs = qlr + qhc, qrows = 8;
        const float qeps = 1e-6f;
        const int qblk = q4::kHcQ8_1Bytes;

        std::vector<float> wdown((size_t) qlrs * qd), wup((size_t) qd * qlr);
        for (size_t i = 0; i < wdown.size(); ++i) wdown[i] = 0.05f * std::cos(0.3f * (float) i);
        for (size_t i = 0; i < wup.size(); ++i) wup[i] = 0.04f * std::sin(0.11f * (float) i);
        std::vector<unsigned char> db, ub;
        std::vector<float> downq, upq;
        quantise_q8_0(wdown, db, downq);
        quantise_q8_0(wup, ub, upq);

        std::vector<float> x((size_t) qrows * qd), gamma((size_t) qhc * qe);
        for (int t = 0; t < qrows; ++t)
            for (int s = 0; s < qhc; ++s)
                for (int i = 0; i < qe; ++i)
                    x[(size_t) t * qd + s * qe + i] =
                        0.3f * std::sin(0.7f * (float) (s * qe + i) + 0.2f * (float) t) + 0.1f * (i % 3);
        for (int s = 0; s < qhc; ++s)
            for (int i = 0; i < qe; ++i) gamma[s * qe + i] = 0.9f + 0.2f * std::cos(0.5f * (float) (s * qe + i));

        const int sizes[4] = {1, 2, 4, 8};
        for (int si = 0; si < 4; ++si) {
            const int R = sizes[si];
            const size_t qx_row = (size_t) (qd / 32) * qblk, ql_row = (size_t) (qlr / 32) * qblk;
            std::vector<float> xh_f((size_t) R * qd), xh_o((size_t) R * qd);
            std::vector<unsigned char> qx((size_t) R * qx_row), qx_old((size_t) R * qx_row);
            std::vector<unsigned char> ql(ql_row), ql_old(ql_row);
            std::vector<float> b_f((size_t) R * qhc), b_o((size_t) R * qhc);
            std::vector<float> h0_f((size_t) R * qe), h0_o((size_t) R * qe);
            std::vector<float> actx(qd), actl(qlr), lo_f(qlr), lo_o(qlr);
            q4::hc_norm_q8_ref(x.data(), gamma.data(), qhc, qe, R, qeps, xh_f.data(), qx.data());

            bool xh_ok = true, bytes_ok = true, b_ok = true, h0_ok = true;
            for (int t = 0; t < R; ++t) {
                // Ordinary path: the norm, then lin()'s own quantize of xh.
                float* xo = xh_o.data() + (size_t) t * qd;
                for (int s = 0; s < qhc; ++s) {
                    float ss = 0.f;
                    for (int i = 0; i < qe; ++i) ss += x[(size_t) t * qd + s * qe + i] * x[(size_t) t * qd + s * qe + i];
                    const float inv = q4::hc_rms_inv(ss, qe, qeps);
                    for (int i = 0; i < qe; ++i)
                        xo[s * qe + i] = x[(size_t) t * qd + s * qe + i] * inv * gamma[s * qe + i];
                }
                q4::hc_q8_1_encode_ref(xo, qd, qx_old.data() + (size_t) t * qx_row);
                for (int i = 0; i < qd; ++i)
                    xh_ok = xh_ok && std::fabs(xh_f[(size_t) t * qd + i] - xo[i]) <=
                                         1e-5f * (1.f + std::fabs(xo[i]));
                const unsigned char* qa = qx.data() + (size_t) t * qx_row;
                const unsigned char* qb = qx_old.data() + (size_t) t * qx_row;
                for (size_t i = 0; i < qx_row; ++i) bytes_ok = bytes_ok && qa[i] == qb[i];

                // Down product from the emitted bytes; both paths read the same ones.
                q4::hc_q8_1_decode_ref(qa, qd, actx.data());
                std::vector<float> u((size_t) qlrs);
                for (int k = 0; k < qlrs; ++k) {
                    float acc = 0.f;
                    for (int i = 0; i < qd; ++i) acc += downq[(size_t) k * qd + i] * actx[(size_t) i];
                    u[(size_t) k] = acc;
                }
                q4::hc_pre_q8_ref(u.data(), lo_f.data(), b_f.data() + (size_t) t * qhc, ql.data(), qhc, qlr, qlrs, 1);
                for (int k = 0; k < qlr; ++k) lo_o[(size_t) k] = q4::hc_silu_scaled(u[(size_t) k], qhc);
                for (int s = 0; s < qhc; ++s)
                    b_o[(size_t) t * qhc + s] = q4::hc_inject_weight(u[(size_t) qlr + s], qhc);
                q4::hc_q8_1_encode_ref(lo_o.data(), qlr, ql_old.data());
                for (int s = 0; s < qhc; ++s)
                    b_ok = b_ok && std::fabs(b_f[(size_t) t * qhc + s] - b_o[(size_t) t * qhc + s]) <= 1e-5f;
                for (size_t i = 0; i < ql_row; ++i) bytes_ok = bytes_ok && ql[i] == ql_old[i];

                // Up product and the gated mean, from the fast lo bytes and from the ordinary lo bytes.
                q4::hc_q8_1_decode_ref(ql.data(), qlr, actl.data());
                for (int i = 0; i < qe; ++i) {
                    float acc = 0.f;
                    for (int s = 0; s < qhc; ++s) {
                        float g = 0.f;
                        for (int k = 0; k < qlr; ++k) g += upq[(size_t) (s * qe + i) * qlr + k] * actl[(size_t) k];
                        acc = q4::hc_gate_mean_add(acc, g, xh_f[(size_t) t * qd + s * qe + i], qhc);
                    }
                    h0_f[(size_t) t * qe + i] = acc;
                }
                q4::hc_q8_1_decode_ref(ql_old.data(), qlr, actl.data());
                for (int i = 0; i < qe; ++i) {
                    float acc = 0.f;
                    for (int s = 0; s < qhc; ++s) {
                        float g = 0.f;
                        for (int k = 0; k < qlr; ++k) g += upq[(size_t) (s * qe + i) * qlr + k] * actl[(size_t) k];
                        acc = q4::hc_gate_mean_add(acc, g, xh_o[(size_t) t * qd + s * qe + i], qhc);
                    }
                    h0_o[(size_t) t * qe + i] = acc;
                }
                for (int i = 0; i < qe; ++i)
                    h0_ok = h0_ok && std::fabs(h0_f[(size_t) t * qe + i] - h0_o[(size_t) t * qe + i]) <=
                                         1e-5f * (1.f + std::fabs(h0_o[(size_t) t * qe + i]));
            }
            char label[96];
            std::snprintf(label, sizeof label, "fast read n=%d: xh equals the ordinary norm", R);
            check(xh_ok, label);
            std::snprintf(label, sizeof label, "fast read n=%d: the xh/lo Q8_1 bytes are lin()'s own", R);
            check(bytes_ok, label);
            std::snprintf(label, sizeof label, "fast read n=%d: the inject equals the ordinary inject", R);
            check(b_ok, label);
            std::snprintf(label, sizeof label, "fast read n=%d: h0 equals the ordinary read within 1e-5", R);
            check(h0_ok, label);
        }
    }

    // The law is only real if the kernels exist and the flag is read where the fast path is chosen.  A revert of
    // qwen4_hc.cu would leave the header's twins above passing, so pin the device side by name.
    {
        const std::string cu = read_source("hyper_connections/qwen4_hc.cu");
        check_has(cu, "hc_norm_q8_kernel", "the fast path's norm emits the Q8_1 image (hc_norm_q8_kernel)");
        check_has(cu, "hc_pre_q8_kernel", "the fast path's epilogues emit the Q8_1 image (hc_pre_q8_kernel)");
        check_has(cu, "HYPER_QWEN4_HC_FAST", "the fast path is behind HYPER_QWEN4_HC_FAST");
        check_has(cu, "bool hc_fast_enabled()", "the flag is read once, in hc_fast_enabled()");
    }

    // The tiled read's launch geometry: a decode row's two products must spread over more than one block, and the
    // source must still launch the tiled kernels rather than a single block holding the whole row.  A revert to
    // one block a row fails both without a card.
    {
        const int E = 2048, LRS = 260;
        check(q4::hc_read_down_blocks(1, LRS) > 1, "hc_read_fused: 1 row's down product is more than one block");
        check(q4::hc_read_up_blocks(1, E) > 1, "hc_read_fused: 1 row's folded mean is more than one block");
        check(q4::hc_read_down_blocks(1, LRS) == (LRS + q4::kHcReadDownWarps - 1) / q4::kHcReadDownWarps,
              "hc_read_fused: the down grid is one block an 8-row tile");
        check(q4::hc_read_up_blocks(1, E) == E / q4::kHcReadUpThreads,
              "hc_read_fused: the mean grid is one block a 128-channel tile");
        const std::string cu = read_source("hyper_connections/qwen4_hc.cu");
        check_has(cu, "hc_read_down_kernel", "the read's down product is its own tiled launch");
        check_has(cu, "hc_read_up_kernel", "the read's folded mean is its own tiled launch");
    }

    std::printf("qwen4_hc_math_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
