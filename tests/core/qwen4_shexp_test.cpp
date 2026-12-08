// tests/core/qwen4_shexp_test.cpp - Qwen4's shared expert, fused for decode.
//
// No GPU and no model.  The shared expert is six launches a block in qwen4.cpp's moe_shared (gate lin, up lin,
// swiglu_clamp, down lin, gate_inp lin, mul_sigmoid); qwen4_shexp.cu runs them as three tiled launches.  This
// test builds synthetic Q8_0 weights and a synthetic Q8_1 input through the header's own readers and writers,
// then holds the fused reference to two independent answers: a double-precision oracle written from the model's
// formulas, and the straight six-step chain (shexp_split) over the same bytes.  Rows 1, 2, 4 and 8, limits 0
// and 7, at the 1e-4 relative bar.  It also pins the block layouts, the guard, that fo is overwritten, and the
// launch geometry that spreads one row over 81 blocks.
#include "experts/qwen4_shexp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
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

/// max |a - b| <= tol * (1 + peak |b|): the 1e-4 relative bar this file holds the fused path to.
bool within(const std::vector<float>& a, const std::vector<float>& b, float tol) {
    float err = 0.f, peak = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::fabs(a[i] - b[i]));
        peak = std::max(peak, std::fabs(b[i]));
    }
    return err <= tol * (1.f + peak);
}

float sigmoid(double x) { return (float) (1.0 / (1.0 + std::exp(-x))); }

/// fp16 bits for a scale, round to nearest even.  Written here independently of the header, so a rounding
/// change on either side shows up.
std::uint16_t half_of(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t abs = bits & 0x7FFFFFFFu;
    const int ex = (int) ((abs >> 23) & 0xFFu) - 127;
    if (ex > 15) return (std::uint16_t) (sign | 0x7C00u);
    if (ex < -24) return (std::uint16_t) sign;
    if (ex < -14) {
        const std::uint32_t m = (abs & 0x7FFFFFu) | 0x800000u;
        const int sh = -14 - ex;
        std::uint32_t out = m >> (13 + sh);
        const std::uint32_t rem = m & ((1u << (13 + sh)) - 1u), halfway = 1u << (12 + sh);
        if (rem > halfway || (rem == halfway && (out & 1u))) out += 1;
        return (std::uint16_t) (sign | out);
    }
    std::uint32_t out = ((std::uint32_t) (ex + 15) << 10) | ((abs >> 13) & 0x3FFu);
    const std::uint32_t rem = abs & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) out += 1;
    return (std::uint16_t) (sign | out);
}

/// Exact fp16 bits -> f32, subnormals included.  The reader side of half_of, independent of the header.
float from_half(std::uint16_t h) {
    const std::uint32_t sign = (std::uint32_t) (h & 0x8000u) << 16;
    const std::uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    std::uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            std::uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++s;
            }
            out = sign | ((std::uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

/// The activation quantiser, as native_quantize_q8_1 writes a block: the codes from d = amax / 127 in f32, the
/// scale kept as the fp16 value the block stores.  Independent of shexp_q8_1_encode.
void oracle_encode(const float* x, int n, float* d, signed char* q) {
    for (int b = 0; b < n / 32; ++b) {
        const float* src = x + (size_t) b * 32;
        float mx = 0.f;
        for (int j = 0; j < 32; ++j) mx = std::max(mx, std::fabs(src[j]));
        const float d32 = mx / 127.f;
        for (int j = 0; j < 32; ++j) {
            const int c = d32 > 0.f ? (int) std::lround(src[j] / d32) : 0;
            q[(size_t) b * 32 + j] = (signed char) std::max(-127, std::min(127, c));
        }
        d[b] = from_half(half_of(d32));
    }
}

/// The oracle: the six phases in doubles, over dequantised weights and the dequantised input, with the down
/// product's input quantised to Q8_1 exactly as the engine does (the header's encoder is not used).
void oracle(const std::vector<float>& xd, const std::vector<float>& xn, const std::vector<float>& gate,
            const std::vector<float>& up, const std::vector<float>& down, const std::vector<float>& gate_inp,
            float clamp, int e, int hid, int rows, std::vector<float>& fo) {
    std::vector<double> g(hid), u(hid);
    std::vector<float> h(hid), hd(hid);
    std::vector<signed char> hq(hid);
    for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < hid; ++k) {
            double a = 0.0;
            for (int i = 0; i < e; ++i) a += double(gate[(size_t) k * e + i]) * xd[(size_t) t * e + i];
            g[k] = a;
        }
        for (int k = 0; k < hid; ++k) {
            double a = 0.0;
            for (int i = 0; i < e; ++i) a += double(up[(size_t) k * e + i]) * xd[(size_t) t * e + i];
            u[k] = a;
        }
        for (int i = 0; i < hid; ++i) {
            const float gc = std::min((float) g[i], clamp);
            const float uc = std::min(std::max((float) u[i], -clamp), clamp);
            h[i] = gc / (1.f + std::exp(-gc)) * uc;
        }
        oracle_encode(h.data(), hid, hd.data(), hq.data());
        for (int i = 0; i < e; ++i) {
            double a = 0.0;
            for (int k = 0; k < hid; ++k) a += double(down[(size_t) i * hid + k]) * (double) hq[k] * hd[k / 32];
            fo[(size_t) t * e + i] = (float) a;
        }
        double sg = 0.0;
        for (int i = 0; i < e; ++i) sg += double(gate_inp[i]) * xn[(size_t) t * e + i];
        const float s = sigmoid(sg);
        for (int i = 0; i < e; ++i) fo[(size_t) t * e + i] *= s;
    }
}

}  // namespace

int main() {
    // ---- the block layouts ----------------------------------------------------------------------------
    check(q4::kShexpQ8_0BlockBytes == 34 && q4::kShexpQ8_1BlockBytes == 36,
          "q8_0 is 34 bytes a block and q8_1 is 36 (scale, sum, 32 codes)");

    {
        // A known block: the fp16 scale 0.5 is 0x3800, then codes -16..15.
        std::vector<unsigned char> blk(34, 0);
        const std::uint16_t h = 0x3800u;
        blk[0] = (unsigned char) (h & 0xFFu);
        blk[1] = (unsigned char) (h >> 8);
        for (int j = 0; j < 32; ++j) blk[2 + j] = (unsigned char) (signed char) (j - 16);
        std::vector<float> out(32, 0.f);
        q4::shexp_q8_0_row_to_float(blk.data(), 32, out.data());
        bool ok = true;
        for (int j = 0; j < 32; ++j) ok = ok && near(out[j], (float) (j - 16) * 0.5f, 1e-6f);
        check(ok, "q8_0: value j is its int8 code times the block's fp16 scale");
    }

    {
        std::vector<unsigned char> blk(36, 0);
        const std::uint16_t h = 0x3800u;
        blk[0] = (unsigned char) (h & 0xFFu);
        blk[1] = (unsigned char) (h >> 8);
        blk[2] = 0xFFu;   // a garbage sum: the reader must not touch it
        blk[3] = 0x7Bu;
        for (int j = 0; j < 32; ++j) blk[4 + j] = (unsigned char) (signed char) (15 - j);
        std::vector<float> out(32, 0.f);
        q4::shexp_q8_1_row_to_float(blk.data(), 32, out.data());
        bool ok = true;
        for (int j = 0; j < 32; ++j) ok = ok && near(out[j], (float) (15 - j) * 0.5f, 1e-6f);
        check(ok, "q8_1: only the low half of ds is the scale, and value j is code * scale");
    }

    {
        // The header's activation encoder against this file's, on a row that exercises every sign.
        const int n = 64;
        std::vector<float> x(n);
        for (int i = 0; i < n; ++i) x[i] = 0.7f * std::sin(0.37f * (float) i) + 0.02f * (i % 5);
        std::vector<float> d1(n / 32), d2(n / 32);
        std::vector<signed char> q1(n), q2(n);
        q4::shexp_q8_1_encode(x.data(), n, d1.data(), q1.data());
        oracle_encode(x.data(), n, d2.data(), q2.data());
        bool ok = true;
        for (int b = 0; b < n / 32; ++b) ok = ok && d1[b] == d2[b];
        for (int i = 0; i < n; ++i) ok = ok && q1[i] == q2[i];
        check(ok, "q8_1: the encoder and an independent twin agree on every code and scale");
    }

    check(q4::shexp_fused_fits(128, 64, 8), "the shape guard accepts whole blocks at the claimed window");
    check(q4::shexp_fused_fits(128, 64, 16), "the shape guard accepts the kernel's upper row count");
    check(!q4::shexp_fused_fits(128, 64, 0), "the shape guard refuses rows = 0");
    check(!q4::shexp_fused_fits(128, 64, 17), "the shape guard refuses more rows than the kernel takes");
    check(!q4::shexp_fused_fits(0, 64, 1), "the shape guard refuses e = 0");
    check(!q4::shexp_fused_fits(128, 0, 1), "the shape guard refuses hid = 0");
    check(!q4::shexp_fused_fits(120, 64, 1), "the shape guard refuses an e that is not whole 32-value blocks");
    check(!q4::shexp_fused_fits(128, 66, 1), "the shape guard refuses a hid that is not whole 32-value blocks");

    // ---- the fused expert -----------------------------------------------------------------------------
    const int e = 128, hid = 64;
    const int grow = (e / 32) * 34, drow = (hid / 32) * 34, xrow = (e / 32) * 36;

    std::vector<float> wg((size_t) hid * e), wu((size_t) hid * e), wd((size_t) e * hid), ginp(e);
    for (size_t i = 0; i < wg.size(); ++i) wg[i] = 0.05f * std::cos(0.31f * (float) i);
    for (size_t i = 0; i < wu.size(); ++i) wu[i] = 0.04f * std::sin(0.17f * (float) i + 0.3f);
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = 0.03f * std::cos(0.23f * (float) i + 1.1f);
    for (int i = 0; i < e; ++i) ginp[i] = 0.5f * std::sin(0.11f * (float) i);

    std::vector<unsigned char> gb((size_t) hid * grow), ub((size_t) hid * grow), db((size_t) e * drow);
    std::vector<float> gdq((size_t) hid * e), udq((size_t) hid * e), ddq((size_t) e * hid);
    for (int k = 0; k < hid; ++k) {
        q4::shexp_q8_0_quant_row(wg.data() + (size_t) k * e, gb.data() + (size_t) k * grow, e);
        q4::shexp_q8_0_row_to_float(gb.data() + (size_t) k * grow, e, gdq.data() + (size_t) k * e);
        q4::shexp_q8_0_quant_row(wu.data() + (size_t) k * e, ub.data() + (size_t) k * grow, e);
        q4::shexp_q8_0_row_to_float(ub.data() + (size_t) k * grow, e, udq.data() + (size_t) k * e);
    }
    for (int i = 0; i < e; ++i) {
        q4::shexp_q8_0_quant_row(wd.data() + (size_t) i * hid, db.data() + (size_t) i * drow, hid);
        q4::shexp_q8_0_row_to_float(db.data() + (size_t) i * drow, hid, ddq.data() + (size_t) i * hid);
    }

    // The Q8_0 round trip stays within a step of the block's own scale, so the readers and writers agree.
    {
        float mx = 0.f, err = 0.f;
        for (float v : wg) mx = std::max(mx, std::fabs(v));
        for (size_t i = 0; i < wg.size(); ++i) err = std::max(err, std::fabs(gdq[i] - wg[i]));
        check(err <= 0.63f * mx / 127.f, "q8_0: the weight round trip is within one step of the block's scale");
    }

    const int kmax = 8;
    std::vector<float> xn((size_t) kmax * e);
    std::vector<unsigned char> xb((size_t) kmax * xrow);
    for (int t = 0; t < kmax; ++t) {
        for (int i = 0; i < e; ++i)
            xn[(size_t) t * e + i] = 0.6f * std::sin(0.41f * (float) (i + 7 * t)) + 0.05f * (i % 3) + 0.02f * t;
        q4::shexp_q8_1_quant_row(xn.data() + (size_t) t * e, xb.data() + (size_t) t * xrow, e);
    }
    std::vector<float> xd((size_t) kmax * e);
    for (int t = 0; t < kmax; ++t)
        q4::shexp_q8_1_row_to_float(xb.data() + (size_t) t * xrow, e, xd.data() + (size_t) t * e);

    for (float clamp : {0.f, 7.f}) {
        for (int rows : {1, 2, 4, 8}) {
            const std::string tag = "shexp e=128 hid=64 rows=" + std::to_string(rows) +
                                    " clamp=" + std::to_string((int) clamp);
            std::vector<float> fused((size_t) rows * e, 0.f), split((size_t) rows * e, 0.f),
                want((size_t) rows * e, 0.f);
            q4::shexp_fused_ref(xb.data(), xn.data(), gdq.data(), udq.data(), ddq.data(), ginp.data(), clamp,
                                fused.data(), e, hid, rows);
            q4::shexp_split(xb.data(), xn.data(), gb.data(), ub.data(), db.data(), ginp.data(), clamp,
                            split.data(), e, hid, rows);
            oracle(xd, xn, gdq, udq, ddq, ginp, clamp, e, hid, rows, want);
            check(within(fused, want, 1e-4f), tag + ": the fused result matches the double oracle");
            check(within(fused, split, 1e-4f), tag + ": the fused result matches the six-step split");

            // fo is overwritten, never accumulated: a garbage starting buffer gives the same answer.
            std::vector<float> dirty((size_t) rows * e);
            for (size_t i = 0; i < dirty.size(); ++i) dirty[i] = 3.f + 0.25f * (float) (i % 11);
            q4::shexp_fused_ref(xb.data(), xn.data(), gdq.data(), udq.data(), ddq.data(), ginp.data(), clamp,
                                dirty.data(), e, hid, rows);
            bool same = true;
            for (size_t i = 0; i < dirty.size(); ++i) same = same && dirty[i] == fused[i];
            check(same, tag + ": fo is overwritten, not accumulated");
        }
    }

    // The sigmoid gate is applied to the down product: a zero gate_inp makes every gate sigmoid(0) = 0.5.  The
    // oracle applies the same expression, so a missing mul_sigmoid (leaving fo as it was) shows up as twice.
    {
        const int rows = 2;
        std::vector<float> zero(e, 0.f), fused((size_t) rows * e, 0.f), half((size_t) rows * e, 0.f);
        q4::shexp_fused_ref(xb.data(), xn.data(), gdq.data(), udq.data(), ddq.data(), zero.data(), 7.f,
                            fused.data(), e, hid, rows);
        oracle(xd, xn, gdq, udq, ddq, zero, 7.f, e, hid, rows, half);
        check(within(fused, half, 1e-4f), "a zero gate_inp is sigmoid(0) = 0.5, and the oracle agrees");
    }

    // The decode launch geometry: one row of the real shape must spread over more than one block, and the tiles
    // are whole 32-row slices of the output, so every output row is covered exactly once.  A revert to one block
    // a row fails these without a card.
    {
        const int E = 2048, HID = 512;
        check(q4::shexp_gate_up_blocks(1, HID) == 16, "1 row: the gate/up launch is 16 blocks, not one");
        check(q4::shexp_down_blocks(1, E) == 64, "1 row: the down launch is 64 blocks, not one");
        check(q4::shexp_gate_inp_blocks(1) == 1, "1 row: the 2048-multiply gate dot stays one block");
        check(q4::shexp_gate_up_blocks(1, HID) + q4::shexp_gate_inp_blocks(1) + q4::shexp_down_blocks(1, E) > 46,
              "1 row: the fused expert spreads over more blocks than the card has SMs");
        check(HID % q4::kShexpTileRows == 0 && E % q4::kShexpTileRows == 0,
              "the tiled widths are whole 32-row tiles, so no output row is missed or done twice");
        check(q4::shexp_gate_up_blocks(8, HID) == 8 * q4::shexp_gate_up_blocks(1, HID),
              "8 rows: the gate/up block count scales with the rows");
    }

    std::printf("qwen4_shexp_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
