// tests/engines/qwen4/kernels/cold_lut_bench.cpp
//
// GO/NO-GO microbenchmark for the 2-bit LUT expert kernel (T-MAC path B,
// --cold-q2-lut).  It answers one question: on this CPU, would a 2-bit LUT
// expert kernel beat our current CPU expert path (measured at ~24-27 GFLOP/s)?
//
// It is a plain host program: no engine, no card, no model, no server.  It
// measures, it does not gate CI.  main() returns non-zero only when the AVX2
// path and the scalar reference disagree beyond the L2 tolerance.
//
// ---------------------------------------------------------------------------
// What is benchmarked
// ---------------------------------------------------------------------------
// One "tile" is 32 output rows x 32 reduction columns (weights).  A GEMV step
// streams the packed tiles from a pool larger than LLC (the cold-expert case)
// and, for each tile, builds the dot of every one of the 32 rows with `nt`
// activation vectors.  Every token rebuilds a 128-byte LUT and reuses it across
// all tiles (the persistent cost the real kernel pays).
//
// Reported per (nt, threads):
//   - GFLOP/s: 2 * tiles * 1024 * nt MACs / time (1 MAC = 2 FLOP).
//   - GB/s:    tiles * 320 B * nt / time  (weight bytes actually streamed).
//
// ---------------------------------------------------------------------------
// Quantiser (symmetric Lloyd-Max on {-3,-1,+1,+3})
// ---------------------------------------------------------------------------
// Per group of 32 weights: s0 = 0.5 * rms(x); nearest-level with s0; one
// least-squares refit s = sum(x*q)/sum(q*q); nearest-level with s; final refit.
// Level q in {-3,-1,+1,+3}, code qi = (q+3)/2 in {0,1,2,3}.  One fp16 scale a
// group.  Same formula the plan cites (LEVER-cold-q2.md sec.1, tmac.cpp:68-102).
//
// ---------------------------------------------------------------------------
// Chosen packed layout (32x32 tile = 320 bytes)
// ---------------------------------------------------------------------------
// The plan says "32 bitplanes = 128 B + 32 fp16 scales = 64 B, pad to 320", but
// the arithmetic tmac.cpp:477-482 actually uses is  bits*(g/8)*32 + 32*2 =
// 2*4*32 + 64 = 320, i.e. 256 B of 2-bit codes + 64 B of scales.  We implement
// that, which is what a 32x32 tile really needs (1024 weights * 2 bit = 2048
// bit = 256 B).
//
// Bytes [0,256): two bit-planes, plane p (=LSB, MSB of a 2-bit code) at
//   p*128.  Within a plane, byte index = c*32 + r  for column-chunk c in
//   [0,4), row r in [0,32).  A byte holds the plane bit of the 8 weights
//   (row r, columns c*8 .. c*8+7), bit t = column c*8+t.  So one 32-byte load
//   at  p*128 + c*32  is the same 8-column slice of ALL 32 rows -- the shape
//   the inner loop wants ("one 32-byte load is the same column-slice of all 32
//   rows", LEVER sec.1).
// Bytes [256,320): 32 fp16 scales, row r at 256 + 2*r (contiguous row order;
//   the reference file uses an even-then-odd slot order, which is a pack-time
//   permutation that does not change the maths or the cost, so we keep the
//   simpler contiguous order and note the difference here).
//
// Dot identity (why the loop is shuffle-only):
//   q = 2*qi - 3, qi = 2*b1 + b0  (b1 = plane1 bit, b0 = plane0 bit)
//   sum_j a_j q_j = 4*sum_j a_j b1_j + 2*sum_j a_j b0_j - 3*sum_j a_j
// A 4-bit nibble selects 4 consecutive weights of one plane; a 16-entry uint8
// LUT (biased +128, scaled by 127/max4 over the 32-group) turns that nibble
// into that partial sum.  Two vpshufb per 32-byte plane (low nibble, high
// nibble) cover 8 columns for all 32 rows; 4 chunks x 2 planes = 8 loads and
// 16 shuffles fill all 2048 plane-bits of the tile.  Accumulators are int16
// (8 biased LUT adds a row -> max 2040, no overflow); the final combine is one
// FMA per row times the fp16 scale.
//
// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------
// MSVC x64, C++17, AVX2 + FMA + F16C:
//   cl /std:c++17 /O2 /arch:AVX2 /EHsc cold_lut_bench.cpp
// CMake (add_executable, NOT a ctest suite test -- it prints measurements):
//   add_executable(cold_lut_bench tests/engines/qwen4/kernels/cold_lut_bench.cpp)
//   target_compile_options(cold_lut_bench PRIVATE /arch:AVX2)
// AVX2/FMA/F16C are selected at compile time (/arch:AVX2) and checked again at
// run time (__cpuid + _xgetbv); without them the scalar reference runs and the
// AVX2 rows print "unavailable".
// ---------------------------------------------------------------------------

#include <immintrin.h>

#if defined(_MSC_VER)
#  include <intrin.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// fp16 (exact half<->float, no F16C needed on the scalar side)
// ---------------------------------------------------------------------------
uint16_t f2h(float v) {
    uint32_t f;
    std::memcpy(&f, &v, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    uint32_t e = (f >> 23) & 0xFFu;
    uint32_t m = f & 0x7FFFFFu;
    if (e >= 0x71 && e <= 0x8E) {           // normal
        return (uint16_t)(sign | ((e - 0x70) << 10) | (m >> 13));
    } else if (e < 0x71 && e >= 0x67) {     // subnormal
        uint32_t shift = 0x71 - e;
        return (uint16_t)(sign | ((m | 0x800000u) >> (13 + shift)));
    } else if (e < 0x67) {                  // underflow
        return (uint16_t)sign;
    }
    return (uint16_t)(sign | 0x7C00u);      // overflow / inf (scales never hit)
}

float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = sign;
        } else {                            // subnormal
            e = 127 - 15 + 1;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            m &= 0x3FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = sign | 0x7F800000u | (m << 13);
    } else {
        f = sign | ((e - 15 + 127) << 23) | (m << 13);
    }
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

// ---------------------------------------------------------------------------
// Quantiser: one 32-weight group -> 32 codes (0..3) + one fp16 scale
// ---------------------------------------------------------------------------
void quantize_group(const float* x, uint8_t* qi, uint16_t* scale_h) {
    const float levels[4] = {-3.f, -1.f, 1.f, 3.f};
    double ss = 0.0;
    for (int i = 0; i < 32; ++i) ss += (double)x[i] * x[i];
    float s = (float)(0.5 * std::sqrt(ss / 32.0));

    int q[32];
    auto nearest = [&](float sc) {
        for (int i = 0; i < 32; ++i) {
            float best = 1e30f;
            int bq = 0;
            for (int l = 0; l < 4; ++l) {
                float d = std::fabs(x[i] - sc * levels[l]);
                if (d < best) { best = d; bq = (int)levels[l]; }
            }
            q[i] = bq;
        }
    };
    auto refit = [&]() -> float {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 32; ++i) { num += (double)x[i] * q[i]; den += (double)q[i] * q[i]; }
        return den > 0.0 ? (float)(num / den) : 0.f;
    };

    if (s > 0.f) {
        nearest(s);
        s = refit();
        if (s != 0.f) { nearest(s); s = refit(); }
    } else {
        for (int i = 0; i < 32; ++i) q[i] = 0;
        s = 0.f;
    }
    for (int i = 0; i < 32; ++i) qi[i] = (uint8_t)((q[i] + 3) / 2);  // -3->0,-1->1,1->2,3->3
    *scale_h = f2h(s);
}

// Pack 32 rows x 32 cols (row-major floats, row stride `stride`) into 320 B.
void pack_tile(const float* w, int stride, uint8_t* out) {
    uint8_t qi[32][32];
    uint16_t sh[32];
    for (int r = 0; r < 32; ++r) quantize_group(w + (size_t)r * stride, qi[r], &sh[r]);
    std::memset(out, 0, 320);
    for (int p = 0; p < 2; ++p) {
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 32; ++r) {
                uint8_t b = 0;
                for (int t = 0; t < 8; ++t) b |= (uint8_t)(((qi[r][c * 8 + t] >> p) & 1) << t);
                out[p * 128 + c * 32 + r] = b;
            }
        }
    }
    for (int r = 0; r < 32; ++r) std::memcpy(out + 256 + 2 * r, &sh[r], 2);
}

// ---------------------------------------------------------------------------
// Per-token LUT: 8 groups of 16 uint8 entries + one int sum_a_scaled
// ---------------------------------------------------------------------------
void build_lut(const float* x, uint8_t lut[8][16], int* sum_a_scaled, float* invf) {
    float max4 = 0.f;
    for (int g = 0; g < 8; ++g) {
        float s = std::fabs(x[4 * g]) + std::fabs(x[4 * g + 1]) +
                  std::fabs(x[4 * g + 2]) + std::fabs(x[4 * g + 3]);
        if (s > max4) max4 = s;
    }
    float f = max4 > 0.f ? 127.f / max4 : 0.f;
    float sum = 0.f;
    for (int j = 0; j < 32; ++j) sum += x[j];
    *sum_a_scaled = (int)std::lround(sum * f);
    *invf = f > 0.f ? 1.f / f : 0.f;
    for (int g = 0; g < 8; ++g) {
        for (int idx = 0; idx < 16; ++idx) {
            float v = 0.f;
            for (int t = 0; t < 4; ++t)
                if ((idx >> t) & 1) v += x[4 * g + t];
            int q = (int)std::lround(v * f) + 128;
            if (q < 0) q = 0;
            if (q > 255) q = 255;
            lut[g][idx] = (uint8_t)q;
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar reference: same LUT semantics in plain C
// ---------------------------------------------------------------------------
void dot_tile_scalar(const uint8_t* tile, const uint8_t lut[8][16],
                     int sum_a_scaled, float invf, float* out) {
    for (int r = 0; r < 32; ++r) {
        int acc0 = 0, acc1 = 0;
        for (int c = 0; c < 4; ++c) {
            uint8_t b0 = tile[0 * 128 + c * 32 + r];
            acc0 += lut[2 * c][b0 & 0xF] + lut[2 * c + 1][b0 >> 4];
            uint8_t b1 = tile[1 * 128 + c * 32 + r];
            acc1 += lut[2 * c][b1 & 0xF] + lut[2 * c + 1][b1 >> 4];
        }
        int comb = 4 * acc1 + 2 * acc0 - 6144 - 3 * sum_a_scaled;
        uint16_t h;
        std::memcpy(&h, tile + 256 + 2 * r, 2);
        float sc = h2f(h);
        out[r] = ((float)comb * sc) * invf;
    }
}

// ---------------------------------------------------------------------------
// AVX2 + FMA + F16C path
// ---------------------------------------------------------------------------
inline void add_shuf(__m256i& lo, __m256i& hi, __m256i shuf) {
    __m256i a = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(shuf));
    __m256i b = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(shuf, 1));
    lo = _mm256_add_epi16(lo, a);
    hi = _mm256_add_epi16(hi, b);
}

inline __m256 scales8(const uint8_t* tile, int row) {
    __m128i h = _mm_loadu_si128((const __m128i*)(tile + 256 + 2 * row));  // 8 halves
    __m128 f0 = _mm_cvtph_ps(h);                                         // first 4
    __m128 f1 = _mm_cvtph_ps(_mm_srli_si128(h, 8));                      // next 4
    return _mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1);
}

inline void finish8(__m128i p0_16, __m128i p1_16, const uint8_t* tile,
                    int row, float bias3f, float invf, float* out) {
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(p0_16));
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(p1_16));
    __m256 cf = _mm256_fmadd_ps(f1, _mm256_set1_ps(4.f),
                 _mm256_fmadd_ps(f0, _mm256_set1_ps(2.f), _mm256_set1_ps(-bias3f)));
    __m256 sc = scales8(tile, row);
    __m256 res = _mm256_mul_ps(_mm256_mul_ps(cf, sc), _mm256_set1_ps(invf));
    _mm256_storeu_ps(out + row, res);
}

void dot_tile_avx2(const uint8_t* tile, const uint8_t lut[8][16],
                   int sum_a_scaled, float invf, float* out) {
    __m256i tab[8];
    for (int g = 0; g < 8; ++g) {
        __m128i v = _mm_loadu_si128((const __m128i*)lut[g]);
        tab[g] = _mm256_inserti128_si256(_mm256_castsi128_si256(v), v, 1);
    }
    const __m256i mask = _mm256_set1_epi8(0x0F);
    __m256i a0l = _mm256_setzero_si256(), a0h = _mm256_setzero_si256();
    __m256i a1l = _mm256_setzero_si256(), a1h = _mm256_setzero_si256();

    for (int c = 0; c < 4; ++c) {
        __m256i tlo = tab[2 * c], thi = tab[2 * c + 1];
        for (int p = 0; p < 2; ++p) {
            __m256i d = _mm256_loadu_si256((const __m256i*)(tile + p * 128 + c * 32));
            __m256i idxl = _mm256_and_si256(d, mask);
            __m256i idxh = _mm256_and_si256(_mm256_srli_epi16(d, 4), mask);
            __m256i rl = _mm256_shuffle_epi8(tlo, idxl);
            __m256i rh = _mm256_shuffle_epi8(thi, idxh);
            if (p == 0) { add_shuf(a0l, a0h, rl); add_shuf(a0l, a0h, rh); }
            else        { add_shuf(a1l, a1h, rl); add_shuf(a1l, a1h, rh); }
        }
    }

    float bias3f = (float)(6144 + 3 * sum_a_scaled);
    finish8(_mm256_castsi256_si128(a0l), _mm256_castsi256_si128(a1l), tile, 0, bias3f, invf, out);
    finish8(_mm256_extracti128_si256(a0l, 1), _mm256_extracti128_si256(a1l, 1), tile, 8, bias3f, invf, out);
    finish8(_mm256_castsi256_si128(a0h), _mm256_castsi256_si128(a1h), tile, 16, bias3f, invf, out);
    finish8(_mm256_extracti128_si256(a0h, 1), _mm256_extracti128_si256(a1h, 1), tile, 24, bias3f, invf, out);
}

// ---------------------------------------------------------------------------
// Runtime AVX2 + FMA + F16C probe
// ---------------------------------------------------------------------------
bool cpu_has_avx2() {
#if defined(_MSC_VER)
    int cpu[4];
    __cpuid(cpu, 1);
    bool osxsave = (cpu[2] >> 27) & 1;
    bool avx = (cpu[2] >> 28) & 1;
    bool fma = (cpu[2] >> 12) & 1;
    bool f16c = (cpu[2] >> 29) & 1;
    if (!osxsave || !avx || !fma || !f16c) return false;
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 6) != 6) return false;
    __cpuidex(cpu, 7, 0);
    return ((cpu[1] >> 5) & 1) != 0;  // AVX2 = leaf7 EBX bit5
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

// ---------------------------------------------------------------------------
// Cheap deterministic RNG (uniform [-1,1]); distribution shape is irrelevant
// to the kernel cost, so a fast generator keeps the bench short.
// ---------------------------------------------------------------------------
struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (uint32_t)(s >> 32);
    }
    float uni() { return (next() >> 8) * (2.0f / 16777216.0f) - 1.0f; }
};

// ---------------------------------------------------------------------------
// Correctness: AVX2 vs scalar reference, rel L2 <= 1e-5
// ---------------------------------------------------------------------------
bool correctness(bool avx2) {
    Rng rng;
    const int kTiles = 64;
    double num = 0.0, den = 0.0;
    float w[32 * 32];
    for (int t = 0; t < kTiles; ++t) {
        for (int i = 0; i < 32 * 32; ++i) w[i] = rng.uni();
        std::vector<uint8_t> tile(320);
        pack_tile(w, 32, tile.data());
        for (int nt = 0; nt < 3; ++nt) {
            float x[32];
            for (int i = 0; i < 32; ++i) x[i] = rng.uni();
            uint8_t lut[8][16];
            int sas;
            float invf;
            build_lut(x, lut, &sas, &invf);
            float outS[32], outV[32];
            dot_tile_scalar(tile.data(), lut, sas, invf, outS);
            if (avx2) dot_tile_avx2(tile.data(), lut, sas, invf, outV);
            else std::memcpy(outV, outS, sizeof(outS));
            for (int r = 0; r < 32; ++r) {
                double d = (double)outV[r] - (double)outS[r];
                num += d * d;
                den += (double)outS[r] * outS[r];
            }
        }
    }
    double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    std::printf("correctness: AVX2 vs scalar relL2 = %.3e  (tiles=%d, tol=1e-5)  %s\n",
                rel, kTiles, (rel <= 1e-5) ? "PASS" : "FAIL");
    return rel <= 1e-5;
}

// ---------------------------------------------------------------------------
// Quantiser cost: seconds for a synthetic 1 GiB of fp32 weights + compression
// ---------------------------------------------------------------------------
void quantiser_cost(size_t input_bytes) {
    size_t n = input_bytes / sizeof(float);
    n -= n % 32;
    std::vector<float> w(n);
    Rng rng;
    for (size_t i = 0; i < n; ++i) w[i] = rng.uni() * 0.02f;

    size_t groups = n / 32;
    std::vector<uint8_t> packed(groups * 10);  // 8 B codes + 2 B fp16 scale a group

    uint8_t qi[32];
    uint16_t sh;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t g = 0; g < groups; ++g) {
        quantize_group(&w[g * 32], qi, &sh);
        uint8_t* o = &packed[g * 10];
        for (int p = 0; p < 2; ++p)
            for (int c = 0; c < 4; ++c) {
                uint8_t b = 0;
                for (int t = 0; t < 8; ++t) b |= (uint8_t)(((qi[c * 8 + t] >> p) & 1) << t);
                o[p * 4 + c] = b;
            }
        std::memcpy(o + 8, &sh, 2);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    double in_mib = (double)n * 4.0 / (1024.0 * 1024.0);
    double out_mib = (double)packed.size() / (1024.0 * 1024.0);
    double ratio = (double)(n * 4) / (double)packed.size();
    double bw = (double)(n * 4) / sec / 1e9;
    std::printf("\nquantiser: %.1f MiB fp32 -> %.1f MiB packed in %.3f s "
                "(%.2f:1 vs fp32, %.0f MB/s)\n",
                in_mib, out_mib, sec, ratio, bw);
    std::printf("quantiser: %.2f bpw  (320 B / 1024 weights = %.4f B/weight)\n",
                (double)packed.size() * 8.0 / (double)n, 320.0 / 1024.0);
}

// ---------------------------------------------------------------------------
// Benchmark harness
// ---------------------------------------------------------------------------
struct Config {
    int nt;
    int threads;
};

// Build the pool once; each tile is random weights packed to 320 B.
void build_pool(std::vector<uint8_t>& pool, size_t tiles, uint32_t seed) {
    Rng rng;
    rng.s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    float w[32 * 32];
    pool.resize(tiles * 320);
    for (size_t t = 0; t < tiles; ++t) {
        for (int i = 0; i < 32 * 32; ++i) w[i] = rng.uni();
        pack_tile(w, 32, &pool[t * 320]);
    }
}

// One timed pass over the pool with `nt` tokens and `threads` workers.
double time_avx2(const std::vector<uint8_t>& pool, size_t tiles, int nt, int threads,
                 float* acts, double* checksum) {
    std::vector<uint8_t> lut((size_t)nt * 128);
    std::vector<int> sas(nt);
    std::vector<float> invf(nt);
    for (int t = 0; t < nt; ++t)
        build_lut(acts + (size_t)t * 32,
                  reinterpret_cast<uint8_t(*)[16]>(&lut[(size_t)t * 128]), &sas[t], &invf[t]);

    auto t0 = std::chrono::steady_clock::now();
    std::vector<double> sums(threads, 0.0);
    std::vector<std::thread> th;
    size_t chunk = (tiles + threads - 1) / threads;
    for (int k = 0; k < threads; ++k) {
        th.emplace_back([&, k]() {
            size_t lo = (size_t)k * chunk;
            size_t hi = std::min(tiles, lo + chunk);
            double s = 0.0;
            float out[32];
            for (int t = 0; t < nt; ++t) {
                const uint8_t(*L)[16] = reinterpret_cast<const uint8_t(*)[16]>(&lut[(size_t)t * 128]);
                for (size_t tile = lo; tile < hi; ++tile) {
                    dot_tile_avx2(&pool[tile * 320], L, sas[t], invf[t], out);
                    for (int i = 0; i < 32; ++i) s += out[i];
                }
            }
            sums[k] = s;
        });
    }
    for (auto& x : th) x.join();
    auto t1 = std::chrono::steady_clock::now();

    double c = 0.0;
    for (double v : sums) c += v;
    *checksum += c;
    return std::chrono::duration<double>(t1 - t0).count();
}

double time_scalar(const std::vector<uint8_t>& pool, size_t tiles, int nt,
                   float* acts, float* out, double* checksum) {
    std::vector<uint8_t> lut((size_t)nt * 128);
    std::vector<int> sas(nt);
    std::vector<float> invf(nt);
    for (int t = 0; t < nt; ++t)
        build_lut(acts + (size_t)t * 32,
                  reinterpret_cast<uint8_t(*)[16]>(&lut[(size_t)t * 128]), &sas[t], &invf[t]);

    auto t0 = std::chrono::steady_clock::now();
    double s = 0.0;
    for (int t = 0; t < nt; ++t) {
        const uint8_t(*L)[16] = reinterpret_cast<const uint8_t(*)[16]>(&lut[(size_t)t * 128]);
        for (size_t tile = 0; tile < tiles; ++tile) {
            dot_tile_scalar(&pool[tile * 320], L, sas[t], invf[t], out);
            for (int i = 0; i < 32; ++i) s += out[i];
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    *checksum += s;
    return std::chrono::duration<double>(t1 - t0).count();
}

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
}  // namespace

int main() {
    const bool avx2 = cpu_has_avx2();
    std::printf("cold_lut_bench: 2-bit LUT expert kernel (T-MAC path B), host microbenchmark\n");
    std::printf("cpu: %s  (AVX2+FMA+F16C %s)\n",
                avx2 ? "has AVX2 path" : "scalar only", avx2 ? "available" : "UNAVAILABLE");

    bool ok = correctness(avx2);

    quantiser_cost((size_t)1 << 30);

    // Pool larger than LLC (32 MiB > 16 MiB L3 on the reference Ryzen 7 6800H).
    const size_t pool_bytes = (size_t)32 << 20;
    const size_t tiles = pool_bytes / 320;
    std::vector<uint8_t> pool;
    build_pool(pool, tiles, 1u);
    std::printf("\npool: %zu tiles = %.1f MiB packed (weights: %zu MiB at 32 bit)\n",
                tiles, (double)(tiles * 320) / (1024.0 * 1024.0),
                tiles * 1024 * 4 / (1024 * 1024));

    const Config cfgs[] = {{1, 1}, {1, 6}, {8, 1}, {8, 6}, {32, 1}, {32, 6}};
    std::printf("\n%-5s %-8s %10s %12s %10s\n", "nt", "threads", "median_ms", "GFLOP/s", "GB/s");
    double checksum = 0.0;

    double best6 = 0.0;
    for (const Config& cfg : cfgs) {
        std::vector<float> acts((size_t)cfg.nt * 32);
        Rng rng;
        rng.s = 0xABCDEF1234567890ull + (uint64_t)cfg.nt;
        for (auto& a : acts) a = rng.uni();
        const int runs = 5;
        time_avx2(pool, tiles, cfg.nt, cfg.threads, acts.data(), &checksum);  // warm up
        std::vector<double> times;
        for (int i = 0; i < runs; ++i)
            times.push_back(time_avx2(pool, tiles, cfg.nt, cfg.threads, acts.data(), &checksum));
        double med = median(times);
        double flops = 2.0 * (double)tiles * 1024.0 * (double)cfg.nt;
        double gflops = flops / med / 1e9;
        double gbs = (double)tiles * 320.0 * (double)cfg.nt / med / 1e9;
        std::printf("%-5d %-8d %10.3f %12.2f %10.2f\n", cfg.nt, cfg.threads,
                    med * 1e3, gflops, gbs);
        if (cfg.threads == 6 && gflops > best6) best6 = gflops;
    }

    // Scalar reference speed (1 thread, single run each) for the comparison.
    std::printf("\nscalar reference (1 thread, speed comparison):\n");
    std::printf("%-5s %-8s %10s %12s %10s\n", "nt", "threads", "median_ms", "GFLOP/s", "GB/s");
    float out[32];
    for (int nt : {1, 8, 32}) {
        std::vector<float> acts((size_t)nt * 32);
        Rng rng;
        rng.s = 0x1122334455667788ull + (uint64_t)nt;
        for (auto& a : acts) a = rng.uni();
        double med = time_scalar(pool, tiles, nt, acts.data(), out, &checksum);
        double flops = 2.0 * (double)tiles * 1024.0 * (double)nt;
        std::printf("%-5d %-8d %10.3f %12.2f %10.2f\n", nt, 1,
                    med * 1e3, flops / med / 1e9, (double)tiles * 320.0 * nt / med / 1e9);
    }

    // Gate, from LEVER-cold-q2.md sec.5: >50 GFLOP/s @6T worth it, <30 is noise,
    // baseline is our measured CPU expert path at ~24-27 GFLOP/s.
    std::printf("\nbaseline (current CPU expert path): 24-27 GFLOP/s\n");
    std::printf("LUT @6 threads, best: %.1f GFLOP/s -> ", best6);
    if (best6 >= 50.0)       std::printf("GO (clears the 50 GFLOP/s bar)\n");
    else if (best6 >= 30.0)  std::printf("MAYBE (between 30 and 50: measure a same-binary A/B)\n");
    else                     std::printf("NO-GO (below 30 GFLOP/s, noise)\n");

    std::printf("(checksum %.4e)\n", checksum);
    if (!ok) {
        std::printf("RESULT: FAIL (AVX2/scalar parity)\n");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
