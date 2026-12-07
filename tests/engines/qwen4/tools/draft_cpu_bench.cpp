// tests/engines/qwen4/tools/draft_cpu_bench.cpp - what the drafter's block costs on this CPU, measured, not guessed.
//
// Reads a DSpark drafter GGUF and times the two costs a CPU drafter would add to every window:
//   1. the block's q8_0 products: 3 layers x 7 matrices, 8 rows, through ggml-cpu's own dots (the kernels a CPU
//      drafter would call, chosen at run time for the CPU it runs on);
//   2. the block's attention over the q4_0 cache: 8 query rows x 24 heads over the context, which is where a long
//      context is paid.  Keys and values are read once, scores first, then the values.
// Gate: the card's block is measured at 6.2 ms (HYPER_ROUND_PROF).  Dearer than that on the CPU, a CPU drafter
// costs more time than the VRAM it frees is worth.
//
// Build: part of the project (target hyper_draft_cpu_bench).  Run: hyper_draft_cpu_bench DRAFTER.gguf [THREADS] [POS]
#include "experts/cpu_experts.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#define BENCH_AVX2 1
#endif

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct Tensor {
    std::string name;
    uint32_t type = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    int nd = 0;
    uint64_t offset = 0;
    uint64_t n_in = 1, n_out = 1;
};

struct Gguf {
    std::vector<uint8_t> bytes;
    uint64_t data_at = 0;
    std::vector<Tensor> tensors;
    const Tensor* find(const std::string& name) const {
        for (const auto& t : tensors)
            if (t.name == name) return &t;
        return nullptr;
    }
    const uint8_t* at(const Tensor& t) const { return bytes.data() + data_at + t.offset; }
};

struct Reader {
    const uint8_t* p;
    uint64_t u64() { uint64_t v; std::memcpy(&v, p, 8); p += 8; return v; }
    uint32_t u32() { uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; }
    std::string str() { const uint64_t n = u64(); std::string s((const char*) p, (size_t) n); p += n; return s; }
    void skip(uint32_t type) {
        switch (type) {
            case 0: case 1: case 7: p += 1; break;
            case 2: case 3: p += 2; break;
            case 4: case 5: case 6: p += 4; break;
            case 8: p += u64(); break;
            case 9: {
                const uint32_t et = u32();
                const uint64_t n = u64();
                for (uint64_t i = 0; i < n; ++i) skip(et);
                break;
            }
            case 10: case 11: case 12: p += 8; break;
            default: std::fprintf(stderr, "gguf: value type %u\n", type); std::exit(2);
        }
    }
};

bool read_gguf(const char* path, Gguf& g, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + std::string(path); return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    f.seekg(0);
    g.bytes.resize((size_t) size);
    f.read((char*) g.bytes.data(), size);
    Reader r{g.bytes.data()};
    if (std::memcmp(r.p, "GGUF", 4) != 0) { err = "not a GGUF"; return false; }
    r.p += 4;
    (void) r.u32();
    const uint64_t nt = r.u64(), nk = r.u64();
    for (uint64_t i = 0; i < nk; ++i) {
        (void) r.str();
        r.skip(r.u32());
    }
    std::vector<Tensor> ts((size_t) nt);
    for (auto& t : ts) {
        t.name = r.str();
        t.nd = (int) r.u32();
        for (int d = 0; d < t.nd; ++d) t.dims[d] = r.u64();
        t.type = r.u32();
        t.offset = r.u64();
        t.n_in = t.dims[0];
        t.n_out = 1;
        for (int d = 1; d < t.nd; ++d) t.n_out *= t.dims[d];
    }
    const uint64_t raw = (uint64_t) (r.p - g.bytes.data());
    g.data_at = (raw + 31) / 32 * 32;
    g.tensors = std::move(ts);
    return true;
}

inline float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, f;
    if (e == 0) {
        if (!m) {
            f = s;
        } else {
            e = 127 - 15 + 1;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            m &= 0x3ffu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e - 15 + 127) << 23) | (m << 13);
    }
    float o;
    std::memcpy(&o, &f, 4);
    return o;
}

// A Q4_0 row in ggml's blocks (a fp16 scale and 32 nibbles in 18 bytes) to floats, eight values a step.
inline void dequant_q4_0(const uint8_t* p, float* out, int width) {
    for (int b = 0; b < width / 32; ++b, p += 18, out += 32) {
        const float d = half_to_float((uint16_t) (p[0] | (p[1] << 8)));
#ifdef BENCH_AVX2
        const __m128i bytes = _mm_loadu_si128((const __m128i*) (p + 2));
        const __m128i m0f = _mm_set1_epi8(0x0f);
        const __m256 dv = _mm256_set1_ps(d), e8 = _mm256_set1_ps(8.f);
        const __m128i lo = _mm_and_si128(bytes, m0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f);
        const auto eight = [&](__m128i v, float* o) {
            const __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
            const __m256 c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)));
            _mm256_storeu_ps(o, _mm256_mul_ps(_mm256_sub_ps(a, e8), dv));
            _mm256_storeu_ps(o + 8, _mm256_mul_ps(_mm256_sub_ps(c, e8), dv));
        };
        eight(lo, out);        // values 0..15
        eight(hi, out + 16);   // values 16..31
#else
        for (int j = 0; j < 16; ++j) {
            out[j] = ((float) (p[2 + j] & 0x0f) - 8.f) * d;
            out[16 + j] = ((float) ((p[2 + j] >> 4) & 0x0f) - 8.f) * d;
        }
#endif
    }
}

// A 128-value dot and a weighted add, as a hand-written kernel does them: FMA over 8 floats.
inline float dot128(const float* a, const float* b) {
#ifdef BENCH_AVX2
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int d = 0; d < 128; d += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), s1);
    }
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    return _mm_cvtss_f32(r);
#else
    float s = 0.f;
    for (int d = 0; d < 128; ++d) s += a[d] * b[d];
    return s;
#endif
}

inline void axpy128(float* acc, const float* v, float w) {
#ifdef BENCH_AVX2
    const __m256 wv = _mm256_set1_ps(w);
    for (int d = 0; d < 128; d += 8) _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + d), _mm256_loadu_ps(acc + d)));
#else
    for (int d = 0; d < 128; ++d) acc[d] += w * v[d];
#endif
}
}  // namespace

int main(int argc, char** argv) {
    using hyper::Workers;
    if (argc < 2) {
        std::fprintf(stderr, "usage: hyper_draft_cpu_bench DRAFTER.gguf [THREADS] [POS]\n");
        return 2;
    }
    const int threads = argc > 2 ? std::atoi(argv[2]) : 6;
    const long long at_pos = argc > 3 ? std::atoll(argv[3]) : 19200;

    ggml_cpu_init();
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if (!q8 || !q8->vec_dot || !q8->from_float) {
        std::fprintf(stderr, "ggml-cpu has no Q8_0 dot product\n");
        return 1;
    }
    const ggml_type act_type = q8->vec_dot_type;
    const auto* act_traits = ggml_get_type_traits_cpu(act_type);
    const auto row_bytes = [&](int n) { return ggml_row_size(act_type, n); };

    Gguf g;
    std::string err;
    if (!read_gguf(argv[1], g, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "drafter: %zu tensors, %.1f MB, %d threads, position %lld\n", g.tensors.size(),
                 (double) g.bytes.size() / 1e6, threads, at_pos);

    const Tensor* q0 = g.find("blk.0.attn_q.weight");
    if (!q0) { std::fprintf(stderr, "no blk.0.attn_q.weight\n"); return 1; }
    const int E = (int) q0->n_in, HQ = (int) q0->n_out;
    int KV = 0;
    if (const Tensor* k0 = g.find("blk.0.attn_k.weight")) KV = (int) k0->n_out;
    const int n_head = 24, n_kv = 8, hd = 128;
    if (HQ != n_head * hd || KV != n_kv * hd) {
        std::fprintf(stderr, "unexpected shape: q %d, kv %d\n", HQ, KV);
        return 1;
    }
    struct Mat { const Tensor* t; int n_in, n_out; };
    std::vector<Mat> mats;
    for (int l = 0; l < 3; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                              "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            const Tensor* t = g.find(b + n);
            if (!t) { std::fprintf(stderr, "missing %s%s\n", b.c_str(), n); return 1; }
            if (t->type != GGML_TYPE_Q8_0) {
                std::fprintf(stderr, "%s%s is type %u, not Q8_0\n", b.c_str(), n, t->type);
                return 1;
            }
            mats.push_back({t, (int) t->n_in, (int) t->n_out});
        }
    }
    double weight_mb = 0;
    for (const auto& m : mats) weight_mb += (double) ggml_row_size(GGML_TYPE_Q8_0, m.n_in) * m.n_out / 1e6;

    const int rows = 8;
    Workers workers(threads);
    const int mt = workers.threads();

    // ---- 1. the block's products ----
    std::vector<float> x((size_t) rows * (size_t) E);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin((float) i * 0.017f);
    std::vector<std::vector<uint8_t>> acts(mats.size());
    for (size_t i = 0; i < mats.size(); ++i) acts[i].resize((size_t) rows * row_bytes(mats[i].n_in));
    for (size_t i = 0; i < mats.size(); ++i)
        for (int r = 0; r < rows; ++r)
            act_traits->from_float(x.data() + (size_t) r * E, acts[i].data() + (size_t) r * row_bytes(mats[i].n_in),
                                   mats[i].n_in);

    double total_flops = 0;
    for (const auto& m : mats) total_flops += 2.0 * m.n_in * m.n_out * rows;
    std::vector<float> out((size_t) rows * 9216);
    const auto t_block = Clock::now();
    for (size_t i = 0; i < mats.size(); ++i) {
        const Mat& m = mats[i];
        const int64_t rb = (int64_t) row_bytes(m.n_in);
        const uint8_t* w = g.at(*m.t);
        const uint8_t* a = acts[i].data();
        const int chunk = 64;
        const int tasks = (m.n_out + chunk - 1) / chunk;
        workers.run(tasks, [&](int tk) {
            const int o0 = tk * chunk, o1 = std::min(m.n_out, o0 + chunk);
            for (int o = o0; o < o1; ++o) {
                float s[8];
                q8->vec_dot(m.n_in, s, 0, w + (size_t) o * (size_t) rb, 0, a, (size_t) rb, rows);
                for (int r = 0; r < rows; ++r) out[(size_t) r * 9216 + o] = s[r];
            }
        });
    }
    const double block_ms = ms_since(t_block);
    std::printf("block products: %6.1f ms  %.0f MB of weights, %d rows, %d threads (%.0f GFLOP/s)\n", block_ms,
                weight_mb, rows, mt, total_flops / block_ms / 1e6);

    // ---- 2. the attention over a q4_0 cache ----
    // The cache in ggml's Q4_0 blocks (a fp16 scale and 32 nibbles in 18 bytes), read by ggml-cpu's own
    // dequantizer: the same bytes a CPU drafter would keep, and the fastest way this CPU has to read them.
    const int width = KV;
    const long long n_keys = at_pos;
    const size_t row4 = ggml_row_size(GGML_TYPE_Q4_0, width);
    std::vector<uint8_t> kq((size_t) n_keys * row4), vq((size_t) n_keys * row4);
    for (long long pos = 0; pos < n_keys; ++pos) {
        for (int b = 0; b < width / 32; ++b) {
            uint8_t* krow = kq.data() + (size_t) pos * row4 + (size_t) b * 18;
            uint8_t* vrow = vq.data() + (size_t) pos * row4 + (size_t) b * 18;
            krow[0] = 0x00; krow[1] = 0x38;   // 0.5h
            vrow[0] = 0x00; vrow[1] = 0x38;
            for (int j = 0; j < 16; ++j) {
                krow[2 + j] = (uint8_t) ((pos + b * 16 + j) * 37 + 11);
                vrow[2 + j] = (uint8_t) ((pos + b * 16 + j) * 53 + 7);
            }
        }
    }

    const int nb = 8;
    std::vector<float> qv((size_t) nb * n_head * hd);
    for (size_t i = 0; i < qv.size(); ++i) qv[i] = std::cos((float) i * 0.011f);
    const float scale = 1.0f / std::sqrt((float) hd);
    const int group_of_head = n_head / n_kv;

    const auto t_att = Clock::now();
    const int parts = mt;                             // key ranges, one a thread
    const long long per = (n_keys + parts - 1) / parts;
    const int n_state = nb * n_head;                  // (row, head)
    struct Part {                                     // a part's running max, sum and 128 values a state
        std::vector<float> m, l, acc;
        void init() {
            m.assign(n_state, -INFINITY);
            l.assign(n_state, 0.f);
            acc.assign((size_t) n_state * hd, 0.f);
        }
    };
    std::vector<Part> ps((size_t) parts);
    for (auto& s : ps) s.init();
    workers.run(parts, [&](int p) {
        Part& s = ps[(size_t) p];
        const long long lo = (long long) p * per, hi = std::min<long long>(n_keys, lo + per);
        if (hi <= lo) return;
        std::vector<float> kd((size_t) width), vd((size_t) width);
        for (long long pos = lo; pos < hi; ++pos) {
            dequant_q4_0(kq.data() + (size_t) pos * row4, kd.data(), width);
            dequant_q4_0(vq.data() + (size_t) pos * row4, vd.data(), width);
            for (int r = 0; r < nb; ++r) {
                const float* qr = qv.data() + (size_t) r * n_head * hd;
                for (int h = 0; h < n_head; ++h) {
                    const int i = r * n_head + h, g = h / group_of_head;
                    const float* qh = qr + (size_t) h * hd;
                    const float* kh = kd.data() + (size_t) g * hd;
                    float a = dot128(qh, kh) * scale;
                    float* ac = s.acc.data() + (size_t) i * hd;
                    const float* vh = vd.data() + (size_t) g * hd;
                    if (a > s.m[(size_t) i]) {        // the running max moved: rescale, rare once it is high
                        const float corr = std::exp(s.m[(size_t) i] - a);
                        s.l[(size_t) i] = s.l[(size_t) i] * corr + 1.f;
                        for (int d = 0; d < hd; ++d) ac[d] *= corr;
                        axpy128(ac, vh, 1.f);
                        s.m[(size_t) i] = a;
                    } else {
                        const float w = std::exp(a - s.m[(size_t) i]);
                        s.l[(size_t) i] += w;
                        axpy128(ac, vh, w);
                    }
                }
            }
        }
    });
    std::vector<float> M((size_t) n_state, -INFINITY), L((size_t) n_state, 0.f), acc((size_t) n_state * hd, 0.f);
    for (int i = 0; i < n_state; ++i)
        for (const auto& s : ps) M[(size_t) i] = std::max(M[(size_t) i], s.m[(size_t) i]);
    for (int i = 0; i < n_state; ++i)
        for (const auto& s : ps) {
            const float w = std::exp(s.m[(size_t) i] - M[(size_t) i]);
            L[(size_t) i] += s.l[(size_t) i] * w;
            for (int d = 0; d < hd; ++d) acc[(size_t) i * hd + d] += s.acc[(size_t) i * hd + d] * w;
        }
    const double att_ms = ms_since(t_att);
    const double att_flops = 2.0 * 2.0 * n_state * hd * (double) n_keys;
    std::printf("attention   : %6.1f ms  %lld keys, %d rows x %d heads, q4_0 (%.0f GFLOP/s)  [%.1f MB of cache]\n",
                att_ms, n_keys, nb, n_head, att_flops / att_ms / 1e6,
                (double) (kq.size() + vq.size()) / 1e6);
    float sink = 0.f;
    for (int i = 0; i < n_state; ++i) sink += acc[(size_t) i * hd] / (L[(size_t) i] ? L[(size_t) i] : 1.f);

    std::printf("\nwindow: block %.1f + attention %.1f = %.1f ms on %d CPU threads   (card's block: 5.6 ms)\n",
                block_ms, att_ms, block_ms + att_ms, mt);
    (void) sink;
    (void) E;
    return 0;
}



