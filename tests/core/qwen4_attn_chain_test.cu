// tests/core/qwen4_attn_chain_test.cu - Qwen4's fused attention-chain launches write the same bytes as the
// sequence they replace.
//
//   1. kv_norm_store_q4_pair: head_norm_rope into a scratch row, then store_q4 of that K row and of the raw V
//      row, against the fused launch.  The whole Q4_0 K and V cache images are compared byte for byte, at 1 and
//      4 rows and at positions around a 32-value block boundary, so the packing and the scale's sign are
//      exercised.  Both the host-position form and the device-position (`at`) form run.
//   2. attn_gate_mul_q8: mul_sigmoid then native_quantize_q8_1, against the fused launch.  The gated floats and
//      the Q8_1 block bytes are compared byte for byte.
//
// Needs a card; prints SKIP and exits 0 without one.
#include "qwen4_attn_chain.hpp"
#include "strata/hyper/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

int g_fails = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qwen4_attn_chain_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, sizeof(T) * (n ? n : 1)), "cudaMalloc");
    ck(cudaMemset(p, 0, sizeof(T) * (n ? n : 1)), "cudaMemset");
    return p;
}

// Bytes of a device buffer of n values, compared as they are: the law here is bitwise equality.
template <typename T>
bool same_bytes(const T* a, const T* b, size_t n, const char* what) {
    std::vector<T> ha(n), hb(n);
    ck(cudaMemcpy(ha.data(), a, sizeof(T) * n, cudaMemcpyDeviceToHost), what);
    ck(cudaMemcpy(hb.data(), b, sizeof(T) * n, cudaMemcpyDeviceToHost), what);
    const bool ok = std::memcmp(ha.data(), hb.data(), sizeof(T) * n) == 0;
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fails;
    return ok;
}

// A deterministic, signed row that makes q4_0's signed-extreme scale matter: the largest |v| is negative for
// some blocks and positive for others.
void fill(std::mt19937& g, std::vector<float>& v, float scale) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& x : v) x = scale * nd(g);
}

void kv_case(std::mt19937& g, int rows, int64_t pos, bool use_at) {
    const int dim = 256, n_kv = 2, n_rot = 64;
    const int width = n_kv * dim, nb = width / 32;
    const float theta = std::pow(1.0e7f, -2.0f / (float) n_rot);
    const float eps = 1.0e-6f;
    const int64_t host_pos = use_at ? pos + 4096 : pos;   // proves the kernel read `at`, not the host argument
    const int64_t cap = pos + rows + 8;

    std::vector<float> kraw((size_t) rows * width), vraw((size_t) rows * width), knorm(dim);
    fill(g, kraw, 2.0f);
    fill(g, vraw, 2.0f);
    fill(g, knorm, 0.7f);
    for (auto& w : knorm) w += 1.0f;   // folded weights are ~1 + w, never zero

    float* dkraw = dev<float>(kraw.size());
    float* dvraw = dev<float>(vraw.size());
    float* dknorm = dev<float>(knorm.size());
    float* dk = dev<float>((size_t) rows * width);   // head_norm_rope's scratch
    uint8_t* kq_old = dev<uint8_t>((size_t) cap * width / 2);
    uint8_t* vq_old = dev<uint8_t>((size_t) cap * width / 2);
    uint16_t* ks_old = dev<uint16_t>((size_t) cap * nb);
    uint16_t* vs_old = dev<uint16_t>((size_t) cap * nb);
    uint8_t* kq_new = dev<uint8_t>((size_t) cap * width / 2);
    uint8_t* vq_new = dev<uint8_t>((size_t) cap * width / 2);
    uint16_t* ks_new = dev<uint16_t>((size_t) cap * nb);
    uint16_t* vs_new = dev<uint16_t>((size_t) cap * nb);
    long long* dat = dev<long long>(1);
    ck(cudaMemcpy(dkraw, kraw.data(), sizeof(float) * kraw.size(), cudaMemcpyHostToDevice), "kraw");
    ck(cudaMemcpy(dvraw, vraw.data(), sizeof(float) * vraw.size(), cudaMemcpyHostToDevice), "vraw");
    ck(cudaMemcpy(dknorm, knorm.data(), sizeof(float) * knorm.size(), cudaMemcpyHostToDevice), "knorm");
    const long long at_pos = (long long) pos;
    ck(cudaMemcpy(dat, &at_pos, sizeof(at_pos), cudaMemcpyHostToDevice), "at");

    // The sequence the fused launch replaces.
    if (use_at) {
        head_norm_rope(dkraw, dim, dknorm, dk, dim, n_kv, n_rot, theta, host_pos, rows, eps, nullptr, nullptr,
                       nullptr, 0, dat, false);
        store_q4_at(dk, kq_old, ks_old, width, dat, rows, 0, nullptr);
        store_q4_at(dvraw, vq_old, vs_old, width, dat, rows, 0, nullptr);
    } else {
        head_norm_rope(dkraw, dim, dknorm, dk, dim, n_kv, n_rot, theta, host_pos, rows, eps, nullptr, nullptr,
                       nullptr, 0, nullptr, false);
        store_q4(dk, kq_old, ks_old, width, host_pos, rows, nullptr);
        store_q4(dvraw, vq_old, vs_old, width, host_pos, rows, nullptr);
    }

    qwen4::kv_norm_store_q4_pair(dkraw, dvraw, dknorm, kq_new, ks_new, vq_new, vs_new, dim, n_kv, n_rot, theta,
                                 (int64_t) host_pos, rows, eps, nullptr, use_at ? dat : nullptr);
    ck(cudaGetLastError(), "kv pair");
    ck(cudaDeviceSynchronize(), "kv pair");

    char name[128];
    std::snprintf(name, sizeof(name), "kv rows %d pos %lld %s K quants", rows, (long long) pos,
                  use_at ? "at" : "host");
    same_bytes(kq_old, kq_new, (size_t) cap * width / 2, name);
    std::snprintf(name, sizeof(name), "kv rows %d pos %lld %s K scales", rows, (long long) pos,
                  use_at ? "at" : "host");
    same_bytes(ks_old, ks_new, (size_t) cap * nb, name);
    std::snprintf(name, sizeof(name), "kv rows %d pos %lld %s V quants", rows, (long long) pos,
                  use_at ? "at" : "host");
    same_bytes(vq_old, vq_new, (size_t) cap * width / 2, name);
    std::snprintf(name, sizeof(name), "kv rows %d pos %lld %s V scales", rows, (long long) pos,
                  use_at ? "at" : "host");
    same_bytes(vs_old, vs_new, (size_t) cap * nb, name);

    cudaFree(dkraw);
    cudaFree(dvraw);
    cudaFree(dknorm);
    cudaFree(dk);
    cudaFree(kq_old);
    cudaFree(vq_old);
    cudaFree(ks_old);
    cudaFree(vs_old);
    cudaFree(kq_new);
    cudaFree(vq_new);
    cudaFree(ks_new);
    cudaFree(vs_new);
    cudaFree(dat);
}

void gate_case(std::mt19937& g, int rows) {
    const int dim = 256, n_head = 16;
    const int groups = rows * n_head;
    const int g_stride = 2 * dim;
    const size_t q8_blocks = (size_t) groups * dim / 32;
    const size_t q8_bytes = q8_blocks * 36;

    std::vector<float> att((size_t) groups * dim), gate((size_t) groups * g_stride);
    fill(g, att, 1.5f);
    fill(g, gate, 1.0f);
    std::vector<float> att_old = att, att_new = att;

    float* datt_old = dev<float>(att.size());
    float* datt_new = dev<float>(att.size());
    float* dgate = dev<float>(gate.size());
    void* dq8_old = dev<unsigned char>(q8_bytes);
    void* dq8_new = dev<unsigned char>(q8_bytes);
    ck(cudaMemcpy(datt_old, att_old.data(), sizeof(float) * att.size(), cudaMemcpyHostToDevice), "att old");
    ck(cudaMemcpy(datt_new, att_new.data(), sizeof(float) * att.size(), cudaMemcpyHostToDevice), "att new");
    ck(cudaMemcpy(dgate, gate.data(), sizeof(float) * gate.size(), cudaMemcpyHostToDevice), "gate");

    mul_sigmoid(datt_old, dgate, dim, groups, g_stride, false, nullptr);
    strata::kernels::native_quantize_q8_1(datt_old, dq8_old, dim * groups, 1, nullptr);
    qwen4::attn_gate_mul_q8(datt_new, dgate, dq8_new, dim, groups, g_stride, false, nullptr);
    ck(cudaGetLastError(), "gate pair");
    ck(cudaDeviceSynchronize(), "gate pair");

    char name[128];
    std::snprintf(name, sizeof(name), "gate rows %d: gated floats", rows);
    same_bytes(datt_old, datt_new, att.size(), name);
    std::snprintf(name, sizeof(name), "gate rows %d: Q8_1 bytes", rows);
    same_bytes((const unsigned char*) dq8_old, (const unsigned char*) dq8_new, q8_bytes, name);

    cudaFree(datt_old);
    cudaFree(datt_new);
    cudaFree(dgate);
    cudaFree(dq8_old);
    cudaFree(dq8_new);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }

    std::mt19937 g(20261206u);
    // Positions on and around a 32-value block boundary; the cache rows themselves are 512 values wide.
    for (int rows : {1, 4}) {
        for (int64_t pos : {0, 31, 32, 33, 63}) {
            kv_case(g, rows, pos, false);
            kv_case(g, rows, pos, true);
        }
    }
    for (int rows : {1, 4}) gate_case(g, rows);

    if (g_fails != 0) {
        std::printf("qwen4_attn_chain_test: FAIL: %d case(s)\n", g_fails);
        return 1;
    }
    std::printf("qwen4_attn_chain_test: PASS\n");
    return 0;
}

