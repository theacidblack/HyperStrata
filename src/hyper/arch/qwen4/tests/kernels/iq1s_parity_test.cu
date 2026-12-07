// src/hyper/arch/qwen4/tests/kernels/iq1s_parity_test.cu
//
// IQ1_S (ggml type 19) must decode and multiply as llama.cpp does.  The host reference below is written from the
// block layout and the codebook rows in the pinned llama.cpp tree (ggml/src/ggml-common.h:425-430 for
// block_iq1_s, :1132 for IQ1S_DELTA, :1650 for iq1s_grid_gpu), not from the kernel under test: a wrong grid
// entry, a wrong nibble half, a dropped delta or a wrong qh scale all change the value by far more than the
// tolerance.  The vec_dot check drives iq_mmvq(), the dequant check drives iq_dequant_f32().
//
// Needs a card; skips 77 with a printed reason when there is none or when IQ1_S is not routed here.

#include "kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// ggml-common.h:425-430: d (fp16) + QK_K/8 qs + QK_K/16 qh (uint16 each) = 50 bytes per 256 values.
struct TestIq1S {
    uint16_t d;
    uint8_t qs[32];
    uint16_t qh[8];
};
static_assert(sizeof(TestIq1S) == 50, "block_iq1_s is 50 bytes per 256 values");

constexpr float kDelta = 0.125f;   // IQ1S_DELTA, ggml-common.h:1132

// iq1s_grid_gpu rows used here, copied from ggml-common.h:1650: index -> eight 4-bit values (byte j low nibble
// is value j, byte j high nibble is value j + 4, because the kernel masks grid32[1] = grid32[0] >> 4).
struct GridRow { int id; uint32_t word; };
const GridRow kGrid[] = {
    {0,  0x00000000u},
    {1,  0x00000002u},   // {2,0,0,0, 0,0,0,0}
    {2,  0x00000101u},   // {1,1,0,0, 0,0,0,0}
    {3,  0x00000200u},   // {0,2,0,0, 0,0,0,0}
    {4,  0x00000202u},   // {2,2,0,0, 0,0,0,0}
    {25, 0x00000110u},   // {0,1,0,0, 1,0,0,0}  (high nibbles: exercises grid32[1])
};
const int kGridIds[] = {1, 2, 3, 4, 25};
constexpr int kGridIdCount = (int) (sizeof(kGridIds) / sizeof(kGridIds[0]));

uint32_t grid_word(int id) {
    for (const GridRow& r : kGrid)
        if (r.id == id) return r.word;
    return 0;
}

// A block_iq1_s per 256 values: qs[4*ib + il] picks the grid row, qh[ib] carries scale ib (bits 12..14) and the
// delta sign (bit 15), left clear here.  d is 1.0 in fp16.
void fill_block(TestIq1S& b, int block) {
    std::memset(&b, 0, sizeof(b));
    b.d = 0x3C00;   // 1.0h
    for (int i = 0; i < 32; ++i) b.qs[i] = (uint8_t) kGridIds[(block + i) % kGridIdCount];
    for (int ib = 0; ib < 8; ++ib) b.qh[ib] = (uint16_t) (ib << 12);
}

// llama.cpp's dequantize_iq1_s: thread tid writes values 8*tid .. 8*tid+7 of the block.
void host_dequant(const TestIq1S& b, float* out) {
    const float row_d = 1.0f;   // b.d is 1.0h
    for (int tid = 0; tid < 32; ++tid) {
        const int il = tid / 8, ib = tid % 8;
        const uint32_t grid = grid_word(b.qs[4 * ib + il]);
        const float d = row_d * (float) (2 * ((b.qh[ib] >> 12) & 7) + 1);
        const float delta = b.qh[ib] & 0x8000 ? -1.0f - kDelta : -1.0f + kDelta;
        float* y = out + 32 * ib + 8 * il;
        for (int j = 0; j < 8; ++j) {
            const int byte = j & 3;
            const int nibble = j < 4 ? (int) ((grid >> (8 * byte)) & 0xF) : (int) ((grid >> (8 * byte + 4)) & 0xF);
            y[j] = d * ((float) nibble + delta);
        }
    }
}

int failures = 0;
void check(bool ok, const char* what, int at, double got, double want) {
    if (ok) return;
    std::fprintf(stderr, "iq1s_parity: %s at %d (got %.9g, want %.9g)\n", what, at, got, want);
    ++failures;
}

}  // namespace

int main() {
    if (!hyper::kernels::iq_supported(19)) {
        std::printf("iq1s_parity: SKIP - type 19 is not in is_iq() in this build\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("iq1s_parity: SKIP - no CUDA device\n");
        return 77;
    }

    // ---- dequantizer, 4 blocks = 1024 values
    constexpr int kBlocks = 4, kN = kBlocks * 256;
    std::vector<TestIq1S> host(kBlocks);
    std::vector<float> want(kN);
    for (int b = 0; b < kBlocks; ++b) {
        fill_block(host[b], b);
        host_dequant(host[b], want.data() + b * 256);
    }

    void* dev_in = nullptr;
    float* dev_out = nullptr;
    if (cudaMalloc(&dev_in, sizeof(TestIq1S) * kBlocks) != cudaSuccess ||
        cudaMalloc((void**) &dev_out, kN * sizeof(float)) != cudaSuccess) {
        std::printf("iq1s_parity: SKIP - cannot allocate device memory\n");
        return 77;
    }
    cudaMemcpy(dev_in, host.data(), sizeof(TestIq1S) * kBlocks, cudaMemcpyHostToDevice);
    hyper::kernels::iq_dequant_f32(19, dev_in, kN, dev_out, nullptr);
    std::vector<float> got(kN);
    cudaMemcpy(got.data(), dev_out, kN * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    for (int i = 0; i < kN; ++i)
        if (std::fabs(got[i] - want[i]) > 1e-6 * std::fmax(1.0f, std::fabs(want[i])))
            check(false, "dequant", i, got[i], want[i]);

    // ---- vec_dot: one row of 256 values, one column of x = 1.0 (which q8_1 stores exactly)
    TestIq1S dot_block;
    std::memset(&dot_block, 0, sizeof(dot_block));
    dot_block.d = 0x3C00;
    for (int i = 0; i < 32; ++i) dot_block.qs[i] = (uint8_t) kGridIds[i % kGridIdCount];
    for (int ib = 0; ib < 8; ++ib) dot_block.qh[ib] = (uint16_t) ((ib & 3) << 12);   // scales 1,3,5,7
    float w_host[256];
    host_dequant(dot_block, w_host);

    std::vector<float> x(256, 1.0f);
    float* dev_w = nullptr;
    float* dev_x = nullptr;
    float* dev_y = nullptr;
    void* dev_xq = nullptr;
    // 256 floats = 8 q8_1 blocks; block_q8_1 is 36 bytes (2+2+32), see native_mmvq.hpp:25.
    const size_t q8_bytes = (size_t) (256 / 32) * 36;
    cudaMalloc(&dev_w, sizeof(TestIq1S));
    cudaMalloc((void**) &dev_x, 256 * sizeof(float));
    cudaMalloc((void**) &dev_y, sizeof(float));
    cudaMalloc(&dev_xq, q8_bytes);
    cudaMemcpy(dev_w, &dot_block, sizeof(TestIq1S), cudaMemcpyHostToDevice);
    cudaMemcpy(dev_x, x.data(), 256 * sizeof(float), cudaMemcpyHostToDevice);
    hyper::kernels::quantize_q8_1_rows(dev_x, 1, 256, dev_xq, nullptr);   // device pointer
    hyper::kernels::iq_mmvq(19, dev_w, dev_xq, dev_y, 256, 1, 1, nullptr);
    float dot_got = 0.0f;
    cudaMemcpy(&dot_got, dev_y, sizeof(float), cudaMemcpyDeviceToHost);

    double dot_want = 0.0;
    for (int i = 0; i < 256; ++i) dot_want += (double) w_host[i];
    // 5e-3: q8_1 keeps its scale in fp16, so 1/127 is rounded by up to 2^-11; a wrong grid row moves a value by
    // a whole code (>= 1, against values of about 1) and is far outside this band.
    check(std::fabs((double) dot_got - dot_want) <= 5e-3 * std::fmax(1.0, std::fabs(dot_want)),
          "vec_dot against the dequantized reference", 0, dot_got, dot_want);

    cudaFree(dev_in);
    cudaFree(dev_out);
    cudaFree(dev_w);
    cudaFree(dev_x);
    cudaFree(dev_y);
    cudaFree(dev_xq);

    if (failures != 0) {
        std::fprintf(stderr, "iq1s_parity: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("iq1s_parity: dequant and vec_dot agree with the ggml block layout\n");
    return 0;
}
