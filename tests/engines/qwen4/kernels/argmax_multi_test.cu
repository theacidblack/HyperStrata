// tests/engines/qwen4/kernels/argmax_multi_test.cu - the multi-block greedy argmax equals the serial scan.
//
// The law: splitting a ~151K-value row across blocks must not change the pick.  For every n the launcher must
// return the serial scan's value and index, a tie must resolve to the lowest index (including the all-equal row,
// which is index 0), a NaN must never be selected, +inf must be selected where the serial scan selects it, and a
// row with nothing above -inf must give index 0.  Revert the ticket merge or widen the tie rule and this fails.
//
// It also prints the multi-block and one-block costs at 151936 us; speed is printed, never asserted.
//
// Needs a card; skips 77 with a printed reason when there is none.
#include "drafter/argmax_multi.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <vector>

namespace {

int failures = 0;
int checks = 0;
void check(bool ok, const char* name) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        ++failures;
    }
}

const float kNegInf = -std::numeric_limits<float>::infinity();

// The serial scan, in the same order and with the same comparison as the kernel's arg_take: strict `>`, so an
// equal value never displaces the lower index, and a NaN never compares true.
void serial(const std::vector<float>& row, float& val, int& idx) {
    float bv = kNegInf;
    int bi = (int) row.size();
    for (int i = 0; i < (int) row.size(); ++i) {
        const float s = row[i];
        if (s > bv) { bv = s; bi = i; }
    }
    val = bv;
    idx = bi < (int) row.size() ? bi : 0;
}

// A deterministic row, spread over the range but never equal to its neighbours by accident.
std::vector<float> make_row(int n) {
    std::vector<float> row((size_t) n);
    uint32_t s = 12345u;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        row[(size_t) i] = (float) ((int) (s >> 8) % 100000) / 10000.0f - 5.0f;
    }
    return row;
}

// The one-block scan, this test's baseline for the timing line (1024 threads, the vendor-shaped single block).
__global__ void one_block_kernel(const float* __restrict__ logits, int n, float* __restrict__ out_val,
                                 int32_t* __restrict__ out_idx) {
    float bv = __int_as_float(0xff800000);
    int bi = n;
    for (int v = (int) threadIdx.x; v < n; v += (int) blockDim.x) {
        const float s = logits[v];
        if (s > bv) { bv = s; bi = v; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 32 ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < 32 ? si[lane] : n;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (threadIdx.x == 0) {
            out_val[0] = bv;
            out_idx[0] = bi < n ? bi : 0;
        }
    }
}

// Compare the launcher's pick with the serial scan's, for one row.
void expect_same(const std::vector<float>& row, const char* name) {
    const int n = (int) row.size();
    float ref_val = 0.0f;
    int ref_idx = 0;
    serial(row, ref_val, ref_idx);

    float* d_row = nullptr;
    float* d_val = nullptr;
    int32_t* d_idx = nullptr;
    if (cudaMalloc((void**) &d_row, (size_t) n * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &d_val, sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &d_idx, sizeof(int32_t)) != cudaSuccess) {
        check(false, "allocate");
        cudaGetLastError();
        return;
    }
    cudaMemcpy(d_row, row.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice);
    const bool multi = hyper::qwen4::argmax_multi_launch(d_row, n, d_val, d_idx, nullptr);
    float got_val = 0.0f;
    int32_t got_idx = -1;
    cudaMemcpy(&got_val, d_val, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&got_idx, d_idx, sizeof(int32_t), cudaMemcpyDeviceToHost);
    (void) cudaFree(d_row);
    (void) cudaFree(d_val);
    (void) cudaFree(d_idx);

    check(multi, name);   // under the cap and armed: the multi-block grid must have run
    check(got_idx == ref_idx, name);
    check(got_val == ref_val, name);   // -inf equals itself, so this covers the empty row too; a NaN is never picked
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        cudaGetLastError();
        std::printf("argmax_multi_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    cudaSetDevice(0);

#if defined(_WIN32)
    _putenv_s("HYPER_QWEN4_ARGMAX_MULTI", "1");
#else
    setenv("HYPER_QWEN4_ARGMAX_MULTI", "1", 1);
#endif
    if (!hyper::qwen4::argmax_multi_enabled()) {
        std::printf("argmax_multi_test: skip 77, the arm did not read as 1\n");
        return 77;
    }

    // The serial scan's pick, for the shapes a verify window sees plus both sides of the tile.
    for (const int n : {1, 31, 1024, 151936, 4096 * 7 + 13}) {
        char name[64];
        std::snprintf(name, sizeof(name), "serial equality n=%d", n);
        expect_same(make_row(n), name);
    }

    // Ties: every element equal is index 0; a tie deep in the array is the lower index.
    {
        std::vector<float> row(151936, 0.25f);
        expect_same(row, "all-equal row is index 0");
        row[(size_t) 100005] = 2.5f;
        row[(size_t) 100000] = 2.5f;   // the lower of the two equal maxima
        expect_same(row, "deep tie takes the lower index");
        // a tie inside one tile as well as across tiles
        row[(size_t) 8128] = 9.0f;
        row[(size_t) 8190] = 9.0f;
        expect_same(row, "intra-tile tie takes the lower index");
    }

    // NaN and -inf: a NaN never wins, +inf wins where the serial scan picks it, -inf alone gives index 0.
    {
        std::vector<float> row(151936, -3.0f);
        row[(size_t) 70000] = 9.0f;
        expect_same(row, "plain maximum");
        row[(size_t) 70000] = std::numeric_limits<float>::quiet_NaN();
        expect_same(row, "NaN at the maximum is not picked");
        row[(size_t) 5] = std::numeric_limits<float>::infinity();
        expect_same(row, "+inf is picked as the serial scan picks it");

        std::vector<float> banned(151936, kNegInf);
        expect_same(banned, "all -inf is index 0");
        banned[(size_t) 1234] = -1.0f;
        expect_same(banned, "-inf alone leaves the finite maximum");
    }

    // The cost line: printed, not asserted.
    {
        const int n = 151936;
        const std::vector<float> row = make_row(n);
        float* d_row = nullptr;
        float* d_val = nullptr;
        int32_t* d_idx = nullptr;
        cudaMalloc((void**) &d_row, (size_t) n * sizeof(float));
        cudaMalloc((void**) &d_val, sizeof(float));
        cudaMalloc((void**) &d_idx, sizeof(int32_t));
        cudaMemcpy(d_row, row.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice);

        const int iters = 200;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);

        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) hyper::qwen4::argmax_multi_launch(d_row, n, d_val, d_idx, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float multi_ms = 0.0f;
        cudaEventElapsedTime(&multi_ms, e0, e1);

        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) one_block_kernel<<<1, 1024>>>(d_row, n, d_val, d_idx);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float one_ms = 0.0f;
        cudaEventElapsedTime(&one_ms, e0, e1);

        std::printf("argmax_multi: n=%d multi %.2f us, one-block %.2f us (mean of %d)\n", n,
                    (double) (multi_ms * 1000.0f / (float) iters), (double) (one_ms * 1000.0f / (float) iters),
                    iters);
        (void) cudaFree(d_row);
        (void) cudaFree(d_val);
        (void) cudaFree(d_idx);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }

    if (failures == 0) {
        std::printf("argmax_multi_test: %d checks\n", checks);
        return 0;
    }
    return 1;
}
