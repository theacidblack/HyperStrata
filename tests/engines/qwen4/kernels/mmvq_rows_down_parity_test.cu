// tests/engines/qwen4/kernels/mmvq_rows_down_parity_test.cu
//
// F2 rows-down identity gate (RAW/ref/qwen4-upstream-2026-12-10/fused-down-f2-design.md section 3,
// identity gate (a)): the rows-down output is bit-equal, row by row, to native_q5_k_mmvq run once a
// row.  The kernel is DEAD until the rows.cpp switch (F3-S4 + the HYPER_QWEN4_ROWS_PATH measurement);
// this file only proves the kernel, and native_mmvq_rows_down has no caller in rows.cpp.
// Skips 77 with a printed reason when there is no card (see qwen4_device_hits_test.py).
//
// Named case: one class run of three experts with counts 3, 5 and 9 - the 9 proves a prefill group
// wider than the planned-down cap of 8, and 9 > 3 / 9 > 5 is the padded-tile case the design removes
// (r.most is the widest expert; a kernel that sourced every expert with r.most would overwrite the
// narrow experts' neighbours). Experts 0 and 1 share one weight matrix (same table slot, distinct
// activation rows); expert 2 has its own. Refusals by name are pinned too (type, experts, cap,
// entries, baked row cap).
//
// Two destination cases, because the plan carries one dst word an entry (rows.cpp's d_place):
//   - contiguous places, dst[e] = src[e]: the original layout, and the class run's common shape;
//   - gapped places, dst[e] = (7*e + 3) % 17: a permutation with no contiguous run, so a kernel that
//     wrote dst_base + ord would land on the wrong row.  Both are compared bit for bit.
//
// Needs a card; skips 77 with a printed reason when there is none.

#include "kernels/native/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct TestQ5K {
    uint16_t dm[2];
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(TestQ5K) == 176, "Q5_K is 176 bytes per 256 values");

constexpr int kType = 13;      // Q5_K, the design's down instance
constexpr int kNin = 512;      // down: 2048 rows x 512 in
constexpr int kNout = 2048;
constexpr int kExperts = 3;
constexpr int kEntCap = 32;                      // plan capacity in entries (src[]/dst[] stride)
constexpr int kCounts[kExperts] = {3, 5, 9};   // 9 > the planned-down group cap of 8
constexpr int kTotal = 17;                       // rows laid back to back
constexpr int kMaxRows = 9;                      // r.most: the widest expert, padding source
constexpr int kMatrices = 2;                     // experts 0 and 1 share matrix 0
constexpr int kBlockBytes = 176;
constexpr int kBlocksPerRow = kNin / 256;        // 2

// The planned-down twin's per-entry word, mirrored: counts(4) | start(experts+1) | src(cap) | dst(cap) | id(experts).
constexpr int kPlanHeaderWords = 4;
constexpr int kStartOff = kPlanHeaderWords;
constexpr int kSrcOff = kStartOff + kExperts + 1;
constexpr int kDstOff = kSrcOff + kEntCap;
constexpr int kIdOff = kDstOff + kEntCap;
constexpr int kPlanWords = kIdOff + kExperts;

uint32_t rng = 0x24681357u;
uint8_t next_byte() {
    rng = rng * 1664525u + 1013904223u;
    return (uint8_t) (rng >> 24);
}

int failures = 0;
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "mmvq_rows_down_parity: FAIL %s\n", what);
        ++failures;
    }
}

// plan[0] = experts, plan[1] = entries; start[g]..start[g+1] is expert g's run; src[e]/dst[e] are
// one word an entry, exactly the arrays a rows.cpp switch fills from d_place.
std::vector<int32_t> build_plan(const int* src_rows, const int* dst_places, const int* matrix_of) {
    std::vector<int32_t> plan((std::size_t) kPlanWords, 0);
    plan[0] = kExperts;
    plan[1] = kTotal;
    int32_t* start = plan.data() + kStartOff;
    start[0] = 0;
    for (int e = 0; e < kExperts; ++e) start[e + 1] = start[e] + kCounts[e];
    for (int e = 0; e < kExperts; ++e) {
        for (int i = 0; i < kCounts[e]; ++i) {
            const int ent = start[e] + i;
            plan[kSrcOff + ent] = src_rows[ent];
            plan[kDstOff + ent] = dst_places[ent];
        }
        plan[kIdOff + e] = matrix_of[e];   // experts 0 and 1 share matrix 0
    }
    return plan;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("mmvq_rows_down_parity: SKIP - no CUDA device\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("mmvq_rows_down_parity: SKIP - cannot create a stream\n");
        return 77;
    }

    const std::size_t matrix_bytes = (std::size_t) kNout * kBlocksPerRow * kBlockBytes;
    std::vector<uint8_t> w((std::size_t) kMatrices * matrix_bytes);
    for (uint8_t& b : w) b = next_byte();
    for (int m = 0; m < kMatrices; ++m) {
        for (int row = 0; row < kNout; ++row) {
            for (int k = 0; k < kBlocksPerRow; ++k) {
                uint8_t* p = w.data() + ((std::size_t) m * kNout * kBlocksPerRow +
                                         (std::size_t) row * kBlocksPerRow + k) * kBlockBytes;
                p[0] = 0x00; p[1] = 0x3C;   // dm.x = 1.0
                p[2] = 0x00; p[3] = 0x00;   // dm.y = 0
            }
        }
    }

    void* d_w = nullptr;
    float* d_h = nullptr;
    void* d_q8 = nullptr;
    float* d_ref = nullptr;
    float* d_got = nullptr;
    int32_t* d_plan = nullptr;
    const void** d_table = nullptr;
    const std::size_t q8_row = hyper::kernels::native_q8_1_bytes(kNin, 1);
    if (cudaMalloc(&d_w, w.size()) != cudaSuccess ||
        cudaMalloc((void**) &d_h, (std::size_t) kTotal * kNin * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_q8, q8_row * kTotal) != cudaSuccess ||
        cudaMalloc((void**) &d_ref, (std::size_t) kTotal * kNout * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &d_got, (std::size_t) kTotal * kNout * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &d_plan, (std::size_t) kPlanWords * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &d_table, (std::size_t) kMatrices * sizeof(void*)) != cudaSuccess) {
        std::printf("mmvq_rows_down_parity: SKIP - cannot allocate device memory\n");
        return 77;
    }
    cudaMemcpy(d_w, w.data(), w.size(), cudaMemcpyHostToDevice);

    // One class run's rows, back to back: expert 0 at row 0, expert 1 at row 3, expert 2 at row 8.
    std::vector<float> h((std::size_t) kTotal * kNin);
    for (float& v : h) v = ((int) next_byte() - 127) / 128.0f;
    cudaMemcpy(d_h, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    hyper::kernels::native_quantize_q8_1(d_h, d_q8, kNin, kTotal, stream);

    const void* matrix_base[kMatrices] = {
        d_w, static_cast<const uint8_t*>(d_w) + matrix_bytes};
    cudaMemcpy(d_table, matrix_base, sizeof(matrix_base), cudaMemcpyHostToDevice);

    int src_rows[kTotal];
    for (int r = 0; r < kTotal; ++r) src_rows[r] = r;
    int matrix_of[kExperts] = {0, 0, 1};

    // Case 1: contiguous places, the original class-run shape (dst[e] == src[e]).
    int contiguous[kTotal];
    for (int r = 0; r < kTotal; ++r) contiguous[r] = r;
    // Case 2: gapped places. 7 is coprime with 17, so this is a permutation and no run is contiguous;
    // a kernel that wrote dst_base + ord would overwrite the wrong places.
    int gapped[kTotal];
    for (int r = 0; r < kTotal; ++r) gapped[r] = (7 * r + 3) % kTotal;

    const int* cases[2] = {contiguous, gapped};
    const char* case_names[2] = {"case_shared_weight_padded_contiguous_3x3_5_9",
                                 "case_gapped_places_3x3_5_9"};

    std::vector<float> want((std::size_t) kTotal * kNout), got((std::size_t) kTotal * kNout);
    for (int c = 0; c < 2; ++c) {
        const int* dst_places = cases[c];
        const std::vector<int32_t> plan = build_plan(src_rows, dst_places, matrix_of);
        cudaMemcpy(d_plan, plan.data(), plan.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        // Reference: native_q5_k_mmvq once a row, into the same per-entry place table (d_place).
        for (int e = 0; e < kExperts; ++e) {
            const int m = matrix_of[e];
            for (int i = 0, ent = (e == 0 ? 0 : (e == 1 ? kCounts[0] : kCounts[0] + kCounts[1]));
                 i < kCounts[e]; ++i, ++ent) {
                hyper::kernels::native_q5_k_mmvq(
                    matrix_base[m], static_cast<const uint8_t*>(d_q8) + (std::size_t) src_rows[ent] * q8_row,
                    d_ref + (std::size_t) dst_places[ent] * kNout, kNin, kNout, 1, stream);
            }
        }

        hyper::kernels::MmvqRowsDown rows{d_plan, d_table, kExperts, kEntCap, kTotal, kMaxRows, 0, d_q8, q8_row,
                                          d_got, (std::size_t) kNout};
        const bool ran = hyper::kernels::native_mmvq_rows_down(kType, rows, kNin, kNout, stream);
        check(ran, (std::string(case_names[c]) + ": rows-down ran").c_str());
        cudaStreamSynchronize(stream);

        cudaMemcpy(want.data(), d_ref, want.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(got.data(), d_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int r = 0; r < kTotal; ++r) {
            const bool same = std::memcmp(&want[(std::size_t) r * kNout], &got[(std::size_t) r * kNout],
                                          (std::size_t) kNout * sizeof(float)) == 0;
            check(same, (std::string(case_names[c]) + ": row bit-equal to native_q5_k_mmvq").c_str());
        }
    }

    // Refusals by name: type, experts, cap, entries, baked row cap.
    hyper::kernels::MmvqRowsDown rows{d_plan, d_table, kExperts, kEntCap, kTotal, kMaxRows, 0, d_q8, q8_row,
                                      d_got, (std::size_t) kNout};
    hyper::kernels::MmvqRowsDown bad = rows;
    check(!hyper::kernels::native_mmvq_rows_down(999, bad, kNin, kNout, stream),
          "refusal: unknown format has no rows-down kernel");
    check(!hyper::kernels::native_mmvq_rows_down(12, bad, kNin, kNout, stream),
          "refusal: Q4_K has no rows-down kernel (the design names Q5_K and IQ4_XS only)");
    bad = rows;
    bad.experts = hyper::kernels::kMmvqPlannedGroupsMax + 1;
    check(!hyper::kernels::native_mmvq_rows_down(kType, bad, kNin, kNout, stream),
          "refusal: experts exceeds 16");
    bad = rows;
    bad.entries = rows.cap + 1;
    check(!hyper::kernels::native_mmvq_rows_down(kType, bad, kNin, kNout, stream),
          "refusal: entries exceeds cap");
    bad = rows;
    bad.cap = 0;
    check(!hyper::kernels::native_mmvq_rows_down(kType, bad, kNin, kNout, stream),
          "refusal: cap below 1");
    bad = rows;
    bad.max_rows = hyper::kernels::kMmvqRowsDownRowsMax + 1;
    check(!hyper::kernels::native_mmvq_rows_down(kType, bad, kNin, kNout, stream),
          "refusal: run exceeds the baked row cap");

    cudaFree(d_w);
    cudaFree(d_h);
    cudaFree(d_q8);
    cudaFree(d_ref);
    cudaFree(d_got);
    cudaFree(d_plan);
    cudaFree(d_table);
    cudaStreamDestroy(stream);
    if (failures != 0) {
        std::fprintf(stderr, "mmvq_rows_down_parity: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("mmvq_rows_down_parity: %d checks; rows-down bit-equal to native_q5_k_mmvq row by row\n", checks);
    return 0;
}
