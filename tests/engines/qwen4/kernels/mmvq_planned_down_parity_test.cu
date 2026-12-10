// tests/engines/qwen4/kernels/mmvq_planned_down_parity_test.cu
//
// T2 planned-down identity gate (RAW/ref/qwen4-upstream-2026-12-10/entry-major-down-design.md
// section 4, identity gate): planned-down output is bit-equal, entry by entry, to the per-entry
// native_mmvq_ids launch it replaced at the slice-3 switch. Registered in CMake
// (dev/CMakeLists.txt:2905) and wired in moe.cpp moe_card_eager via the T2-3 switch;
// skips 77 with a printed reason when there is no card (see qwen4_device_hits_test.py).
//
// Named case: shared-weight distinct-activation, 2 experts x 3 entries. The three entries of an
// expert share one Q5_K down matrix but carry distinct Q8_1 activations, and their plan tok[e] is
// the same token row (e/3) while ent[e] differs (e): a kernel that sourced x by tok would feed
// every entry the first activation and fail here. Refusals by name are pinned too (groups, cap,
// group size 9 > 8, unknown format).
//
// Needs a card; skips 77 with a printed reason when there is none.

#include "kernels/native/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct TestQ5K {
    uint16_t dm[2];
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(TestQ5K) == 176, "Q5_K is 176 bytes per 256 values");

constexpr int kType = 13;      // Q5_K, the down projection's type
constexpr int kNin = 512;      // down: 2048 rows x 512 in
constexpr int kNout = 2048;
constexpr int kExperts = 2;
constexpr int kPerExpert = 3;                    // 2 experts x 3 entries
constexpr int kEntries = kExperts * kPerExpert;  // 6
constexpr int kCap = 128;                        // device_hits::kPlanCap on the ring
constexpr int kBlockBytes = 176;
constexpr int kBlocksPerRow = kNin / 256;        // 2
// Plan-word offsets at cap 128 (device_hits.hpp plan_words), ent appended at the end (T2-1):
constexpr int kDstOff = 4 + (kCap + 1);                                  // 133
constexpr int kTokOff = kDstOff + kCap;                                  // 261
constexpr int kPtrOff = ((4 + (kCap + 1) + 2 * kCap) + 1) & ~1;          // 390
constexpr int kEntOff = kPtrOff + 4 * kCap + (kCap + 1);                 // 1031
constexpr int kPlanWords = kEntOff + kCap;                               // 1159
static_assert(kPlanWords == 1159, "plan_words(128) with ent appended");

uint32_t rng = 0x34567812u;
uint8_t next_byte() {
    rng = rng * 1664525u + 1013904223u;
    return (uint8_t) (rng >> 24);
}

int failures = 0;
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "mmvq_planned_down_parity: FAIL %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("mmvq_planned_down_parity: SKIP - no CUDA device\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("mmvq_planned_down_parity: SKIP - cannot create a stream\n");
        return 77;
    }

    const std::size_t expert_bytes = (std::size_t) kNout * kBlocksPerRow * kBlockBytes;
    std::vector<uint8_t> w((std::size_t) kExperts * expert_bytes);
    for (uint8_t& b : w) b = next_byte();
    for (int e = 0; e < kExperts; ++e) {
        for (int row = 0; row < kNout; ++row) {
            for (int k = 0; k < kBlocksPerRow; ++k) {
                uint8_t* p = w.data() + ((std::size_t) e * kNout * kBlocksPerRow +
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
    int32_t* d_ids = nullptr;
    const std::size_t q8_row = hyper::kernels::native_q8_1_bytes(kNin, 1);
    if (cudaMalloc(&d_w, w.size()) != cudaSuccess ||
        cudaMalloc((void**) &d_h, (std::size_t) kEntries * kNin * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_q8, q8_row * kEntries) != cudaSuccess ||
        cudaMalloc((void**) &d_ref, (std::size_t) kEntries * kNout * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &d_got, (std::size_t) kEntries * kNout * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &d_plan, (std::size_t) kPlanWords * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &d_table, (std::size_t) kExperts * sizeof(void*)) != cudaSuccess ||
        cudaMalloc((void**) &d_ids, (std::size_t) kEntries * sizeof(int32_t)) != cudaSuccess) {
        std::printf("mmvq_planned_down_parity: SKIP - cannot allocate device memory\n");
        return 77;
    }
    cudaMemcpy(d_w, w.data(), w.size(), cudaMemcpyHostToDevice);

    // Case: shared-weight distinct-activation (2 experts x 3 entries sharing weights).
    std::vector<float> h((std::size_t) kEntries * kNin);
    for (float& v : h) v = ((int) next_byte() - 127) / 128.0f;
    cudaMemcpy(d_h, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    hyper::kernels::native_quantize_q8_1(d_h, d_q8, kNin, kEntries, stream);

    const void* expert_base[kExperts] = {
        d_w, static_cast<const uint8_t*>(d_w) + expert_bytes};
    cudaMemcpy(d_table, expert_base, sizeof(expert_base), cudaMemcpyHostToDevice);
    const int32_t ids[kEntries] = {0, 0, 0, 1, 1, 1};
    cudaMemcpy(d_ids, ids, sizeof(ids), cudaMemcpyHostToDevice);

    std::vector<int32_t> plan((std::size_t) kPlanWords, 0);
    plan[0] = kExperts;                              // counts[0] groups
    plan[1] = kEntries;                              // counts[1] entries
    plan[4 + 0] = 0;                                 // start[0]
    plan[4 + 1] = kPerExpert;                        // start[1]
    plan[4 + 2] = kEntries;                          // start[2]
    unsigned long long* ptr = reinterpret_cast<unsigned long long*>(plan.data() + kPtrOff);
    ptr[0] = (unsigned long long) (uintptr_t) expert_base[0];
    ptr[1] = (unsigned long long) (uintptr_t) expert_base[1];
    plan[kPtrOff + 4 * kCap] = kEntries;             // start2[0]
    for (int e = 0; e < kEntries; ++e) {
        plan[kDstOff + e] = e;                       // dst[e]: output row is the entry ordinal here
        plan[kTokOff + e] = e / kPerExpert;          // tok[e]: same token row per group (the trap)
        plan[kEntOff + e] = e;                       // ent[e]: distinct Q8_1 row per entry
    }
    cudaMemcpy(d_plan, plan.data(), plan.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Reference: per-entry ids launch (what slice 3 replaces in moe_card_eager).
    hyper::kernels::MmvqIds ref{d_table, d_ids, 0, d_q8, q8_row, 1, d_ref, (std::size_t) kNout};
    const bool ref_ran = hyper::kernels::native_mmvq_ids(kType, ref, kEntries, kNin, kNout, stream);
    check(ref_ran, "case_shared_weight_distinct_activation_2x3: ids reference ran");

    hyper::kernels::MmvqPlanned planned{d_plan, kCap, kExperts, kEntries, 0, d_q8, q8_row, d_got,
                                        (std::size_t) kNout, kPerExpert};
    const bool ran = hyper::kernels::native_mmvq_down_planned(kType, planned, kNin, kNout, stream);
    check(ran, "case_shared_weight_distinct_activation_2x3: planned-down ran");
    cudaStreamSynchronize(stream);

    std::vector<float> want((std::size_t) kEntries * kNout), got((std::size_t) kEntries * kNout);
    cudaMemcpy(want.data(), d_ref, want.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), d_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int e = 0; e < kEntries; ++e) {
        const bool same = std::memcmp(&want[(std::size_t) e * kNout], &got[(std::size_t) e * kNout],
                                      (std::size_t) kNout * sizeof(float)) == 0;
        check(same, "case_shared_weight_distinct_activation_2x3: entry bit-equal to ids");
    }

    // Refusals by name: groups, entries>cap, group size 9 > 8, unknown format.
    hyper::kernels::MmvqPlanned bad = planned;
    bad.groups = 17;
    check(!hyper::kernels::native_mmvq_down_planned(kType, bad, kNin, kNout, stream),
          "refusal: groups 17 exceeds 16");
    bad = planned;
    bad.entries = kCap + 1;
    check(!hyper::kernels::native_mmvq_down_planned(kType, bad, kNin, kNout, stream),
          "refusal: entries exceeds cap");
    bad = planned;
    bad.max_group = 9;
    check(!hyper::kernels::native_mmvq_down_planned(kType, bad, kNin, kNout, stream),
          "refusal: group size 9 exceeds 8");
    check(!hyper::kernels::native_mmvq_down_planned(999, planned, kNin, kNout, stream),
          "refusal: unknown format has no planned-down kernel");

    cudaFree(d_w);
    cudaFree(d_h);
    cudaFree(d_q8);
    cudaFree(d_ref);
    cudaFree(d_got);
    cudaFree(d_plan);
    cudaFree(d_table);
    cudaFree(d_ids);
    cudaStreamDestroy(stream);
    if (failures != 0) {
        std::fprintf(stderr, "mmvq_planned_down_parity: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("mmvq_planned_down_parity: %d checks; planned-down bit-equal to ids per entry\n", checks);
    return 0;
}
