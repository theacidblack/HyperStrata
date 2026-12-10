#pragma once

#include <cstddef>
#include <cstdint>

namespace hyper::kernels {

// Native GGUF Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL
// and IQ4_XS / CUDA Q8_1 adapters, pinned to llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, sm_120 generic MMVQ.
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1..8
// (plan v0.3 P3). Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out. See
// native_mmvq_set_multi_exact for how ncols > 1 relates to ncols == 1.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q5_0/Q8_0/IQ4_NL,
// 64 for Q2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements.
// Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

// Layout for ncols > 1. false: llama.cpp's generic multi-column table (upstream), equal to ncols == 1 to
// float rounding, speed not yet measured. true (default): the ncols == 1 layout, every column bitwise equal to a
// single-column call. Set before
// graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_multi_exact(bool exact);
bool native_mmvq_multi_exact();
// B6 HYPER_B6_MMVQ_ROWS (lab, code default 1 = 2 rows per block): the exact multi-column layout with the activation
// blocks of every column loaded once per weight block and reused across the block's rows (bitwise the same sums as
// the exact layout). 0 = off, 1 = 2 rows, 2 / 4 / 8 = that many rows. Q4_K, Q5_K, Q6_K and IQ4_XS only.
// Armed by default (2026-12-10) to match Strata's STRATA_B6_MMVQ_ROWS=1, kept by drop-one (A4000 0, 3060 -1.7).
// Gate: b6_launch at native_mmvq.cu:1640 (falls through at <= 0, upstream layout, or TSUM on).
// Set before graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_b6_rows(int mode);
int native_mmvq_b6_rows();

// One quantization may serve multiple weight matrices sharing the same input.
// Q8_1 stores FP16 scale and FP16 warp sum of the ORIGINAL float inputs; it does
// not reconstruct that sum from the quantized integers.
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols,
                          void* stream);

/// An RMS norm of `rows` rows of n values and native_quantize_q8_1() of its output in one launch, bit for bit what
/// the two launches give: y = x / rms(x) * w as hyper's rms_norm() writes it with `threads` a block (its
/// sum_threads(n)), and y_q8_1 its Q8_1 blocks.  With `add` (null: none), x += add first, as axpy() adds, and x
/// keeps the sum.  n is a multiple of 32.
void native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* y_q8_1, int n, int rows,
                              float eps, int threads, void* stream);

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream);

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

// Convenience composition: caller owns scratch sized by native_q8_1_bytes.
void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q2_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

/// HYPER_Q8_PACKED=1 (opt-in): a lossless load-time repack of a Q8_0 matrix into a qs plane (n_out x n_in int8)
/// followed by a d plane (n_out x n_in / 32 fp16), the same bytes (34 per 32 values). A registered matrix's
/// native_q8_0_mmvq calls (keyed by its GGUF-layout device pointer, which stays valid for the prompt path) read the
/// packed copy instead; every output is bitwise equal to the GGUF-layout kernels.
bool native_q8_0_packed_enabled();
bool native_q8_0_packed_eligible(int n_in, int n_out);
void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out);
void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out);
void native_q8_0_packed_unregister(const void* gguf_weights);

/// HYPER_Q6_PACKED=1 (opt-in): a packed copy of a Q6_K matrix (the output heads) - the same bytes as ql / qh /
/// scales / d planes - that native_q6_k_mmvq calls on `weights` read instead (bitwise equal outputs). The copy is
/// owned here: native_q6_k_pack builds it from the device matrix (false: not eligible or failed; nothing changes),
/// native_q6_k_unpack frees it. HYPER_Q6P_SELFTEST=1 checks it bitwise and times it at load.
bool native_q6_k_packed_enabled();
bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what);
void native_q6_k_unpack(const void* weights);

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

// Up to kMmvqSlotsMax (32) matrices of one format and shape in one launch: matrix i times its own Q8_1 column x[i]
// into y[i], as native_mmvq(type, w[i], x[i], y[i], n_in, n_out, 1, stream) would each.  A launch costs the calling thread more
// than a small product costs the card, which is what this saves.  False, with nothing launched: there is no
// kernel for it (a format native_mmvq() does not take, or a HIP build), and the caller launches them one by one.
constexpr int kMmvqSlotsMax = 32;   // 8 before: hyper's cached experts go 32 a launch where the wide path is on
struct MmvqSlots {
    const void* w[kMmvqSlotsMax];
    const void* x[kMmvqSlotsMax];
    float* y[kMmvqSlotsMax];
};
bool native_mmvq_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream);
// Whether the slots launches take a warp per row group where a row's blocks fit one warp (an expert's IQ4_XS down
// projection of 512 values), and hyper gives them its cached experts 32 at a time instead of 8.  The same bits
// either way.  On by default on HIP (measured on an RX 7800 XT), off by default on CUDA (not measured there);
// HYPER_SLOTS_WARP=0 turns it off, =1 on.
bool native_mmvq_slots_wide();
// native_mmvq_slots with the matrices the card picked, so that the launch needs nothing of the host (a decode
// step's routed experts when every one of them is in VRAM): matrix j is table[ids[j]] + offset bytes, times the
// Q8_1 column x + (j / x_every) * x_stride bytes, into y + j * y_stride floats.  count may pass 8.  False, with
// nothing launched: there is no kernel for the format (native_mmvq_ids_supported() says so beforehand).
struct MmvqIds {
    const void* const* table;
    const int32_t* ids;
    std::size_t offset;
    const void* x;
    std::size_t x_stride;
    int x_every;
    float* y;
    std::size_t y_stride;
};
bool native_mmvq_ids_supported(int ggml_type);
bool native_mmvq_ids(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream);

// native_mmvq_slots with the matrices a device plan picked (C-2b, device-hits-c2-design.md section 2):
// resident_plan wrote one group's plan word (device_hits.hpp plan_words(): counts(4) | start(cap+1) |
// dst(cap) | tok(cap) | ptr(cap u64) | ptr2(cap u64) | start2(cap+1) | ent(cap)) and entry e takes its matrix from
// ptr[group(e)] + w_offset bytes, its column from x + tok[e] * x_stride bytes and its output row from
// y + dst[e] * y_stride floats, all loaded from the plan word on the card. groups/entries are counts[0]/
// counts[1] as the host read them from the mapped ring (the refusal gate below); cap sizes the word.
// False, with nothing launched: there is no planned kernel for the format in this file, groups is outside
// 1..kMmvqPlannedGroupsMax, or entries exceeds cap. Wired in moe_card_eager (moe.cpp) for both
// planned launches (gate/up and down), after wait_flag_ge_or on the skip word; native_mmvq_ids is
// the fallback, and the host plan in moe() stays until C-2c.
constexpr int kMmvqPlannedGroupsMax = 16;   // device_hits::kPlanGroups (kSkipWords)
constexpr int kMmvqPlannedCapMax = 128;     // device_hits::kPlanCap
struct MmvqPlanned {
    const int32_t* plan;
    int cap;
    int groups;
    int entries;
    std::size_t w_offset;
    const void* x;
    std::size_t x_stride;
    float* y;
    std::size_t y_stride;
    int max_group = 0;   // T2-2 (down only): largest start[g+1]-start[g], host-known from the mapped plan; 0 = unknown, down refuses
};
bool native_mmvq_slots_planned(int ggml_type, const MmvqPlanned& planned, int n_in, int n_out, void* stream);
// T2-2 planned down (entry-major-down-design.md section 4.2): group-major over the same plan word, but the
// Q8_1 column is x + ent[e] * x_stride (entry ordinal), never tok[e]; the matrix is ptr[group] + w_offset
// (the down offset, L.gu2() in moe_card_eager) and the row is y + dst[e] * y_stride. Wired in moe_card_eager
// (moe.cpp, T2-3 slice 3) after act+quantize, behind the C-2 gates (armed, ring present, produced this call,
// plan_err==0, parity_bad==0) plus planned gate/up done this call and !L.mixed(); groups and the largest
// group are host-checked (1..16, 1..kMmvqPlannedDownGroupMax) from the mapped start[] before the call, and
// any refusal keeps the ids down launch. Group size is capped at kMmvqPlannedDownGroupMax; larger (or
// unknown) groups refuse by name. False, with nothing launched, on every refusal the gate/up planned
// wrapper names, mirrored here.
constexpr int kMmvqPlannedDownGroupMax = 8;
bool native_mmvq_down_planned(int ggml_type, const MmvqPlanned& planned, int n_in, int n_out, void* stream);
bool native_mmvq_slots_planned_down(int ggml_type, const MmvqPlanned& planned, int n_in, int n_out, void* stream);

// F2 rows-down (fused-down-f2-design.md section 3): the down GEMM over a prompt class's grouped rows, one expert a
// grid.y slice, with each expert's EXACT row count instead of the class's padded tile width (r.most). Wired in
// rows.cpp at both down sites on the F3-S4 taken leg: arm HYPER_QWEN4_ROWS_DOWN exact "1", off by default, and any
// refusal or arm-off keeps today's two mmq_->mul statements byte for byte. The fallback is those statements, byte
// for byte.
//
// The plan word is the planned-down twin's per-entry shape, not one word an expert: counts(4) | start(experts+1) |
// src(cap) | dst(cap) | id(experts), cap = entries. Entry e sits in the expert g with start[g] <= e < start[g+1];
// it reads the Q8_1 row src[e] and writes the destination row dst[e]. Because dst is one word an entry (the twin's
// dst[], the same index rows.cpp's d_place holds), a gapped place table writes the right row and never a contiguous
// column that misses it. The activation row is src[e], never a base plus an ordinal, and the expert's weight is
// table[id[g]] + w_offset (L.gu2() for a cached slot, 0 for a staged pointer that already names its down). The GEMV
// fragment body is the planned-down twin's (native_mmvq_slots_planned_down_kernel), sourced by entry, so one output
// column agrees bitwise with native_q5_k_mmvq.
//
// Refusals by name (false, nothing launched), mirroring the planned-down wrapper plus the design's list: a type other
// than Q5_K (13) / IQ4_XS (23) - the design names only those two down instances; experts outside 1..kMmvqPlannedGroupsMax;
// cap below 1, entries below experts or entries above cap; max_rows unknown (< 1) or a run wider than the baked cap
// kMmvqRowsDownRowsMax (design section 3: "a run wider than the baked cap"). A mixed layer, an NVFP4 scale row and a
// half-sum-guarded sum are the caller's refusals (rows.cpp), never this kernel's: they change which plan the caller
// builds, not the launch.
constexpr int kMmvqRowsDownRowsMax = 256;   // the baked cap: the widest ladder threshold a class run can name
struct MmvqRowsDown {
    const int32_t* plan;   // device: counts(4) | start(experts+1) | src(cap) | dst(cap) | id(experts)
    const void* const* table;   // device: expert id -> the expert's slot base
    int experts;           // grid.y, this class run's experts (= plan[0])
    int cap;               // plan capacity in ENTRIES (>= entries), the stride of src[] and dst[]
    int entries;           // plan entries, one a routed row (= plan[1]); >= experts
    int max_rows;          // largest count, host-known from the plan; 0 = unknown, refuses
    std::size_t w_offset;  // the down matrix offset in the slot
    const void* x;         // the Q8_1 image (mq2_), rows addressed by src[e]
    std::size_t x_stride;  // bytes a Q8_1 row
    float* y;              // destination, rows addressed by dst[e]
    std::size_t y_stride;  // floats a row
};
// HYPER_QWEN4_ROWS_DOWN exact "1": the arm reader, cached once (no launch path calls getenv).
bool native_mmvq_rows_down_armed();
bool native_mmvq_rows_down(int ggml_type, const MmvqRowsDown& rows, int n_in, int n_out, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine: Q4_0=2, Q5_0=6, Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13,
// Q6_K=14, IQ4_NL=20, IQ4_XS=23, MXFP4=39, NVFP4=40, Q2_0=42. Unsupported IDs throw in the byte-count
// and launch helpers; only the
// capability query returns false.
bool native_mmvq_supported(int ggml_type) noexcept;
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);
/// S26 HYPER_LFUSE: native_mmvq(w1 -> y1) and native_mmvq(w2 -> y2), same type / shape / input, in ONE launch,
/// bitwise the two calls. Returns false (nothing launched) where that is not the case (Q8_0, 2-8 columns only).
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream);

// Fork F4 (Eddoursul): 2..4 columns also INTERLEAVED, so one 16-byte load reads a position of every column: CP = 2 (2
// columns) or 4 (3-4), zero-padded; nb = n_in / 32 blocks; int32 bm[nb][8][CP] (block-major), int32 pm[8][nb][CP]
// (position-major), float d[nb][CP] (each block's scale as the dots read it, __low2float of ds).
constexpr int native_q8_1_il_cp(int ncols) { return ncols <= 2 ? 2 : ncols <= 4 ? 4 : 8; }
std::size_t native_q8_1_il_bytes(int n_in, int ncols);
// Writes the interleaved copy of 2..4 columns of plain q8_1 blocks (native_quantize_q8_1's, or a fused producer's)
// to x_il (native_q8_1_il_bytes): the same values in the same bytes.
/// native_quantize_q8_1 and native_q8_1_interleave in one launch (CUDA): the same bytes in both buffers.
void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream);
void native_q8_1_interleave(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream);
// True when native_mmvq_il runs its own kernel for this call (IQ4_XS, Q4_K, Q5_K, Q6_K, 2-4 columns, the exact layout).
bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out);
// native_mmvq for 2..4 columns whose copy native_q8_1_interleave wrote, bitwise native_mmvq's output: kernels in which a
// warp takes 1, 2 or 4 rows and reads the columns from the interleaved copy; native_mmvq (x_q8_1) when not supported.
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream);
// The table's rows a warp (0, 1, 2, 4; 0 = native_mmvq's kernels) for a card of compute capability `cc` (major * 10 + minor).
// Per-architecture tables plus HYPER_MMVQ_IL_ROWS; see native_mmvq.cu and docs/internals/MMVQ_IL_TABLE.md.
int native_mmvq_il_rows_for(int cc, int ggml_type, int ncols, int n_out);

// HYPER_QWEN4_SPLITK=2|4|8 (opt-in; unset or 1 = off): split each output row's dot product of a 1..3-row decode
// product across that many blocks and join the partials in one fixed tree.  The split only changes which block sums
// which terms and the order the final tree adds them, so the same input gives the same bits run to run; it is not
// bitwise the single-kernel result.  native_mmvq_splitk() is the arm the environment selects (1 when off).
int native_mmvq_splitk();
// Tests and benchmarks: force the arm (1 = off, 2 / 4 / 8 = that split, 0 = the environment).  Not read by the engine.
void native_mmvq_splitk_tune(int n);
// The arm's launch: false with nothing enqueued where the shape or format is refused (the caller then runs
// native_mmvq() exactly as before).  `partials` is caller-owned, at least ncols * n_out * native_mmvq_splitk() floats
// (a persistent engine buffer, never a per-call allocation).  Supported: ncols 1..3, n_in a positive multiple of the
// format's block width, n_in / block width >= split (every split gets at least one block) and n_out >= split.
bool native_mmvq_splitk_run(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                            int n_in, int n_out, int ncols, float* partials, std::size_t partials_floats,
                            void* stream);
// Tests and benchmarks: every native_mmvq_il call takes `rows` a warp (0: the table).
void native_mmvq_il_tune(int rows);

} // namespace hyper::kernels
