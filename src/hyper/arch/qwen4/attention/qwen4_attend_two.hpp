// src/hyper/arch/qwen4/attention/qwen4_attend_two.hpp - Qwen4's opt-in two-cell decode attention: the two-cell
// decode chunk form (two KV cells a step in the score phase, a four-cell value fold, and the reduce12
// scatter reduction), tailored to this engine's q4_0 layout and QSA selection rule.
//
// This header is host-safe (no CUDA includes) so the host test can pin the arm, the route table and the scratch
// arithmetic. The device code is qwen4_attend_two.cu. Nothing calls it yet: the dispatch in model/attend.cpp is
// the orchestrator's to wire, behind attend_two_enabled() below.
//
// Selection rule (the same AttendMaskWalk qwen4_attend_mask.hpp and the flash kernel walk, so the visible set and
// its ascending order are unchanged): the top 512 complete blocks (kQsaTopBlocks, sel_stride in the production
// dispatch, four positions a block) plus the trailing incomplete block, always. The kernel cuts that walk into
// 64-cell chunks; a chunk grid wider than the walk writes neutral partials, and a walk the direct path cannot
// reproduce (dense or a broken selection) is finished by chunk 0 alone, exactly as the flash split arm keeps a
// plain walk for those inputs.
//
// Geometry: 256-value heads, 16 query heads over 2 KV heads (a group of 8 query heads a KV head). The kernel is
// fp32 and portable (no tensor-core MMA), so unlike the flash arm it carries no sm_80 gate of its own; the
// caller still picks it only where the mask/flash arms could run. The indexer is MQA 128-wide at ratio 4; it
// only produces the selection above and is not touched here.
//
// KV formats, and the fallback table this arm encodes (attend_two_route()):
//   q4_0   armed   -> this kernel (attend_two_q4)
//          disarmed -> the existing arms, unchanged (flash split when the caller picks it, else mask)
//   q8_0   either  -> the existing arms, unchanged (attend_flash_q8_split / attend_mask_q8)
//   fp16   either  -> the existing arms, unchanged (attend_flash_f16_split / attend_mask_f16)
//   other          -> refused by name (attend_two_refusal); no arm is taken silently
// Trait 14 of AGENTS.md (every KV format has a flash arm and a mask arm) is untouched: the two-cell kernel is a
// third, q4_0-only arm behind a default-off switch, never a replacement for the q8_0/fp16 arms.
//
// Accumulation order, stated plainly. Inside one 64-cell chunk this kernel keeps the plain chunk body
// order: the score dot is the same left-associated eight-product expression, reduce12 keeps warp_sum's xor
// pairing (16, 8, 4, 2, 1) so every head sum adds the same operand pairs a per-head warp_sum would, and the
// value fold issues four cell loads together but folds them into each accumulator in ascending cell order
// (one fmaf a cell a head). A direct one-chunk CTA therefore reproduces the plain body's partial for
// that chunk bit for bit, and the merge folds chunk partials in ascending chunk order as the plain merge
// does. It is NOT bit-identical to attend_flash_*: that kernel stages Q/K/V/P in fp16, contracts with
// m16n8k16 MMA and rescales per 32-position tile, so parity against flash is a tolerance, never bitwise. The
// loop-all CTAs (the dense/broken-selection owner and the last chunk, which only loop past one chunk when the
// walk outruns the grid) online-merge their extra chunks instead of writing one partial a chunk; that changes
// cross-chunk rounding on those paths only. Parts of the reference form that do not survive this tailoring are
// not shipped here: the query swizzle, the lane-cell score form, DPP/HIP shuffles and the merge-v2 kernel.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace hyper::qwen4 {

/// The full attention head width.
inline constexpr int kTwoDim = 256;
/// Query heads of one KV head (16 over 2).
inline constexpr int kTwoGroup = 8;
/// KV cells one chunk CTA scores before its softmax (the CHUNK size).
inline constexpr int kTwoChunk = 64;
/// One chunk partial of one (row, KV head): m[8] | l[8] | o[8 * 256] fp32, head-major.
inline constexpr int kTwoPartFloats = 2 * kTwoGroup + kTwoGroup * kTwoDim;

/// The KV format codes attend_two_route() takes. They mirror the flash/mask kernels' kFmt order; the model's
/// own KvFmt enum lives in model/ code and the caller maps it once at the dispatch. Anything else is refused.
inline constexpr int kAttendTwoFmtQ4 = 0;
inline constexpr int kAttendTwoFmtQ8 = 1;
inline constexpr int kAttendTwoFmtF16 = 2;

/// The arm HYPER_QWEN4_ATTEND_TWO_CELLS: read once, compiled default OFF. Unlike HYPER_QWEN4_ATTN_FAST (whose
/// ON arm only changes a launch shape), this arm swaps in a different kernel, so absent, empty, the off
/// spellings and anything unrecognised all leave it OFF; only the four on spellings below turn it on.
enum class AttendTwoArm : int { kOff = 0, kOn = 1 };
// The one compiled default.
inline constexpr bool kEnvAttendTwoDefault = false;

inline bool attend_two_word_is(const char* v, const char* lit) {
    while (*lit != '\0') {
        if (*v != *lit) return false;
        ++v;
        ++lit;
    }
    return *v == '\0';
}

inline AttendTwoArm attend_two_from(const char* value) {
    if (value == nullptr || value[0] == '\0')
        return kEnvAttendTwoDefault ? AttendTwoArm::kOn : AttendTwoArm::kOff;
    if (attend_two_word_is(value, "1") || attend_two_word_is(value, "on") ||
        attend_two_word_is(value, "true") || attend_two_word_is(value, "yes"))
        return AttendTwoArm::kOn;
    return AttendTwoArm::kOff;
}

// The switch, read once. One static a process, so a decode step never pays a getenv.
inline bool attend_two_enabled() {
    static const bool on = attend_two_from(std::getenv("HYPER_QWEN4_ATTEND_TWO_CELLS")) == AttendTwoArm::kOn;
    return on;
}

/// Where a KV format goes under this arm. The existing-arm answer means "whatever the caller already does for
/// that format (flash split or mask), unchanged"; the launcher itself also enqueues nothing and returns false
/// when disarmed, so a caller may either branch on this table or simply try attend_two_q4() first.
enum class AttendTwoRoute : int { kTwoCells = 0, kExistingArm = 1, kRefuseByName = 2 };

inline AttendTwoRoute attend_two_route(int kv_fmt, bool armed) {
    if (kv_fmt == kAttendTwoFmtQ4) return armed ? AttendTwoRoute::kTwoCells : AttendTwoRoute::kExistingArm;
    if (kv_fmt == kAttendTwoFmtQ8 || kv_fmt == kAttendTwoFmtF16) return AttendTwoRoute::kExistingArm;
    return AttendTwoRoute::kRefuseByName;
}

inline const char* attend_two_format_name(int kv_fmt) {
    if (kv_fmt == kAttendTwoFmtQ4) return "q4_0";
    if (kv_fmt == kAttendTwoFmtQ8) return "q8_0";
    if (kv_fmt == kAttendTwoFmtF16) return "fp16";
    return "unknown";
}

/// The refusal text for an unknown format: the caller throws or logs it by name, never a silent fallback.
inline std::string attend_two_refusal(int kv_fmt) {
    return "attend_two: unknown KV format " + std::to_string(kv_fmt) + " (expected q4_0, q8_0 or fp16)";
}

/// Chunk CTAs a launch of this shape needs: the selection ceiling (sel_stride blocks, the production
/// kQsaTopBlocks = 512) plus one trailing block of at most 4 positions, at 64 cells a chunk. A sel_stride at or
/// below zero launches one chunk; the dense walk then runs inside chunk 0 (see the .cu).
inline int attend_two_chunk_count(int sel_stride) {
    if (sel_stride <= 0) return 1;
    const int64_t cells = (int64_t) sel_stride * 4 + 4;
    return (int) ((cells + kTwoChunk - 1) / kTwoChunk);
}

/// This shape runs the two-cell kernel: 256 values and a whole group of 8 query heads a KV head (16 over 2 in
/// production). Pure shape arithmetic; there is no device query here because the fp32 kernel is portable.
inline bool attend_two_supported(int dim, int n_head, int n_kv) {
    return dim == kTwoDim && n_kv > 0 && n_head == kTwoGroup * n_kv;
}

/// Bytes the caller must allocate for `scratch` (device memory, at least 16-byte aligned; the cudaMalloc
/// pointer the flash split scratch already is suffices). rows*n_kv*chunks partials of kTwoPartFloats fp32,
/// chunks from attend_two_chunk_count(sel_stride). Zero on an unsupported shape. Size it once for the widest
/// batch the caller runs and reuse it every token, as the flash split scratch is sized today.
inline size_t attend_two_q4_scratch(int rows, int n_head, int n_kv, int head_dim, int sel_stride) {
    if (rows <= 0 || !attend_two_supported(head_dim, n_head, n_kv)) return 0;
    return (size_t) rows * (size_t) n_kv * (size_t) attend_two_chunk_count(sel_stride) *
           (size_t) kTwoPartFloats * sizeof(float);
}

/// attend_flash_q4_split()'s arguments and answer, from the two-cell chunk pair (chunk kernel, then the plain
/// merge), both on `stream`. q4_0 only: the signatures of the q8_0/fp16 arms do not exist here. Returns false
/// and enqueues nothing when the arm is off, the shape is unsupported, scratch is null or rows exceed the grid
/// z bound, so the caller falls back to the existing arm unchanged. `at` and `row_slot` as in
/// attend_flash_q4()'s; a row_slot of -1 masks that cell here instead of being dereferenced.
bool attend_two_q4(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq, const uint16_t* vs,
                   int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                   int sel_stride, const int32_t* sel_tail, float* out, void* scratch, void* stream,
                   const long long* at = nullptr, const int32_t* row_slot = nullptr);

}  // namespace hyper::qwen4
