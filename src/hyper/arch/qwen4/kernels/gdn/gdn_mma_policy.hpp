// Host-only dispatch policy for the opt-in GDN prefill adapter.
#pragma once
#include <climits>
#include <cstdint>

#include "platform/gpu_tier.hpp"
namespace hyper::kernels {
enum class GdnMmaPath { unavailable, whole_head, slice32_one_block, slice32_two_blocks };
// The lanes that measured the schedule are a row in the tier registry, not a `major == 8` test here:
// GA10x, Ada and Blackwell carry it and every other lane falls back to gdn_single (unavailable).
inline bool gdn_mma_arch(int major, int minor) {
    return core::feature_on(core::Feature::gdn_mma, core::lane_rules(10 * major + minor), core::TierFlags{});
}
constexpr bool gdn_mma_shape(int dim, int heads, int key_heads, int rows, bool snapshots) {
    return dim == 128 && key_heads == 16 && (heads == 16 || heads == 32 || heads == 48 || heads == 64) &&
           rows >= 64 && rows <= INT_MAX / heads && !snapshots;
}
// The prompt chunk width: tokens one serial step of gdn_single owns.  It stays 16 because the chunk
// and the schedule are budgeted together, not separately.  On the 32-head, 46-SM card the schedule
// below picks whole_head (heads * 2 = 64 > 46), whose shared image is sizeof(shared<16,128>) =
// 93312 B at C=16 and 147456 B at C=32 after 128 B padding.  The listed lanes' smallest opt-in
// ceiling is 101376 B, so C=32 cannot launch at the schedule's 1-CTA/SM occupancy: it would halve the
// serial chain (64 -> 32 steps a 1024-row call) but the kernel no longer fits.  A wider chunk needs a
// smaller image or the two-level scan, not a constant change.  Pinned by qwen4_gdn_test.
inline constexpr int kGdnChunkTokens = 16;
// The smallest opt-in shared-memory ceiling among the lanes gdn_mma_arch's row lists (sm_86, sm_89 and
// sm_120 all report 101376 B; the registry's gdn_mma row is where that lane set lives).
inline constexpr int kGdnOptinSharedBytesFloor = 101376;
constexpr GdnMmaPath gdn_mma_schedule(int multiprocessors, int heads) {
    if (multiprocessors <= 0 || heads <= 0) return GdnMmaPath::unavailable;
    if (int64_t(heads) * 2 > multiprocessors) return GdnMmaPath::whole_head;
    return int64_t(heads) * 4 <= multiprocessors ? GdnMmaPath::slice32_one_block : GdnMmaPath::slice32_two_blocks;
}
} // namespace hyper::kernels
