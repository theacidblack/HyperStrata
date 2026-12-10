// dev/tests/engines/qwen4/host/kv_slab_count_test.cpp - the hot KV slab is 256 MiB a sequence.
//
// What this pins.  kv_host::plan_slab() (cache/kv_host/kv_slab.hpp) sizes the VRAM KV slab from the
// config's concurrency, and model/qwen4.cpp reads that plan for its slot count and for the static
// per-sequence split.  Three laws:
//
//   1. At concurrency 1 the pool is exactly what the old code allocated.  The old auto branch was
//        needed = per_token * context * workers
//        floor  = 256 MiB * workers
//        cap    = min(needed, floor)              (vram_first: cap = needed)
//        slab   = clamp(spare / 2, floor, cap)
//      with workers = min(8, batch + 1).  At workers == 1 floor == cap == 256 MiB, so the pool was
//      256 MiB for every spare of 256 MiB or more.  The new formula must reproduce that byte count,
//      and therefore the same kv_slots_ and every slot index.
//   2. At concurrency N the pool holds one full 256 MiB slab a sequence (owner order 2026-12-10,
//      superseding K3's shared pool): quota = slots / N is the single-sequence slot count at every
//      admitted count, and the pool is 256 MiB * N - sized by the admitted count from the config,
//      never by batch + 1.
//   3. A pool that cannot carry one QSA call for every admitted sequence is refused by name with the
//      three numbers (sequences, MiB needed, MiB available), never silently served to fewer.
//
// Host only: no card, no model, no engine.
//
//   g++ -std=c++20 -I dev/src/hyper/arch/qwen4 tests/engines/qwen4/host/kv_slab_count_test.cpp \
//       -o kv_slab_count_test
//   ./kv_slab_count_test
//
// CMake target: qwen4_kv_slab_count_test (one add_executable line in dev/CMakeLists.txt).

#include <cstddef>
#include <cstdio>
#include <string>

#include "cache/kv_host/kv_slab.hpp"

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

constexpr std::size_t kMib = std::size_t(1) << 20;

// The shipped run: q4_0 KV at 131072.  per_token_all_layers is the documented 6,336 bytes a token
// (AGENTS.md section 9 and the q4_0 line model/qwen4.cpp prints), and one slab slot is one block of
// every attention layer, so block_bytes = layers * slot_bytes = 4 * per_token_all_layers.
constexpr std::size_t kPerToken = 6336;
constexpr std::size_t kBlockBytes = 4 * kPerToken;   // 25,344
constexpr int kContext = 131072;
constexpr int kBlocksACall = 513;                    // kQsaTopBlocks 512 + the trailing block

hyper::kv_host::SlabShape shipped_shape() {
    hyper::kv_host::SlabShape s;
    s.per_token_all_layers = kPerToken;
    s.max_context = kContext;
    s.block_bytes = kBlockBytes;
    s.blocks_a_call = kBlocksACall;
    return s;
}

hyper::kv_host::SlabBudget healthy_budget(std::size_t spare) {
    hyper::kv_host::SlabBudget b;
    b.measured = true;
    b.spare_bytes = spare;
    return b;
}

}  // namespace

int main() {
    using namespace hyper::kv_host;
    const SlabShape shape = shipped_shape();
    const std::size_t needed_one = kPerToken * (std::size_t) kContext;   // 830,472,192 = 792 MiB
    const std::size_t old_slots = (std::size_t(256) * kMib) / kBlockBytes;   // the old kv_slots_

    // ---- 1. concurrency 1 is exactly today's allocation --------------------------------------------
    {
        const SlabPlan p = plan_slab(shape, healthy_budget(4 * 1024 * kMib), 1);
        check(p.sequences == 1, "concurrency 1 admits exactly 1 sequence");
        check(p.slab_bytes == 256 * kMib, "concurrency 1 slab is the old 256 MiB");
        check(p.needed_bytes == needed_one, "concurrency 1 needed is one whole context's KV");
        check(p.slots_per_layer == old_slots,
              "concurrency 1 slot count is the old max(513, 256 MiB / block_bytes) = " +
                  std::to_string(old_slots));
        check(p.quota == old_slots, "concurrency 1 quota is every slot: the old single-sequence range");
        check(p.clamped, "concurrency 1 reports the budget clamp (the pool is under the whole KV)");
        check(!p.refused, "concurrency 1 is admitted");
        // The old floor/cap collapse at workers == 1: min(needed, 256 MiB) == 256 MiB, so the old
        // clamp(spare / 2, 256 MiB, 256 MiB) is 256 MiB.  This is the byte-for-byte identity.
        const std::size_t old_cap = needed_one < 256 * kMib ? needed_one : 256 * kMib;
        const std::size_t old_floor = 256 * kMib;
        std::size_t old_slab = (4 * 1024 * kMib) / 2;
        if (old_slab < old_floor) old_slab = old_floor;
        if (old_slab > old_cap) old_slab = old_cap;
        check(p.slab_bytes == old_slab, "concurrency 1 equals the old floor/cap formula byte for byte");
    }

    // No free figure and a pinned pool keep their old answers at one sequence.
    {
        SlabBudget blind;   // measured == false
        const SlabPlan p = plan_slab(shape, blind, 1);
        check(p.slab_bytes == 256 * kMib, "no free figure: the flat 256 MiB floor, as before");
        SlabBudget pinned;
        pinned.pinned_bytes = 512 * kMib;
        pinned.measured = true;
        const SlabPlan q = plan_slab(shape, pinned, 1);
        check(q.slab_bytes == 512 * kMib, "a pinned pool is used exactly, as before");
    }

    // ---- 2. concurrency 4 holds one full 256 MiB slab a sequence ----------------------------------
    {
        const SlabPlan p = plan_slab(shape, healthy_budget(4 * 1024 * kMib), 4);
        check(p.sequences == 4, "concurrency 4 admits 4 sequences, not 5 (--batch 4 would double count)");
        check(p.sequences != 5 && p.sequences != 8, "concurrency 4 is neither the batch+1 count nor the cap");
        check(p.slab_bytes == 4 * 256 * kMib, "concurrency 4 pool is 4 slabs of 256 MiB (1,024 MiB)");
        check(p.quota == old_slots, "concurrency 4 quota is a full slab: the single-sequence slot count");
        check(p.quota >= (std::size_t) kBlocksACall, "every sequence's slab holds one QSA call");
        check(!p.refused, "concurrency 4 is admitted");
        const SlabPlan eight = plan_slab(shape, healthy_budget(8 * 1024 * kMib), 8);
        check(eight.slab_bytes == 8 * 256 * kMib, "concurrency 8 pool is 8 slabs of 256 MiB (2,048 MiB)");
        check(eight.quota == old_slots, "concurrency 8 quota is a full slab a sequence");
        check(!eight.refused, "concurrency 8 is admitted at a healthy budget");
    }

    // ---- 3. a budget that cannot carry the sequences is refused with the three numbers -------------
    {
        // 8 MiB of slab at one sequence: one call needs 513 x 25,344 = 12.4 MiB, so it cannot fit.
        const SlabPlan p = plan_slab(shape, healthy_budget(8 * kMib), 1);
        check(p.refused, "a pool under one QSA call is refused");
        check(has(p.refusal, "1 sequences were asked for"), "refusal names the sequences requested");
        check(has(p.refusal, "13 MiB"), "refusal names the MiB needed");
        check(has(p.refusal, "8 MiB"), "refusal names the MiB available");
        check(has(p.refusal, "lower --concurrency to 0"), "refusal names what fits at this budget");
        // 64 MiB at eight sequences: 8 x 12.4 = 99.2 MiB needed, ~5 fit.
        const SlabPlan q = plan_slab(shape, healthy_budget(64 * kMib), 8);
        check(q.refused, "a pool that cannot carry eight calls is refused");
        check(has(q.refusal, "8 sequences were asked for"), "the eight-sequence refusal names the count");
        check(has(q.refusal, "100 MiB"), "the eight-sequence refusal names the MiB needed");
        check(has(q.refusal, "64 MiB"), "the eight-sequence refusal names the MiB available");
        check(has(q.refusal, "5 sequences fit"), "the refusal names how many do fit");
        // Above the owner's cap is refused by name, never clamped to eight silently.
        const SlabPlan r = plan_slab(shape, healthy_budget(4 * 1024 * kMib), 12);
        check(r.refused, "a concurrency above the cap is refused, not clamped");
        check(has(r.refusal, "12"), "the cap refusal names the count asked for");
    }

    // ---- 4. no sequence's index ever runs past the allocation, for every admitted count ------------
    {
        for (int c = 1; c <= kSlabSequenceCap; ++c) {
            const SlabPlan p = plan_slab(shape, healthy_budget(4 * 1024 * kMib), c);
            const std::string at = " (concurrency " + std::to_string(c) + ")";
            check(p.sequences == c, "admitted sequences equal the concurrency" + at);
            check(!p.refused, "a healthy budget admits the count" + at);
            check(p.quota >= (std::size_t) kBlocksACall, "every sequence holds one QSA call" + at);
            check(p.quota * (std::size_t) p.sequences <= p.slots_per_layer,
                  "quota * sequences never exceeds the pool: no index can pass the allocation" + at);
            check(p.slots_per_layer * kBlockBytes <= p.slab_bytes + kBlockBytes,
                  "the slots fit inside the pool's bytes" + at);
        }
    }

    // ---- 5. the clamp path, budget smaller than the floor, is reported not fatal -------------------
    {
        // 32 MiB of spare: half is 16 MiB, under the 256 MiB floor, so the pool is the spare itself.
        const SlabPlan p = plan_slab(shape, healthy_budget(32 * kMib), 2);
        check(p.slab_bytes == 32 * kMib, "the pool is clamped down to the 32 MiB budget");
        check(p.clamped, "the clamped pool is reported as clamped");
        check(!p.refused, "32 MiB still carries two QSA calls (25 MiB), so it is not refused");
        check(p.quota >= (std::size_t) kBlocksACall, "two sequences still get one call each at 32 MiB");
        check(p.quota * (std::size_t) p.sequences <= p.slots_per_layer, "the clamped pool's ranges stay inside it");
    }

    if (g_fail != 0) {
        std::printf("kv_slab_count_test: %d checks, %d FAILED\n", g_checks, g_fail);
        return 1;
    }
    std::printf("kv_slab_count_test: %d checks\n", g_checks);
    return 0;
}
