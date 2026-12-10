// dev/tests/engines/qwen4/host/tier_plan_test.cpp - the one expert tier planner's laws.
//
// The planner answers tier assignment, slot count, batch and staging in one pass.  This test fails when the
// single pass is reverted to the five separate decisions, because each law below holds only if the allocation
// and the batch are chosen from the same byte figures:
//   1. no VRAM slot is left idle while an expert is below his tier;
//   2. a hot expert reaches VRAM before a cold one of the same size;
//   3. a cold, low-value expert lands on NVMe;
//   4. the batch falls when free VRAM falls, with the slots unchanged;
//   5. the move list never costs more than the millisecond budget, highest value first.
// Host only: no card, no model, no file.
#include <cmath>
#include <cstdio>

#include "experts/brain/tier_plan.hpp"

using hyper::expert_brain::Home;
using hyper::expert_brain::LiveRecord;
using hyper::expert_brain::Move;
using hyper::expert_brain::PlanLimits;
using hyper::expert_brain::Scratch;
using hyper::expert_brain::TierCapacity;
using hyper::expert_brain::TierFree;
using hyper::expert_brain::TierPlan;
using hyper::expert_brain::plan_tiers;

namespace {

constexpr unsigned long long kMib = 1024ull * 1024ull;

int failures = 0;
int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// A plan over records this test owns; the scratch is a fixed array so nothing allocates inside the planner.
struct Fixture {
    LiveRecord rec[16];
    int order[16];
    TierCapacity cap;
    TierFree free;
    PlanLimits lim;
    Move moves[16];

    Fixture(int n) {
        for (int i = 0; i < n; ++i) {
            rec[i].layer = 0;
            rec[i].expert = i;
            rec[i].tier = Home::Nvme;
            rec[i].bytes = 2 * kMib;
            rec[i].predict = 0.f;
        }
        lim.slot_bytes = 2 * kMib;
        lim.row_bytes = 16384;   // 2048 hidden values twice, the engine's prompt row scratch
    }

    TierPlan run(int n) {
        Scratch s{order, 16};
        return plan_tiers(rec, n, cap, free, lim, moves, 16, s);
    }
};

// 1. Every slot the byte figures allow is filled; a below-tier expert exists only when all slots are taken.
void test_no_idle_slot() {
    Fixture f(8);
    for (int i = 0; i < 8; ++i) f.rec[i].predict = 0.1f * (float) (i + 1);
    f.cap.vram_slots = 2;
    f.free.vram = 4096 * kMib;
    f.lim.ms_budget = 100.0;   // room for every move this test makes
    const TierPlan p = f.run(8);
    check(p.planned, "the pass ran");
    check(p.vram_slots == 2 && p.vram_used == 2, "two slots are both filled");
    int in_vram = 0, below = 0;
    for (int i = 0; i < 8; ++i) {
        if (f.rec[i].target == Home::Vram) ++in_vram;
        if (f.rec[i].target != Home::Vram) ++below;
    }
    check(in_vram == 2, "exactly two experts are in VRAM");
    check(below > 0, "the test does leave experts below tier");
    check(p.vram_used == p.vram_slots, "no slot is idle while a below-tier expert exists");

    // More capacity than experts: every expert fills a slot and none is left below, so no slot needs filling.
    Fixture g(4);
    g.cap.vram_slots = 8;
    g.free.vram = 4096 * kMib;
    g.lim.ms_budget = 100.0;
    const TierPlan q = g.run(4);
    check(q.vram_used == 4 && q.nvme_used == 0, "four experts fill four of eight slots, none idle below");
}

// 2. The hotter record wins the one slot, whatever its record index.
void test_hot_reaches_vram_first() {
    Fixture f(4);
    f.rec[0].predict = 0.10f;
    f.rec[1].predict = 0.20f;
    f.rec[2].predict = 0.90f;
    f.rec[3].predict = 0.30f;
    f.cap.vram_slots = 1;
    f.free.vram = 4096 * kMib;
    f.lim.ms_budget = 100.0;
    const TierPlan p = f.run(4);
    check(p.vram_used == 1, "one slot was handed out");
    check(f.rec[2].target == Home::Vram, "the hottest expert reaches VRAM first");
    check(f.rec[0].target != Home::Vram, "the coldest of the lot does not");
    check(p.n_moves >= 1 && f.moves[0].expert == 2, "the first move is the hottest expert");
}

// 3. A cold expert with low predicted value is the one pushed to NVMe.
void test_cold_goes_to_nvme() {
    Fixture f(4);
    f.rec[0].predict = 0.90f;
    f.rec[1].predict = 0.50f;
    f.rec[2].predict = 0.20f;
    f.rec[3].predict = 0.05f;
    f.cap.vram_slots = 1;
    f.cap.ram_slots = 1;
    f.free.vram = 4096 * kMib;
    f.free.ram = 4096 * kMib;
    f.lim.ms_budget = 100.0;
    const TierPlan p = f.run(4);
    check(f.rec[0].target == Home::Vram, "the hottest lands in VRAM");
    check(f.rec[1].target == Home::Ram, "the next lands in host RAM");
    check(f.rec[3].target == Home::Nvme, "the cold, low-value expert goes to NVMe");
    check(p.nvme_used == 2, "the two lowest values are on disk");
}

// 4. Same slots, less free VRAM: the batch shrinks instead of overcommitting the card.
void test_batch_falls_with_free_vram() {
    Fixture f(8);
    for (int i = 0; i < 8; ++i) f.rec[i].predict = 0.5f;
    f.cap.vram_slots = -1;          // the card may hold every expert
    f.lim.reserve_bytes = 16 * kMib;
    f.lim.max_batch = 1024;
    f.lim.decode_batch = 128;
    f.lim.ms_budget = 0.0;

    f.free.vram = 80 * kMib;
    const TierPlan big = f.run(8);
    f.free.vram = 36 * kMib;
    const TierPlan small = f.run(8);

    check(big.vram_used == 8 && small.vram_used == 8, "the slot set is unchanged in both cases");
    check(big.batch == 1024, "plenty of VRAM buys the full prompt batch");
    check(small.batch < big.batch, "the batch falls when free VRAM falls");
    check(small.batch == 256, "the smaller batch is the largest that fits beside the slots");
    check(big.staging_mib > small.staging_mib, "staging shrinks with the batch");
}

// 5. The move list is bounded by milliseconds and ordered by descending predicted value.
void test_move_budget() {
    Fixture f(4);
    f.rec[0].predict = 0.40f;
    f.rec[1].predict = 0.80f;
    f.rec[2].predict = 0.20f;
    f.rec[3].predict = 0.60f;
    f.cap.vram_slots = 4;
    f.free.vram = 4096 * kMib;
    f.lim.copy_ms = 0.146;
    f.lim.ms_budget = 0.40;   // two moves at 0.146 ms; a third would be 0.438
    const TierPlan p = f.run(4);
    check(p.n_moves == 2, "the budget admits exactly two moves");
    check(p.n_deferred == 2, "the other two are deferred, not dropped");
    check(std::fabs(p.ms_used - 0.292) < 1e-6, "the listed moves cost what they are priced at");
    check(f.moves[0].value >= f.moves[1].value, "the highest value lands first");
    check(f.moves[0].expert == 1, "the hottest expert is the first move");

    // The deferred experts are still target changes: the next pass can pay for them.
    int still_wanted = 0;
    for (int i = 0; i < 4; ++i)
        if (f.rec[i].target != f.rec[i].tier) ++still_wanted;
    check(still_wanted == 4, "a deferred move keeps its target for the next call");
}

}  // namespace

int main() {
    test_no_idle_slot();
    test_hot_reaches_vram_first();
    test_cold_goes_to_nvme();
    test_batch_falls_with_free_vram();
    test_move_budget();
    if (failures != 0) {
        std::fprintf(stderr, "tier_plan_test: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("tier_plan_test: %d checks\n", checks);
    return 0;
}
