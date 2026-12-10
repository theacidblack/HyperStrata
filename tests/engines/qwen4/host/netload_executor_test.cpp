// dev/tests/engines/qwen4/host/netload_executor_test.cpp - the hands and the KPI.
//
// The brain plans (tier_plan.hpp); this file proves the executor runs that plan and nothing else:
//   1. the planner's list is applied in its own order;
//   2. the byte budget stops the walk mid-list and the rest keeps its place for the next call;
//   3. an eviction frees its VRAM slot before the promotion that needs it is applied, even when the
//      planner ranked the promotion first;
//   4. an NVMe spill happens only when the planner listed one - a full card with no listed eviction
//      leaves the promotion queued and writes nothing to disk;
//   5. the hit-rate counter reports 79.9 percent for 262 hits of 328 uses.
// Host only: no card, no model, no file.  The copy path is a fake that records calls.
#include <cstdio>
#include <cstring>

#include "runtime/net_load/executor.hpp"
#include "runtime/net_load/hit_rate.hpp"

using hyper::expert_brain::Home;
using hyper::expert_brain::LiveRecord;
using hyper::expert_brain::Move;
using hyper::net_load::CopyPort;
using hyper::net_load::ExecLimits;
using hyper::net_load::ExecResult;
using hyper::net_load::Executor;
using hyper::net_load::HitRate;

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

// The engine's copy paths as a recorder: what was applied, in which order, and how much it moved.
struct FakePort : CopyPort {
    struct Call {
        int layer;
        int expert;
        Home from;
        Home to;
    };
    Call calls[32];
    int n = 0;
    bool refuse = false;

    bool apply(const Move& m, unsigned long long* bytes, double* ms) override {
        if (refuse) return false;
        if (n < 32) {
            calls[n].layer = m.layer;
            calls[n].expert = m.expert;
            calls[n].from = m.from;
            calls[n].to = m.to;
            ++n;
        }
        *bytes = 2 * kMib;
        *ms = 0.146;
        return true;
    }
};

// One layer of experts by default; the records are flat as the engine keeps them.
struct Fixture {
    LiveRecord rec[8];
    Executor ex;
    ExecLimits lim;

    explicit Fixture(int experts, int layers = 1) {
        for (int i = 0; i < experts * layers; ++i) {
            rec[i].layer = i / experts;
            rec[i].expert = i % experts;
            rec[i].tier = Home::Nvme;
            rec[i].bytes = 2 * kMib;
            rec[i].fetch_ms = 0.146;
        }
        ex.open(experts, 16);
    }

    void seed(int n) { ex.seed(rec, n); }
};

Move mk(int layer, int expert, Home from, Home to, float value) {
    Move m;
    m.layer = layer;
    m.expert = expert;
    m.from = from;
    m.to = to;
    m.value = value;
    return m;
}

// 1. The list is applied in the order the planner wrote it.
void test_order() {
    Fixture f(4);
    f.seed(4);
    Move list[3] = {mk(0, 2, Home::Nvme, Home::Vram, 0.9f), mk(0, 0, Home::Nvme, Home::Vram, 0.6f),
                    mk(0, 1, Home::Nvme, Home::Vram, 0.3f)};
    FakePort port;
    const ExecResult r = f.ex.execute(list, 3, f.rec, 4, f.lim, port);
    check(r.completed == 3 && r.deferred == 0 && r.queued == 0, "all three moves ran and the queue is empty");
    check(port.n == 3, "the copy path was asked three times");
    check(port.calls[0].expert == 2 && port.calls[1].expert == 0 && port.calls[2].expert == 1,
          "the copies happen in list order, not sorted");
    check(f.rec[2].tier == Home::Vram && f.rec[0].tier == Home::Vram && f.rec[1].tier == Home::Vram,
          "every record moved to its target tier");
    check(r.vram_used == 3 && r.nvme_used == 1, "the by-tier answer follows the copies");
    check(r.bytes_moved == 6 * kMib, "the bytes moved are the copies' own bytes");
}

// 2. The budget stops the walk; the unpaid moves keep their order for the next call.
void test_budget_stops_mid_list() {
    Fixture f(4);
    f.seed(4);
    Move list[4] = {mk(0, 0, Home::Nvme, Home::Vram, 0.9f), mk(0, 1, Home::Nvme, Home::Vram, 0.8f),
                    mk(0, 2, Home::Nvme, Home::Vram, 0.7f), mk(0, 3, Home::Nvme, Home::Vram, 0.6f)};
    f.lim.byte_budget = 5 * kMib;   // two 2 MiB copies fit; the third would make 6 MiB
    FakePort port;
    const ExecResult first = f.ex.execute(list, 4, f.rec, 4, f.lim, port);
    check(first.completed == 2, "the budget admits exactly two copies");
    check(first.deferred == 2 && first.queued == 2, "the rest stays queued rather than dropped");
    check(f.rec[2].tier == Home::Nvme && f.rec[3].tier == Home::Nvme, "the unpaid experts did not move");

    // The next call has no new list: it must continue the queue, in the same order.
    f.lim.byte_budget = 8 * kMib;
    const ExecResult second = f.ex.execute(nullptr, 0, f.rec, 4, f.lim, port);
    check(second.completed == 2 && second.queued == 0, "the deferred moves run on the next call");
    check(port.n == 4 && port.calls[2].expert == 2 && port.calls[3].expert == 3,
          "the queue kept the planner's order across the budget stop");
}

// 3. A promotion ranked first still gets its slot from the listed eviction, which runs first.
void test_eviction_precedes_promotion() {
    Fixture f(2);
    f.rec[0].tier = Home::Vram;
    f.rec[1].tier = Home::Ram;
    f.seed(2);
    f.lim.slots.vram_slots = 1;
    Move list[2] = {mk(0, 1, Home::Ram, Home::Vram, 0.9f), mk(0, 0, Home::Vram, Home::Ram, 0.1f)};
    FakePort port;
    const ExecResult r = f.ex.execute(list, 2, f.rec, 2, f.lim, port);
    check(r.completed == 2, "both moves ran");
    check(port.n == 2 && port.calls[0].expert == 0 && port.calls[0].to == Home::Ram,
          "the eviction is applied before the promotion that needs its slot");
    check(port.calls[1].expert == 1 && port.calls[1].to == Home::Vram, "the promotion runs second");
    check(r.evictions_first == 1, "the result names the dependency it drained");
    check(f.rec[0].tier == Home::Ram && f.rec[1].tier == Home::Vram, "one expert in one tier, the slot reused");
    check(r.vram_used == 1, "the card still holds one expert");
}

// 4. No listed eviction means no spill: the promotion waits, and nothing goes to NVMe behind the plan's back.
void test_spill_only_when_planned() {
    Fixture f(2);
    f.rec[0].tier = Home::Vram;
    f.rec[1].tier = Home::Ram;
    f.seed(2);
    f.lim.slots.vram_slots = 1;
    Move promote = mk(0, 1, Home::Ram, Home::Vram, 0.9f);
    FakePort port;
    const ExecResult wait = f.ex.execute(&promote, 1, f.rec, 2, f.lim, port);
    check(wait.completed == 0 && wait.queued == 1 && wait.deferred == 1, "a full card with no eviction defers");
    check(port.n == 0, "the executor did not invent a move to make the slot");
    check(f.rec[0].tier == Home::Vram && f.rec[1].tier == Home::Ram, "no expert changed tier");

    // The planner asks for the spill: now the card is freed through NVMe and the promotion lands.
    Move spill = mk(0, 0, Home::Vram, Home::Nvme, 0.1f);
    Move both[2] = {promote, spill};
    FakePort port2;
    const ExecResult r = f.ex.execute(both, 2, f.rec, 2, f.lim, port2);
    check(r.completed == 2, "the planned spill and the promotion both run");
    check(port2.n == 2 && port2.calls[0].expert == 0 && port2.calls[0].to == Home::Nvme,
          "the spill runs first, and only because it was listed");
    check(f.rec[0].tier == Home::Nvme && f.rec[1].tier == Home::Vram, "the spilled expert is the one listed");
}

// 5. The counter's one report line, at the measured rate.
void test_hit_rate_report() {
    HitRate h;
    for (int i = 0; i < 262; ++i) h.note_hit();
    for (int i = 0; i < 66; ++i) h.note_miss();
    check(h.uses() == 328, "328 uses in the window");
    check(h.hits() == 262 && h.misses() == 66, "262 hits, 66 misses");
    char line[96];
    const int n = h.report(line, static_cast<int>(sizeof line));
    check(n > 0, "the report fits the buffer");
    check(std::strcmp(line, "expert hit rate: 79.9% (window 1, 262 of 328 uses)") == 0,
          "the report line names the rate, the window and the counts");
    check(h.hit_percent() > 79.8 && h.hit_percent() < 79.9, "79.9 percent is 262 of 328, rounded");

    // A window closes on the token clock, so a bad window cannot hide behind a good one.
    h.advance(HitRate::kWindow);
    check(h.window() == 2 && h.uses() == 0 && h.hit_percent() == 100.0, "a new window starts empty");
}

}  // namespace

int main() {
    test_order();
    test_budget_stops_mid_list();
    test_eviction_precedes_promotion();
    test_spill_only_when_planned();
    test_hit_rate_report();
    if (failures != 0) {
        std::fprintf(stderr, "netload_executor_test: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("netload_executor_test: %d checks\n", checks);
    return 0;
}
