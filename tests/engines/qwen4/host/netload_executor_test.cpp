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
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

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
    // Where this path actually puts the bytes.  By default a faithful path lands where the move asked.  A forced
    // placement models the engine's pool claim (a Vram Preload that lands in Ram); `report_placed` false models a
    // legacy port that writes nothing, the case the executor's own `placed = m.to` fallback covers.
    Home placed_home = Home::Ram;
    bool force_placed = false;
    bool report_placed = true;

    bool apply(const Move& m, unsigned long long* bytes, double* ms, Home* placed) override {
        if (refuse) return false;
        if (n < 32) {
            calls[n].layer = m.layer;
            calls[n].expert = m.expert;
            calls[n].from = m.from;
            calls[n].to = m.to;
            ++n;
        }
        if (report_placed && placed != nullptr) *placed = force_placed ? placed_home : m.to;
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

// 5. The record follows the slot the copy path actually filled, not the tier it was asked for (F1).
void test_record_follows_placed_tier() {
    Fixture f(2);
    f.seed(2);
    Move promote = mk(0, 1, Home::Nvme, Home::Vram, 0.9f);
    FakePort port;
    port.force_placed = true;
    port.placed_home = Home::Ram;   // the engine carries a Vram Preload with a host pool claim
    const ExecResult r = f.ex.execute(&promote, 1, f.rec, 2, f.lim, port);
    check(r.completed == 1, "the move was applied");
    check(f.rec[1].tier == Home::Ram, "the record ends at the tier the path placed, not the requested Vram");
    check(f.ex.used(Home::Ram) == 1 && f.ex.used(Home::Vram) == 0, "the tier accounting counts the placed home");
    check(r.ram_used == 1 && r.vram_used == 0, "the by-tier answer follows the placed home too");
    check(r.bytes_moved == 2 * kMib, "the path's byte report is unchanged");

    // The same move again: the record no longer sits at `from`, so it is stale and is not carried out a second
    // time.  This is the "move is not re-issued" half of the paper's step-1 pin.
    const ExecResult again = f.ex.execute(&promote, 1, f.rec, 2, f.lim, port);
    check(again.completed == 0 && again.queued == 0 && again.stale == 1, "the same move is not re-issued");
    check(f.rec[1].tier == Home::Ram, "the record stays where the bytes landed");
}

// 6. A legacy port that reports no placed tier leaves the executor's fallback, the requested tier, in place.
void test_legacy_port_falls_back_to_to() {
    Fixture f(2);
    f.seed(2);
    Move promote = mk(0, 1, Home::Nvme, Home::Vram, 0.9f);
    FakePort port;
    port.placed_home = Home::Ram;
    port.report_placed = false;   // a port that does not write the out-param
    const ExecResult r = f.ex.execute(&promote, 1, f.rec, 2, f.lim, port);
    check(r.completed == 1, "the move was applied");
    check(f.rec[1].tier == Home::Vram, "with no placed report the requested tier stands (documented fallback)");
}

// 7. The source keeps the two step-1 facts that a host-only executor test cannot reach: the record is written
//    from `placed`, and the engine seeds vram_slots from its real card-slot count instead of -1 (F1).
void test_source_pins() {
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path unit = dev / "src/hyper/arch/qwen4";
    auto read = [](const std::filesystem::path& p, std::string& out) {
        std::ifstream in(p, std::ios::binary);
        if (!in) return false;
        std::ostringstream ss;
        ss << in.rdbuf();
        out = ss.str();
        return true;
    };
    std::string ex, pool;
    check(read(unit / "runtime/net_load/executor.cpp", ex), "executor.cpp is readable");
    check(read(unit / "runtime/engine/experts/pool.cpp", pool), "experts/pool.cpp is readable");
    check(ex.find("at.tier = placed;") != std::string::npos, "executor records the placed tier");
    check(ex.find("++used_[home_index(placed)]") != std::string::npos, "executor accounts the placed tier");
    check(ex.find("at.tier = m.to;") == std::string::npos, "executor no longer records the requested tier");
    check(pool.find("lim.slots.vram_slots = cache_experts_") != std::string::npos,
          "pool seeds vram_slots from the engine's card-slot capacity");
    check(pool.find("lim.slots.vram_slots = -1") == std::string::npos, "vram_slots is never seeded -1");
}

}  // namespace

int main() {
    test_order();
    test_budget_stops_mid_list();
    test_eviction_precedes_promotion();
    test_spill_only_when_planned();
    test_hit_rate_report();
    test_record_follows_placed_tier();
    test_legacy_port_falls_back_to_to();
    test_source_pins();
    if (failures != 0) {
        std::fprintf(stderr, "netload_executor_test: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("netload_executor_test: %d checks\n", checks);
    return 0;
}
