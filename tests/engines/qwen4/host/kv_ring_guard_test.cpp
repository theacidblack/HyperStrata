// tests/engines/qwen4/host/kv_ring_guard_test.cpp - the deferred KV ring's kept/generation guard.
//
// Pins the crash fix that followed a draft gear downgrade: a pending ring row is appended only
// when it is the current window's live slot and a kept position, so a rejected or superseded row
// never reaches the arena or a slab slot.  Also pins the verify-window clamp (never wider than the
// guesses the round wrote, or the gear that proposed them) and HYPER_QWEN4_RING_GUARD's default.
// Host only: the ring type and the draft policy are pure, and the engine's wiring is read as source.
#include "cache/kv_host/append_ring.hpp"
#include "spec/draft_policy.hpp"

#include "../../../lib/check.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

std::string read_source(const char* name) {
    // host -> qwen4 -> engines -> tests -> dev, then the engine's own root.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    std::ifstream in((dev / "src" / "hyper" / "arch" / "qwen4" / name).string(), std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "kv_ring_guard_test: cannot open %s\n", name);
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using hyper::kv_host::AppendRing;
    using hyper::spec::DraftPolicy;
    using hyper::test::check;
    using hyper::test::check_eq;
    using hyper::test::check_has;

    // (a) A position the window never produced is not a kept position: row() refuses it, so the
    //     flush never appends it.
    {
        AppendRing ring;
        ring.open(1, 8);
        ring.sync(0, 0, 4);         // the window's next run starts at position 4
        check(ring.can_defer(0, 0, 4, 2), "a contiguous run defers");
        ring.publish(0, 0, 4, 2);   // positions 4 and 5 written
        check(ring.row(0, 0, 4) == 0, "the written row is the window's");
        check(ring.row(0, 0, 6) == -1, "a row past the produced run is refused");
        check(ring.pending(0) == 2, "two rows wait for the append");
        ring.consumed(0, 2);
    }

    // (b) A row from a superseded window is refused: the generation moves with the re-base.
    {
        AppendRing ring;
        ring.open(1, 4);
        ring.publish(0, 0, 0, 2);
        const uint32_t gen = ring.generation(0);
        const uint32_t slot_gen = ring.slot_generation(0, 1);
        ring.consumed(0, 2);
        ring.reset(0, 2);
        check(ring.generation(0) == gen + 1, "a re-base is a new generation");
        check(ring.slot_generation(0, 1) == slot_gen, "the old bytes keep the old generation");
        check(ring.row(0, 0, 1) == -1, "a previous generation's row is refused");
    }

    // (c) The verify window never exceeds the guesses the round wrote.
    {
        DraftPolicy p(8);
        check(p.choose(3, 0, 0).t <= 3, "no lookup: the MTP window is not widened");
        check(p.choose(2, 0, 0).t <= 2, "no lookup: never past the block's written guesses");
        check_eq(p.choose(1, 0, 0).t, 1, "one written token verifies one token");
        for (int i = 0; i < 20; ++i) p.observe(true, 6, 6, 40, 10.0);   // a confident long lookup
        const DraftPolicy::Pick k = p.choose(2, 4, 40);
        check(k.t <= (k.lookup ? 5 : 2), "a pick never exceeds the guesses actually available");
    }

    // (d) The wiring, read as source: the guard is on by default, =0 restores the old append, the
    //     flush drops stale/unkept rows, and the auto depth prints the gearbox's ceiling, not 4.
    {
        const std::string attend = read_source("model/attend_store.cpp");
        check(!attend.empty(), "the KV store source is readable");
        check_has(attend, "HYPER_QWEN4_RING_GUARD", "the ring guard has its environment flag");
        check_has(attend, "return cli::kEnvRingGuardDefault;", "the guard is on when the flag is unset");
        const std::string dflt = read_source("runtime/cli/defaults.hpp");
        check_has(dflt, "inline constexpr bool kEnvRingGuardDefault = true;", "the default is one compiled constant");
        check_has(attend, "std::strcmp(v, \"0\") == 0", "=0 is the off word");
        check_has(attend, "if (idx < 0 || p >= pos) continue;", "a stale or unkept pending row is dropped");
        check_has(attend, "R.ring.row(layer, R.ring.seq(layer), p)", "the flush checks the ring's generation");
        const std::string session = read_source("runtime/cli/session.hpp");
        check_has(session, "const int cap = std::min(gear, wrote + 1);", "the verify window is clamped");
        check_has(session, "if (use.t > cap) use.t = cap;", "and the clamp is applied");
        const std::string seed = read_source("runtime/cli/session.cpp");
        check_has(seed, "s.mtp_guesses < 0 ? 3 :", "the auto depth seeds at the proven gear, not the ceiling");
    }

    // (e) Brain lobotomy (2026-12-10): resident means VRAM only, and adapt_half_life() is the one
    //     half-life writer. Reverting either fails here.
    {
        const std::string pool = read_source("runtime/engine/experts/pool.cpp");
        check_has(pool, "row[e] = L.slot[(size_t) e] ? 1u : 0u;", "brain resident map is VRAM only");
        const std::string res = read_source("runtime/engine/experts/residency.cpp");
        check(res.find("nudge_half_life") == std::string::npos, "the hit-target nudge writer is gone");
        check_has(res, "if (!brain_on_) policy_->adapt_half_life();",
                  "the policy adapts the half-life only while the brain is off");
        check_has(res, "conductor_->half_life()", "the pool reads the brain's half-life when it is on");
        check_has(pool, "if (brain_on_) return;", "the stock top-k prefetch yields claims to the brain");
        check_has(pool, "brain_preloads_ += conductor_->last_preloads();", "brain preloads are counted");
        check_has(res, "hyper: brain card %d:", "brain actuation prints once a request");
    }

    return hyper::test::report("kv_ring_guard_test");
}
