// tests/core/net_load_wiring_test.cpp - what the engine's load path takes from the AUTO memory policy.
//
// fill_expert_cache() feeds plan_memory() the card and the host it measured and the bytes the loader mapped, and
// load() builds the RAM expert pool and the router lookahead from the plan when the operator named neither (the
// default Options::ram_experts_mib = -2).  This file pins the decision the engine will make on the reference rig and
// on a small one, with the policy header only: no Engine, no card, no model, no allocation.  The wiring itself is
// checked by the engine build and its run; here the plan's output is the contract.
#include "../lib/check.hpp"

#include "runtime/net_load/policy.hpp"

namespace {

using hyper::net_load::Hardware;
using hyper::net_load::ModelNeeds;
using hyper::net_load::Plan;
using hyper::net_load::plan_memory;
using hyper::test::check;
using hyper::test::check_lacks;

constexpr unsigned long long kMib = 1024ull * 1024ull;

unsigned long long mib(unsigned long long n) { return n * kMib; }

// The reference rig: an 8 GiB card with 8192 MiB free, 32 GiB of RAM of which 31 GiB is available.
Hardware rig(unsigned long long vram_mib, unsigned long long ram_mib, unsigned long long ram_avail_mib) {
    Hardware h;
    h.vram_total = mib(vram_mib);
    h.vram_free = mib(vram_mib);
    h.ram_total = mib(ram_mib);
    h.ram_avail = mib(ram_avail_mib);
    return h;
}

// The model needs the loader reports for Qwen4-35B-A3B at 131072 tokens: dense 2775 MiB, routed experts 19743 MiB,
// the whole-context q4_0 KV 6192 MiB, the PLE row cache 608 MiB.  The engine passes the PLE share as 0 today (the
// Engine base cannot reach Qwen4Options::ple_cache_bytes); it changes no share here either, so the plan is the same.
ModelNeeds qwen4(unsigned long long dense_mib, unsigned long long kv_mib, unsigned long long ple_mib) {
    ModelNeeds n;
    n.dense_bytes = mib(dense_mib);
    n.expert_bytes = mib(19743);
    n.kv_bytes = mib(kv_mib);
    n.ple_cache_bytes = mib(ple_mib);
    return n;
}

}  // namespace

int main() {
    // 1. The default path on the reference rig: the -2 "adaptive hold" becomes the plan's pool, so the predictor is
    // on and a lookahead depth is chosen.  The pool is what load() builds when Options::ram_experts_mib is -2.
    {
        Hardware h = rig(8192, 32768, 31ull * 1024ull);
        ModelNeeds n = qwen4(2775, 6192, 608);
        Plan p = plan_memory(h, n);

        check(p.ram_experts > 0, "ref: the plan returns a RAM expert pool");
        check(p.ram_experts >= kMib, "ref: the pool is at least one MiB, so load() builds it");
        check(p.expert_prefetch_depth >= 1, "ref: the pool turns the router-lookahead predictor on");
        check(p.expert_prefetch_depth <= 4, "ref: the lookahead depth stays in the measured 1..4 band");
        check(p.kv_host > 0, "ref: the 6 GiB KV cannot fit the 8 GiB card beside the dense floor");
        check_lacks(std::string(p.reason), "does not fit", "ref: the dense floor fits, so the plan never refuses");
    }

    // 2. A 4 GiB card with 16 GiB of RAM: the dense floor fits and the plan never refuses.  Everything the load path
    // applies (reserve, pool, depth) is still a valid decision, not a refusal arm.
    {
        Hardware h = rig(4096, 16384, 16384);
        ModelNeeds n = qwen4(2775, 6192, 608);
        Plan p = plan_memory(h, n);

        check_lacks(std::string(p.reason), "does not fit", "small: the plan does not refuse");
        check(p.reason != nullptr && p.reason[0] != '\0', "small: the reason is non-empty");
        check(p.vram_reserve_mib >= 128 && p.vram_reserve_mib <= 1024, "small: reserve is a sane default");
        check(mib((unsigned long long) p.vram_reserve_mib) + n.dense_bytes <= h.vram_total,
              "small: the dense floor fits beside the reserve");
    }

    // 3. The plan's reserve is only the default the engine uses when no flag was given: it never asks for more than
    // 1024 MiB, so an explicit --vram-reserve-mib at or above that always wins in fill_expert_cache().
    {
        const unsigned long long cards[] = {4096ull, 6144ull, 8192ull, 12288ull, 16384ull, 24576ull, 49152ull};
        for (unsigned long long card : cards) {
            Hardware h = rig(card, 65536, 65536);
            ModelNeeds n = qwen4(2775, 6192, 608);
            Plan p = plan_memory(h, n);
            check(p.vram_reserve_mib >= 128 && p.vram_reserve_mib <= 1024,
                  "reserve: the plan's default stays in 128..1024 MiB on every card");
        }
    }

    return hyper::test::report("net_load_wiring_test");
}
