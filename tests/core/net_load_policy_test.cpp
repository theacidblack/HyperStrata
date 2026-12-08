// tests/core/net_load_policy_test.cpp - the AUTO memory policy's arithmetic.
//
// The engine decides every memory share from the hardware it measures.  This file
// pins the rules that decision must keep: the reserve scales with the card, the
// dense floor is never taken, the KV moves to the host when it does not fit, the
// expert pool turns the predictor on, underflow never wraps, and the same inputs
// give the same plan.  No card, no Engine, no model, no allocation.
#include "runtime/net_load/policy.hpp"

#include "../lib/check.hpp"

#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::net_load::Hardware;
using hyper::net_load::ModelNeeds;
using hyper::net_load::Plan;
using hyper::net_load::expert_prefetch_depth;
using hyper::net_load::plan_memory;
using hyper::net_load::reserve_mib;

constexpr unsigned long long kMib = 1024ull * 1024ull;
constexpr unsigned long long kGiB = 1024ull * kMib;

unsigned long long mib(unsigned long long n) { return n * kMib; }

Hardware rig(unsigned long long vram_mib, unsigned long long ram_mib) {
    Hardware h;
    h.vram_total = mib(vram_mib);
    h.vram_free = mib(vram_mib);
    h.ram_total = mib(ram_mib);
    h.ram_avail = mib(ram_mib);
    return h;
}

ModelNeeds qwen4(unsigned long long dense_mib, unsigned long long kv_mib) {
    ModelNeeds n;
    n.dense_bytes = mib(dense_mib);
    n.expert_bytes = mib(19743);  // 19.28 GiB of routed experts
    n.kv_bytes = mib(kv_mib);
    n.ple_cache_bytes = 0;
    return n;
}

// The whole-context KV at q4_0: 6336 bytes a token over 131072 tokens, in bytes.
unsigned long long kv_131k_bytes() { return 6336ull * 131072ull; }

bool same_plan(const Plan& a, const Plan& b) {
    return a.vram_reserve_mib == b.vram_reserve_mib &&
           a.vram_experts == b.vram_experts &&
           a.ram_experts == b.ram_experts &&
           a.kv_host == b.kv_host &&
           a.expert_prefetch_depth == b.expert_prefetch_depth &&
           a.prompt_batch == b.prompt_batch &&
           a.decode_batch == b.decode_batch &&
           a.heat_map == b.heat_map &&
           std::string(a.reason) == std::string(b.reason);
}

}  // namespace

int main() {
    // 1. The reference rig: 8 GiB card, 32 GiB host, the shipped 131k context.
    {
        Hardware h = rig(8192, 32768);
        h.ram_avail = 31ull * kGiB;
        ModelNeeds n = qwen4(2775, 0);
        n.kv_bytes = kv_131k_bytes();
        Plan p = plan_memory(h, n);

        check(p.vram_reserve_mib >= 128 && p.vram_reserve_mib <= 1024,
              "ref: reserve in [128,1024]");
        check(p.ram_experts > 0, "ref: a nonzero expert pool turns the predictor on");
        check(p.expert_prefetch_depth >= 2, "ref: prefetch is at least two layers");
        check(p.heat_map, "ref: heat map is on by default");
        check_eq(p.prompt_batch, 1024, "ref: prompt batch is the measured fast size");
        check(p.kv_host == 0, "ref: the KV fits in VRAM beside the dense floor");
    }

    // 2. A 6 GB card with 16 GB RAM: still valid, reserve stays small.
    {
        Hardware h = rig(6144, 16384);
        ModelNeeds n = qwen4(2775, 792);
        Plan p = plan_memory(h, n);

        check(p.vram_reserve_mib <= 192, "6gb: reserve stays at or below 192 MiB");
        check(p.vram_reserve_mib >= 128, "6gb: reserve is at least 128 MiB");
        check(p.reason != nullptr && p.reason[0] != '\0', "6gb: reason is non-empty");
        check(p.vram_experts + mib(static_cast<unsigned long long>(p.vram_reserve_mib)) <=
                  h.vram_total,
              "6gb: reserve plus expert VRAM stays inside the card");
        check(p.ram_experts > 0, "6gb: a pool exists on 16 GiB");
    }

    // 3. A 24 GB card with 96 GB RAM: the routed set lives on the card.
    {
        Hardware h = rig(24576, 98304);
        ModelNeeds n = qwen4(2775, 792);
        Plan p = plan_memory(h, n);

        check(p.vram_experts > 0, "24gb: expert VRAM is positive");
        check_eq(static_cast<long long>(p.vram_experts),
                 static_cast<long long>(n.expert_bytes),
                 "24gb: the whole routed set fits in VRAM");
        check_eq(static_cast<long long>(p.ram_experts),
                 static_cast<long long>(n.expert_bytes),
                 "24gb: the RAM pool takes min(expert_bytes, usable)");
        check_eq(static_cast<long long>(p.kv_host), 0,
                 "24gb: the KV stays in VRAM when it fits");
        check_has(std::string(p.reason), "VRAM", "24gb: reason names the VRAM bound");
    }

    // 4. The dense floor cannot be placed: the plan refuses by name and zeroes
    // every movable share.  6000 MiB plus the 192 MiB reserve is past a 6144 MiB
    // card, which is the smallest dense floor that cannot fit that card.
    {
        Hardware h = rig(6144, 16384);
        ModelNeeds n = qwen4(6000, 792);
        Plan p = plan_memory(h, n);

        check_has(std::string(p.reason), "does not fit", "dense: reason says does not fit");
        check_eq(static_cast<long long>(p.vram_experts), 0, "dense: no expert VRAM");
        check_eq(static_cast<long long>(p.ram_experts), 0, "dense: no RAM pool");
        check_eq(static_cast<long long>(p.kv_host), 0, "dense: no host KV");
        check_eq(p.expert_prefetch_depth, 0, "dense: prefetch is off");
    }

    // 5. Reserve bounds by card size: 6 / 8 / 24 GB.
    {
        check(reserve_mib(mib(6144)) >= 128 && reserve_mib(mib(6144)) <= 192,
              "reserve: 6 GB card keeps 128..192 MiB");
        check(reserve_mib(mib(8192)) >= 256 && reserve_mib(mib(8192)) <= 384,
              "reserve: 8 GB card keeps 256..384 MiB");
        check_eq(reserve_mib(mib(24576)), 1024, "reserve: 24 GB card keeps 1024 MiB");
    }

    // 6. Underflow: the host is too small for the KV plus the margin.  The pool
    // stays zero, the host KV takes only what RAM allows, and nothing wraps.
    {
        Hardware h;
        h.vram_total = mib(4096);
        h.vram_free = mib(4096);
        h.ram_total = mib(1024);
        h.ram_avail = mib(1024);
        ModelNeeds n;
        n.dense_bytes = mib(200);
        n.expert_bytes = mib(19743);
        n.kv_bytes = mib(8192);  // far more than the host can hold
        Plan p = plan_memory(h, n);

        check(p.ram_experts == 0, "underflow: the pool is zero, not wrapped");
        check(p.kv_host > 0, "underflow: the host KV is still sized");
        check(p.kv_host <= h.ram_avail, "underflow: the host KV never exceeds RAM");
        check(p.kv_host <= n.kv_bytes, "underflow: the host KV never exceeds the KV");
        check(p.vram_experts + mib(static_cast<unsigned long long>(p.vram_reserve_mib)) <=
                  h.vram_total,
              "underflow: expert VRAM plus reserve stays inside the card");
    }

    // 7. Determinism: the same inputs give an identical plan twice.
    {
        Hardware h = rig(8192, 32768);
        h.ram_avail = 31ull * kGiB;
        ModelNeeds n = qwen4(2775, 0);
        n.kv_bytes = kv_131k_bytes();
        Plan a = plan_memory(h, n);
        Plan b = plan_memory(h, n);

        check(same_plan(a, b), "determinism: two plans of the same input are identical");
    }

    // 8. Prefetch depth follows what exists: no pool and no host KV is zero; a
    // full pool is between two and four layers.
    {
        check_eq(expert_prefetch_depth(0, 200), 0, "depth: nothing to prefetch is zero");
        check(expert_prefetch_depth(mib(19743), 200) >= 2 &&
                  expert_prefetch_depth(mib(19743), 200) <= 4,
              "depth: a full pool prefetches two to four layers");

        Hardware h;
        h.vram_total = mib(16384);
        h.vram_free = mib(16384);
        h.ram_total = 0;
        h.ram_avail = 0;
        ModelNeeds n = qwen4(2775, 792);
        Plan p = plan_memory(h, n);
        check_eq(p.ram_experts, 0, "depth: no host RAM means no pool");
        check_eq(static_cast<long long>(p.kv_host), 0, "depth: the KV is resident here");
        check_eq(p.expert_prefetch_depth, 0, "depth: nothing to prefetch turns it off");
    }

    // 9. A small rig: 4 GiB VRAM free, 16 GiB RAM, the 6 GiB KV that cannot fit
    // VRAM.  The plan is valid and non-refusing: the KV takes what RAM allows, the
    // experts take the rest, and the stream-from-disk path is named.
    {
        Hardware h = rig(4096, 16384);
        ModelNeeds n = qwen4(2775, 6192);
        Plan p = plan_memory(h, n);

        check(p.vram_reserve_mib >= 128 && p.vram_reserve_mib <= 192,
              "small: reserve is 128..192 MiB");
        check(p.vram_experts + mib(static_cast<unsigned long long>(p.vram_reserve_mib)) <=
                  h.vram_total,
              "small: expert VRAM plus reserve stays inside the card");
        check(p.kv_host > 0, "small: the KV moves to the host");
        check(p.kv_host <= n.kv_bytes, "small: the host KV never exceeds the KV");
        check(p.ram_experts > 0, "small: the experts take the rest of RAM");
        check(p.expert_prefetch_depth >= 1,
              "small: a pool turns the expert predictor on");
        check_eq(p.prompt_batch, 1024, "small: the prompt batch stays at 1024");
        check(p.decode_batch >= 64 && p.decode_batch <= 128,
              "small: the decode batch drops to 64..128 under pressure");
        check(p.reason != nullptr && p.reason[0] != '\0', "small: reason is non-empty");
        check(std::string(p.reason).find("does not fit") == std::string::npos,
              "small: a fitting dense floor is never refused");
        check_has(std::string(p.reason), "RAM", "small: reason names the RAM bound");
    }

    return hyper::test::report("net_load_policy_test");
}
