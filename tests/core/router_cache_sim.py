"""router_cache_sim.py - Qwen4 router-cache vs expert-cache split/TTL simulator.

Owner concept (2026-12-11): the router fires 320 picks/token (40 layers x 8).
On a pick, load that expert on demand into a GPU router-cache slot immediately
(the copy overlaps compute), lease it for a TTL, then release it.  The expert
cache separately keeps a longer-lived hot set (LRU, with promotion).  The
question: the right TTL per router slot, and the right dynamic split of free
VRAM between the two pools, so no slot is wasted.

DATA HONESTY (read first)
-------------------------
`hyper-lab/packs/qwen4-7e8e494b/expert-profile.txt` is hyper-expert-profile v2:
per (layer, expert) aggregate `used` and `hot` counts over 3,236 trunk tokens
(each trunk layer sums to exactly 25,888 = 3236 x 8; layer 40 is the MTP
block, 900 x 8, hot = 0 - excluded here).  It carries NO token order, and
`hyper-lab/logs/qwen4-kill1.engine.log` carries only aggregate request/decode
lines, no per-pick lines.  So no real token-ordered stream exists on disk.

Streams used (every printed number is labelled):
  * profile-iid   - MEASURED-FROM-PROFILE marginals, SYNTHETIC order (iid
                    weighted top-8 sampling without replacement, per layer).
  * profile-burst - MEASURED-FROM-PROFILE marginals, SYNTHETIC order with
                    32-token topics (per-layer/per-block lognormal boosts),
                    i.e. the temporal locality a TTL can exploit.
  * zipf-iid      - SYNTHETIC Zipf (s = 1.0, per-layer seeded rank shuffle).
If the profile file is not found (it lives outside the repo), profile-*
streams fall back to the Zipf marginals and say so in the output.

POOL MODEL (assumptions, all stated here so the numbers can be re-derived)
--------------------------------------------------------------------------
* Total slots S split: expert-cache E = round(share*S), router-cache R = S-E,
  disjoint (a key lives in at most one pool).
* Expert-cache: LRU.  Router-cache: lease = last-pick token + TTL tokens.
* Pick lookup: expert-cache hit, else router hit (refreshes lease), else miss.
* Miss: one demand copy.  Into router pool if R > 0 (evict expired first,
  else earliest-expiry); into expert pool as LRU insert only when R == 0.
* Promotion: an expert re-picked >= 2 times inside its router lease moves to
  the expert cache (LRU insert, evicting the LRU expert).  One-hit wonders
  therefore pollute neither pool for long; proven-hot experts graduate.
* Pools start empty unless seed_keys is given: the shipped engine seeds its
  expert cache from the profile (logger: '1384 hot + 76 used slots of 1460'),
  so the sweep passes the top-E experts by marginal weight, hottest last
  (MRU).  The router pool always starts empty.  Warmup tokens still run
  uncounted.  Seeding is the conservative-faithful choice: without it an
  LRU-from-empty sim hits ~11% at 512 slots where the MEASURED static
  top-512 share is 34.8%.
* Expert size 1.75 MiB (owner-given; the shipped 1460-slot cache at 2716 MiB
  implies 1.86 MiB/slot - same order).  Copy time = 70 us fixed +
  size/bandwidth: RAM-warm PCIe 25 GB/s -> 143 us; NVMe cold 5 GB/s (mid of
  3.5-7) -> 437 us.
* Exposed latency: a miss copy issued at pick time overlaps compute.  Model:
  exposed = copies/token x max(0, copy_time - OVERLAP_US), OVERLAP_US = 250
  (ESTIMATE: half of one 0.5 ms layer slot at 50 t/s).  In-flight dedup
  (a re-pick while the same expert's copy is still landing) is ~never
  triggered at these rates: the same (layer, expert) recurs at earliest one
  token later (10-20 ms >> 437 us).  Raw copy us/token is printed too, so any
  other overlap assumption can be applied by hand.  Queueing when demanded
  GB/s approaches the 25 GB/s PCIe ceiling is flagged, not modelled.

Run:  python router_cache_sim.py            (invariants + full sweep, ~1-2 min)
      python router_cache_sim.py --quick    (invariants + small sweep, <10 s)
Exit 0 iff every invariant holds.  (Named router_cache_sim.py per contract;
it is a runnable sim that also asserts, not a *_test.py panel member.)
"""

import heapq
import math
import os
import random
import sys
from collections import OrderedDict
from pathlib import Path

# --------------------------------------------------------------------------
# Constants (labels: owner-given / ESTIMATE - see docstring)
# --------------------------------------------------------------------------
LAYERS = 40                 # trunk blocks; profile layer 40 is MTP, excluded
EXPERTS = 256
ROUTED = 8
PICKS_PER_TOKEN = LAYERS * ROUTED          # 320
EXPERT_BYTES = 1.75 * 1024 * 1024          # owner-given ESTIMATE
COPY_FIXED_US = 70.0                       # owner-given ESTIMATE
PCIE_GBS = 25.0                            # owner-given ESTIMATE (~13,600 exp/s)
NVME_GBS = 5.0                             # mid of 3.5-7 GB/s
COPY_WARM_US = COPY_FIXED_US + EXPERT_BYTES / (PCIE_GBS * 1e9) * 1e6
COPY_COLD_US = COPY_FIXED_US + EXPERT_BYTES / (NVME_GBS * 1e9) * 1e6
OVERLAP_US = 250.0                         # ESTIMATE, half a layer at 50 t/s
PROMOTE_HITS = 2                           # re-picks inside a lease -> graduate

SLOTS_SWEEP = [512, 1460, 2048, 4096]      # 1460 = shipped MEASURED residency
SPLIT_SWEEP = [100, 80, 60, 40, 20, 0]     # expert-cache percent
TTL_SWEEP = [4, 32, 256, 4096]             # tokens; 4096 ~ never expires here
NTOK = 192
WARMUP = 48


# --------------------------------------------------------------------------
# Profile (MEASURED marginals) and stream generation (SYNTHETIC order)
# --------------------------------------------------------------------------
def find_profile():
    env = os.environ.get("HYPER_EXPERT_PROFILE")
    cands = []
    if env:
        cands.append(Path(env))
    here = Path(__file__).resolve()
    for anc in [Path.cwd(), *here.parents]:
        cands.append(anc / "hyper-lab" / "packs" / "qwen4-7e8e494b"
                     / "expert-profile.txt")
    for c in cands:
        if c.exists():
            return c
    return None


def read_marginals(path):
    """Return weights[layer][expert] from a v2 profile (trunk layers only)."""
    weights = [[0.0] * EXPERTS for _ in range(LAYERS)]
    seen_layers = set()
    for line in path.read_text(errors="ignore").splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            layer, expert, used = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if 0 <= layer < LAYERS and 0 <= expert < EXPERTS:
            weights[layer][expert] = float(used)
            seen_layers.add(layer)
    tokens = None
    if len(seen_layers) == LAYERS:
        per_layer = sum(weights[0])
        tokens = per_layer / ROUTED
    return weights, tokens


def zipf_weights(seed=20261211, s=1.0):
    rng = random.Random(seed)
    weights = []
    for _ in range(LAYERS):
        rank = list(range(EXPERTS))
        rng.shuffle(rank)
        w = [0.0] * EXPERTS
        for pos, expert in enumerate(rank):
            w[expert] = (pos + 1) ** (-s)
        weights.append(w)
    return weights


def weighted_top8(weights, rng):
    """Efraimidis-Spirakis weighted sampling without replacement, top 8."""
    keyed = []
    for e, w in enumerate(weights):
        if w <= 0:
            continue
        key = rng.random() ** (1.0 / w)
        keyed.append((key, e))
    top = heapq.nlargest(ROUTED, keyed)
    return [e for _, e in top]


def ranked_keys_of(weights):
    """All (layer,expert) keys sorted by marginal weight, hottest first."""
    flat = [(weights[layer][e], layer * EXPERTS + e)
            for layer in range(LAYERS) for e in range(EXPERTS)]
    flat.sort(reverse=True)
    return [k for _, k in flat]


def gen_stream(weights, n_tokens, seed, burst=False):
    """Token-major stream of ints key = layer*256+expert, layer order 0..39."""
    rng = random.Random(seed)
    stream = []
    block_w = None
    for tok in range(n_tokens):
        if burst and (tok % 32 == 0):
            # One topic per 32-token block: per-layer lognormal boosts.
            block_w = []
            for layer in range(LAYERS):
                base = weights[layer]
                block_w.append([base[e] * math.exp(rng.gauss(0.0, 1.0))
                                for e in range(EXPERTS)])
        source_w = block_w if burst else weights
        for layer in range(LAYERS):
            for e in weighted_top8(source_w[layer], rng):
                stream.append(layer * EXPERTS + e)
    assert len(stream) == n_tokens * PICKS_PER_TOKEN
    return stream


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------
def simulate(stream, total_slots, expert_share_pct, ttl_tokens,
             warmup_tokens=WARMUP, ranked_keys=None):
    e_cap = int(round(total_slots * expert_share_pct / 100.0))
    r_cap = total_slots - e_cap
    expert_pool = OrderedDict()          # key -> None, LRU order
    if ranked_keys and e_cap > 0:
        # Seed hottest-last so the coldest seed sits at the LRU front.
        for key in ranked_keys[:e_cap][::-1]:
            expert_pool[key] = None
    # Router pool in last-pick order: with a fixed TTL, expiry order equals
    # last-pick order, so the front is always the earliest expiry (O(1)).
    router_pool = OrderedDict()          # key -> [expiry_token, rehits]
    counts = dict(picks=0, e_hits=0, r_hits=0, copies=0, expiries=0,
                  steals=0, promotions=0)
    occ_e = occ_r = 0.0
    n_tokens = len(stream) // PICKS_PER_TOKEN
    counted_tokens = max(1, n_tokens - warmup_tokens)
    max_occ = 0

    def evict_expired(now):
        n = 0
        while router_pool:
            k0, v0 = next(iter(router_pool.items()))
            if v0[0] > now:
                break
            del router_pool[k0]
            n += 1
        counts["expiries"] += n
        return n

    for tok in range(n_tokens):
        base = tok * PICKS_PER_TOKEN
        counted = tok >= warmup_tokens
        for key in stream[base:base + PICKS_PER_TOKEN]:
            if counted:
                counts["picks"] += 1
            if key in expert_pool:
                expert_pool.move_to_end(key)
                if counted:
                    counts["e_hits"] += 1
                continue
            lease = router_pool.get(key)
            if lease is not None and lease[0] > tok:
                lease[0] = tok + ttl_tokens
                lease[1] += 1
                router_pool.move_to_end(key)
                if counted:
                    counts["r_hits"] += 1
                if lease[1] >= PROMOTE_HITS and e_cap > 0:
                    del router_pool[key]
                    expert_pool[key] = None
                    while len(expert_pool) > e_cap:
                        expert_pool.popitem(last=False)
                    if counted:
                        counts["promotions"] += 1
                continue
            if lease is not None:        # present but expired
                del router_pool[key]
                if counted:
                    counts["expiries"] += 1
            # Miss: one demand copy.
            if counted:
                counts["copies"] += 1
            if r_cap > 0:
                if len(router_pool) >= r_cap:
                    evict_expired(tok)
                if len(router_pool) >= r_cap:
                    router_pool.popitem(last=False)   # earliest expiry
                    counts["steals"] += 1
                router_pool[key] = [tok + ttl_tokens, 0]
            elif e_cap > 0:
                expert_pool[key] = None
                while len(expert_pool) > e_cap:
                    expert_pool.popitem(last=False)
            max_occ = max(max_occ, len(expert_pool) + len(router_pool))
        if tok >= warmup_tokens:
            occ_e += len(expert_pool)
            occ_r += len(router_pool)

    picks = counts["picks"]
    hit_rate = (counts["e_hits"] + counts["r_hits"]) / picks if picks else 0.0
    copies_per_token = counts["copies"] / counted_tokens
    gbs50 = copies_per_token * EXPERT_BYTES * 50 / 1e9
    return dict(
        slots=total_slots, e_cap=e_cap, r_cap=r_cap, ttl=ttl_tokens,
        hit=hit_rate,
        e_hit=counts["e_hits"] / picks if picks else 0.0,
        r_hit=counts["r_hits"] / picks if picks else 0.0,
        copies_per_token=copies_per_token,
        misses_per_token=copies_per_token,
        gbs50=gbs50, gbs100=gbs50 * 2.0,
        rho50=gbs50 / PCIE_GBS, rho100=gbs50 * 2.0 / PCIE_GBS,
        exposed_warm_us=copies_per_token * max(0.0, COPY_WARM_US - OVERLAP_US),
        exposed_cold_us=copies_per_token * max(0.0, COPY_COLD_US - OVERLAP_US),
        raw_copy_us=copies_per_token * COPY_WARM_US,
        occ_e=occ_e / counted_tokens, occ_r=occ_r / counted_tokens,
        max_occ=max_occ, **counts)


# --------------------------------------------------------------------------
# Invariants (reference implementations independent of simulate())
# --------------------------------------------------------------------------
def ref_lru_hits(stream, cap, warmup, ranked_keys=None):
    pool = OrderedDict()
    if ranked_keys:
        for key in ranked_keys[:cap][::-1]:
            pool[key] = None
    hits = picks = 0
    for i, key in enumerate(stream):
        tok = i // PICKS_PER_TOKEN
        if tok < warmup:
            pool[key] = None
            pool.move_to_end(key)
            while len(pool) > cap:
                pool.popitem(last=False)
            continue
        picks += 1
        if key in pool:
            hits += 1
            pool.move_to_end(key)
        else:
            pool[key] = None
            while len(pool) > cap:
                pool.popitem(last=False)
    return hits, picks


def ref_ttl_hits(stream, cap, ttl, warmup):
    pool = OrderedDict()                 # key -> expiry, last-pick order
    hits = picks = 0
    for i, key in enumerate(stream):
        tok = i // PICKS_PER_TOKEN
        counted = tok >= warmup
        if counted:
            picks += 1
        exp = pool.get(key)
        if exp is not None and exp > tok:
            pool[key] = tok + ttl
            pool.move_to_end(key)
            if counted:
                hits += 1
            continue
        pool.pop(key, None)
        while pool:
            k0, v0 = next(iter(pool.items()))
            if v0 > tok:
                break
            del pool[k0]
        if len(pool) >= cap and pool:
            pool.popitem(last=False)
        pool[key] = tok + ttl
    return hits, picks


def run_invariants():
    checks = []

    def check(ok, name):
        checks.append((ok, name))
        print(("PASS " if ok else "FAIL ") + name)

    rng_weights = zipf_weights()
    stream = gen_stream(rng_weights, 96, seed=7, burst=True)
    warm = 24
    ranked = ranked_keys_of(rng_weights)

    # 1. Split 100:0 reproduces a pure LRU sim, hit for hit.
    res = simulate(stream, 1024, 100, 32, warmup_tokens=warm, ranked_keys=ranked)
    ref_hits, ref_picks = ref_lru_hits(stream, 1024, warm, ranked_keys=ranked)
    check(res["e_hits"] + res["r_hits"] == ref_hits and res["picks"] == ref_picks,
          "split 100:0 == pure LRU reference (%d hits)" % ref_hits)

    # 2. Split 0:100 reproduces a pure TTL pool, hit for hit.
    res = simulate(stream, 1024, 0, 32, warmup_tokens=warm)
    ref_hits, ref_picks = ref_ttl_hits(stream, 1024, 32, warm)
    check(res["e_hits"] + res["r_hits"] == ref_hits and res["picks"] == ref_picks,
          "split 0:100 == pure TTL reference (%d hits)" % ref_hits)
    check(res["e_cap"] == 0 and res["promotions"] == 0,
          "split 0:100 has no expert pool and no promotions")

    # 3. TTL=0 is pure demand for the router pool: it can never hit, nothing
    #    promotes through it, and every pick that misses the (seeded) expert
    #    pool copies.  Expert-pool seed hits still count.
    res = simulate(stream, 256, 50, 0, warmup_tokens=warm, ranked_keys=ranked)
    check(res["r_hits"] == 0 and res["promotions"] == 0,
          "TTL=0: zero router hits, zero promotions")
    check(res["copies"] == res["picks"] - res["e_hits"],
          "TTL=0: copies == picks - expert hits (%d)" % res["copies"])

    # 4. TTL=0 at split 100:0 equals the TTL-irrelevant pure LRU arm.
    a = simulate(stream, 256, 100, 0, warmup_tokens=warm, ranked_keys=ranked)
    b = simulate(stream, 256, 100, 4096, warmup_tokens=warm, ranked_keys=ranked)
    check(a["e_hits"] == b["e_hits"] and a["r_hits"] == b["r_hits"] == 0,
          "TTL irrelevant when router pool is empty")

    # 5. Hit rate monotonic in slots on the pure-LRU arm (same stream).
    ladder = [simulate(stream, s, 100, 32, warmup_tokens=warm,
                       ranked_keys=ranked)["hit"]
              for s in (512, 1024, 2048, 4096)]
    check(all(x <= y for x, y in zip(ladder, ladder[1:])),
          "hit monotonic in slots 512..4096: " +
          " ".join("%.3f" % h for h in ladder))

    # 6. Accounting: hits + copies == picks; pools never exceed total slots.
    res = simulate(stream, 1024, 60, 32, warmup_tokens=warm, ranked_keys=ranked)
    counted = res["picks"]
    check(res["e_hits"] + res["r_hits"] + res["copies"] == counted,
          "hits + copies == picks (%d + %d == %d)" %
          (res["e_hits"] + res["r_hits"], res["copies"], counted))
    check(res["e_hits"] + res["r_hits"] > 0,
          "mixed split produces real hits (E %d, R %d)" %
          (res["e_hits"], res["r_hits"]))
    check(res["max_occ"] <= 1024 and res["occ_e"] <= 614.0 and res["occ_r"] <= 410.0,
          "pool occupancy within caps (max_occ=%d)" % res["max_occ"])

    # 7. A key is never copied twice inside one token-layer: streams are
    #    generated top-8 without replacement.
    ok = True
    for tok in range(0, 96, 7):
        chunk = stream[tok * PICKS_PER_TOKEN:(tok + 1) * PICKS_PER_TOKEN]
        for layer in range(LAYERS):
            seg = chunk[layer * ROUTED:(layer + 1) * ROUTED]
            if len(set(seg)) != ROUTED:
                ok = False
    check(ok, "stream: 8 distinct experts per layer per token")

    failed = [n for okk, n in checks if not okk]
    print("invariants: %d/%d passed" % (len(checks) - len(failed), len(checks)))
    return not failed


# --------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------
def fmt_row(stream_name, r):
    return ("%-14s slots=%4d E=%4d R=%4d TTL=%4d hit=%.4f (E %.3f R %.3f) "
            "copy/tok=%6.1f GB/s@50=%.2f rho=%.2f expWarmUs=%.0f "
            "expColdUs=%.0f occE=%.0f occR=%.0f promo=%d steal=%d" %
            (stream_name, r["slots"], r["e_cap"], r["r_cap"], r["ttl"],
             r["hit"], r["e_hit"], r["r_hit"], r["copies_per_token"],
             r["gbs50"], r["rho50"], r["exposed_warm_us"],
             r["exposed_cold_us"], r["occ_e"], r["occ_r"],
             r["promotions"], r["steals"]))


def main():
    quick = "--quick" in sys.argv
    print("router_cache_sim: Qwen4 expert/router cache split+TTL sweep")
    print("copy: warm %.0f us (70 + 1.75MiB/25GB/s), cold %.0f us "
          "(70 + 1.75MiB/5GB/s); overlap budget %.0f us ESTIMATE"
          % (COPY_WARM_US, COPY_COLD_US, OVERLAP_US))
    if not run_invariants():
        print("INVARIANTS FAILED")
        return 1

    profile_path = find_profile()
    if profile_path is not None:
        weights, tokens = read_marginals(profile_path)
        label = "MEASURED-FROM-PROFILE"
        print("profile: %s (marginals over %s trunk tokens, SYNTHETIC order)"
              % (profile_path, tokens))
    else:
        weights = zipf_weights()
        label = "SYNTHETIC (profile not found, Zipf marginals)"
        print("profile: NOT FOUND - profile streams use Zipf marginals [%s]"
              % label)

    zipf_w = zipf_weights()
    streams = [
        ("profile-iid", gen_stream(weights, NTOK, seed=11, burst=False),
         label, weights),
        ("profile-burst", gen_stream(weights, NTOK, seed=12, burst=True),
         label, weights),
        ("zipf-iid", gen_stream(zipf_w, NTOK, seed=13, burst=False),
         "SYNTHETIC", zipf_w),
    ]
    if quick:
        streams = streams[:1]
        slots_sweep, split_sweep, ttl_sweep = [512, 2048], [100, 50, 0], [0, 32, 256]
        ntok_warm = 16
    else:
        slots_sweep, split_sweep, ttl_sweep = SLOTS_SWEEP, SPLIT_SWEEP, TTL_SWEEP
        ntok_warm = WARMUP

    # Static-oracle ceiling from the marginals themselves (MEASURED if real).
    flat = sorted((w for layer in weights for w in layer), reverse=True)
    total_w = sum(flat)
    for n in (512, 1460, 2048, 4096):
        print("static top-%d marginal share: %.4f [%s]" %
              (n, sum(flat[:n]) / total_w, label))

    runs = 0
    results = []
    for name, stream, lab, wts in streams:
        ranked = ranked_keys_of(wts)
        print("\n== stream %s [%s] tokens=%d warmup=%d picks=%d ==" %
              (name, lab, len(stream) // PICKS_PER_TOKEN, ntok_warm,
               len(stream)))
        print("%-14s %4s %4s %4s %4s %7s %6s %6s %8s %9s %6s %9s %9s" %
              ("stream", "slot", "E", "R", "TTL", "hit", "eHit", "rHit",
               "copy/tk", "GB/s@50", "rho", "expWarm", "expCold"))
        for slots in slots_sweep:
            for share in split_sweep:
                ttls = ttl_sweep if share < 100 else [ttl_sweep[0]]
                for ttl in ttls:
                    r = simulate(stream, slots, share, ttl,
                                 warmup_tokens=ntok_warm, ranked_keys=ranked)
                    r["stream"] = name
                    r["label"] = lab
                    runs += 1
                    results.append(r)
                    print("%-14s %4d %4d %4d %4d %.4f %.3f %.3f %8.1f %9.2f "
                          "%6.2f %9.0f %9.0f" %
                          (name, slots, r["e_cap"], r["r_cap"], ttl, r["hit"],
                           r["e_hit"], r["r_hit"], r["copies_per_token"],
                           r["gbs50"], r["rho50"], r["exposed_warm_us"],
                           r["exposed_cold_us"]))
        best = max((r for r in results if r["stream"] == name),
                   key=lambda r: (r["hit"], -r["copies_per_token"]))
        print("BEST %s: slots=%d E=%d R=%d TTL=%d hit=%.4f copy/tok=%.1f "
              "GB/s@50=%.2f [%s]" %
              (name, best["slots"], best["e_cap"], best["r_cap"], best["ttl"],
               best["hit"], best["copies_per_token"], best["gbs50"],
               best["label"]))
        print("  detail " + fmt_row(name, best))

    print("\nTOTAL simulation runs: %d (streams=%d)" % (runs, len(streams)))
    print("router_cache_sim: invariants passed, sweep complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
