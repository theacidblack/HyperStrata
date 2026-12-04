"""tools/qwen4_expert_sim.py - offline replay of Qwen4 routed expert ids through residency policies.

WHY.  The expert cache decides placement: which expert sits in VRAM, which is fetched, which is
served by the CPU.  A policy's hit rate and byte count depend only on the ORDER the model routes
(layer, expert) pairs.  This tool replays that order with no card and no model, so policies are
ranked before the engine changes.

TRACE FORMAT.  JSON Lines, one object per step (one token, or one verify row).  Line 1 is a header:

    {"format": "qwen4-expert-trace", "layers": 41, "experts": 256, "top_k": 8}

Each later line is one step:

    {"layers": [[e, e, ...], ...], "logits": [[[e, s], ...], ...], "t": 0.0}

  layers  required.  One list per MoE layer, in layer order.  Each list holds the routed expert
          ids, highest router weight first.  `top_k` ids a layer (8 for Qwen4).
  logits  optional.  One list per layer of [expert, score] pairs, or a dense list of scores of
          length `experts`.  It must include the ids ranked just BELOW the cutoff, because the
          lookahead policy stages them.  `weights` is accepted as an alias.
  t       optional.  Milliseconds.  Kept for a future cost trace; not used by the counters.

Units: bytes are bytes, transfer is GB/s in decimal (1e9 B/s), CPU work is GFLOP/s, time is ms,
speed is tokens a second at the trace's own step rate.

POLICIES.
  classic    one decayed use count a layer, admit a newcomer only when its score clears 1.25x the
             victim's (the engine's margin), victim is the least-used resident not used now.
  adaptive   the three-track value of include/strata/core/expert_policy.hpp: fast half-life 16,
             medium 128..4096, slow 4096, weights .35/.35/.15, smoothstep warmth, evict multiplier
             0.85..1.30, imminent-reuse guard, Least-Stale protection.  No partner table or saved
             profile, because the trace carries neither.
  lookahead  adaptive, plus it stages the experts the PREVIOUS step's logits ranked just below the
             cutoff (the first `--lookahead` ids not routed).  A staged expert is resident before
             the next step, so it is a hit if the router picks it.
  tail-skip  adaptive, but drops the last N routed ids of each layer (lowest router weight).  A
             dropped expert is never fetched and counts as a quality trade, not a cache miss.
  dispatcher the model-agnostic expert brain: an EWMA heat state per (layer, expert), two-signal
             next-step prediction (router margin and co-activation), a budgeted value-per-byte
             scheduler with a cold-start floor, an optional probation slice, an autotuner with hard
             revert, and a GPU/CPU split model.  It reads an ExpertDescriptor; no geometry is
             implied, so unequal layers, experts and sizes are ordinary.

COST.  One weight pass per step, one fetch per distinct missing (layer, expert) row.  A resident
expert is card work and is not charged here.  A miss costs its row from RAM and, if a CPU rate is
given, its expert MACs on the host CPU.  A missed expert is NOT copied to the card (measured: the
miss path never crosses PCIe, docs/perf/DEAD_ENDS.md:20-23).

NO INVENTED HARDWARE.  Every default cites a file, or says PENDING.  `--cpu-gflops` is PENDING, so
the CPU term stays out until the owner passes a measured value.  No speed claim comes from this
tool; it ranks policies and predicts the engine's hit rate on a real trace.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

TRACE_FORMAT = "qwen4-expert-trace"

# value/source for each cost input.  A default with no measured source is PENDING and stays out.
COST_SOURCES = {
    "expert_row_bytes": (
        1900544.0,
        "DERIVED",
        "RAW/plan/qwen4-2026-12-04/R-E-PLAN.md:433 (IQ4_XS gate/up + Q5_K down = 1,900,544 B)",
    ),
    "transfer_gbps": (
        59.6,
        "MEASURED",
        "docs/perf/DEAD_ENDS.md:20 (0.31 GB in 5.2 ms from RAM, Qwen path, same box)",
    ),
    "macs_per_expert": (
        3150000.0,
        "DERIVED",
        "RAW/plan/qwen4-2026-12-04/PERF-PLAN.md:32 (3.15M MAC per expert miss)",
    ),
    "cpu_gflops": (
        None,
        "PENDING",
        "60-120 GFLOPS AVX2 on 6 cores is an estimate, not a measurement on this rig",
    ),
    "fixed_ms_per_step": (
        0.0,
        "PENDING",
        "card terms (GDN, QSA, indexer, sampler) are outside this tool",
    ),
}

POLICIES = ("classic", "adaptive", "tail-skip", "lookahead", "dispatcher")


@dataclass
class Step:
    """One token or verify row.  ids[l] is the routing order, highest weight first."""

    ids: tuple
    logits: tuple | None = None
    t: float | None = None


@dataclass
class Trace:
    n_layers: int
    n_experts: int
    top_k: int
    steps: list = field(default_factory=list)
    path: str = ""


def _norm_logits(raw, n_layers):
    """None, or a tuple per layer of (id, score) sorted by score desc then id asc."""
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != n_layers:
        raise ValueError("logits must hold one entry per layer")
    out = []
    for layer in raw:
        if not layer:
            out.append(())
            continue
        if isinstance(layer[0], (int, float)):
            pairs = [(i, float(v)) for i, v in enumerate(layer) if v is not None]
        else:
            pairs = [(int(p[0]), float(p[1])) for p in layer]
        pairs.sort(key=lambda p: (-p[1], p[0]))
        out.append(tuple(pairs))
    return tuple(out)


def read_trace(path, n_layers=None, n_experts=None):
    """Read the JSON Lines trace described in the module docstring."""
    header = {}
    steps = []
    p = Path(path)
    with p.open("r", encoding="ascii") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError("%s:%d: bad JSON: %s" % (p, lineno, e)) from e
            if rec.get("format") == TRACE_FORMAT:
                header = rec
                continue
            rows = rec.get("layers")
            if not isinstance(rows, list):
                raise ValueError("%s:%d: missing layers" % (p, lineno))
            ids = []
            for row in rows:
                if not isinstance(row, list):
                    raise ValueError("%s:%d: a layer row is not a list" % (p, lineno))
                ids.append(tuple(int(e) for e in row))
            logits = _norm_logits(rec.get("logits", rec.get("weights")), len(ids))
            tv = rec.get("t")
            steps.append(Step(tuple(ids), logits, None if tv is None else float(tv)))
    if not steps:
        raise ValueError("%s: trace has no steps" % p)
    nl = int(header.get("layers") or n_layers or len(steps[0].ids))
    ne = int(header.get("experts") or n_experts or 0)
    if ne <= 0:
        ne = 1 + max((e for s in steps for row in s.ids for e in row), default=0)
    tk = int(header.get("top_k") or max((len(row) for s in steps for row in s.ids), default=0))
    for s in steps:
        if len(s.ids) != nl:
            raise ValueError("trace step has %d layers, expected %d" % (len(s.ids), nl))
        for row in s.ids:
            if len(row) > ne:
                raise ValueError("trace routes more experts than `experts`")
            for e in row:
                if e < 0 or e >= ne:
                    raise ValueError("expert id %d outside 0..%d" % (e, ne - 1))
    return Trace(nl, ne, tk, steps, str(p))


def write_trace(path, trace):
    """Write a Trace as JSON Lines with the header line."""
    p = Path(path)
    with p.open("w", encoding="ascii", newline="\r\n") as f:
        f.write(json.dumps({"format": TRACE_FORMAT, "layers": trace.n_layers,
                            "experts": trace.n_experts, "top_k": trace.top_k}) + "\n")
        for s in trace.steps:
            rec = {"layers": [list(r) for r in s.ids]}
            if s.logits is not None:
                rec["logits"] = [[[int(e), float(sc)] for e, sc in layer] for layer in s.logits]
            if s.t is not None:
                rec["t"] = s.t
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return p


# --------------------------------------------------------------------------------------------------
# cost model

@dataclass
class CostModel:
    expert_row_bytes: float = COST_SOURCES["expert_row_bytes"][0]
    transfer_gbps: float = COST_SOURCES["transfer_gbps"][0]
    macs_per_expert: float = COST_SOURCES["macs_per_expert"][0]
    cpu_gflops: float | None = COST_SOURCES["cpu_gflops"][0]
    fixed_ms_per_step: float = COST_SOURCES["fixed_ms_per_step"][0]
    bytes_by_layer: tuple | None = None
    macs_by_layer: tuple | None = None

    def layer_bytes(self, l):
        """Expert bytes of one layer.  A descriptor-driven run overrides the uniform default."""
        if self.bytes_by_layer is not None:
            return float(self.bytes_by_layer[l])
        return float(self.expert_row_bytes)

    def layer_macs(self, l):
        if self.macs_by_layer is not None:
            return float(self.macs_by_layer[l])
        return float(self.macs_per_expert)

    def costs(self, distinct_misses):
        """Bytes, transfer ms, CPU ms (None when PENDING), and total ms for one step."""
        return self.costs_bytes(distinct_misses * self.expert_row_bytes,
                                distinct_misses * self.macs_per_expert)

    def costs_bytes(self, nbytes, macs=None):
        """The same, from a byte total and an optional MAC total (per-layer traces)."""
        nbytes = float(nbytes)
        if macs is None:
            macs = nbytes / max(self.expert_row_bytes, 1e-9) * self.macs_per_expert
        transfer = nbytes / (self.transfer_gbps * 1e6) if self.transfer_gbps > 0 else 0.0
        cpu = None
        if self.cpu_gflops:
            cpu = float(macs) * 2.0 / (self.cpu_gflops * 1e9) * 1e3
        total = transfer + (cpu or 0.0) + self.fixed_ms_per_step
        return nbytes, transfer, cpu, total

    def labels(self):
        return {
            "expert_row_bytes": {"value": self.expert_row_bytes,
                                 "source": COST_SOURCES["expert_row_bytes"][1],
                                 "detail": COST_SOURCES["expert_row_bytes"][2]},
            "transfer_gbps": {"value": self.transfer_gbps,
                              "source": COST_SOURCES["transfer_gbps"][1],
                              "detail": COST_SOURCES["transfer_gbps"][2]},
            "macs_per_expert": {"value": self.macs_per_expert,
                                "source": COST_SOURCES["macs_per_expert"][1],
                                "detail": COST_SOURCES["macs_per_expert"][2]},
            "cpu_gflops": {"value": self.cpu_gflops,
                           "source": COST_SOURCES["cpu_gflops"][1] if self.cpu_gflops is None else "GIVEN",
                           "detail": COST_SOURCES["cpu_gflops"][2]},
            "fixed_ms_per_step": {"value": self.fixed_ms_per_step,
                                  "source": COST_SOURCES["fixed_ms_per_step"][1],
                                  "detail": COST_SOURCES["fixed_ms_per_step"][2]},
        }


# --------------------------------------------------------------------------------------------------
# policies

class ClassicPolicy:
    """Decayed use count a layer, admit only past the margin, protect the pass that just ran."""

    name = "classic"

    def __init__(self, n_layers, n_experts, slots_per_layer, margin=1.25, decay=0.7, swaps=8):
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.slots = min(max(0, slots_per_layer), n_experts)
        self.margin = margin
        self.decay = decay
        self.swap_limit = swaps
        self.resident = [bytearray(n_experts) for _ in range(n_layers)]
        self.usage = [[0.0] * n_experts for _ in range(n_layers)]
        self.protected = [set() for _ in range(n_layers)]
        self.clock = 0
        self.swaps = 0

    def begin(self):
        for s in self.protected:
            s.clear()

    def prepare(self, step):
        pass

    def finish(self, step):
        pass

    def observe(self, step, served):
        self.clock += 1
        for l, row in enumerate(served):
            u = self.usage[l]
            for e in row:
                u[e] += 1.0
            self.protected[l] = set(row)
        self._maintain()
        for u in self.usage:
            for e in range(self.n_experts):
                u[e] *= self.decay

    def _maintain(self):
        moves = []
        for l in range(self.n_layers):
            u = self.usage[l]
            res = self.resident[l]
            residents = [e for e in range(self.n_experts) if res[e]]
            free = self.slots - len(residents)
            cand = [e for e in range(self.n_experts) if not res[e] and u[e] > 0.0]
            cand.sort(key=lambda e: (-u[e], e))
            if free > 0:
                for e in cand[:free]:
                    moves.append((u[e], l, e, -1))
                continue
            if not residents or not cand:
                continue
            victims = [e for e in residents if e not in self.protected[l]]
            victims.sort(key=lambda e: (u[e], e))
            vi = 0
            for e in cand:
                if vi >= len(victims):
                    break
                out = victims[vi]
                if u[e] >= self.margin * u[out]:
                    moves.append((u[e] - u[out], l, e, out))
                    vi += 1
                else:
                    break
        moves.sort(key=lambda m: (-m[0], m[1], m[2]))
        fills = [m for m in moves if m[3] < 0]
        repl = [m for m in moves if m[3] >= 0]
        for _gain, l, i, _o in fills:
            self.resident[l][i] = 1
            self.swaps += 1
        for _gain, l, i, o in repl[:self.swap_limit]:
            self.resident[l][i] = 1
            self.resident[l][o] = 0
            self.swaps += 1

    def stats(self):
        return {"swaps": self.swaps}


class AdaptivePolicy(ClassicPolicy):
    """The engine's three-track value.  Simplified: no partner table and no saved profile."""

    name = "adaptive"
    FAST_HALF = 16.0
    SLOW_HALF = 4096.0
    HALF_MIN = 128.0
    HALF_MAX = 4096.0
    GAP_ALPHA = 0.20
    IMMINENT = 0.5
    STAGE_GRACE = 0.70
    STAGE_WINDOW = 256.0
    GUESS_HALF = 32.0
    GUESS_SHARE = 0.5
    WARM_AT = 0.20
    HOT_AT = 0.66
    COLD_GRACE = 0.85
    HOT_GUARD = 1.30

    def __init__(self, n_layers, n_experts, slots_per_layer, margin=1.25, swaps=8,
                 half_life=512.0, damper=0.0):
        super().__init__(n_layers, n_experts, slots_per_layer, margin=margin, decay=0.7, swaps=swaps)
        self.half = float(half_life)
        self.damper = float(damper)
        self.fast = [[0.0] * n_experts for _ in range(n_layers)]
        self.mid = [[0.0] * n_experts for _ in range(n_layers)]
        self.slow = [[0.0] * n_experts for _ in range(n_layers)]
        self.gap = [[0.0] * n_experts for _ in range(n_layers)]
        self.last = [[-1] * n_experts for _ in range(n_layers)]
        self.staged = [dict() for _ in range(n_layers)]
        self.predict = [dict() for _ in range(n_layers)]
        self.evicted = [dict() for _ in range(n_layers)]
        self.df = 0.5 ** (1.0 / self.FAST_HALF)
        self.ds = 0.5 ** (1.0 / self.SLOW_HALF)

    # -- decay and rhythm ---------------------------------------------------------------------------
    def _decay(self):
        dm = 0.5 ** (1.0 / max(1.0, self.half))
        for l in range(self.n_layers):
            f, m, s = self.fast[l], self.mid[l], self.slow[l]
            for e in range(self.n_experts):
                f[e] *= self.df
                m[e] *= dm
                s[e] *= self.ds

    def _adapt_half(self):
        gaps = [g for layer in self.gap for g in layer if g > 0.0]
        if not gaps:
            return
        target = min(self.HALF_MAX, max(self.HALF_MIN, 4.0 * statistics.median(gaps)))
        step = 0.25 * self.half
        self.half = min(self.HALF_MAX, max(self.HALF_MIN,
                                           self.half + min(step, max(-step, target - self.half))))

    # -- value ---------------------------------------------------------------------------------------
    def _layer_totals(self, l):
        tf = sum(self.fast[l])
        tm = sum(self.mid[l])
        ts = sum(self.slow[l])
        return tf, tm, ts

    def _value(self, l, e, totals):
        tf, tm, ts = totals
        hf = self.fast[l][e] / tf if tf > 0.0 else 0.0
        hm = self.mid[l][e] / tm if tm > 0.0 else 0.0
        hs = self.slow[l][e] / ts if ts > 0.0 else 0.0
        at = self.predict[l].get(e)
        pred = 0.0 if at is None else self.GUESS_SHARE * (0.5 ** ((self.clock - at) / self.GUESS_HALF))
        return min(1.0, 0.35 * hf + 0.35 * hm + 0.15 * hs + 0.10 * pred)

    def _warmth(self, value, best):
        if best <= 0.0:
            return 0.0
        r = value / best
        if r <= self.WARM_AT:
            return 0.0
        if r >= self.HOT_AT:
            return 1.0
        t = (r - self.WARM_AT) / (self.HOT_AT - self.WARM_AT)
        return t * t * (3.0 - 2.0 * t)

    def _evict_mult(self, l, e, value, best):
        base = self.COLD_GRACE + (self.HOT_GUARD - self.COLD_GRACE) * self._warmth(value, best)
        return min(base, self.STAGE_GRACE) if e in self.staged[l] else base

    def _imminent(self, l, e):
        g = self.gap[l][e]
        if g <= 0.0 or self.last[l][e] < 0:
            return False
        due = g - (self.clock - self.last[l][e])
        return 0.0 <= due <= self.IMMINENT * g

    # -- step ----------------------------------------------------------------------------------------
    def observe(self, step, served):
        self.clock += 1
        for l, row in enumerate(served):
            st = self.staged[l]
            for e in row:
                if e in st:
                    del st[e]
            self.protected[l] = set(row)

        self._decay()
        for l, row in enumerate(served):
            f, m, s = self.fast[l], self.mid[l], self.slow[l]
            gap, last = self.gap[l], self.last[l]
            for e in row:
                f[e] += 1.0
                m[e] += 1.0
                s[e] += 1.0
                if last[e] >= 0:
                    d = float(self.clock - last[e])
                    gap[e] = d if gap[e] <= 0.0 else (1.0 - self.GAP_ALPHA) * gap[e] + self.GAP_ALPHA * d
                last[e] = self.clock
                age = self.evicted[l].pop(e, None)
                if age is not None and self.clock - age <= 8:
                    self.damper = min(0.50, self.damper + 0.05)
        self.damper = max(0.0, self.damper * 0.995)
        if self.clock % 64 == 0:
            self._adapt_half()
        self._maintain(served)
        for l in range(self.n_layers):
            st = self.staged[l]
            for e, at in list(st.items()):
                if self.clock - at > self.STAGE_WINDOW:
                    del st[e]
                    if self.resident[l][e]:
                        self.resident[l][e] = 0
                        self.evicted[l][e] = self.clock

    def _maintain(self, served):
        moves = []
        for l in range(self.n_layers):
            res = self.resident[l]
            totals = self._layer_totals(l)
            values = [self._value(l, e, totals) for e in range(self.n_experts)]
            best = max(values) if values else 0.0
            residents = [e for e in range(self.n_experts) if res[e]]
            free = self.slots - len(residents)
            cand = [e for e in range(self.n_experts) if not res[e] and values[e] > 0.0]
            cand.sort(key=lambda e: (-values[e], e))
            if free > 0:
                for e in cand[:free]:
                    moves.append((values[e], l, e, -1))
                continue
            if not residents or not cand:
                continue
            protect = self.protected[l]
            victims = [e for e in residents if e not in protect and not self._imminent(l, e)]
            victims.sort(key=lambda e: (values[e] * self._evict_mult(l, e, values[e], best), e))
            vi = 0
            for e in cand:
                if vi >= len(victims):
                    break
                out = victims[vi]
                mult = self._evict_mult(l, out, values[out], best)
                need = self.margin * mult * (1.0 + self.damper) * values[out]
                if values[e] >= need:
                    moves.append((values[e] - need, l, e, out))
                    vi += 1
                else:
                    break
        moves.sort(key=lambda m: (-m[0], m[1], m[2]))
        fills = [m for m in moves if m[3] < 0]
        repl = [m for m in moves if m[3] >= 0]
        for _gain, l, i, _o in fills:
            self.resident[l][i] = 1
            self.swaps += 1
        for _gain, l, i, o in repl[:self.swap_limit]:
            self.resident[l][i] = 1
            self.resident[l][o] = 0
            self.staged[l].pop(o, None)
            self.evicted[l][o] = self.clock
            self.swaps += 1

    def stats(self):
        return {"swaps": self.swaps, "half_life": self.half, "damper": self.damper,
                "staged": sum(len(s) for s in self.staged)}


class LookaheadPolicy(AdaptivePolicy):
    """Adaptive plus stage the previous step's just-below-cutoff experts."""

    name = "lookahead"

    def __init__(self, *args, lookahead=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.lookahead = max(0, int(lookahead))
        self.prev_ids = None
        self.prev_logits = None
        self.staged_total = 0

    def finish(self, step):
        self.prev_ids = step.ids
        self.prev_logits = step.logits

    def prepare(self, step):
        if self.prev_logits is None or self.prev_ids is None:
            return
        for l, pairs in enumerate(self.prev_logits):
            if not pairs:
                continue
            used = set(self.prev_ids[l])
            totals = self._layer_totals(l)
            res = self.resident[l]
            admits = 0
            for e, _score in pairs:
                if admits >= self.lookahead:
                    break
                if e in used or res[e]:
                    continue
                residents = [x for x in range(self.n_experts) if res[x]]
                if len(residents) < self.slots:
                    res[e] = 1
                else:
                    if not residents:
                        continue
                    values = {x: self._value(l, x, totals) for x in residents}
                    victims = [x for x in residents if x not in self.protected[l]
                               and not self._imminent(l, x) and x not in self.staged[l]]
                    if not victims:
                        continue
                    out = min(victims, key=lambda x: (values[x], x))
                    best = max(values.values()) if values else 0.0
                    mult = self._evict_mult(l, out, values[out], best)
                    vin = self._value(l, e, totals)
                    if vin < self.margin * mult * values[out]:
                        continue
                    res[out] = 0
                    self.evicted[l][out] = self.clock
                    res[e] = 1
                self.staged[l][e] = self.clock
                self.predict[l][e] = self.clock
                self.staged_total += 1
                admits += 1

    def stats(self):
        s = super().stats()
        s["staged_total"] = self.staged_total
        return s


# --------------------------------------------------------------------------------------------------
# dispatcher: a model-agnostic expert brain
#
# Every dimension is data.  The arch unit builds an ExpertDescriptor (layer labels, experts a layer,
# top-k a layer, bytes an expert a layer, fetch rate, byte budget); nothing here names a layer count,
# an expert count, a top-k or a model.  Layers without routed experts (attention, GDN) are simply
# absent from the descriptor.  A layer of 900 experts beside a layer of 3 is an ordinary descriptor.

@dataclass
class ExpertDescriptor:
    """The arch unit's answer to every dimension the dispatcher needs. No implied constants."""

    layer_ids: tuple
    experts: tuple
    top_k: tuple
    expert_bytes: tuple
    fetch_gbps: float
    budget_bytes: float
    cpu_gflops: float | None = None
    macs_per_expert: tuple | None = None
    fixed_ms: float = 0.0

    def __post_init__(self):
        n = len(self.layer_ids)
        if n == 0:
            raise ValueError("descriptor needs at least one expert layer")
        for name in ("experts", "top_k", "expert_bytes"):
            if len(getattr(self, name)) != n:
                raise ValueError("%s must hold one value per layer" % name)
        if self.macs_per_expert is not None and len(self.macs_per_expert) != n:
            raise ValueError("macs_per_expert must hold one value per layer")
        for l in range(n):
            if int(self.experts[l]) <= 0:
                raise ValueError("layer %d has no experts" % l)
            if not 0 < int(self.top_k[l]) <= int(self.experts[l]):
                raise ValueError("layer %d top_k outside 1..experts" % l)
            if float(self.expert_bytes[l]) <= 0.0:
                raise ValueError("layer %d expert bytes must be positive" % l)
        if not self.fetch_gbps > 0.0:
            raise ValueError("fetch_gbps must be positive")
        if self.budget_bytes < 0.0:
            raise ValueError("budget_bytes must be non-negative")

    @property
    def n_layers(self):
        return len(self.layer_ids)

    def bytes_of(self, l):
        return float(self.expert_bytes[l])

    def fetch_ms(self, l):
        """Milliseconds to move one expert of layer l at the descriptor's measured rate."""
        return self.bytes_of(l) / (self.fetch_gbps * 1e6)


def descriptor_from_trace(trace, budget_bytes=None, expert_row_bytes=None, fetch_gbps=None,
                          cpu_gflops=None, macs_per_expert=None):
    """Build a uniform descriptor from a trace.  Only the CLI and tests need this helper."""
    n = trace.n_layers
    experts = [1] * n
    top_k = [1] * n
    for s in trace.steps:
        for l, row in enumerate(s.ids):
            if row:
                experts[l] = max(experts[l], max(row) + 1)
                top_k[l] = max(top_k[l], len(row))
    if trace.n_experts > 0:
        experts = [max(e, trace.n_experts) for e in experts]
    row_bytes = COST_SOURCES["expert_row_bytes"][0] if expert_row_bytes is None else expert_row_bytes
    gbps = COST_SOURCES["transfer_gbps"][0] if fetch_gbps is None else fetch_gbps
    nbytes = float(row_bytes) * n
    budget = nbytes * max(experts) if budget_bytes is None else budget_bytes
    macs = None if macs_per_expert is None else tuple(float(macs_per_expert) for _ in range(n))
    return ExpertDescriptor(
        layer_ids=tuple("moe.%d" % l for l in range(n)),
        experts=tuple(int(e) for e in experts),
        top_k=tuple(int(k) for k in top_k),
        expert_bytes=tuple(float(row_bytes) for _ in range(n)),
        fetch_gbps=float(gbps),
        budget_bytes=float(budget),
        cpu_gflops=cpu_gflops,
        macs_per_expert=macs,
    )


# Three prefill envelopes.  These are policy profiles, not hardware: the controller may move any of
# them, and the safe column is the fallback.  budget_share scales the descriptor's byte budget;
# prefetch_depth caps predicted admissions a layer; tokens_per_pass is the rows one weight pass serves.
ENVELOPES = {
    "low": {"budget_share": 0.40, "prefetch_depth": 1, "tokens_per_pass": 1,
            "floor_share": 0.20, "pred_window": 16},
    "average": {"budget_share": 0.70, "prefetch_depth": 2, "tokens_per_pass": 4,
                "floor_share": 0.12, "pred_window": 32},
    "max": {"budget_share": 1.00, "prefetch_depth": 4, "tokens_per_pass": 8,
            "floor_share": 0.08, "pred_window": 64},
}


class DispatcherPolicy:
    """The expert brain: state, two-signal predictor, budgeted scheduler, decay and guards.

    State per (layer, expert), all updated in observe():
      rate      EWMA activation with an explicit half-life H: rate <- d*rate + (1-d)*used, d=2^(-1/H).
                It is a per-token activation probability, so it is comparable across layers.
      count     lifetime activations, used only for confidence and the cold-start floor.
      last      clock of the last activation.
      gap       EWMA of the reuse distance in tokens (0 = never seen twice).
      confidence count/(count+1), 0..1.
    bytes and fetch cost come from the descriptor, per layer, so they are scale-free.
    """

    name = "dispatcher"

    def __init__(self, descriptor, half_life=512.0, margin=1.25, swaps=8,
                 co_slots=4, co_half=256.0, co_support=4.0, floor_share=0.10,
                 pred_floor=0.50, pred_window=32, gap_alpha=0.20,
                 thrash_gain=0.05, thrash_max=0.50, stage_share=0.0, envelope="max"):
        self.desc = descriptor
        self.n = [int(e) for e in descriptor.experts]
        nl = descriptor.n_layers
        self.half = float(max(1.0, half_life))
        self.d = 0.5 ** (1.0 / self.half)
        self.margin = float(margin)
        self.swap_limit = max(0, int(swaps))
        self.co_slots = max(1, int(co_slots))
        self.co_half = float(max(1.0, co_half))
        self.co_support = float(max(0.1, co_support))
        self.floor_share = min(1.0, max(0.0, float(floor_share)))
        self.pred_floor = float(pred_floor)
        self.pred_window = max(1, int(pred_window))
        self.gap_alpha = float(gap_alpha)
        self.thrash_gain = float(thrash_gain)
        self.thrash_max = float(thrash_max)
        self.stage_share = min(0.90, max(0.0, float(stage_share)))
        self.envelope = envelope if envelope in ENVELOPES else "max"
        plan = ENVELOPES[self.envelope]
        self.budget_share = float(plan["budget_share"])
        self.prefetch_depth = int(plan["prefetch_depth"])
        self.tokens_per_pass = int(plan["tokens_per_pass"])
        self.floor_share = float(plan["floor_share"])
        self.pred_window = int(plan["pred_window"])

        self.rate = [[0.0] * n for n in self.n]
        self.count = [[0.0] * n for n in self.n]
        self.last = [[-1] * n for n in self.n]
        self.gap = [[0.0] * n for n in self.n]
        self.resident = [bytearray(n) for n in self.n]
        self.protected = [set() for _ in range(nl)]
        self.evicted = [[-1] * n for n in self.n]
        self.co = [dict() for _ in range(nl)]
        self.co_row = [dict() for _ in range(nl)]
        self.co_cap = [max(1, self.co_slots * n) for n in self.n]
        self.co_age = 0.0

        self.clock = 0
        self.swaps = 0
        self.thrash = 0.0
        self.damper = 0.0
        self.prev_ids = None
        self.prev_logits = None
        self.pred = [dict() for _ in range(nl)]
        self.pred_sets = [set() for _ in range(nl)]
        self.pred_hits = 0
        self.pred_total = 0
        self.actual_total = 0
        self.win_hits = 0
        self.win_total = 0
        self.pred_gated = False
        self.gate_flips = 0
        self.pred_admits = 0

    # -- state ---------------------------------------------------------------------------------------
    def confidence(self, l, e):
        c = self.count[l][e]
        return c / (c + 1.0)

    def _saved_ms(self, l):
        """Measured host ms one resident expert saves per use.  Fetch is the floor."""
        fetch = self.desc.fetch_ms(l)
        if self.desc.cpu_gflops and self.desc.macs_per_expert is not None:
            macs = float(self.desc.macs_per_expert[l])
            cpu = macs * 2.0 / (self.desc.cpu_gflops * 1e9) * 1e3
            return max(fetch, cpu)
        return fetch

    def _density(self, l, e):
        pred = self.pred[l].get(e, 0.0) if not self.pred_gated else 0.0
        prob = max(self.rate[l][e], pred)
        if prob <= 0.0:
            return 0.0
        return prob * self._saved_ms(l) / self.desc.bytes_of(l)

    def _prior(self, l, e):
        return self.confidence(l, e)

    def _imminent(self, l, e):
        if self.last[l][e] < 0 or not self.gap[l][e] > 0.0:
            return False
        due = self.gap[l][e] - float(self.clock - self.last[l][e])
        return 0.0 <= due <= 0.5 * self.gap[l][e]

    # -- heat ----------------------------------------------------------------------------------------
    def heat(self, l, e):
        """Decayed activation normalised inside the layer: 0..1, the layer's hottest expert is 1."""
        r = self.rate[l]
        best = max(r) if r else 0.0
        return r[e] / best if best > 0.0 else 0.0

    def heat_map(self):
        """A JSON-able export for a user or a run: per layer, every expert with heat or residency."""
        out = {}
        for l in range(self.desc.n_layers):
            rows = []
            for e in range(self.n[l]):
                h = self.heat(l, e)
                if h > 0.0 or self.resident[l][e]:
                    rows.append({
                        "expert": e,
                        "heat": round(h, 6),
                        "resident": bool(self.resident[l][e]),
                        "predicted": round(self.pred[l].get(e, 0.0), 6),
                        "confidence": round(self.confidence(l, e), 6),
                        "bytes": self.desc.bytes_of(l),
                    })
            rows.sort(key=lambda r: (-r["heat"], -r["predicted"], r["expert"]))
            out[str(self.desc.layer_ids[l])] = rows
        return out

    # -- expert MTP: next expert set, several steps ahead --------------------------------------------
    def expert_mtp(self, l, depth=1):
        """Ranked prefetch list [(expert, confidence, bytes)] for `depth` steps ahead.

        One step is the margin and co-activation union.  Beyond one, the current active set is walked
        through the co-activation table again and the result fades by 2^(-(depth-1)/H); a chain that
        long is a guess and its confidence says so.
        """
        depth = max(1, int(depth))
        if l >= self.desc.n_layers:
            return []
        prev = set(self.prev_ids[l]) if self.prev_ids and l < len(self.prev_ids) else set()
        probs = {}
        for e, p in self._margin_probs(l).items():
            probs[e] = max(probs.get(e, 0.0), p)
        for e, p in self._coact_probs(l, prev).items():
            probs[e] = max(probs.get(e, 0.0), p)
        for e in range(self.n[l]):
            h = self.heat(l, e) * self.d
            if h > 0.0:
                probs[e] = max(probs.get(e, 0.0), h)
        for step in range(2, depth + 1):
            src = set(sorted(probs, key=lambda e: (-probs[e], e))[:self.desc.top_k[l]])
            nxt = self._coact_probs(l, src)
            fade = 0.5 ** ((step - 1) / self.half)
            for e, p in nxt.items():
                probs[e] = max(probs.get(e, 0.0), p * fade)
        ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
        return [(e, p, self.desc.bytes_of(l)) for e, p in ranked if p > 0.0]

    # -- knobs the controller may move, one at a time -------------------------------------------------
    KNOBS = ("budget_share", "floor_share", "prefetch_depth", "tokens_per_pass",
             "half_life", "margin", "pred_floor", "gap_alpha", "stage_share")

    def get_knob(self, name):
        if name == "half_life":
            return self.half
        return getattr(self, name)

    def set_knob(self, name, value):
        if name not in self.KNOBS:
            raise ValueError("unknown knob %r" % (name,))
        if name == "budget_share":
            self.budget_share = min(1.0, max(0.05, float(value)))
        elif name == "floor_share":
            self.floor_share = min(1.0, max(0.0, float(value)))
        elif name == "prefetch_depth":
            self.prefetch_depth = max(0, int(value))
        elif name == "tokens_per_pass":
            self.tokens_per_pass = max(1, int(value))
        elif name == "half_life":
            self.half = max(1.0, float(value))
            self.d = 0.5 ** (1.0 / self.half)
        elif name == "margin":
            self.margin = max(1.0, float(value))
        elif name == "pred_floor":
            self.pred_floor = min(1.0, max(0.0, float(value)))
        elif name == "gap_alpha":
            self.gap_alpha = min(1.0, max(0.0, float(value)))
        elif name == "stage_share":
            self.stage_share = min(0.90, max(0.0, float(value)))
        return self.get_knob(name)

    def budget(self):
        return float(self.desc.budget_bytes) * self.budget_share

    # -- predictor -----------------------------------------------------------------------------------
    def _margin_probs(self, l):
        """Signal 1: the previous step's ranks just below the cutoff, as a softmax over their margins."""
        if self.prev_logits is None or l >= len(self.prev_logits):
            return {}
        pairs = self.prev_logits[l]
        if not pairs:
            return {}
        if len(pairs) == 1:
            return {int(pairs[0][0]): 0.5}
        scores = [float(s) for _e, s in pairs]
        hi, lo = max(scores), min(scores)
        t = max(hi - lo, 1e-9)
        z = 1.0 + sum(math.exp((s - hi) / t) for s in scores)
        out = {}
        for (e, s) in pairs:
            p = math.exp((float(s) - hi) / t) / z
            if p > 0.0:
                out[int(e)] = p
        return out

    def _coact_probs(self, l, prev):
        """Signal 2: P(e | previous active set), smoothed by the pair's own observed support."""
        out = {}
        tab = self.co[l]
        if not tab or not prev:
            return out
        row = self.co_row[l]
        for e in range(self.n[l]):
            num = 0.0
            den = 0.0
            for a in prev:
                c = tab.get((a, e), 0.0)
                if c > 0.0:
                    num += c
                    den += row.get(a, 0.0)
            if den > 0.0:
                p = num / (den + self.co_support)
                if p > 0.0:
                    out[e] = min(1.0, p)
        return out

    def _predict(self):
        nl = self.desc.n_layers
        self.pred = [dict() for _ in range(nl)]
        self.pred_sets = [set() for _ in range(nl)]
        if self.prev_ids is None:
            return
        for l in range(nl):
            prev = set(self.prev_ids[l]) if l < len(self.prev_ids) else set()
            merged = {}
            for e, p in self._margin_probs(l).items():
                if p > merged.get(e, 0.0):
                    merged[e] = p
            for e, p in self._coact_probs(l, prev).items():
                if p > merged.get(e, 0.0):
                    merged[e] = p
            if self.prefetch_depth <= 0:
                merged = {}
            else:
                ranked = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))
                merged = dict(ranked[:self.prefetch_depth])
            self.pred[l] = merged
            self.pred_sets[l] = set(merged)

    # -- scheduler -----------------------------------------------------------------------------------
    def _layer_caps(self):
        """The budget split across layers by their weight mass: agnostic to count, size and top-k."""
        total = sum(self.n[l] * self.desc.bytes_of(l) for l in range(self.desc.n_layers))
        budget = self.budget()
        if total <= 0.0:
            return [0.0] * self.desc.n_layers
        return [budget * (self.n[l] * self.desc.bytes_of(l)) / total
                for l in range(self.desc.n_layers)]

    def _schedule(self):
        """Pick each layer's resident set: expected value under its byte cap, floor, guards."""
        nl = self.desc.n_layers
        caps = self._layer_caps()
        left = self.swap_limit

        for l in range(nl):
            b = self.desc.bytes_of(l)
            stage_cap = caps[l]
            cap = stage_cap * (1.0 - self.stage_share)
            layer_keep = set()
            spent = 0.0

            # 1. Least-stale: a resident the last pass used, or one its own rhythm says is due.
            for e in range(self.n[l]):
                if self.resident[l][e] and (e in self.protected[l] or self._imminent(l, e)):
                    layer_keep.add(e)
                    spent += b

            # 2. Floor: a share of this layer's cap, filled by lifetime confidence, so a cold start
            #    cannot collapse and a layer with no history still gets one slot if it can.
            floor_b = self.floor_share * cap
            floor_spent = 0.0
            order = sorted(range(self.n[l]), key=lambda e: (-self._prior(l, e), e))
            for e in order:
                if floor_spent >= floor_b:
                    break
                if floor_spent + b <= floor_b and e not in layer_keep:
                    layer_keep.add(e)
                    floor_spent += b
                    spent += b
            if not layer_keep and order and b <= cap:
                layer_keep.add(order[0])
                spent += b

            # 3. Fill the rest of this layer by expected value per byte.  Deterministic tie-break.
            cand = []
            for e in range(self.n[l]):
                if e not in layer_keep:
                    d = self._density(l, e)
                    if d > 0.0:
                        cand.append((d, e))
            cand.sort(key=lambda x: (-x[0], x[1]))
            for d, e in cand:
                if spent + b <= cap:
                    layer_keep.add(e)
                    spent += b

            # 3b. Staging: the layer's remaining cap holds predicted experts on probation.  They are
            #     in the same descriptor budget, so a wrong prediction costs a slot, never a stall.
            if self.prefetch_depth > 0 and self.stage_share > 0.0 and not self.pred_gated:
                preds = sorted(((self.pred[l].get(e, 0.0), e) for e in range(self.n[l])
                                if e not in layer_keep and self.pred[l].get(e, 0.0) > 0.0),
                               key=lambda x: (-x[0], x[1]))[:self.prefetch_depth]
                for _p, e in preds:
                    if spent + b <= stage_cap:
                        layer_keep.add(e)
                        spent += b

            # 4. Changes inside the layer: at most the swap budget, newcomer past the margin.
            evict = sorted((self._density(l, e), e) for e in range(self.n[l])
                           if self.resident[l][e] and e not in layer_keep)
            admit = sorted(((self._density(l, e), e) for e in layer_keep if not self.resident[l][e]),
                           key=lambda x: (-x[0], x[1]))
            for (out_d, out_e), (in_d, in_e) in zip(evict, admit):
                if left <= 0:
                    break
                if in_d < self.margin * (1.0 + self.damper) * out_d:
                    break
                self.resident[l][out_e] = 0
                self.evicted[l][out_e] = self.clock
                if not self.pred_gated and self.pred[l].get(in_e, 0.0) > 0.0:
                    self.pred_admits += 1
                self.resident[l][in_e] = 1
                if self.evicted[l][in_e] >= 0:
                    g = self.gap[l][in_e] if self.gap[l][in_e] > 0.0 else self.half
                    if float(self.clock - self.evicted[l][in_e]) < g:
                        self.thrash += 1.0
                    self.evicted[l][in_e] = -1
                self.swaps += 1
                left -= 1

            # 5. Free slots: admit the rest of the target while the layer's real occupancy fits.
            cur = sum(b for e in range(self.n[l]) if self.resident[l][e])
            for e in sorted(layer_keep):
                if not self.resident[l][e] and cur + b <= stage_cap + 1e-9:
                    self.resident[l][e] = 1
                    cur += b
                    if not self.pred_gated and self.pred[l].get(e, 0.0) > 0.0:
                        self.pred_admits += 1

        self.damper = min(self.thrash_max, self.thrash * self.thrash_gain)

    # -- step ----------------------------------------------------------------------------------------
    def begin(self):
        # Deliberately does not clear `protected`: the last pass's experts are the best guess for this
        # one, and the Least-Stale rule needs them inside prepare().
        pass

    def prepare(self, step):
        self._predict()
        self._schedule()

    def observe(self, step, served):
        nl = self.desc.n_layers
        d = self.d

        # Prediction accuracy for the set this step was given.
        for l, row in enumerate(served):
            if l >= nl:
                continue
            actual = set(row)
            ps = self.pred_sets[l]
            inter = len(ps & actual)
            self.pred_hits += inter
            self.pred_total += len(ps)
            self.actual_total += len(actual)
            self.win_hits += inter
            self.win_total += len(ps)

        # Decay in place, then add this step's uses.  One multiply per expert, no exp per expert.
        for l in range(nl):
            r = self.rate[l]
            for e in range(self.n[l]):
                r[e] *= d
        for l, row in enumerate(served):
            if l >= nl:
                continue
            for e in set(row):
                if e < 0 or e >= self.n[l]:
                    continue
                self.rate[l][e] += 1.0 - d
                self.count[l][e] += 1.0
                if self.last[l][e] >= 0:
                    gap = float(self.clock - self.last[l][e])
                    g = self.gap[l][e]
                    self.gap[l][e] = g * (1.0 - self.gap_alpha) + gap * self.gap_alpha if g > 0.0 else gap
                self.last[l][e] = self.clock
            self.protected[l] = set(row)

        self.clock += 1
        self._learn_co(served)
        self._age_co()

        # The prediction gate: a predictor that has been wrong lately loses its admission power.
        if self.clock % self.pred_window == 0:
            if self.win_total > 0:
                prec = self.win_hits / self.win_total
                if prec < self.pred_floor and not self.pred_gated:
                    self.pred_gated = True
                    self.gate_flips += 1
                elif prec >= self.pred_floor + 0.10 and self.pred_gated:
                    self.pred_gated = False
                    self.gate_flips += 1
            self.win_hits = 0
            self.win_total = 0

    def finish(self, step):
        self.prev_ids = step.ids
        self.prev_logits = step.logits

    def _learn_co(self, served):
        if self.prev_ids is None:
            return
        for l, row in enumerate(served):
            if l >= self.desc.n_layers or l >= len(self.prev_ids):
                continue
            cur = set(row)
            tab = self.co[l]
            rowt = self.co_row[l]
            for a in set(self.prev_ids[l]):
                for e in cur:
                    key = (a, e)
                    tab[key] = tab.get(key, 0.0) + 1.0
                rowt[a] = rowt.get(a, 0.0) + len(cur)
            cap = self.co_cap[l]
            if len(tab) > cap:
                drop = sorted(tab.items(), key=lambda kv: (kv[1], kv[0]))[:len(tab) - cap]
                for key, _c in drop:
                    del tab[key]

    def _age_co(self):
        self.co_age += 1.0
        while self.co_age >= self.co_half:
            self.co_age -= self.co_half
            for l in range(self.desc.n_layers):
                tab = self.co[l]
                for key in list(tab):
                    v = tab[key] * 0.5
                    if v < 0.05:
                        del tab[key]
                    else:
                        tab[key] = v
                rowt = self.co_row[l]
                for key in list(rowt):
                    v = rowt[key] * 0.5
                    if v < 0.05:
                        del rowt[key]
                    else:
                        rowt[key] = v

    def stats(self):
        prec = self.pred_hits / self.pred_total if self.pred_total else None
        rec = self.pred_hits / self.actual_total if self.actual_total else None
        return {
            "swaps": self.swaps,
            "half_life": self.half,
            "damper": self.damper,
            "envelope": self.envelope,
            "budget_bytes": self.budget(),
            "tokens_per_pass": self.tokens_per_pass,
            "prefetch_depth": self.prefetch_depth,
            "pred_precision": prec,
            "pred_recall": rec,
            "mtp_precision": prec,
            "mtp_recall": rec,
            "pred_gated": self.pred_gated,
            "gate_flips": self.gate_flips,
            "pred_admits": self.pred_admits,
            "thrash": self.thrash,
            "co_entries": sum(len(t) for t in self.co),
        }


class Autotuner:
    """One knob at a time, median against a noise band, hard revert, bounded exploration.

    The caller feeds one step time per step through observe(); a window is `window` steps.  The first
    window is the baseline, then each trial gets one window.  A trial is kept only when its median
    clears the baseline by `band`; otherwise the knob is put back.  `note_output` is the output guard:
    the engine passes the request's token signature, and a changed signature disables tuning and
    restores every safe value.  `max_waste` bounds the windows a losing trial may cost.
    """

    def __init__(self, policy, candidates, window=32, band=0.02, max_waste=6):
        self.policy = policy
        self.window = max(1, int(window))
        self.band = max(0.0, float(band))
        self.max_waste = max(0, int(max_waste))
        self.trials = []
        for name, values in candidates.items():
            for v in values:
                self.trials.append((name, v))
        self.index = 0
        self.pending = None
        self.best_ms = None
        self.window_ms = []
        self.wasted = 0
        self.kept = 0
        self.disabled = False
        self.output_sig = None
        self.history = []
        self.safe = {name: policy.get_knob(name) for name in candidates}

    def note_output(self, sig):
        """Call at a request boundary with the produced-token signature of the arm without tuning."""
        if self.output_sig is None:
            self.output_sig = sig
            return
        if sig != self.output_sig and not self.disabled:
            self.disabled = True
            for name, value in self.safe.items():
                self.policy.set_knob(name, value)
            self.pending = None
            self.window_ms = []
            self.history.append(("output_diverged", None, None))

    def observe(self, step_ms):
        if self.disabled:
            return None
        self.window_ms.append(float(step_ms))
        if len(self.window_ms) < self.window:
            return None
        med = statistics.median(self.window_ms)
        self.window_ms = []
        if self.pending is not None:
            name, old, new = self.pending
            if self.best_ms is not None and med < self.best_ms * (1.0 - self.band):
                self.best_ms = med
                self.kept += 1
                self.history.append(("kept", name, new))
            else:
                self.policy.set_knob(name, old)
                self.wasted += 1
                self.history.append(("reverted", name, old))
            self.pending = None
        elif self.best_ms is None or med < self.best_ms:
            self.best_ms = med
        if self.pending is None and self.index < len(self.trials) and self.wasted < self.max_waste:
            name, value = self.trials[self.index]
            self.index += 1
            old = self.policy.get_knob(name)
            if float(value) != float(old):
                self.pending = (name, old, value)
                self.policy.set_knob(name, value)
        return self.history[-1] if self.history else None


def optimal_split(hit_rate, routed, gpu_ms, cpu_ms, fetch_ms, deadline_ms, parallel=1):
    """The per-layer card/CPU split that minimises one step, and the share copied up.

    A resident expert costs gpu_ms.  A miss costs cpu_ms if computed on the host, or fetch_ms plus
    gpu_ms if copied up; copy only when that is cheaper.  With `routed` experts a layer and hit rate
    h, the step is

        T(share) = routed * (h*gpu_ms + (1-h) * (share*(fetch_ms+gpu_ms) + (1-share)*cpu_ms))

    so T falls with the copy share exactly when fetch+gpu < cpu, and the deadline caps the share:
    the copy time routed*(1-h)*share*fetch_ms/parallel must fit after the resident GPU floor.
    Returns (share, predicted step ms).  A mis-hit is never a stall: it is this CPU term or the next
    layer's work, both already in the sum.
    """
    h = min(1.0, max(0.0, float(hit_rate)))
    routed = max(0.0, float(routed))
    if routed <= 0.0:
        return 0.0, 0.0
    miss = 1.0 - h
    cpu_step = routed * (h * gpu_ms + miss * cpu_ms)
    if miss <= 0.0 or not (fetch_ms + gpu_ms < cpu_ms):
        return 0.0, cpu_step
    room = max(0.0, float(deadline_ms) - routed * h * gpu_ms)
    denom = routed * miss * fetch_ms / max(1, int(parallel))
    share = 1.0 if denom <= 0.0 else min(1.0, room / denom)
    step = routed * (h * gpu_ms + miss * (share * (fetch_ms + gpu_ms) + (1.0 - share) * cpu_ms))
    return share, step


# --------------------------------------------------------------------------------------------------
# simulation

def simulate(trace, policy, tail_skip=0, tokens_per_step=1.0, costs=None, tuner=None):
    """Replay every step through `policy` and return counters, cost and a per-layer breakdown."""
    costs = costs or CostModel()
    n_steps = len(trace.steps)
    if n_steps == 0:
        raise ValueError("trace has no steps")
    nl = trace.n_layers
    hits = [0] * nl
    entries = [0] * nl
    misses = [0] * nl
    distinct = [0] * nl
    distinct_bytes = [0.0] * nl
    distinct_macs = [0.0] * nl
    skipped = 0

    for step in trace.steps:
        policy.begin()
        policy.prepare(step)
        rows = []
        for l, row in enumerate(step.ids):
            if tail_skip > 0 and len(row) > 1:
                keep = max(1, len(row) - tail_skip)
                skipped += len(row) - keep
                row = row[:keep]
            rows.append(row)
        step_bytes = 0.0
        for l, row in enumerate(rows):
            res = policy.resident[l]
            seen = set()
            for e in row:
                entries[l] += 1
                if res[e]:
                    hits[l] += 1
                else:
                    misses[l] += 1
                    if e not in seen:
                        distinct[l] += 1
                        distinct_bytes[l] += costs.layer_bytes(l)
                        distinct_macs[l] += costs.layer_macs(l)
                        step_bytes += costs.layer_bytes(l)
                        seen.add(e)
        policy.observe(step, rows)
        policy.finish(step)
        if tuner is not None:
            _b, _tr, _cpu, step_ms = costs.costs_bytes(step_bytes)
            tuner.observe(step_ms)

    tot_entries = sum(entries)
    tot_hits = sum(hits)
    tot_misses = sum(misses)
    tot_dist = sum(distinct)
    nbytes, transfer, cpu, _one_step = costs.costs_bytes(sum(distinct_bytes), sum(distinct_macs))
    fixed = costs.fixed_ms_per_step * n_steps
    total = transfer + (cpu or 0.0) + fixed
    layers = []
    for l in range(nl):
        lb, lt, lc, _ = costs.costs_bytes(distinct_bytes[l], distinct_macs[l])
        layers.append({
            "layer": l,
            "entries": entries[l],
            "hits": hits[l],
            "misses": misses[l],
            "distinct_misses": distinct[l],
            "hit_rate": hits[l] / entries[l] if entries[l] else 0.0,
            "bytes": lb,
            "transfer_ms": lt,
            "cpu_ms": lc,
            "ms": lt + (lc or 0.0),
        })
    summary = {
        "policy": policy.name,
        "steps": n_steps,
        "tokens_per_step": tokens_per_step,
        "entries": tot_entries,
        "hits": tot_hits,
        "misses": tot_misses,
        "missed_entries": tot_misses,
        "skipped": skipped,
        "hit_rate": tot_hits / tot_entries if tot_entries else 0.0,
        "misses_per_step": tot_dist / n_steps,
        "missed_entries_per_step": tot_misses / n_steps,
        "bytes_per_step": nbytes / n_steps,
        "transfer_ms_per_step": transfer / n_steps,
        "cpu_ms_per_step": None if cpu is None else cpu / n_steps,
        "ms_per_step": total / n_steps,
        "tokens_per_second": (n_steps * tokens_per_step * 1000.0 / total) if total > 0.0 else None,
        "cost_floor": cpu is None,
        "swaps": policy.stats().get("swaps", 0),
        "policy_stats": policy.stats(),
    }
    return {"summary": summary, "layers": layers, "cost": costs.labels(),
            "trace": {"path": trace.path, "layers": trace.n_layers, "experts": trace.n_experts,
                      "top_k": trace.top_k, "steps": n_steps}}


# --------------------------------------------------------------------------------------------------
# synthetic trace: Zipf over experts, with a decaying window of hot experts

def generate_trace(n_tokens, n_layers=41, n_experts=256, top_k=8, zipf=1.1, hot_window=64,
                   seed=0, pool=16, local=1.5):
    """A deterministic, synthetic-but-realistic trace.  Not measured data; for tests and dry runs.

    Each layer draws from a Zipf(s) rank order.  A hot set of experts changes every `hot_window`
    tokens and its members get a x`local` score boost, so routing has a short memory and a decay.
    `pool` logits below the cutoff are emitted, so the lookahead policy has its candidates.
    """
    rng = random.Random(seed)
    n_experts = max(n_experts, top_k + pool)
    base = [1.0 / ((r + 1) ** zipf) for r in range(n_experts)]
    perms = []
    for _ in range(n_layers):
        p = list(range(n_experts))
        rng.shuffle(p)
        perms.append(p)
    hot = set()
    steps = []
    for t in range(n_tokens):
        if t % max(1, hot_window) == 0:
            size = min(n_experts, max(top_k * 3, hot_window // 8))
            hot = set(rng.sample(range(n_experts), size))
        ids = []
        logits = []
        for l in range(n_layers):
            scores = [0.0] * n_experts
            perm = perms[l]
            for rank, e in enumerate(perm):
                s = base[rank]
                if e in hot:
                    s *= local
                scores[e] = s * (0.9 + 0.2 * rng.random())
            ranked = sorted(range(n_experts), key=lambda e: (-scores[e], e))
            ids.append(tuple(ranked[:top_k]))
            logits.append(tuple((e, scores[e]) for e in ranked[top_k:top_k + pool]))
        steps.append(Step(tuple(ids), tuple(logits), None))
    return Trace(n_layers, n_experts, top_k, steps, "<generated seed=%d>" % seed)


def _trace_from_rank(n_tokens, n_layers, n_experts, top_k, zipf, pool, rank_of, seed):
    """Shared tail: rank_of(l, t, e) gives an expert's live Zipf rank at step t."""
    rng = random.Random(seed)
    steps = []
    for t in range(n_tokens):
        ids = []
        logits = []
        for l in range(n_layers):
            scores = [0.0] * n_experts
            for e in range(n_experts):
                scores[e] = (1.0 / ((rank_of(l, t, e) + 1) ** zipf)) * (0.9 + 0.2 * rng.random())
            ranked = sorted(range(n_experts), key=lambda e: (-scores[e], e))
            ids.append(tuple(ranked[:top_k]))
            logits.append(tuple((e, scores[e]) for e in ranked[top_k:top_k + pool]))
        steps.append(Step(tuple(ids), tuple(logits), None))
    return Trace(n_layers, n_experts, top_k, steps, "<generated drift seed=%d>" % seed)


def generate_drifting_trace(n_tokens, n_layers=41, n_experts=256, top_k=8, zipf=1.1,
                            window=256, drift=0.10, seed=0, pool=16):
    """Zipf whose rank order is slowly reranked every `window` tokens: the same domain, drifting."""
    rng = random.Random(seed + 1)
    n_experts = max(n_experts, top_k + pool)
    ranks = [[float(e) for e in range(n_experts)] for _ in range(n_layers)]
    gap = max(1, int(round(drift * n_experts)))

    def rank_of(l, t, e):
        return ranks[l][e]

    steps = []
    rng2 = random.Random(seed + 2)
    for t in range(n_tokens):
        if t % max(1, window) == 0 and t > 0:
            for l in range(n_layers):
                for _ in range(gap):
                    a, b = rng2.randrange(n_experts), rng2.randrange(n_experts)
                    ranks[l][a], ranks[l][b] = ranks[l][b], ranks[l][a]
        ids = []
        logits = []
        for l in range(n_layers):
            scores = [0.0] * n_experts
            for e in range(n_experts):
                scores[e] = (1.0 / ((ranks[l][e] + 1.0) ** zipf)) * (0.9 + 0.2 * rng.random())
            ranked = sorted(range(n_experts), key=lambda e: (-scores[e], e))
            ids.append(tuple(ranked[:top_k]))
            logits.append(tuple((e, scores[e]) for e in ranked[top_k:top_k + pool]))
        steps.append(Step(tuple(ids), tuple(logits), None))
    return Trace(n_layers, n_experts, top_k, steps, "<generated drift seed=%d>" % seed)


def generate_switch_trace(n_tokens, n_layers=41, n_experts=256, top_k=8, zipf=1.1,
                          switch_at=None, seed=0, pool=16):
    """A domain switch: phase A draws from the low half of the experts, phase B from the high half."""
    rng = random.Random(seed + 3)
    n_experts = max(n_experts, 2 * top_k + pool)
    switch = n_tokens // 2 if switch_at is None else int(switch_at)
    half = n_experts // 2
    perms = []
    for _ in range(n_layers):
        a = list(range(half))
        b = list(range(half, n_experts))
        rng.shuffle(a)
        rng.shuffle(b)
        perms.append((a, b))
    rank = [[[0.0] * n_experts for _ in range(2)] for _ in range(n_layers)]
    for l in range(n_layers):
        for phase, order in enumerate(perms[l]):
            for r, e in enumerate(order):
                rank[l][phase][e] = r
        # Experts outside the phase's half are pushed behind every in-half expert.
        for phase in (0, 1):
            for e in range(n_experts):
                if (phase == 0 and e >= half) or (phase == 1 and e < half):
                    rank[l][phase][e] = float(half + e)

    def rank_of(l, t, e):
        return rank[l][0 if t < switch else 1][e]

    trace = _trace_from_rank(n_tokens, n_layers, n_experts, top_k, zipf, pool, rank_of, seed)
    trace.path = "<generated switch at %d seed=%d>" % (switch, seed)
    return trace


# --------------------------------------------------------------------------------------------------
# CLI

HELP_TRACE = """trace format (JSON Lines, ASCII):
  line 1: {"format": "qwen4-expert-trace", "layers": 41, "experts": 256, "top_k": 8}
  line n: {"layers": [[e, ...], ...], "logits": [[[e, score], ...], ...], "t": 0.0}
    layers  one list per MoE layer, routed ids in router order, top 8 of 256 a layer
    logits  optional, per layer: [id, score] pairs, or a dense score list of length `experts`.
            Include the ids ranked just below the cutoff; lookahead stages them.
    t       optional milliseconds; accepted, not used by the counters.
  ids are 0-based.  top_k ids a layer are the Qwen4 routing.

units: bytes are bytes; transfer is decimal GB/s (1e9 B/s); CPU is GFLOP/s; time is ms;
tokens/s uses the trace's step rate.  --tokens-per-step says how many rows one weight pass serves;
it scales tokens/s only, because bytes a step are fixed by the routed set.

cost: a hit is card work and is not charged.  A miss pays its row from RAM and, when --cpu-gflops
is given, its MACs on the CPU.  A miss is not copied to the card (docs/perf/DEAD_ENDS.md:20-23).
--cpu-gflops is PENDING by default, so the CPU term and the speed stay PENDING.
"""


def build_parser():
    p = argparse.ArgumentParser(
        prog="qwen4_expert_sim.py",
        description="Replay Qwen4 routed expert ids through residency policies, offline.",
        epilog=HELP_TRACE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("trace", nargs="?", help="trace file (JSON Lines); omit with --generate")
    p.add_argument("--generate", type=int, metavar="TOKENS", help="write a synthetic trace and stop")
    p.add_argument("--out", metavar="FILE", help="output file for --generate")
    p.add_argument("--layers", type=int, default=41, help="layers for --generate (default 41)")
    p.add_argument("--experts", type=int, default=256, help="experts a layer (default 256)")
    p.add_argument("--top-k", type=int, default=8, help="routed experts a layer (default 8)")
    p.add_argument("--zipf", type=float, default=1.1, help="Zipf exponent for --generate (default 1.1)")
    p.add_argument("--hot-window", type=int, default=64, help="hot-set decay window (default 64)")
    p.add_argument("--seed", type=int, default=0, help="generator seed (default 0)")
    p.add_argument("--pool", type=int, default=16, help="logits below cutoff to emit (default 16)")

    p.add_argument("--policy", choices=POLICIES, default="adaptive", help="residency policy")
    p.add_argument("--slots-per-layer", type=int, default=None,
                   help="VRAM slots a layer (default: all experts, so nothing evicts)")
    p.add_argument("--tail-skip", type=int, default=None,
                   help="drop N lowest-weight routed ids a layer (default 2 for --policy tail-skip)")
    p.add_argument("--lookahead", type=int, default=8,
                   help="ids to stage below the cutoff (default 8)")
    p.add_argument("--margin", type=float, default=1.25, help="admission margin (default 1.25)")
    p.add_argument("--swaps", type=int, default=8, help="max swaps a step (default 8)")
    p.add_argument("--half-life", type=float, default=512.0,
                   help="starting medium half-life in tokens (default 512)")
    p.add_argument("--decay", type=float, default=0.7, help="classic use-count decay (default 0.7)")

    p.add_argument("--expert-row-bytes", type=float, default=COST_SOURCES["expert_row_bytes"][0],
                   help="bytes an expert row (default 1900544, DERIVED)")
    p.add_argument("--transfer-gbps", type=float, default=COST_SOURCES["transfer_gbps"][0],
                   help="RAM-to-host rate, GB/s (default 59.6, MEASURED)")
    p.add_argument("--macs-per-expert", type=float, default=COST_SOURCES["macs_per_expert"][0],
                   help="MACs to apply one expert (default 3150000, DERIVED)")
    p.add_argument("--cpu-gflops", type=float, default=None,
                   help="measured CPU expert GFLOP/s (default PENDING: no CPU term)")
    p.add_argument("--fixed-ms", type=float, default=COST_SOURCES["fixed_ms_per_step"][0],
                   help="constant ms a step for unmodeled card work (default 0, PENDING)")
    p.add_argument("--tokens-per-step", type=float, default=1.0,
                   help="rows one weight pass serves (default 1)")
    p.add_argument("--envelope", choices=("low", "average", "max"), default="max",
                   help="dispatcher prefill envelope (default max)")
    p.add_argument("--budget-mib", type=float, default=None,
                   help="dispatcher resident budget in MiB (default: every expert fits)")
    p.add_argument("--floor-share", type=float, default=0.10,
                   help="dispatcher cold-start floor share of the budget (default 0.10)")
    p.add_argument("--stage-share", type=float, default=0.0,
                   help="dispatcher probation share of the budget (default 0, off)")
    p.add_argument("--heat-out", metavar="FILE", default=None,
                   help="write the dispatcher heat map as JSON after the run")
    p.add_argument("--tune", action="store_true",
                   help="let the dispatcher autotune one knob at a time, reverting on a loss")
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    return p


def make_policy(args, trace):
    slots = trace.n_experts if args.slots_per_layer is None else args.slots_per_layer
    if not 0 <= slots <= trace.n_experts:
        raise SystemExit("--slots-per-layer must be 0..%d" % trace.n_experts)
    common = dict(margin=args.margin, swaps=args.swaps)
    if args.policy == "classic":
        return ClassicPolicy(trace.n_layers, trace.n_experts, slots, decay=args.decay, **common)
    if args.policy == "lookahead":
        return LookaheadPolicy(trace.n_layers, trace.n_experts, slots, half_life=args.half_life,
                               lookahead=args.lookahead, **common)
    if args.policy == "dispatcher":
        budget = None if args.budget_mib is None else args.budget_mib * 1024.0 * 1024.0
        if budget is None and args.slots_per_layer is not None:
            budget = slots * args.expert_row_bytes * trace.n_layers
        desc = descriptor_from_trace(trace, budget_bytes=budget,
                                     expert_row_bytes=args.expert_row_bytes,
                                     fetch_gbps=args.transfer_gbps,
                                     cpu_gflops=args.cpu_gflops,
                                     macs_per_expert=args.macs_per_expert)
        pol = DispatcherPolicy(desc, half_life=args.half_life,
                               floor_share=args.floor_share, stage_share=args.stage_share,
                               envelope=args.envelope, **common)
        pol.set_knob("floor_share", args.floor_share)
        return pol
    return AdaptivePolicy(trace.n_layers, trace.n_experts, slots, half_life=args.half_life, **common)


def print_report(rep, args):
    s = rep["summary"]
    t = rep["trace"]
    print("trace: %s (%d steps, %d layers, %d experts, top-%d)"
          % (t["path"], t["steps"], t["layers"], t["experts"], t["top_k"]))
    tail = args.tail_skip if args.tail_skip is not None else (2 if args.policy == "tail-skip" else 0)
    print("policy: %-9s slots/layer: %s  tail-skip: %d  tokens/step: %g"
          % (s["policy"], "all" if args.slots_per_layer is None else args.slots_per_layer,
             tail, s["tokens_per_step"]))
    print("hit rate: %.1f%%  (%d of %d entries; %d skipped)"
          % (100.0 * s["hit_rate"], s["hits"], s["entries"], s["skipped"]))
    print("misses/step: %.2f distinct, %.2f entries" % (s["misses_per_step"],
                                                       s["missed_entries_per_step"]))
    print("bytes/step: %.0f B" % s["bytes_per_step"])
    print("transfer: %.3f ms/step" % s["transfer_ms_per_step"])
    if s["cpu_ms_per_step"] is None:
        print("cpu: PENDING (pass --cpu-gflops to charge host expert work)")
        print("estimated: %.3f ms/step  [floor; CPU term PENDING]" % s["ms_per_step"])
        if s["tokens_per_second"] is not None:
            print("tokens/s: %.1f  [ceiling; CPU term PENDING]" % s["tokens_per_second"])
    else:
        print("cpu: %.3f ms/step" % s["cpu_ms_per_step"])
        print("estimated: %.3f ms/step" % s["ms_per_step"])
        if s["tokens_per_second"] is not None:
            print("tokens/s: %.1f" % s["tokens_per_second"])
    print("swaps: %d" % s["swaps"])
    print()
    print("layer  entries   hits   hit%   dmiss      bytes  transfer_ms  cpu_ms")
    for row in rep["layers"]:
        cpu = "PENDING" if row["cpu_ms"] is None else "%.3f" % row["cpu_ms"]
        print("%5d  %7d  %5d  %5.1f  %5d  %9.0f  %11.3f  %6s"
              % (row["layer"], row["entries"], row["hits"], 100.0 * row["hit_rate"],
                 row["distinct_misses"], row["bytes"], row["transfer_ms"], cpu))


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.generate:
        if args.generate <= 0:
            raise SystemExit("--generate needs a positive token count")
        out = args.out or "qwen4-trace.jsonl"
        trace = generate_trace(args.generate, args.layers, args.experts, args.top_k, args.zipf,
                               args.hot_window, args.seed, args.pool)
        p = write_trace(out, trace)
        print("wrote %s (%d steps, %d layers, %d experts, top-%d, seed %d)"
              % (p, len(trace.steps), trace.n_layers, trace.n_experts, trace.top_k, args.seed))
        return 0
    if not args.trace:
        build_parser().error("give a trace file, or --generate TOKENS")
    trace = read_trace(args.trace)
    policy = make_policy(args, trace)
    if args.policy == "tail-skip":
        policy.name = "tail-skip"
    tail = args.tail_skip
    if tail is None:
        tail = 2 if args.policy == "tail-skip" else 0
    costs = CostModel(expert_row_bytes=args.expert_row_bytes, transfer_gbps=args.transfer_gbps,
                      macs_per_expert=args.macs_per_expert, cpu_gflops=args.cpu_gflops,
                      fixed_ms_per_step=args.fixed_ms)
    if args.policy == "dispatcher":
        desc = policy.desc
        costs.bytes_by_layer = tuple(desc.expert_bytes)
        costs.macs_by_layer = desc.macs_per_expert
        if args.tokens_per_step == 1.0:
            args.tokens_per_step = float(policy.tokens_per_pass)
    tuner = None
    if args.tune and args.policy == "dispatcher":
        tuner = Autotuner(policy, {
            "half_life": [16, 64, 256],
            "prefetch_depth": [0, 2, 8],
            "floor_share": [0.02, 0.20],
        }, window=64, band=0.02, max_waste=4)
    rep = simulate(trace, policy, tail_skip=tail, tokens_per_step=args.tokens_per_step,
                   costs=costs, tuner=tuner)
    if tuner is not None:
        rep["summary"]["autotune"] = {
            "kept": tuner.kept, "wasted": tuner.wasted, "disabled": tuner.disabled,
            "best_ms": tuner.best_ms, "history": tuner.history,
            "final": {k: policy.get_knob(k) for k in ("half_life", "prefetch_depth", "floor_share")},
        }
    if args.heat_out and args.policy == "dispatcher":
        from pathlib import Path as _P
        _P(args.heat_out).write_text(json.dumps(policy.heat_map(), indent=1), encoding="ascii")
        print("wrote %s" % args.heat_out)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print_report(rep, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
