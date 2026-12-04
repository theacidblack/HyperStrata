"""Tests for tools/qwen4_expert_sim.py: synthetic ids, no card, no model, no engine.

    python -m unittest tools.test_qwen4_expert_sim
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import qwen4_expert_sim as Q  # noqa: E402


def make_trace(rows_per_step, logits_per_step=None, n_experts=32):
    """rows_per_step: list of steps, each a list of per-layer id lists."""
    steps = []
    for i, rows in enumerate(rows_per_step):
        logits = None
        if logits_per_step is not None and logits_per_step[i] is not None:
            logits = tuple(tuple(sorted(layer, key=lambda p: (-p[1], p[0])))
                           for layer in logits_per_step[i])
        steps.append(Q.Step(tuple(tuple(r) for r in rows), logits, None))
    return Q.Trace(len(rows_per_step[0]), n_experts, len(rows_per_step[0][0]), steps)


def costs(cpu=None):
    return Q.CostModel(expert_row_bytes=1000.0, transfer_gbps=50.0, macs_per_expert=1e6,
                       cpu_gflops=cpu, fixed_ms_per_step=0.0)


class FitsAndOverflows(unittest.TestCase):
    def test_every_expert_fits_so_the_second_pass_is_all_hits(self):
        # 2 layers, 4 experts, 4 slots a layer: the first pass fills, the second pass hits.
        trace = make_trace([
            [[0, 1], [2, 3]],
            [[0, 1], [2, 3]],
        ], n_experts=4)
        pol = Q.ClassicPolicy(2, 4, 4)
        rep = Q.simulate(trace, pol, costs=costs())
        self.assertEqual(rep["summary"]["entries"], 8)
        self.assertEqual(rep["summary"]["hits"], 4)
        self.assertAlmostEqual(rep["summary"]["hit_rate"], 0.5)
        self.assertAlmostEqual(rep["summary"]["misses_per_step"], 2.0)  # 4 distinct across 2 layers

    def test_no_slot_fits_so_every_entry_misses_and_every_byte_is_fetched(self):
        trace = make_trace([
            [[0, 1, 2]],
            [[1, 2, 3]],
        ], n_experts=4)
        pol = Q.ClassicPolicy(1, 4, 0)
        rep = Q.simulate(trace, pol, costs=costs())
        s = rep["summary"]
        self.assertEqual(s["hits"], 0)
        self.assertAlmostEqual(s["hit_rate"], 0.0)
        self.assertAlmostEqual(s["misses_per_step"], 3.0)
        self.assertAlmostEqual(s["bytes_per_step"], 3000.0)
        self.assertAlmostEqual(s["transfer_ms_per_step"], 3000.0 / (50.0 * 1e6))


class Lookahead(unittest.TestCase):
    def test_lookahead_beats_classic_on_the_step_after_the_logits(self):
        # Step 0 routes 0..7 and its logits rank 8..15 next.  Step 1 routes 8..15.
        step0 = [[0, 1, 2, 3, 4, 5, 6, 7]]
        step1 = [[8, 9, 10, 11, 12, 13, 14, 15]]
        below = [tuple((e, float(100 - e)) for e in range(8, 24))]
        trace = make_trace([step0, step1], logits_per_step=[below, below], n_experts=24)

        classic = Q.simulate(trace, Q.ClassicPolicy(1, 24, 16), costs=costs())
        look = Q.simulate(trace, Q.LookaheadPolicy(1, 24, 16, lookahead=8), costs=costs())
        self.assertAlmostEqual(classic["summary"]["hit_rate"], 0.0)
        self.assertAlmostEqual(look["summary"]["hit_rate"], 0.5)  # step 1 is all staged hits
        self.assertLess(look["summary"]["bytes_per_step"], classic["summary"]["bytes_per_step"])

    def test_lookahead_without_logits_does_not_crash_and_equals_adaptive(self):
        rows = [[[0, 1], [2, 3]], [[1, 3], [0, 2]]]
        trace = make_trace(rows, n_experts=8)
        a = Q.simulate(trace, Q.AdaptivePolicy(2, 8, 4), costs=costs())
        b = Q.simulate(trace, Q.LookaheadPolicy(2, 8, 4), costs=costs())
        self.assertEqual(a["summary"]["hits"], b["summary"]["hits"])


class Determinism(unittest.TestCase):
    def test_generator_is_reproducible_from_the_seed(self):
        a = Q.generate_trace(20, n_layers=3, n_experts=16, top_k=2, seed=7, pool=4)
        b = Q.generate_trace(20, n_layers=3, n_experts=16, top_k=2, seed=7, pool=4)
        self.assertEqual([s.ids for s in a.steps], [s.ids for s in b.steps])
        c = Q.generate_trace(20, n_layers=3, n_experts=16, top_k=2, seed=8, pool=4)
        self.assertNotEqual([s.ids for s in a.steps], [s.ids for s in c.steps])

    def test_same_trace_and_policy_give_the_same_report(self):
        trace = Q.generate_trace(30, n_layers=3, n_experts=16, top_k=2, seed=3, pool=4)
        one = Q.simulate(trace, Q.AdaptivePolicy(3, 16, 8), costs=costs(cpu=80.0))
        two = Q.simulate(trace, Q.AdaptivePolicy(3, 16, 8), costs=costs(cpu=80.0))
        self.assertEqual(json.dumps(one, sort_keys=True), json.dumps(two, sort_keys=True))


class Format(unittest.TestCase):
    def test_round_trip_through_the_file_format(self):
        trace = Q.generate_trace(5, n_layers=2, n_experts=12, top_k=3, seed=2, pool=3)
        with tempfile.TemporaryDirectory() as d:
            p = Q.write_trace(Path(d) / "t.jsonl", trace)
            back = Q.read_trace(p)
        self.assertEqual(back.n_layers, 2)
        self.assertEqual(back.n_experts, 12)
        self.assertEqual(back.top_k, 3)
        self.assertEqual([s.ids for s in back.steps], [s.ids for s in trace.steps])
        self.assertEqual([s.logits for s in back.steps], [s.logits for s in trace.steps])

    def test_tail_skip_drops_the_lowest_ids_and_counts_them_as_skipped(self):
        trace = make_trace([[[0, 1, 2, 3]]], n_experts=8)
        rep = Q.simulate(trace, Q.AdaptivePolicy(1, 8, 8), tail_skip=2, costs=costs())
        self.assertEqual(rep["summary"]["entries"], 2)
        self.assertEqual(rep["summary"]["skipped"], 2)


def descriptor(experts, top_k=None, expert_bytes=1000.0, budget=None, gbps=50.0,
               cpu_gflops=None, macs=1e6):
    """Build a descriptor from small data; no model geometry is implied."""
    n = len(experts)
    k = list(top_k) if top_k is not None else [min(2, e) for e in experts]
    b = list(expert_bytes) if isinstance(expert_bytes, (list, tuple)) else [expert_bytes] * n
    total = sum(experts[i] * b[i] for i in range(n))
    return Q.ExpertDescriptor(
        layer_ids=tuple("m%d" % i for i in range(n)), experts=tuple(experts), top_k=tuple(k),
        expert_bytes=tuple(b), fetch_gbps=gbps,
        budget_bytes=total if budget is None else budget,
        cpu_gflops=cpu_gflops,
        macs_per_expert=tuple(macs for _ in range(n)) if macs is not None else None)


def brain_costs(desc):
    return Q.CostModel(expert_row_bytes=desc.expert_bytes[0], transfer_gbps=desc.fetch_gbps,
                       macs_per_expert=1e6, cpu_gflops=None,
                       bytes_by_layer=desc.expert_bytes)


class Descriptor(unittest.TestCase):
    def test_mismatched_dimensions_are_refused(self):
        with self.assertRaises(ValueError):
            Q.ExpertDescriptor(("a", "b"), (2,), (1,), (1000.0, 1000.0), 50.0, 4000.0)
        with self.assertRaises(ValueError):
            Q.ExpertDescriptor(("a",), (0,), (1,), (1000.0,), 50.0, 4000.0)
        with self.assertRaises(ValueError):
            Q.ExpertDescriptor(("a",), (2,), (3,), (1000.0,), 50.0, 4000.0)


class DispatcherState(unittest.TestCase):
    def test_decay_half_life_is_exact_in_tokens(self):
        d = descriptor([8], top_k=[1])
        pol = Q.DispatcherPolicy(d, half_life=16.0)
        step = Q.Step(((0,),), None, None)
        pol.observe(step, [(0,)])
        first = pol.rate[0][0]
        for _ in range(16):
            pol.observe(Q.Step(((),), None, None), [()])
        self.assertAlmostEqual(pol.rate[0][0] / first, 0.5, places=12)
        for _ in range(16):
            pol.observe(Q.Step(((),), None, None), [()])
        self.assertAlmostEqual(pol.rate[0][0] / first, 0.25, places=12)

    def test_coactivation_updates_and_ages(self):
        d = descriptor([8], top_k=[1])
        pol = Q.DispatcherPolicy(d, half_life=16.0, co_half=2.0)
        s0 = Q.Step(((0,),), None, None)
        pol.observe(s0, [(0,)])
        pol.finish(s0)
        s1 = Q.Step(((1,),), None, None)
        pol.observe(s1, [(1,)])
        self.assertEqual(pol.co[0].get((0, 1)), 0.5)  # learned once, then one half-life passed
        probs = pol._coact_probs(0, {0})
        self.assertIn(1, probs)
        self.assertGreater(probs[1], 0.0)


class HandsOff(unittest.TestCase):
    def test_two_layers_two_experts(self):
        trace = make_trace([[[0, 1], [1, 0]], [[0, 1], [1, 0]]], n_experts=2)
        d = descriptor([2, 2], top_k=[2, 2], budget=4000.0)
        rep = Q.simulate(trace, Q.DispatcherPolicy(d, half_life=8.0), costs=brain_costs(d))
        self.assertEqual(rep["summary"]["entries"], 8)
        self.assertGreater(rep["summary"]["hit_rate"], 0.0)

    def test_sixty_layers_with_unequal_expert_counts(self):
        layers = [3] * 59 + [900]
        steps = []
        for t in range(12):
            rows = []
            for l in range(60):
                if l < 59:
                    rows.append(tuple((t + i) % 3 for i in range(3)))
                else:
                    rows.append(tuple(((t * 7 + i) * 37) % 900 for i in range(3)))
            steps.append(Q.Step(tuple(rows), None, None))
        trace = Q.Trace(60, 900, 3, steps, "<ragged>")
        d = descriptor(layers, top_k=[3] * 60, expert_bytes=[1000.0] * 59 + [4096.0],
                       budget=sum(layers[i] * (4096.0 if i == 59 else 1000.0) for i in range(60)) * 0.4)
        pol = Q.DispatcherPolicy(d, half_life=8.0)
        rep = Q.simulate(trace, pol, costs=brain_costs(d))
        self.assertEqual(len(rep["layers"]), 60)
        self.assertEqual(rep["summary"]["entries"], 60 * 3 * 12)
        self.assertGreater(rep["summary"]["hits"], 0)
        held = sum(d.expert_bytes[l] for l in range(60) for e in range(d.experts[l])
                   if pol.resident[l][e])
        self.assertLessEqual(held, d.budget_bytes + 1e-6)

    def test_seven_small_layers_and_one_large(self):
        layers = [3] * 7 + [900]
        steps = []
        for t in range(8):
            rows = [tuple((t + i) % 3 for i in range(3)) for _ in range(7)]
            rows.append(tuple(((t * 7 + i) * 37) % 900 for i in range(3)))
            steps.append(Q.Step(tuple(rows), None, None))
        trace = Q.Trace(8, 900, 3, steps, "<7+1>")
        d = descriptor(layers, top_k=[3] * 8, expert_bytes=[1000.0] * 7 + [4096.0],
                       budget=sum(layers[i] * (4096.0 if i == 7 else 1000.0) for i in range(8)) * 0.5)
        rep = Q.simulate(trace, Q.DispatcherPolicy(d, half_life=8.0), costs=brain_costs(d))
        self.assertEqual(rep["summary"]["entries"], 8 * 3 * 8)
        self.assertGreater(rep["summary"]["hit_rate"], 0.0)

    def test_single_expert_single_layer(self):
        trace = make_trace([[[0]], [[0]], [[0]], [[0]], [[0]]], n_experts=1)
        d = descriptor([1], top_k=[1], budget=1000.0)
        rep = Q.simulate(trace, Q.DispatcherPolicy(d, half_life=4.0), costs=brain_costs(d))
        # The floor admits the only expert before step 0, so even a cold start hits.
        self.assertAlmostEqual(rep["summary"]["hit_rate"], 1.0)
        self.assertEqual(rep["summary"]["misses_per_step"], 0.0)


class PredictorAndGuard(unittest.TestCase):
    def _adversarial(self):
        steps = []
        for t in range(64):
            a = (2 * t) % 6
            ids = (a, (a + 1) % 6)
            logits = (tuple((e, 10.0 - e) for e in (6, 7)),)
            steps.append(Q.Step((ids,), logits, None))
        return Q.Trace(1, 8, 2, steps, "<adversarial>")

    def test_prediction_accuracy_is_reported_and_gate_limits_damage(self):
        trace = self._adversarial()
        d = descriptor([8], top_k=[2], budget=2000.0)
        gated = Q.DispatcherPolicy(d, half_life=8.0, pred_floor=0.9, pred_window=8,
                                   stage_share=0.5)
        rep = Q.simulate(trace, gated, costs=brain_costs(d))
        st = rep["summary"]["policy_stats"]
        self.assertIsNotNone(st["pred_precision"])
        self.assertIsNotNone(st["mtp_precision"])
        self.assertTrue(st["pred_gated"])
        loose = Q.DispatcherPolicy(d, half_life=8.0, pred_floor=0.0, pred_window=8,
                                   stage_share=0.5)
        rep2 = Q.simulate(trace, loose, costs=brain_costs(d))
        self.assertGreaterEqual(rep["summary"]["hit_rate"], rep2["summary"]["hit_rate"])

    def test_domain_switch_does_not_thrash_the_whole_run(self):
        trace = Q.generate_switch_trace(600, n_layers=6, n_experts=32, top_k=4, seed=1,
                                         pool=6, switch_at=300)
        d = descriptor([32] * 6, top_k=[4] * 6, budget=6 * 4 * 1000.0)
        pol = Q.DispatcherPolicy(d, half_life=8.0, pred_floor=0.4)
        rep = Q.simulate(trace, pol, costs=brain_costs(d))
        st = rep["summary"]["policy_stats"]
        self.assertLess(st["thrash"], rep["summary"]["entries"])
        self.assertGreater(rep["summary"]["hit_rate"], 0.25)

    def test_envelopes_are_monotone_and_max_wins(self):
        trace = Q.generate_drifting_trace(600, n_layers=6, n_experts=32, top_k=4, seed=2,
                                          pool=6, window=100, drift=0.15)
        d = descriptor([32] * 6, top_k=[4] * 6, budget=6 * 6 * 1000.0)
        hits = {}
        for env in ("low", "average", "max"):
            rep = Q.simulate(trace, Q.DispatcherPolicy(d, half_life=8.0, envelope=env),
                             costs=brain_costs(d))
            hits[env] = rep["summary"]["hit_rate"]
            self.assertEqual(rep["summary"]["policy_stats"]["envelope"], env)
        self.assertLess(hits["low"], hits["average"])
        self.assertLess(hits["average"], hits["max"])


class Tuning(unittest.TestCase):
    class Knob:
        def __init__(self):
            self.v = 1.0

        def get_knob(self, name):
            return self.v

        def set_knob(self, name, value):
            self.v = value

    def test_losing_trial_is_reverted_and_winning_trial_is_kept(self):
        k = self.Knob()
        t = Q.Autotuner(k, {"x": [2.0]}, window=2, band=0.02)
        for ms in (10.0, 10.0, 12.0, 12.0):
            t.observe(ms)
        self.assertEqual(k.v, 1.0)
        self.assertEqual(t.wasted, 1)
        k2 = self.Knob()
        t2 = Q.Autotuner(k2, {"x": [2.0]}, window=2, band=0.02)
        for ms in (10.0, 10.0, 8.0, 8.0):
            t2.observe(ms)
        self.assertEqual(k2.v, 2.0)
        self.assertEqual(t2.kept, 1)

    def test_output_divergence_hard_disables_tuning(self):
        k = self.Knob()
        t = Q.Autotuner(k, {"x": [2.0]}, window=2)
        t.note_output("aaaa")
        t.note_output("bbbb")
        self.assertTrue(t.disabled)
        self.assertEqual(k.v, 1.0)

    def test_tuning_never_changes_the_routed_ids(self):
        trace = Q.generate_trace(120, n_layers=4, n_experts=16, top_k=3, seed=4, pool=4)
        before = [s.ids for s in trace.steps]
        d = descriptor([16] * 4, top_k=[3] * 4, budget=4 * 4 * 1000.0)
        pol = Q.DispatcherPolicy(d, half_life=8.0)
        tuner = Q.Autotuner(pol, {"half_life": [4.0], "prefetch_depth": [0]}, window=16, band=0.02)
        Q.simulate(trace, pol, costs=brain_costs(d), tuner=tuner)
        self.assertEqual(before, [s.ids for s in trace.steps])
        tuner.note_output("tokens-1")
        tuner.note_output("tokens-1")
        self.assertFalse(tuner.disabled)


class Split(unittest.TestCase):
    def test_copy_is_chosen_only_when_it_is_cheaper_and_fits(self):
        share, ms = Q.optimal_split(0.5, 8, 0.1, 0.4, 0.2, 10.0)
        self.assertAlmostEqual(share, 1.0)
        self.assertAlmostEqual(ms, 1.6)
        share, ms = Q.optimal_split(0.5, 8, 0.1, 0.4, 0.5, 10.0)
        self.assertAlmostEqual(share, 0.0)
        self.assertAlmostEqual(ms, 2.0)
        share, ms = Q.optimal_split(0.5, 8, 0.1, 0.4, 0.2, 1.0)
        self.assertAlmostEqual(share, 0.75)
        self.assertAlmostEqual(ms, 1.7)

    def test_deadline_of_zero_keeps_every_miss_on_the_cpu(self):
        share, ms = Q.optimal_split(0.0, 4, 0.1, 0.4, 0.2, 0.0)
        self.assertAlmostEqual(share, 0.0)
        self.assertAlmostEqual(ms, 1.6)


class HeatAndDeterminism(unittest.TestCase):
    def test_heat_map_is_exportable_and_marks_residents(self):
        trace = Q.generate_trace(60, n_layers=3, n_experts=12, top_k=2, seed=5, pool=3)
        d = descriptor([12] * 3, top_k=[2] * 3, budget=3 * 4 * 1000.0)
        pol = Q.DispatcherPolicy(d, half_life=8.0)
        Q.simulate(trace, pol, costs=brain_costs(d))
        hm = pol.heat_map()
        self.assertEqual(len(hm), 3)
        self.assertTrue(any(r["resident"] for rows in hm.values() for r in rows))
        json.dumps(hm)
        self.assertAlmostEqual(max(pol.heat(0, e) for e in range(12)), 1.0)

    def test_same_trace_and_dispatcher_give_the_same_report(self):
        trace = Q.generate_drifting_trace(80, n_layers=3, n_experts=16, top_k=2, seed=6,
                                          pool=4, window=20, drift=0.2)
        d = descriptor([16] * 3, top_k=[2] * 3, budget=3 * 4 * 1000.0)
        a = Q.simulate(trace, Q.DispatcherPolicy(d, half_life=8.0), costs=brain_costs(d))
        b = Q.simulate(trace, Q.DispatcherPolicy(d, half_life=8.0), costs=brain_costs(d))
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
