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


if __name__ == "__main__":
    unittest.main()
