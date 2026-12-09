"""serve/test_sampling_forward.py - #loop-free 6.1 item 3: top_k 0 ("off") reaches the engine as 0, not 64.

The engine reads top_k 0 as "off" (all candidates), but the server used to rewrite 0 to 64 before forwarding,
which changes sampling on Inkling 2 (whose card asks for top_k 0) and can amplify repetition loops.  These
tests fail if that rewrite returns.

    python -m pytest serve/test_sampling_forward.py
"""
from __future__ import annotations

import unittest

from serve import runconfig
from serve.engine_service import HyperEngine


class SamplingKeys(unittest.TestCase):
    def test_zero_is_off_and_forwarded_as_zero(self):
        keys = HyperEngine.sampling_keys({"top_k": 0})
        self.assertIn(" top_k=0", keys)
        self.assertNotIn("top_k=64", keys)

    def test_sixty_four_passes_through(self):
        self.assertIn(" top_k=64", HyperEngine.sampling_keys({"top_k": 64}))

    def test_above_sixty_four_clamps_to_sixty_four(self):
        self.assertIn(" top_k=64", HyperEngine.sampling_keys({"top_k": 100}))

    def test_absent_top_k_adds_no_key(self):
        self.assertNotIn("top_k=", HyperEngine.sampling_keys({}))


class RunConfigTopK(unittest.TestCase):
    CFG = {"exe": "engine/hyper.exe", "args": ["--pack", "data/packs/q2_0"]}

    def test_zero_is_accepted_and_stored(self):
        new, changed = runconfig.apply(self.CFG, {"sampling.top_k": 0})
        self.assertEqual(new["sampling"]["top_k"], 0)
        self.assertEqual(changed, ["sampling.top_k"])

    def test_minus_one_and_sixty_five_are_refused(self):
        for value in (-1, 65):
            with self.subTest(value=value), self.assertRaises(ValueError):
                runconfig.apply(self.CFG, {"sampling.top_k": value})


if __name__ == "__main__":
    unittest.main()
