"""CPU-only: the loop guard and the card defaults must hold for EVERY family, not just Qwen.

Four arches loop: Qwen4, Qwen3.6, Flint and Inkling 2.  The guard lives in the shared server, so this
file runs the same reasoning loop under each family's row and checks the reply is cut for all four.
"""
import threading
import unittest

from serve import archs
from serve.server import ByteTokenizer, HIGH_EFFORT, MockEngine, Service


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls = 0

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls += 1
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class EveryFamilyIsGuarded(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = self.tok.encode('<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True)
        self.loop = 'Need maybe Agent support agent seven b. ' * 700

    def run_family(self, arch):
        engine = RecordingEngine(self.tok, [self.loop])
        svc = Service(engine, self.tok, None)
        svc.model_arch = arch
        events = list(svc.run(self.ids, True, [], 20000, {}, threading.Event()))
        return svc, events

    def test_every_family_cuts_a_reasoning_loop(self):
        for arch in archs.FAMILIES:
            with self.subTest(arch=arch):
                svc, events = self.run_family(arch)
                done = events[-1][1]
                self.assertLess(done['completion_tokens'], 20000,
                                f"{arch}: the loop ran to the cap")
                self.assertGreater(done['completion_tokens'], 0)
                self.assertIn(done['finish'], ('stop', 'length'))

    def test_every_family_has_a_card_sampling_row_that_is_not_greedy(self):
        for arch in archs.FAMILIES:
            for thinking in (True, False):
                with self.subTest(arch=arch, thinking=thinking):
                    row = archs.model_card_sampling(arch, thinking)
                    self.assertTrue(row, f"{arch}: no card sampling row")
                    self.assertGreater(row.get('temperature', 0), 0.0,
                                       f"{arch}: the card row would sample greedily")

    def test_family_stop_ids_never_remove_a_tokenizer_stop(self):
        for arch in archs.FAMILIES:
            with self.subTest(arch=arch):
                svc = Service(MockEngine(self.tok, "ok"), self.tok, None)
                svc.model_arch = arch
                before = set(svc.engine.eos_ids)
                svc.add_family_stop_ids()
                self.assertTrue(before <= set(svc.engine.eos_ids),
                                f"{arch}: the family row removed a tokenizer stop id")


if __name__ == '__main__':
    unittest.main()
