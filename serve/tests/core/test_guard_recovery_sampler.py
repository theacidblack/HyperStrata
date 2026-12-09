"""CPU-only regression for the recovery sampler: python -m pytest serve/test_guard_recovery_sampler.py."""
import threading
import unittest
from serve.server import Service, ByteTokenizer, MockEngine, HIGH_EFFORT


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls = []
        self.sampling_calls = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_calls.append(dict(sampling or {}))
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class GuardRecoverySampler(unittest.TestCase):
    def test_the_pass_after_a_recovery_uses_the_request_sampler(self):
        """The boosted sampler belongs to the recovered reasoning pass only, not to the answer after it."""
        tok = Tokenizer()
        ids = tok.encode('<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True)
        loop = 'Need maybe Agent support agent seven b. ' * 700
        still_reasoning = 'Still working through the review, one moment.'   # short: never writes </think>
        engine = RecordingEngine(tok, [loop, still_reasoning, 'Complete solution.'])
        service = Service(engine, tok, None)
        service.reasoning_loop_recovery = "recover"
        service.answer_room = False
        service.reasoning_close_retry = True
        list(service.run(ids, True, [], 20000,
                         {'temperature': 0.2, 'presence_penalty': 0.0}, threading.Event()))
        calls = len(engine.calls)
        self.assertEqual(calls, 3, f"expected 3 generate calls, saw {calls}: {engine.sampling_calls}")
        self.assertGreaterEqual(engine.sampling_calls[1]['temperature'], 1.0)
        self.assertGreaterEqual(engine.sampling_calls[1]['presence_penalty'], 1.5)
        self.assertEqual(engine.sampling_calls[2]['temperature'], 0.2)
        self.assertEqual(engine.sampling_calls[2]['presence_penalty'], 0.0)


if __name__ == '__main__':
    unittest.main()
