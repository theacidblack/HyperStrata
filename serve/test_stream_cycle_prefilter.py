"""The per-token cycle guard skips periods that cannot be the cycle, and returns exactly what it did.

repeated_cycle runs every LOOP_CYCLE_CHECK (16) tokens over the whole reply, so its per-call cost is
per-token cost.  The fix reads the two tail id pairs first: a cycle of period p has the last ids equal
to the ids p back, which is the last term of the check that used to run last.  That is a necessary
condition, so the function returns the same length; the bench's pre-fix body is the oracle.

These tests fail on revert: without the prune, one call reads thousands of ids on a tail that is not
a cycle, above the bound asserted here; with it, a little over two reads per period.

    python -m pytest serve/test_stream_cycle_prefilter.py -q
"""
import random
import unittest

from serve.bench_stream import reference_repeated_cycle
from serve.server import repeated_cycle


class CountedList(list):
    """Counts every index read, so the cost of one call is visible as a number, not a clock."""

    def __init__(self, items):
        super().__init__(items)
        self.reads = 0

    def __getitem__(self, i):
        self.reads += 1
        return list.__getitem__(self, i)


class SameResultTest(unittest.TestCase):
    """The prune cannot change the answer."""

    def same(self, ids):
        self.assertEqual(repeated_cycle(list(ids)), reference_repeated_cycle(list(ids)), ids[:24])

    def test_whole_repeated_blocks(self):
        for period in (3, 8, 40, 200):
            block = [1000 + period * 10 + i for i in range(period)]
            need = max(3, -(-96 // period))          # span >= LOOP_CYCLE_MIN
            self.same(block * need)
            self.same(block * (need + 1))

    def test_near_cycles_are_not_cycles(self):
        block = [7, 8, 9, 10, 11, 12, 13, 14]
        self.same(block * 12 + [1, 2, 3])
        self.same(block * 2 + list(range(40)))

    def test_one_token_repeated_is_left_to_repeat_stop_tokens(self):
        self.same([7] * 500)

    def test_random_tails(self):
        rng = random.Random(20261208)
        for _ in range(300):
            n = rng.randint(3, 900)
            self.same([rng.randrange(40) for _ in range(n)])

    def test_a_tail_that_lines_up_but_does_not_repeat(self):
        ids = list(range(400))
        ids[-1] = ids[-4]                            # the prefilter lets this period through
        ids[-2] = ids[-5]
        self.assertEqual(repeated_cycle(ids), 0)
        self.assertEqual(repeated_cycle(ids), reference_repeated_cycle(ids))


class PrunedCostTest(unittest.TestCase):
    """One call on a 4096-id tail that is not a cycle reads a few hundred ids, not tens of thousands."""

    def test_current_reads_few_ids(self):
        ids = CountedList(range(4096))
        self.assertEqual(repeated_cycle(ids), 0)
        self.assertLess(ids.reads, 3000, "repeated_cycle read %d ids" % ids.reads)

    def test_the_pre_fix_body_reads_many_ids(self):
        ids = CountedList(range(4096))
        self.assertEqual(reference_repeated_cycle(ids), 0)
        self.assertGreater(ids.reads, 3000, "the reference arm no longer shows the old cost")


if __name__ == "__main__":
    unittest.main()
