import unittest
from types import SimpleNamespace

import numpy as np

from data_pipeline.terminal import check_open, passed


class Env:
    def __init__(self, seq):
        self.env = SimpleNamespace(ignore_done=False)
        self.seq = iter(seq)
        self.steps = 0

    def step(self, u):
        np.testing.assert_array_equal(u, [0, 0, 0, 0, 0, 0, -1])
        assert self.env.ignore_done
        self.steps += 1

    def check_success(self):
        return next(self.seq)


class TestEnd(unittest.TestCase):
    def test_same_counts_different_endpoints(self):
        for seq in (
            [False] + [True] * 11,
            [True] * 11 + [False],
            [False] * 11 + [True],
            [False] * 6 + [True] * 6,
            [True] * 6 + [False] + [True] * 5,
            [False] * 12,
        ):
            env = Env(seq)
            r = check_open(env, True)
            self.assertFalse(env.env.ignore_done)
            self.assertEqual(r["release12"], sum(seq))
            self.assertEqual(env.steps, 12)
            self.assertEqual(passed(dict(success=True, **r)), all(seq[-6:]))
            self.assertFalse(passed(dict(success=False, **r)))

    def test_every_mask(self):
        from data_pipeline.terminal import classify

        for bits in range(1 << 12):
            seq = [bool((bits >> k) & 1) for k in range(12)]
            got = classify(seq)
            self.assertEqual(got["release_tail"], seq[6:])
            self.assertEqual(passed(dict(success=True, **got)), (bits >> 6) == 63)
            self.assertFalse(passed(dict(success=False, **got)))

    def test_no_trigger(self):
        env = Env([])
        self.assertFalse(passed(dict(success=False, **check_open(env, False))))
        self.assertEqual(env.steps, 0)

    def test_unknown_or_incomplete(self):
        with self.assertRaises(ValueError):
            passed(dict(success=True, release12=11))
        with self.assertRaises(ValueError):
            passed(dict(success=True, release12=1, release_end=True, release_history=[True]))
        env = Env([True])
        with self.assertRaises(StopIteration):
            check_open(env, True)
        self.assertFalse(env.env.ignore_done)


if __name__ == "__main__":
    unittest.main()
