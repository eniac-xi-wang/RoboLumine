"""Boundaries are zero-based, end-exclusive 20 Hz steps."""

import unittest

import numpy as np

from data_pipeline.codec import GripperAlignmentError, align_gripper, encode_actions


def trace(*runs, n=175):
    a = np.zeros((n, 7))
    a[:, 0] = np.sin(np.arange(n)) / 8
    for i, j, sign in runs:
        a[i:j, 6] = sign
    return a


class TestGrip(unittest.TestCase):
    def test_phases(self):
        for phase in range(4):
            for rem, delta in enumerate((0, -1, 2, 1)):
                with self.subTest(phase=phase, rem=rem):
                    start = 48 + phase + rem
                    a = trace((12 + phase, 20 + phase, 1), (start, start + 8, -1))
                    old = a.copy()
                    shifted, log = align_gripper(a)
                    np.testing.assert_array_equal(a, old)
                    np.testing.assert_array_equal(a[:, :6], shifted[:, :6])
                    np.testing.assert_array_equal(
                        np.flatnonzero(shifted[:, 6] < 0),
                        np.arange(start + delta, start + 8 + delta),
                    )
                    self.assertEqual([x["steps"] for x in log], [delta] if delta else [])
                    np.testing.assert_array_equal(align_gripper(shifted)[0], shifted)

    def test_active_initial_tick_preserves_opening(self):
        a = trace((0, 4, -1), (42, 50, 1), (111, 119, -1), n=141)
        shifted, log = align_gripper(a)
        self.assertEqual([m["steps"] for m in log], [2, 1])
        np.testing.assert_array_equal(shifted[:4], a[:4])
        np.testing.assert_array_equal(shifted[:, :6], a[:, :6])
        z = encode_actions(a, [141], gain=np.ones(6))
        self.assertEqual(z["pad"], 0)
        np.testing.assert_array_equal(z["y"][: len(a), 6], shifted[:, 6])
        with self.assertRaises(GripperAlignmentError):
            align_gripper(trace((0, 3, -1), (42, 50, 1)))

    def test_casa_saturation_preserves_every_target(self):
        from data_pipeline.casa import saturate

        a = trace((0, 5, -1), (42, 52, 1), (71, 81, -1), n=100)
        initial = a.copy()
        expanded, log = saturate(a)
        self.assertEqual([v["saturated_steps"] for v in log], [3, 2, 2])
        np.testing.assert_array_equal(a, initial)

        def levels(seq):
            v = 0.0
            result = []
            for u in seq[:, 6]:
                v = np.clip(v + 0.2 * u, -1.0, 1.0)
                result.append(v)
            return result

        np.testing.assert_array_equal(levels(expanded), levels(a))
        z = encode_actions(a, [100], np.ones(6), backend="robocasa")
        self.assertEqual(z["gripper_moves"][:3], log)
        for bad in (trace((0, 3, -1)), trace((0, 5, -1), (6, 16, 1)), trace((0, 5, -1), n=5)):
            with self.assertRaises(GripperAlignmentError):
                saturate(bad)
        with self.assertRaises(GripperAlignmentError):
            encode_actions(a, [100], np.ones(6), backend="robocasa", protected=[(5, 9)])

    def test_regrasp(self):
        a = trace((54, 62, 1), (82, 90, -1), (121, 129, 1))
        z = encode_actions(a, np.array([81, 101, 175]), gain=np.ones(6), protected=[(81, 101)])
        self.assertEqual(z["pad"], 2)
        self.assertEqual(z["gripper_moves"], [dict(g=1, old=[121, 129], new=[122, 130], steps=1)])
        np.testing.assert_array_equal(z["y"][2 + 81 : 2 + 101, 6], a[81:101, 6])
        self.assertEqual(np.sum(z["y"][:, 6] > 0), 16)

    def test_infeasible(self):
        cases = [
            trace((4, 12, 1), (23, 30, -1)),
            trace((3, 11, 1), (12, 20, 1)),
            trace((3, 11, 1), (22, 30, -1), n=30),
        ]
        for a in cases:
            with self.assertRaises(GripperAlignmentError):
                align_gripper(a)
        with self.assertRaises(GripperAlignmentError):
            align_gripper(trace((3, 11, 1), (36, 44, -1)), protected=[(33, 36)])

    def test_multiple_and_unchanged(self):
        a = trace((43, 51, 1), (75, 83, -1), (102, 110, 1), (131, 139, -1), (149, 157, 1))
        shifted, log = align_gripper(a, protected=[(73, 85)])
        self.assertEqual([r["steps"] for r in log], [1, 2])
        np.testing.assert_array_equal(shifted[:, 6][shifted[:, 6] != 0], a[:, 6][a[:, 6] != 0])
        for x in (trace(), shifted, trace((0, 8, -1), (16, 20, 1))):
            y, m = align_gripper(x)
            np.testing.assert_array_equal(x, y)
            self.assertEqual(m, [])


if __name__ == "__main__":
    unittest.main()
