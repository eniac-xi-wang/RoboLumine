import os
import unittest
from train.index import config, read_index, DEFAULT
from eval.evaluate import episode, intervention, released


class Static:
    def start(self, task):
        assert task.strip()

    def act(self, frame, forced):
        assert frame.shape == (224, 448, 3)
        return dict(action=[0] * 7, plan=False)

    def close(self):
        pass


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config(os.environ.get("SFT_CONFIG", DEFAULT))
        cls.idx = read_index(cls.cfg)

    def test_release(self):
        self.assertFalse(released([True] * 11, 0))
        self.assertFalse(released([True] * 12, None))
        self.assertTrue(released([False] * 6 + [True] * 6, 0))
        self.assertFalse(released([True] * 6 + [False] + [True] * 6, 0))
        self.assertEqual([intervention(k)[-1] for k in range(5)], [-1, -1, 0, 0, 0])

    def test_sim(self):
        c = self.cfg["evaluation"] | dict(horizon=2)
        rows = [
            episode(Static(), c, c["tasks"][0], c["seeds"][0], group, self.idx["initial"])
            for group in c["groups"]
        ]
        self.assertEqual(len({r["init"] for r in rows}), 1)
        self.assertTrue(all(r["steps"] == 8 and not r["success"] for r in rows))
        with self.assertRaisesRegex(ValueError, "already in SFT"):
            episode(Static(), c, c["tasks"][0], c["seeds"][0], "native", {rows[0]["init"]})


if __name__ == "__main__":
    unittest.main()
