import os
import unittest
from train.index import config, read_index, DEFAULT
from collections import Counter
from train.data import schedule


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config(os.environ.get("SFT_CONFIG", DEFAULT))
        cls.idx = read_index(cls.cfg)

    def test_packs(self):
        for stage in self.cfg["stages"]:
            rows = self.idx["data"][stage["name"]]
            for val in (False, True):
                for packing in (True, False):
                    args = (rows, stage, 8, self.cfg | dict(packing=packing))
                    groups = schedule(*args, val=val)
                    self.assertEqual(groups, schedule(*args, val=val))
                    items = [p for g in groups for p in g if p]
                    self.assertTrue(all(len(g) == 8 and any(g) for g in groups))
                    self.assertTrue(all(sum(r["n"] for r in p) <= stage["tokens"] for p in items))
                    self.assertEqual(
                        Counter(id(r) for p in items for r in p),
                        Counter(id(r) for r in rows if r["val"] == val),
                    )
                    self.assertEqual(max(map(len, items)) > 1, packing)

    def test_route(self):
        import torch
        from train.sft import route_counts

        # Think=1, action=2, end=3. The highest raw logit is illegal in both turns.
        y = torch.tensor([1, 0, 2, 0, 3, 2, 0, 3])
        logits = torch.zeros(8, 4)
        logits[:, 0] = 42.0
        logits[0, 1] = 1.0
        logits[5, 2] = 1.0
        self.assertEqual(route_counts(logits, y, 1, 2).tolist(), [2, 2, 1, 1, 1])
        logits[0, 2] = 2.0
        self.assertEqual(route_counts(logits, y, 1, 2).tolist(), [2, 1, 1, 0, 0])
