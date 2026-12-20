import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter
import torch
import torch.nn.functional as F

from train.vqa import Mixer, weights
from train.data import schedule
from train.sft import mixed_loss, loss_mass
from data_pipeline.protocol import ACTION_START_ID, THOUGHT_START_ID


class VQATests(unittest.TestCase):
    def test_split_keeps_connected_views_and_coco_ids_together(self):
        from train.publish_vqa import curated

        def item(images, q, a="one", coco=None):
            return dict(
                images=[["shard.bin", 0, 1, k] for k in images],
                question=q,
                answer=a,
                source="sat" if coco is None else "vqa2",
                origin={} if coco is None else {"coco": coco},
            )

        rows = [
            item(["a", "b"], "pair 1"),
            item(["b", "c"], "pair 2"),
            item(["c"], "single"),
            item(["x"], "view 1", coco=77),
            item(["y"], "view 2", coco=77),
            item(["z"], "question"),
            item(["z"], " QUESTION ", "two"),
            item(["w"], "duplicate"),
            item(["w"], "duplicate"),
        ]
        c = dict(seed=99, max_per_view=dict(sat=5, vqa2=2), holdout=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "chunks.json").write_text('["part"]')
            (work / "part").write_text("".join(json.dumps(x) + "\n" for x in rows))
            picked = list(curated(c, work))
            self.assertEqual(list(curated(c, work)), picked)
        groups = {x["question"]: (x["val"], x["group"]) for x in picked}
        self.assertEqual(len(picked), 6)
        self.assertIn("duplicate", groups)
        self.assertEqual(groups["pair 1"], groups["pair 2"])
        self.assertEqual(groups["pair 2"], groups["single"])
        self.assertEqual(groups["view 1"], groups["view 2"])

    def test_mixing_preserves_all_trajectories_and_validation(self):
        c = dict(seed=9, bucket_window=32, packing=True)
        stage = dict(tokens=1024)
        rows = [dict(n=57 + i % 70, id=i, val=(i < 100)) for i in range(1500)]
        bank = {
            k: [dict(vqa=k, n=30 + i % 4, targets=t, id=i) for i in range(50)]
            for k, t in [("short", 2), ("long", 12)]
        }
        v = dict(
            input_fraction=0.1,
            input_mix=dict(short=0.5, long=0.5),
            loss_mix=dict(short=0.25, long=0.75),
            seed=99,
            image_tokens=[16, 32],
        )

        def run():
            return schedule(rows, stage, 4, c, mixer=Mixer(v, bank))

        groups = run()
        self.assertEqual(groups, run())
        self.assertTrue(all(sum(x["n"] for x in p or []) <= 1024 for g in groups for p in g))
        allrows = [r for g in groups for p in g for r in p or ()]
        self.assertEqual(
            Counter(r["id"] for r in allrows if "vqa" not in r), Counter(range(100, 1500))
        )
        qa = [r for r in allrows if "vqa" in r]
        self.assertAlmostEqual(
            sum(r["n"] for r in qa) / sum(r["n"] for r in allrows), 0.1, delta=0.002
        )
        w = weights(groups, v)
        nt = sum(r["targets"] for r in qa)
        for key, target in v["loss_mix"].items():
            self.assertAlmostEqual(
                w[key] * sum(r["targets"] for r in qa if r["vqa"] == key) / nt, target
            )
        val = schedule(rows, stage, 4, c, val=True)
        self.assertTrue(all("vqa" not in r and r["val"] for g in val for p in g for r in p or ()))
        with self.assertRaises(ValueError):
            schedule(rows, stage, 4, c, val=True, mixer=Mixer(v, bank))

    def test_ce_and_routes_with_inactive_rank(self):
        rows = [
            dict(targets=5),
            dict(vqa="ground", targets=3, n=33, views=1),
            dict(vqa="sat", targets=2, n=54, views=2),
        ]
        pieces = [dict(input_ids=torch.zeros((1, 80))), {}, {}]
        # The same end token finishes two robot turns and two ordinary answers.
        y = torch.tensor([ACTION_START_ID, 7, 3, THOUGHT_START_ID, 3, 9, 5, 3, 4, 3])
        x = torch.randn(len(y), THOUGHT_START_ID + 1, requires_grad=True)
        w = dict(ground=0.5, sat=2.0)
        m = torch.zeros(10, dtype=torch.float64)
        qa = {k: torch.zeros(5) for k in w}
        loss = mixed_loss(x, y, rows, pieces, w, m, qa)
        self.assertEqual(m[1:4].tolist(), [5, 80, 1])
        self.assertEqual((m[5].item(), m[7].item()), (2, 1))
        self.assertEqual(qa["sat"][1:].tolist(), [2, 54, 1, 1])
        mass = loss_mass([[rows, None]], w)
        self.assertEqual(mass, 10.5)
        (loss / mass).backward()
        orig = x.grad.clone()
        x.grad = None
        token_w = torch.tensor([1.0] * 5 + [0.5] * 3 + [2.0] * 2)
        (F.cross_entropy(x, y, reduction="none").dot(token_w) / token_w.sum()).backward()
        torch.testing.assert_close(x.grad, orig)
        x.grad = None
        mixed_loss(x, y, None, pieces, w, m, qa).backward()
        self.assertEqual(x.grad.abs().max().item(), 0)
        self.assertEqual(m[5].item(), 2)
