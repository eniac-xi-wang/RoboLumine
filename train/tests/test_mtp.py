"""MTP must never predict into the next trajectory or train on masked history."""

import unittest
import torch

from data_pipeline.protocol import ACTION_START_ID as ACT, THOUGHT_START_ID as THINK
from train.mtp import layout

FRAME = [61, 62, 63, 64]
SYSTEM = [61, 11, 12, 13]


def piece(body, old=(), active=True):
    ids = SYSTEM + list(old) + FRAME
    reply = [THINK] + list(body) + [ACT, 40, 41] if body else [ACT, 40, 41]
    labels = [-100] * len(ids) + (reply if active else [-100] * len(reply))
    return {"input_ids": torch.tensor([ids + reply]), "labels": torch.tensor([labels])}


class MTPTest(unittest.TestCase):
    def test_packing(self):
        a = piece([21, 22], FRAME + [THINK, 98, ACT, 47])
        b = piece([23])
        batch = layout([a, piece([79], active=False), piece([]), b], FRAME)
        self.assertEqual(batch.targets, [21, 22, ACT, 23, ACT])
        ids = torch.cat([v["input_ids"][0] for v in (a, piece([79], active=False), piece([]), b)])
        idx, take, targets, cu, _ = batch.tensors("cpu")
        self.assertEqual(cu.tolist(), [0, 9, 17])
        self.assertEqual(ids[idx[take] + 1].tolist(), [THINK, 21, 22, THINK, 23])
        self.assertEqual(ids[idx[take] + 2].tolist(), targets.tolist())
        self.assertEqual(idx[:6].tolist(), [0, 1, 2, 12, 13, 14])
        self.assertEqual(idx[9].item(), len(ids) - b["input_ids"].numel())

    def test_empty_or_inactive(self):
        for batch in [layout([piece([])], FRAME), layout([piece([61])], FRAME, False)]:
            self.assertEqual(batch.targets, [])
            _, _, targets, cu, _ = batch.tensors("cpu")
            self.assertEqual(targets.tolist(), [-100])
            self.assertEqual(cu.tolist(), [0, 1])

    def test_masked_or_missing_boundary(self):
        for pos in [-3, -4]:
            p = piece([19, 20])
            p["labels"][0, pos] = -100
            with self.assertRaises(ValueError):
                layout([p, piece([24])], FRAME)

    def test_causality(self):
        one = piece([71, 72])
        two = piece([99, 72])
        a, b = (layout([p], FRAME) for p in (one, two))
        self.assertNotEqual(a.targets[0], b.targets[0])
        for row in a.hidden[: a.take[0] + 1]:
            self.assertTrue(
                torch.equal(one["input_ids"][0, row : row + 2], two["input_ids"][0, row : row + 2])
            )


class ExportTest(unittest.TestCase):
    def test_publish_error_reaches_all_ranks(self):
        from pathlib import Path
        from unittest.mock import patch
        import train.checkpoint as ck

        with patch.object(ck, "get_model_state_dict", return_value={}), patch.object(
            ck, "_publish", side_effect=ValueError("invalid MTP tensor")
        ), patch.object(ck.dist, "get_rank", return_value=0), patch.object(
            ck.dist, "broadcast_object_list"
        ) as notify:
            with self.assertRaisesRegex(RuntimeError, "invalid MTP tensor"):
                ck.export(Path("."), 1, {}, None)
            self.assertIn("invalid MTP tensor", notify.call_args.args[0][0])
