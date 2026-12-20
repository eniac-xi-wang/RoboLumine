"""Deterministic checks that do not start model servers."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from data_pipeline.__main__ import validate
from data_pipeline.build import Reject, decode, mask_ticks, source
from data_pipeline.camera import offsets
from data_pipeline.codec import GripperAlignmentError, encode_actions
from data_pipeline.format import parse, record, sparse
from data_pipeline.intent import fields
from data_pipeline.label import generate, mixed, request
from data_pipeline.teacher import allow
from data_pipeline.teacher import parse as parse_teacher


class Pipeline(unittest.TestCase):
    def test_plan(self):
        plan = json.loads((Path(__file__).parents[1] / "example.json").read_text())
        validate(plan)
        for bad in (
            plan * 2,
            [dict(plan[0], task="libero_goal_t1")],
            [dict(plan[2], gain=[1] * 5)],
            [dict(plan[2], view="side")],
            [dict(plan[0], offline="../milk.hdf5")],
            [dict(plan[2], key="../unsafe")],
        ):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_grid(self):
        self.assertEqual(mask_ticks([(81, 101)], 2, 60), [21, 22, 23, 24, 25, 26])
        self.assertEqual(mask_ticks([(82, 102)], 2, 60), [22, 23, 24, 25, 26])
        self.assertEqual(mask_ticks([], 0, 6), [])

    def test_sparse(self):
        for v in ([0] * 7, [-1, 3, 0, 4, 0, -4, 1]):
            self.assertEqual(parse(sparse(v)), v)
        for s in ("G+2", "X+1 X+1", "Z-3 Y+1", "X+0", "X+5", "", "0 "):
            with self.assertRaises(ValueError):
                parse(s)

    def test_gain_codebook(self):
        a = np.zeros((16, 7))
        a[:, 0] = 0.34
        a[4:12, 6] = 1
        z = encode_actions(a, [16], [2, 1, 1, 1, 1, 1])
        # 0.34 is exactly the second translation level under gain 2.
        self.assertEqual([row[0] for row in z["tokens"]], [2] * 4)
        np.testing.assert_array_equal(decode(z["tokens"]) * [2, 1, 1, 1, 1, 1, 1], a)

    def test_partial_grip_not_resampled(self):
        a = np.zeros((32, 7))
        a[4:12, 6] = 1
        a[16:24, 6] = [1, -1] * 4
        with self.assertRaises(GripperAlignmentError):
            encode_actions(a, [32], [1] * 6)

    def test_reject_incomplete_intervention(self):
        job = {"key": "short", "task": "libero_goal_t6", "seed": 0, "recovery": True}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "raw/short"
            d.mkdir(parents=True)
            (d / "generation.json").write_text(json.dumps(dict(case=job, success=False)))
            with self.assertRaisesRegex(Reject, "teacher_failed"):
                source(job, Path(tmp))

    def test_one_plan_per_group(self):
        reply = """<tool_call><function=python><parameter=intent>Lift it.</parameter>
<parameter=code>robot.gripper('close')
robot.goto(by=(0,0,0.1))</parameter></function></tool_call>"""
        _, calls = parse_teacher(reply)
        self.assertEqual(len(calls), 1)
        self.assertEqual(fields(calls)["intent"], "Lift it.")
        self.assertTrue(allow(calls[0]["function"]["arguments"]["code"]))
        self.assertFalse(allow("import pathlib"))
        self.assertFalse(allow("print(robot.__dict__)"))

    def test_camera_schedule(self):
        self.assertEqual(offsets("jump", 19), (0, 0, 0))
        self.assertEqual(offsets("jump", 20), (25, 0, 0))
        self.assertEqual(offsets("minus", 0), (-25, 0, 0))
        self.assertEqual(offsets("wrist", 0), (0, 15, 5))

    @patch("data_pipeline.label.pictures", return_value=[])
    def test_numeric_request_and_history(self, _pictures):
        node = dict(
            intent="Reach for it.", tick=2, sensor={"xyz": [1.0, 2.0, 3.0]}, targets=[{"jaw": 0}]
        )
        prev = dict(node, tick=1, caption="I can see it.")
        row = dict(task="Lift the block", case={"key": "SECRET"}, gain=[4] * 6, success=True)
        _, audit = request(None, row, node, prev)
        text = " ".join(audit["parts"])
        self.assertIn(prev["caption"], text)
        self.assertIn(node["intent"], text)
        self.assertNotIn("SECRET", text)
        self.assertNotIn("success", text)
        self.assertNotIn("gain", text)

    @patch("data_pipeline.label.ask")
    @patch("data_pipeline.label.request", return_value=({}, {}))
    @patch("data_pipeline.label.nodes")
    def test_bad_reply_does_not_create_partial_mixed_record(self, nodes, req, ask):
        nodes.return_value = [dict(tick=1), dict(tick=2)]
        ask.side_effect = [
            dict(replies=[dict(text="Reach.", finish="stop")]),
            dict(replies=[dict(text="Lift", finish="length")]),
        ]
        row = dict(case={"key": "a"}, labels=[])
        generate(None, None, [row])
        self.assertEqual(row["labels"], [])
        self.assertEqual(row["label_error"], "malformed_reply")
        self.assertEqual(req.call_args.args[3]["caption"], "Reach.")

    def test_mixed_preserves_mask_and_original(self):
        pure = record("Lift it", ["a", "b"], [[0] * 7, [1] + [0] * 6])
        pure["messages"][2]["loss"] = 0
        row = dict(labels=[dict(tick=2, caption="Reach.")])
        result = mixed(pure, row)
        self.assertEqual(result["messages"][4]["content"], "<|thought_start|>Reach.<|action_start|>X+1")
        self.assertEqual(pure["messages"][4]["content"], "<|action_start|>X+1")
        self.assertEqual(result["messages"][2], pure["messages"][2])
        with self.assertRaises(AssertionError):
            mixed(pure, dict(labels=[dict(tick=1, caption="Bad")]))
