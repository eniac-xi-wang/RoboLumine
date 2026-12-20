"""LIBERO training splits, demonstration metadata and exact reset replay."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from data_pipeline import layout
from data_pipeline.__main__ import validate
from data_pipeline.build import Reject, source
from data_pipeline.offline import align_distractor, instruction
from data_pipeline.simulation import Conversation, collection_budget, protocol
from data_pipeline.teacher import inject, next_reply


class Expansion(unittest.TestCase):
    def test_old_distractor_xml_preserves_physics(self):
        tree = ET.fromstring(
            '<mujoco><mesh file="salad_dressing_1_a.obj" name="salad_dressing_1_mesh" />'
            '<body name="salad_dressing_1_main"><geom mass="0.1" mesh="salad_dressing_1_mesh" />'
            "</body></mujoco>"
        )
        before = ET.tostring(tree)
        align_distractor(tree, "LIVING_ROOM_SCENE4_pick_up_the_salad_dressing.bddl")
        self.assertEqual(ET.tostring(tree), before)
        align_distractor(
            tree, "LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray.bddl"
        )
        self.assertEqual(tree.find("mesh").get("file"), "salad_dressing_1_a.obj")
        self.assertEqual(tree.find("body").get("name"), "new_salad_dressing_1_main")
        self.assertEqual(tree.find(".//geom").get("mass"), "0.1")
        self.assertEqual(tree.find(".//geom").get("mesh"), tree.find("mesh").get("name"))

    def test_partial_drop_never_counts_as_recovery(self):
        robot = SimpleNamespace(grip=object())
        sim = SimpleNamespace(actions=[[0] * 6 + [1]])
        s = SimpleNamespace(step=1, server=SimpleNamespace(sim=sim, robot=robot))
        s.host = SimpleNamespace(_wait=lambda n: None, _gripper=lambda op: None)
        event = inject(s)
        self.assertTrue(event["incomplete"])
        case = dict(key="partial", task="libero_goal_t8", seed=8, recovery=True)
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "raw" / case["key"]
            d.mkdir(parents=True)
            for extra, reason in [
                ({"event": event}, "incomplete_intervention"),
                ({"context_exhausted": True}, "context_exhausted"),
            ]:
                (d / "generation.json").write_text(
                    json.dumps(dict(case=case, success=True, **extra))
                )
                with self.assertRaisesRegex(Reject, reason):
                    source(case, Path(tmp))

    @patch.dict("os.environ", DECODE_SOCKET="unused")
    def test_bounded_context_retry(self):
        convo = Conversation("system", images_max=20, images_low=14)
        pic = np.zeros((32, 32, 3), np.uint8)
        convo.user("task", [convo.picture(pic, "start", pinned=True) for _ in range(2)])
        convo.tool("one", "retain the numerical readings")
        convo.user("trajectory", [convo.picture(pic, "step") for _ in range(8)])
        s = SimpleNamespace(convo=convo, tools=lambda: [], task="test")
        too_long = RuntimeError("maximum context length exceeded by input tokens")
        with patch("data_pipeline.teacher.ask", side_effect=[too_long, dict(replies=["reply"])]):
            self.assertEqual(next_reply(s), "reply")
        self.assertEqual((convo.images_max, convo.images_low), (20, 14))
        self.assertEqual(convo.live_counts()[0], 4)
        self.assertEqual(convo.messages[2]["content"], "retain the numerical readings")
        self.assertEqual(
            [
                p["_picture"]
                for m in convo.messages
                if isinstance(m["content"], list)
                for p in m["content"]
                if "_picture" in p
            ],
            [1, 2, 9, 10],
        )
        with patch("data_pipeline.teacher.ask", side_effect=too_long):
            self.assertIsNone(next_reply(s))
        mm = RuntimeError(
            "The decoder prompt (length 25084) is longer than the maximum model length of 24576."
        )
        with patch("data_pipeline.teacher.ask", side_effect=mm):
            self.assertIsNone(next_reply(s))
        with patch("data_pipeline.teacher.ask", side_effect=RuntimeError("engine failed")):
            with self.assertRaisesRegex(RuntimeError, "engine failed"):
                next_reply(s)

    def test_scene_prefix(self):
        self.assertEqual(
            instruction("libero_90/LIVING_ROOM_SCENE10_pick_up_the_milk.bddl"), "pick up the milk"
        )
        self.assertEqual(
            instruction("libero_90/STUDY_SCENE2_pick_up_a_book.bddl"), "pick up a book"
        )
        self.assertEqual(instruction("libero_goal/open_the_drawer.bddl"), "open the drawer")

    def test_recovery_budget(self):
        task = "libero_spatial_t4"
        case = dict(
            key="fresh", task=task, seed=6001, recovery=True, layout="sampled", recovery_steps=400
        )
        validate([case])
        self.assertEqual(protocol.official_steps("libero_90_t89"), 400)
        self.assertEqual(protocol.official_steps(task), 220)
        with self.assertRaises(RuntimeError):
            with collection_budget(case):
                self.assertEqual(protocol.official_steps(task), 400)
                self.assertEqual(protocol.official_steps("libero_object_t1"), 280)
                raise RuntimeError("construction failed")
        self.assertEqual(protocol.official_steps(task), 220)
        for bad in [
            dict(recovery=False),
            dict(recovery_steps=521),
            dict(recovery_steps=0),
            dict(layout="other"),
            dict(recovery_steps=True),
        ]:
            with self.assertRaises(ValueError):
                validate([{**case, **bad}])

    def test_bddl_layout(self):
        model = SimpleNamespace(
            body_pos=np.arange(6, dtype=float).reshape(2, 3),
            body_quat=np.arange(8, dtype=float).reshape(2, 4),
        )
        env = SimpleNamespace(
            env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=model))),
            get_sim_state=lambda: np.arange(10, dtype=float),
            set_init_state=lambda x: x,
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.json"
            self.assertIsNone(layout.capture_path.get())
            with layout.capture(path):
                self.assertEqual(layout.capture_path.get(), path)
                layout.bind(env, path)
                state = env.set_init_state(None)
            self.assertIsNone(layout.capture_path.get())
            checksum = layout.digest(path)
            env.set_init_state = lambda x: x
            env.get_sim_state = lambda: np.full(10, -1.0)
            layout.bind(env, path, checksum)
            for _ in range(2):
                model.body_pos.fill(-1)
                model.body_quat.fill(-1)
                np.testing.assert_array_equal(state, env.set_init_state(None))
                np.testing.assert_array_equal(model.body_pos.ravel(), np.arange(6))
                np.testing.assert_array_equal(model.body_quat.ravel(), np.arange(8))
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "checksum"):
                layout.bind(env, path, checksum)
