"""Contract between the native RoboCasa session, raw collection and the fixed-arm builder."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from data_pipeline import build, intent, recipe, services, teacher
from data_pipeline.__main__ import validate
from data_pipeline.casa import command
from data_pipeline.casa_teacher import KitchenSession, record_command
from data_pipeline.simulation import system_prompt
from rua_harness.errors import Refused


class CasaTeacherTest(unittest.TestCase):
    def setUp(self):
        self.case = dict(key="scene", task="OpenDrawer", backend="robocasa", runtime="/sim", seed=0)

    def test_fixed_profiles(self):
        for mode, cams in [
            ("fixed_two", ("left", "wrist")),
            ("fixed_three", ("left", "right", "wrist")),
        ]:
            job = dict(self.case, casa_mode=mode)
            validate([job])
            s = KitchenSession(job)
            self.assertEqual(s.cams, cams)
            self.assertEqual(s.reply_budget, 40)
            self.assertEqual(s.open_args()["split"], "pretrain50")
            self.assertNotIn("drive", s.host_class.public)
            self.assertFalse(teacher.allow("robot.drive(0.1)", mode))
            self.assertTrue(teacher.allow("robot.rim_pick(target)", mode))
            self.assertTrue(teacher.allow("robot.push_arc(center, 0.1)", mode))
            p = intent.instruction(s.prompt())
            self.assertIn("start frame", p)
            self.assertIn(intent.RULE, p)
            self.assertNotIn("robot.drive", p)
            self.assertEqual("'right'" in p, "right" in cams)
            if "right" not in cams:
                with self.assertRaisesRegex(Refused, "camera must be"):
                    s.check_cam("robot0_agentview_right")
        self.assertEqual(KitchenSession(self.case).casa_mode, "fixed_two")
        self.assertFalse(teacher.allow("robot.rim_pick(target)"))

    def test_recipe_can_select_teacher_views(self):
        s = dict(
            kind="rua",
            backend="robocasa",
            runtime="/sim",
            tasks=["CloseToasterOvenDoor"],
            seeds={"fixed": [0, 1]},
            recovery=False,
            casa_mode="fixed_three",
        )
        ((job, _),) = list(recipe.inputs(s))
        self.assertEqual(job["casa_mode"], "fixed_three")

    def test_context_selected_once_for_mixed_shards(self):
        short = {"task": "libero_goal_t0"}
        self.assertEqual(services.teacher_options([short]), {})
        self.assertEqual(services.teacher_options(iter([short, self.case])), {"context": 65536})

    def test_mobile_is_diagnostic_only(self):
        mobile = dict(self.case, casa_mode="mobile")
        s = KitchenSession(mobile)
        self.assertEqual(s.prompt(), system_prompt("robocasa"))
        self.assertIn("drive", s.host_class.public)
        self.assertTrue(teacher.allow("robot.drive(0.1)", s.casa_mode))
        with self.assertRaisesRegex(ValueError, "stationary"):
            validate([mobile])
        with self.assertRaisesRegex(build.Reject, "mobile_diagnostic_only"):
            build.source(mobile, None)

    @patch.dict("os.environ", DECODE_SOCKET="unused")
    def test_decoder_retry_does_not_spend_a_turn(self):
        s = SimpleNamespace(convo=SimpleNamespace(messages=[]), tools=lambda: [], task="OpenDrawer")
        bad = dict(replies=[dict(finish="error", tokens=0)])
        ok = dict(replies=[dict(finish="stop", tokens=80)])
        with patch("data_pipeline.teacher.ask", side_effect=[bad, ok]) as send:
            self.assertEqual(teacher.next_reply(s), ok["replies"][0])
            self.assertEqual(send.call_args_list[0], send.call_args_list[1])
        with patch("data_pipeline.teacher.ask", return_value=bad) as send:
            with self.assertRaisesRegex(RuntimeError, "Persistent teacher decoder error"):
                teacher.next_reply(s)
            self.assertEqual(send.call_count, 2)

    def test_stationary_is_lossless(self):
        a = command(np.linspace(-1, 1, 7))
        np.testing.assert_array_equal(command(record_command(a, False)), a)
        for j in range(7, 12):
            bad = a.copy()
            bad[j] += 0.01
            with self.assertRaisesRegex(ValueError, "base or torso"):
                record_command(bad, False)
            np.testing.assert_array_equal(record_command(bad, True), bad)
        for invalid in (a[:7], np.full(12, np.nan)):
            with self.assertRaises(ValueError):
                record_command(invalid, True)
