"""Ensure the teacher's tool output respects decision boundaries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from data_pipeline.label import nodes


def cell(begin, end, intent, calls, feedback):
    return dict(
        summary=dict(begin=begin, end=end, intent=intent),
        operations=[dict(code="", calls=calls, feedback=feedback)],
        response=f"<parameter=intent>\n{intent}\n</parameter>",
    )


class TestDecisions(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.row = dict(
            source=str(self.folder / "actions.npy"),
            pad=0,
            tokens=[[0] * 7] * 12,
            masked_ticks=[],
            protected=[],
        )
        states = [dict(step=i, tcp=[0.1, 0.1, 0.2], width=0.02) for i in range(1, 49)]
        (self.folder / "states.json").write_text(json.dumps(states))
        self.query = cell(0, 0, "Find it.", [], "arm: grasp point (0.100, 0.100, 0.200)")
        self.move = dict(name="goto", args="None, by=(0, 0, 0.1), dry_run=False")

    def extract(self, *cells):
        (self.folder / "trace.json").write_text(json.dumps([self.query, *cells]))
        return list(nodes(self.row))

    def test_query_in_motion_group(self):
        calls = [self.move, dict(name="look", args=""), dict(name="gripper", args="'open'")]
        first = cell(0, 8, "Move up.", calls, "Move: ok\nSpot (0.321, 0.456, 0.123)\nGrip: open")
        second = cell(8, 16, "Raise.", [self.move], "Move: ok")
        a, b = self.extract(first, second)
        self.assertEqual([a["tick"], b["tick"]], [1, 3])
        self.assertEqual([cmd["jaw"] for cmd in a["targets"]], [0, -1])
        self.assertNotIn("points", a["sensor"])
        self.assertEqual(b["sensor"]["points"], [[0.321, 0.456, 0.123]])

    def test_masked_plan_only_in_next_teacher_context(self):
        self.row.update(masked_ticks=[3, 4, 5, 6, 7, 8], protected=[(9, 29)])
        first = cell(0, 9, "Reach.", [self.move], "Move: ok")
        masked = cell(29, 35, "Adjust.", [self.move], "Move: ok")
        last = cell(35, 44, "Lift.", [self.move], "Move: ok")
        a, b = self.extract(first, masked, last)
        self.assertEqual([a["tick"], b["tick"]], [1, 9])
        self.assertEqual(b["previous_drafts"], ["Adjust."])
        self.assertEqual(b["lead_steps"], 3)

    def test_failed_detection_then_multiple_array_targets(self):
        failed = "Thing 'fruit'  NOT FOUND: retry"
        seen = "Thing#2 'item'  center (0.652, -0.101, 0.049)  top 0.080  size 0.060×0.057×0.061"
        lookup = cell(0, 0, "Locate.", [], failed + "\n" + seen)
        lookup["operations"][0][
            "code"
        ] = "item = robot.measure('fruit')\nitem = robot.measure('item')"
        calls = [
            dict(
                name="goto",
                args="(<array () float64>, <array () float64>, 0.05), grip='close', dry_run=False",
            ),
            dict(name="goto", args="(<array () float64>, <array () float64>, 0.27), dry_run=False"),
        ]
        move = cell(0, 12, "Lift.", calls, "Move: ok\n" + seen.replace("0.652", "0.999"))
        move["operations"][0][
            "code"
        ] = """p = np.array(item.center)
target = (p[0], p[1], 0.05)
m = robot.goto(target, grip='close')
if m.ok:
    print(robot.goto((target[0], target[1], 0.27)))
"""
        (node,) = self.extract(lookup, move)
        self.assertEqual(len(node["sensor"]["regions"]), 1)
        self.assertEqual(
            [item["xyz"] for item in node["targets"]],
            [[0.652, -0.101, 0.05], [0.652, -0.101, 0.27]],
        )
        self.assertEqual(node["targets"][0]["jaw"], 1)
        self.assertNotIn("0.999", json.dumps(node))
        move["operations"][0]["calls"] = calls[1:]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.extract(lookup, move)

    def test_home_uses_only_initial_pose_and_pre_motion_base(self):
        self.query["operations"][0][
            "feedback"
        ] = "Start pose of the arm: grasp point (0.100, 0.100, 0.200) pitch 72 yaw 7 roll 6"
        path = self.folder / "states.json"
        states = json.loads(path.read_text())
        states[7]["base"] = [0.05, 0.08, 90]
        states[8]["base"] = [1.0, 1.0, 0]
        path.write_text(json.dumps(states))
        first = cell(0, 8, "Reach.", [self.move], "Move: ok")
        go_home = dict(name="home", args="")
        last = cell(
            8, 16, "Return.", [go_home], "Home: arm home\narm: grasp point (0.955, 0.955, 0.955)"
        )
        _, node = self.extract(first, last)
        self.assertEqual(
            node["targets"][0],
            dict(xyz=[-0.05, 0.18, 0.2], pitch=72, yaw=97, roll=6, jaw=0, delta=[-0.15, 0.08, 0.0]),
        )
        last["operations"][0]["calls"] = [self.move, go_home]
        _, combined = self.extract(first, last)
        self.assertEqual(combined["targets"][1]["xyz"], node["targets"][0]["xyz"])
        self.assertEqual(combined["targets"][1]["delta"], [-0.15, 0.08, -0.1])
        self.assertNotIn("0.955", json.dumps(combined))

    def test_level_depth_warning_preserves_slots_without_using_surface_as_object(self):
        from data_pipeline.feedback import feedback

        readings = (
            "arm: grasp point (0.100, 0.100, 0.200)\n"
            "Thing#5 'lid'  ⚠ its depth points lie level with the surface around it (z 0.920): "
            "it is flat  center (0.380, 0.575, 0.920)  top 0.921  size 0.015×0.014×0.001\n"
            "Thing#6 'handle'  center (0.500, 0.000, 1.000)  top 1.050  size 0.100×0.100×0.100"
        )
        slots = []
        sensor = feedback(readings, 0, [], measurements=slots)
        self.assertIsNone(slots[0])
        self.assertEqual(slots[1][0], 6)
        self.assertEqual(sensor["regions"], [slots[1]])
        wall = readings.replace("level with the surface around it", "on the surface behind it")
        self.assertEqual(feedback(wall, 0, []), sensor)
