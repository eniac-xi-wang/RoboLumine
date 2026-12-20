"""Regression checks on RUA tool boundaries without loading a model."""

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from data_pipeline import simulation as runner


class Sim:
    def __init__(self, limit=5):
        self.steps = 0
        self.success = False
        self.horizon = limit
        self.actions = []

    @property
    def over(self):
        return self.success or self.steps >= self.horizon

    def status(self):
        return dict(step=self.steps, over=self.over, success=self.success)


def original(q, u):
    q.steps += 1
    q.success = bool(u[0])
    return not q.over


class TestTerminal(TestCase):
    def execute(self, goals, limit=5):
        q = Sim(limit)

        def cell(code):
            for target in goals:
                if not runner.keep(q, np.r_[target, np.zeros(6)]):
                    break

        s = SimpleNamespace(
            kernel_run=cell,
            server=SimpleNamespace(sim=q),
            status=q.status(),
            finished=False,
            placement_finish=None,
        )
        with patch.object(runner, "step_original", original):
            runner.finish_program(s, "")
        self.assertIsNone(q.program_goals)
        self.assertEqual(q.steps, len(q.actions))
        return s, q

    def test_external_placement_can_release_on_the_next_call(self):
        q = Sim()
        q.backend = "liberopro"
        s = SimpleNamespace(
            server=SimpleNamespace(sim=q),
            status=q.status(),
            finished=False,
            placement_finish=None,
            kernel_run=lambda grip: runner.keep(q, np.r_[1, np.zeros(5), grip]),
        )
        with patch.object(runner, "step_original", original):
            runner.finish_program(s, 1)
            self.assertFalse(q.over or s.finished)
            runner.finish_program(s, -1)
            self.assertTrue(q.success and s.finished)
            self.assertEqual(q.steps, 2)

    def test_midrun_recovery(self):
        s, q = self.execute([0, 1, 0, 1, 1], 7)
        self.assertEqual(s.placement_finish["first"], 2)
        self.assertEqual(q.steps, 5)
        self.assertTrue(s.finished and q.success)

    def test_no_sticky_success(self):
        s, q = self.execute([1, 1, 0])
        self.assertTrue(s.finished)
        self.assertFalse(s.status["success"])

    def test_budget(self):
        s, q = self.execute([1, 0, 1, 1], 2)
        self.assertTrue(s.placement_finish["at_limit"])
        self.assertEqual(q.steps, 2)
        self.assertFalse(q.success)

    def test_without_goal(self):
        s, q = self.execute([0, 0, 0])
        self.assertFalse(s.finished)
        self.assertIsNone(s.placement_finish)


if __name__ == "__main__":
    main()
