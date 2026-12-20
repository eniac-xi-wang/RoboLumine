"""Portable checks for retiming, protected windows, physics fallback and replay provenance."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from data_pipeline import build, codec, offline, refine
from data_pipeline.refine.audit import reconstruct
from data_pipeline.refine.events import relation_roles, timeline
from data_pipeline.refine.plan import rel
from data_pipeline.refine.replay import pair
from data_pipeline.refine.sparsify import sparsify
from data_pipeline.refine.windows import FIELDS, metrics, propose, windows


class Refinement(unittest.TestCase):
    def setUp(self):
        self.raw = np.zeros((100, 7))
        self.raw[:, 6] = -1
        self.raw[21:66, 6] = 1
        self.raw[13:49, 0] = 0.17
        self.gain = np.array([0.9, 1, 1, 1, 1, 1])
        self.base = offline.encode(self.raw, self.gain, lock_first="until_effect")
        self.t = np.array(self.base["tokens"])
        self.locked = refine.locked_prefix(self.t, self.gain, "until_effect")
        self.data = dict(
            a=self.raw,
            tokens=self.t,
            pad=self.base["pad"],
            native_horizon=400,
            dynamic=np.array([], int),
            rigid=[],
            cuts=[],
            pos=np.zeros((100, 1, 3)),
            contact=np.zeros((100, 1, 1), bool),
            cloud=None,
            group=None,
        )

    def test_gain_prefix_and_retimed_gripper(self):
        line = timeline(self.data, self.gain, self.locked)
        self.assertGreater(self.locked, 1)
        np.testing.assert_array_equal(line.ticks[: self.locked], self.t[: self.locked])
        self.assertEqual(line.source[-1], len(self.raw))
        self.assertTrue(np.all(np.diff(line.source) > 0))
        np.testing.assert_allclose(line.edges[codec.edges(line.ticks)], codec.edges(self.raw))
        self.assertEqual(len(line.source), 4 * len(line.ticks))
        self.data["native_horizon"] = 4 * (len(self.t) + 1)
        self.assertEqual(len(timeline(self.data, self.gain, self.locked).ticks), len(self.t))

    def test_relative_frame_and_roles(self):
        a, b, shift = np.eye(3)
        A, B, Q = Rotation.random(3, random_state=6).as_matrix()
        for left, right in zip(rel(a, A, b, B), rel(Q @ a + shift, Q @ A, Q @ b + shift, Q @ B)):
            np.testing.assert_allclose(left, right, atol=1e-12)
        span = dict(obj=2, goal=1, start=15, touch=17, lift=21, engage=56, stop=64)
        roles = relation_roles(np.array([1, 10, 19, 26, 60, 69]), [span])
        self.assertEqual(roles[:, 2].tolist(), [0, 1, 2, 3, 4, 0])

    def test_mask_decision_and_final_ticks(self):
        masked = [7, 8, 9, 10, 11, 12]
        bounds = refine.boundaries(self.t, [14, 59, 100], self.base["pad"], masked)
        for width in (3, 5):
            for lo, hi in windows(len(self.t), width, bounds, self.locked):
                self.assertGreaterEqual(lo, self.locked)
                self.assertLessEqual(hi, len(self.t) - 2)
                self.assertFalse(set(range(lo + 1, hi + 1)).intersection(masked))
                self.assertFalse(any(lo < cut < hi for cut in (4, 15, 16)))

    def test_proposals_never_trade_chatter_for_sparsity(self):
        rng = np.random.default_rng(624)
        count = 0
        for _ in range(12):
            t = rng.integers(-4, 5, (10, 7))
            t[:, 6] = 0
            for item in propose(t, 2, 7):
                count += 1
                new = t.copy()
                new[2:7] = item.commands
                self.assertFalse((t.any(1) & ~new.any(1)).any())
                np.testing.assert_array_equal(t[:, 6], new[:, 6])
                self.assertTrue(all(metrics(new)[f] <= metrics(t)[f] for f in (*FIELDS, "ids")))
        self.assertGreater(count, 0)

    def test_last_feasible_edit_can_follow_a_large_settled_error(self):
        # The intermediate program must still pass both releases.
        t = np.zeros((18, 7), int)
        t[:, 6] = -1
        t[1::2, 0] = 1
        src = dict(original=t, n=len(t), bounds=[], locked=0)

        def outcome(score):
            return "pass", dict(path_score=1, settled=dict(early=score, whole=1))

        with patch("data_pipeline.refine.sparsify.Physics") as sim:
            sim.return_value.test.side_effect = [outcome(20), outcome(12)] + [outcome(17)] * 16
            selected, edits, _ = sparsify(None, src)
        self.assertEqual(len(edits), 2)
        self.assertLess(metrics(selected)["ids"], metrics(t)["ids"])
        np.testing.assert_array_equal(selected[-2:], t[-2:])

    def fixture(self):
        e = dict(hit=True, stable=True, n=73, first=73, tail=[0] * 6 + [1] * 6)
        w = dict(e, n=76)
        audit = dict(
            method="base",
            base_sha256=codec.sha(self.t),
            locked=self.locked,
            source_at_tick=refine.grid(self.t, self.base["pad"], len(self.raw)).tolist(),
            input=self.t.tolist(),
            edits=[],
            attempts=0,
            fallback=None,
            early=e,
            whole=w,
            before=metrics(self.t[:19]),
            after=metrics(self.t[:19]),
            final_sha256=codec.sha(self.t),
        )
        return dict(
            case=dict(offline="demo", lock_first="until_effect"),
            gain=self.gain,
            refinement=audit,
            cuts=[],
            masked_ticks=[],
            control_steps=73,
            test="post_success",
            neutral_steps=0,
        )

    def test_reconstruction_rejects_altered_records(self):
        self.assertEqual(reconstruct(self.fixture(), self.raw, self.base), self.t.tolist())
        for change in (
            lambda a: a["whole"]["tail"].__setitem__(-1, 0),
            lambda a: a["source_at_tick"].__setitem__(2, 0),
            lambda a: a["input"][0].__setitem__(0, 2),
            lambda a: a.update(locked=0),
            lambda a: a.update(final_sha256="bad"),
        ):
            row = self.fixture()
            change(row["refinement"])
            with self.assertRaises(AssertionError):
                reconstruct(row, self.raw, self.base)

    def test_cached_frames_and_releases_come_from_two_fresh_replays(self):
        steps = []
        d = SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1), site_xpos=np.zeros((1, 3)))

        def reset():
            steps.append(0)
            d.qpos.fill(0)

        def step(u):
            steps[-1] += 1
            d.qpos[:] = steps[-1]

        env = SimpleNamespace(
            env=SimpleNamespace(ignore_done=False), step=step, check_success=lambda: steps[-1] >= 5
        )
        q = SimpleNamespace(
            env=env, reset=reset, horizon=20, site=0, d=d, pose=lambda: (None, None, 0)
        )
        with patch("data_pipeline.refine.replay.Branch") as branch, patch(
            "data_pipeline.refine.replay.snapshot", side_effect=lambda q: steps[-1]
        ):
            branch.return_value.save.side_effect = lambda: steps[-1]
            early, whole, trace = pair(q, np.zeros((2, 7), int))
            self.assertEqual((early["n"], whole["n"]), (5, 8))
            self.assertTrue(early["stable"] and whole["stable"])
            self.assertEqual(steps, [17, 20])
            self.assertEqual(trace.released, {"early": 17, "whole": 20})
            self.assertEqual(trace.checkpoints, [0, 4, 8])
            self.assertEqual([f[0] for f in trace.frames], [4, 8])
            self.assertEqual(trace.states[:, 0].tolist(), list(range(1, 9)))
            _, _, final = pair(q, np.zeros((2, 7), int), capture=False)
            self.assertEqual(steps, [17, 20, 17, 20])
            self.assertFalse(final.checkpoints or final.frames or final.released)
            branch.assert_called_once_with(q)

    def test_reused_model_restores_reset_flags_on_error(self):
        env = SimpleNamespace(deterministic_reset=False)

        def reset():
            self.assertTrue(env.deterministic_reset)
            raise RuntimeError("bad reset")

        env.reset = reset
        with self.assertRaisesRegex(RuntimeError, "bad reset"):
            offline.reset_model(env, {}, True)
        self.assertFalse(env.deterministic_reset)

    def test_teacher_cannot_be_retimed(self):
        q = SimpleNamespace(tokens=self.t, pad=3, a=self.raw, rua=True)
        with patch.object(refine, "pair", return_value=({"stable": False}, {}, None)), patch.object(
            refine, "plan"
        ) as replan:
            with self.assertRaises(refine.RecodeFailure):
                refine.select(q, self.data, 0)
            replan.assert_not_called()

    def test_divergent_prediction_rejects_only_that_demo(self):
        q = SimpleNamespace(tokens=self.t, pad=3, a=self.raw, rua=False, reset=lambda: None)
        missed = ({"stable": False, "hit": False}, {}, None)
        states = np.zeros((4, 2))
        predicted = states.copy()
        predicted[-1, 0] = 0.12
        hit = ({"stable": True}, {"stable": True}, SimpleNamespace(states=states))
        with patch.object(refine, "pair", side_effect=[missed, hit, missed, hit]), patch.object(
            refine, "plan", side_effect=[(self.t, None, predicted), (self.t, None, states)]
        ):
            with self.assertRaisesRegex(refine.RecodeFailure, "offline_prediction_diverged"):
                refine.select(q, self.data, 0)
            self.assertEqual(refine.select(q, self.data, 0)[0], "relative")

    def test_reject_replay_with_changed_initial_state(self):
        q = SimpleNamespace(rua=False, env=None, x={}, init="original")
        with patch.object(build.sources, "reset", return_value="different"):
            with self.assertRaisesRegex(refine.RecodeFailure, "offline_reset_mismatch"):
                refine.Episode.reset(q)

    def test_dual_replay_must_match_even_if_both_succeed(self):
        hit = {"hit": True, "stable": True}
        with patch(
            "data_pipeline.refine.replay.verify",
            side_effect=[(hit, np.zeros((1, 4))), (hit, np.ones((2, 4)))],
        ):
            with self.assertRaisesRegex(refine.RecodeFailure, "dual_replay_diverged"):
                pair(SimpleNamespace(rua=False), self.t)

    def test_offline_randomization_error_rejects_only_placement_failures(self):
        err = type("RandomizationError", (Exception,), {"__module__": "robosuite.utils.errors"})
        case = {"backend": "pro2", "offline": "demo.hdf5"}
        for message in ("Cannot place all objects ):", "Failed to reset after 10 placement attempts"):
            with patch.object(build, "from_demo", side_effect=err(message)):
                self.assertEqual(build.package(1, case, None)["rejected"], "offline_placement_failed")
        with patch.object(build, "from_demo", side_effect=err("Unknown problem")):
            with self.assertRaises(err):
                build.package(1, case, None)
        with patch.object(build, "from_demo", side_effect=ValueError("Cannot place all objects")):
            with self.assertRaises(ValueError):
                build.package(1, case, None)

    def test_perturbation_placement_rejections_are_scoped_to_pro2(self):
        err = type(
            "PerturbationValidationError",
            (RuntimeError,),
            {"__module__": "libero.libero.envs.nonphysical_perturbations"},
        )
        case = {"backend": "pro2", "offline": "demo.hdf5"}
        for message in (
            "No collision-clear workspace position",
            "S04 swap for 'plate_1'/'akita_black_bowl_1' has no collision-clear placement",
            "S04 grounded swap for 'a'/'b' has no collision-clear placement",
            "S10 clutter asset 'a' has no collision-clear support position",
            "D06 injected distractor initial pose is not collision-clear",
            "No collision-free D20 robot displacement satisfies the configured limits",
        ):
            with self.subTest(message=message), patch.object(build, "from_demo", side_effect=err(message)):
                self.assertEqual(build.package(1, case, None)["rejected"], "pro2_placement_failed")
                with self.assertRaises(err):
                    build.package(1, dict(case, backend="libero"), None)
        for message in ("Unknown mechanism", "No collision geometry found for 'plate_1'"):
            with patch.object(build, "from_demo", side_effect=err(message)):
                with self.assertRaises(err):
                    build.package(1, case, None)
        with patch.object(
            build,
            "from_demo",
            side_effect=RuntimeError("Perturbation S01 makes the task successful at reset"),
        ):
            self.assertEqual(build.package(1, case, None)["rejected"], "pro2_initially_successful")

    def test_full_program_failure_restores_unedited_plan(self):
        row = self.fixture()["refinement"]
        e, w = row["early"], row["whole"]
        q = SimpleNamespace(
            tokens=self.t,
            gain=self.gain,
            horizon=400,
            cuts=[100],
            pad=self.base["pad"],
            a=self.raw,
            rua=True,
            reset=lambda: None,
        )
        new = self.t.copy()
        new[10, 0] = 0
        with patch.object(refine, "ref_data", return_value=self.data), patch.object(
            refine, "pair", return_value=(e, w, None)
        ), patch.object(refine, "sparsify", return_value=(new, [{}], 1)):
            t, audit = refine.optimize(q, "until_effect", program=lambda t: False)
        self.assertEqual(t, self.t.tolist())
        self.assertEqual(audit["fallback"], "program")
        self.assertEqual(audit["edits"], [])
