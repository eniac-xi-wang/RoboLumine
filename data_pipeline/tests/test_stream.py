"""Integration tests for refill, the global CPU budget and one service lifetime per phase."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch
import numpy as np

from data_pipeline import build, mix, recipe, stream, label
from data_pipeline.format import record
from data_pipeline.__main__ import validate
from data_pipeline.casa import command


class StreamTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = SimpleNamespace(
            workers=2, drain_workers=3, replicas=1, environments=1, label_concurrency=4
        )

    def config(self):
        return dict(
            seed=3,
            cells=dict(native=1),
            lock_first=False,
            views={},
            gains={},
            sources=dict(
                online=dict(
                    kind="rua",
                    count=2,
                    batch=2,
                    shard=1,
                    seeds=dict(fixed=[0, 7]),
                    recovery=False,
                    tasks={"libero_goal": [0]},
                )
            ),
        )

    def test_idle_oversampling_shares_slots_and_stops_after_first_usable_result(self):
        c = self.config()
        c["sources"]["online"].update(batch=10, seeds={"fixed": [0, 20]})
        refill = mix.Refill(self.root, c, ["online"], set(), {}, {}, None, oversample=True)
        initial = refill.enqueue("online")
        extra = refill.fill_idle(4)
        self.assertEqual(len(extra), 4)
        self.assertEqual(sorted(refill.reserved.values()), [3, 3])
        self.assertEqual(len(refill.used), 6)
        self.assertFalse(refill.fill_idle(0))
        # The same reservations are restored without generating duplicate parents.
        used, filled, pending, _ = mix.scan(self.root, c)
        refill = mix.Refill(self.root, c, ["online"], used, filled, pending, None, oversample=True)
        self.assertFalse(refill.enqueue("online"))

        def complete(folder, plan, error=None):
            case, = plan
            row = dict(case=case, init=case["key"], cmd_sha256="a", source_sha256="b")
            with patch("data_pipeline.label.decision_group", return_value=([], error)):
                refill(folder, {"records": [row]})

        first, second = initial.items()
        complete(*first, error="unsupported_trace: ValueError")
        self.assertFalse(refill.done)
        complete(*second)
        self.assertEqual(len(refill.done), 1)
        following = refill.fill_idle(2)
        self.assertEqual(len(following), 2)
        for folder, plan in following.items():
            self.assertNotIn(plan[0]["key"].rsplit("-", 1)[0], refill.done)
        for folder, plan in {**extra, **following}.items():
            complete(folder, plan)
        self.assertEqual(len(refill.done), 2)
        self.assertFalse(refill.fill_idle(64))
        self.assertEqual(refill.active["online"], 0)

    def test_idle_oversampling_respects_attempt_cap(self):
        c = self.config()
        c["sources"]["online"].update(batch=3, count=1)
        refill = mix.Refill(self.root, c, ["online"], set(), {}, {}, 1, oversample=True)
        initial = refill.enqueue("online")
        self.assertEqual(len(refill.fill_idle(64)), 2)
        self.assertFalse(refill.fill_idle(64))
        refill(next(iter(initial)), {"records": []})
        self.assertFalse(refill.fill_idle(64))

    def test_one_remaining_slot_fills_all_environments_and_exports_once(self):
        c = self.config()
        c["sources"]["online"].update(count=1, batch=6)
        self.args.replicas = 2
        self.args.environments = 3
        refill = mix.Refill(self.root, c, ["online"], set(), {}, {}, None, oversample=True)
        initial = refill.enqueue("online")
        barrier = threading.Barrier(6, timeout=5)
        launched = []

        @contextmanager
        def engines(*args):
            yield ["first", "second"]

        def episode(env, item):
            launched.append(env)
            barrier.wait()

        def worker(job):
            _, case, _ = job
            return dict(
                case=case, init=case["key"], source_sha256="a", cmd_sha256="b",
                tokens=[[0] * 7], masked_ticks=[], stage1=record("Move", ["frame.png"], [[0]*7]),
            )

        with patch("data_pipeline.services.engines", engines), patch(
            "data_pipeline.services.episode", episode
        ), patch(
            "data_pipeline.build.ProcessPoolExecutor",
            side_effect=lambda n, **kw: ThreadPoolExecutor(n),
        ), patch("data_pipeline.build.worker", worker), patch(
            "data_pipeline.label.decision_group", return_value=([{}], None)
        ):
            shards = stream.collect_build(initial, self.root, self.args, refill=refill)
        self.assertCountEqual(launched, ["first", "second"] * 3)
        for folder in shards:
            meta = mix.load(folder / "replays.json")
            (folder / "frame.png").touch()
            meta["records"][0]["labels"] = [{"tick":1, "caption":"Reach."}]
            label.publish(folder, meta)
            mix.write(folder / "verify.json", dict(
                manifest_sha256=mix.checksum(folder / "manifest.json"),
                stage1=dict(sha256=mix.checksum(folder / "stage1.jsonl")),
                stage2=dict(sha256=mix.checksum(folder / "stage2.jsonl")),
            ))
        _, filled, _, status = mix.scan(self.root, c)
        self.assertTrue(status["complete"])
        self.assertEqual(status["reasons"], {"surplus": 5})
        mix.export(self.root, filled)
        self.assertEqual(len(mix.load(self.root / "accepted.json")), 1)

    def test_refill_reuses_engines_preserves_slots_and_deduplicates(self):
        c = self.config()
        refill = mix.Refill(self.root, c, ["online"], set(), {}, {}, None)
        initial = refill.enqueue("online")
        first = [j[0]["key"] for j in initial.values()]
        launches = []
        episodes = []
        released = threading.Event()
        built = threading.Event()

        @contextmanager
        def engines(teacher, *args):
            self.assertTrue(teacher)
            launches.append(teacher)
            yield [{}]
            released.set()

        def episode(env, item):
            episodes.append(item[1]["key"])
            if len(episodes) == 2:
                self.assertTrue(built.wait(3), "Replay blocked on later RUA episodes")

        def worker(job):
            _, case, _ = job
            key = case["key"]
            if key == first[0]:
                built.set()
                return dict(case=case, rejected="physics")
            # First successful replacement duplicates the already accepted parent.
            tag = "dup" if len(episodes) < 4 else key
            return dict(
                case=case, kind="rua", init="x", cmd_sha256=tag, source_sha256=tag, stage1={}
            )

        def label(shards, *args, **kw):
            self.assertTrue(released.is_set())
            self.assertEqual(len(shards), 4)
            launches.append(False)
            for d in shards:
                kw["on_ready"](d)

        with patch("data_pipeline.services.engines", engines), patch(
            "data_pipeline.services.episode", episode
        ), patch(
            "data_pipeline.build.ProcessPoolExecutor",
            side_effect=lambda n, **kw: ThreadPoolExecutor(n),
        ), patch(
            "data_pipeline.build.worker", worker
        ), patch(
            "data_pipeline.label.label_many", label
        ), patch(
            "data_pipeline.verify.verify"
        ) as verify, patch.dict(
            os.environ, STUDENT="fake"
        ), patch(
            "data_pipeline.verify.AutoProcessor.from_pretrained"
        ) as processor:
            stream.run(initial, self.root, self.args, refill=refill, allow_empty=True)
            self.assertEqual(verify.call_count, 4)
            processor.assert_called_once()
        self.assertEqual(launches, [True, False])
        self.assertEqual(len(set(episodes)), 4)
        self.assertEqual(len(refill.done), 2)
        self.assertEqual(len(refill.used), 4)
        # Completed replays can be consumed after an interruption without a GPU.
        used, filled, pending, _ = mix.scan(self.root, c)
        resume = mix.Refill(self.root, c, ["online"], used, filled, pending, None)
        with patch("data_pipeline.services.engines") as never:
            stream.collect_build(pending, self.root, self.args, refill=resume, allow_empty=True)
            never.assert_not_called()
        self.assertEqual(resume.done, refill.done)

    def test_concurrent_offline_and_online_global_cap(self):
        a, b = self.root / "a", self.root / "b"
        a.mkdir()
        b.mkdir()
        plan = {
            a: [dict(key=str(i), offline="milk") for i in range(4)],
            b: [dict(key="online", task="libero_goal_t0")],
        }
        live = set()
        lock = threading.Lock()
        first = threading.Event()
        started = threading.Event()
        queued = threading.Event()
        order = []
        self.args.drain_workers = 2

        @contextmanager
        def engines(*args):
            self.assertTrue(first.wait(3), "Offline work blocked on startup")
            yield [{}]

        def episode(*args):
            started.set()

        def work(item):
            _, job, _ = item
            with lock:
                order.append(job["key"])
                live.add(job["key"])
                self.assertLessEqual(len(live), 2)
            if "offline" in job:
                first.set()
                self.assertTrue(started.wait(3))
                if job["key"] == "0":
                    self.assertTrue(queued.wait(3))
            else:
                queued.set()
            with lock:
                live.remove(job["key"])
            return dict(case=job, rejected="test")

        with patch("data_pipeline.services.engines", engines), patch(
            "data_pipeline.services.episode", episode
        ), patch(
            "data_pipeline.build.ProcessPoolExecutor",
            side_effect=lambda n, **kw: ThreadPoolExecutor(n),
        ), patch(
            "data_pipeline.build.worker", work
        ):
            stream.collect_build(plan, self.root, self.args, allow_empty=True)
        self.assertIn("online", order)
        self.assertEqual([r["case"] for r in build.read(a / "replays.json")["rejected"]], plan[a])

    def test_bounds_and_parent_identity(self):
        c = self.config()
        s = c["sources"]["online"]
        s.update(backend="pro2", runtime="/tmp/test", variants=["S01", "D01"])
        self.assertEqual(len(recipe.candidates(c, "online", set())), 14)
        s["seeds"] = {"sampled": [0, 3]}
        with self.assertRaises(ValueError):
            list(recipe.inputs(s))
        job = dict(
            key="x",
            task="stack_d0",
            seed=1,
            backend="mimicgen",
            instruction="stack",
            root="/data",
            runtime="/deps",
        )
        validate([job])
        for kw in [dict(task="../oops"), dict(instruction=""), dict(root="relative")]:
            with self.assertRaises(ValueError):
                validate([dict(job, **kw)])
        self.assertEqual(command(np.ones(7)).tolist(), [1] * 7 + [0] * 4 + [-1])
        with self.assertRaises(ValueError):
            command(np.ones(12))

    def test_pending_reservations_and_explicit_attempt_limit(self):
        c = self.config()
        refill = mix.Refill(self.root, c, ["online"], set(), {}, {}, 1)
        initial = refill.enqueue("online")
        for d in initial:
            self.assertFalse(refill(d, dict(records=[])))
        used, filled, pending, _ = mix.scan(self.root, c)
        resume = mix.Refill(self.root, c, ["online"], used, filled, pending, None)
        self.assertFalse(resume.enqueue("online"))
        d = next(iter(pending))
        retry = resume(d, dict(records=[]))
        (job,) = next(iter(retry.values()))
        self.assertEqual(job["key"].rsplit("-", 1)[0], pending[d][0]["key"].rsplit("-", 1)[0])
        self.assertNotEqual(job["key"], pending[d][0]["key"])

    def test_label_starts_without_waiting_for_offline_build(self):
        a, b = self.root / "cached", self.root / "offline"
        a.mkdir()
        b.mkdir()
        old = dict(key="x", task="libero_goal_t0")
        demo = dict(key="off", offline="milk")
        build.publish(a, [dict(case=old, rejected="fixture")], True)
        started = threading.Event()

        def work(item):
            self.assertTrue(started.wait(3))
            return dict(case=item[1], rejected="fixture")

        def label(shards, *args, **kw):
            self.assertEqual(list(shards), [a])
            self.assertFalse((b / "replays.json").exists())
            started.set()
            kw["on_ready"](a)

        with patch("data_pipeline.services.engines") as never, patch(
            "data_pipeline.build.ProcessPoolExecutor",
            side_effect=lambda n, **kw: ThreadPoolExecutor(n),
        ), patch("data_pipeline.build.worker", work), patch(
            "data_pipeline.label.label_many", label
        ), patch(
            "data_pipeline.verify.verify"
        ) as verify, patch.dict(
            os.environ, STUDENT="fake"
        ), patch(
            "data_pipeline.verify.AutoProcessor.from_pretrained"
        ):
            stream.run({a: [old], b: [demo]}, self.root, self.args, allow_empty=True)
            self.assertEqual({call.args[0] for call in verify.call_args_list}, {a, b})
            never.assert_not_called()

    def test_mimicgen_only_needs_initial_state(self):
        import json
        import h5py
        from data_pipeline.online import mimic_scene

        ctrl = dict(
            type="OSC_POSE",
            control_delta=True,
            input_min=-1,
            input_max=1,
            output_max=[0.05] * 3 + [0.5] * 3,
            output_min=[-0.05] * 3 + [-0.5] * 3,
        )
        env = dict(robots=["Panda"], control_freq=20, controller_configs=ctrl)
        with h5py.File(self.root / "stack_d0.hdf5", "w") as file:
            g = file.create_group("data")
            g.attrs["env_args"] = json.dumps(dict(env_kwargs=env))
            demo = g.create_group("demo_2")
            demo.attrs["model_file"] = "<scene/>"
            demo.create_dataset("states", data=np.array([[0.0, 1.0, 2.0]]))
        spec = dict(
            kind="rua",
            backend="mimicgen",
            tasks=["stack_d0"],
            seeds={"fixed": [0, 4]},
            root=str(self.root),
            runtime=str(self.root),
            instructions={"stack_d0": "Stack"},
            recovery=False,
        )
        ((job, _),) = list(recipe.inputs(spec))
        self.assertEqual(job["seed"], 2)
        scene = mimic_scene(job)
        np.testing.assert_array_equal(scene["init"], [0.0, 1.0, 2.0])
        self.assertEqual(scene["goal"], "Stack")
        self.assertNotIn("a", scene)

    def test_failed_stream_shard_remains_resumable(self):
        folder = self.root / "fail"
        folder.mkdir()
        job = dict(key="raw", task="libero_object_t0")
        released = threading.Event()

        @contextmanager
        def engines(*args):
            try:
                yield [{}]
            finally:
                released.set()

        with patch("data_pipeline.services.engines", engines), patch(
            "data_pipeline.services.episode", side_effect=RuntimeError("lost teacher")
        ):
            with self.assertRaisesRegex(RuntimeError, "lost teacher"):
                stream.collect_build({folder: [job]}, self.root, self.args, allow_empty=True)
        self.assertTrue(released.is_set())
        self.assertFalse((folder / "replays.json").exists())
