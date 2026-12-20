"""Concurrency tests with real Unix sockets, no CUDA or model imports."""

import asyncio
import json
import os
import socket
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_pipeline.__main__ import main
from data_pipeline.build import build_many
from data_pipeline.decoder import serve
from data_pipeline.label import label_many
from data_pipeline.services import ask, collect_many, dispatch, engines
from data_pipeline.verification_pool import verify_many


class SocketTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            with TemporaryDirectory() as d, socket.socket(socket.AF_UNIX) as sock:
                sock.bind(str(Path(d) / "test.sock"))
        except PermissionError:
            raise unittest.SkipTest("The sandbox prohibits Unix sockets")

    async def test_requests_overlap_and_replies_are_routed(self):
        waiting = asyncio.Event()
        release = asyncio.Event()
        ids = set()

        async def infer(uid, item):
            self.assertNotIn(uid, ids)
            ids.add(uid)
            if item == "slow":
                waiting.set()
                await asyncio.wait_for(release.wait(), 4)
            if item == "bad":
                raise ValueError("bad input")
            return item.upper()

        with TemporaryDirectory() as d:
            sock = Path(d) / "engine.sock"
            server = asyncio.create_task(serve(sock, infer, 0, 8))
            try:
                for _ in range(100):
                    if sock.exists():
                        break
                    await asyncio.sleep(0.01)
                slow = asyncio.create_task(
                    asyncio.to_thread(ask, sock, {"batch": ["slow", "pair"]})
                )
                await asyncio.wait_for(waiting.wait(), 2)
                fast = await asyncio.wait_for(asyncio.to_thread(ask, sock, {"batch": ["fast"]}), 2)
                self.assertEqual(fast["replies"], ["FAST"])
                self.assertFalse(slow.done())
                with patch("data_pipeline.decoder.traceback.print_exc"):
                    with self.assertRaisesRegex(RuntimeError, "bad input"):
                        await asyncio.to_thread(ask, sock, {"batch": ["bad"]})
                release.set()
                self.assertEqual((await slow)["replies"], ["SLOW", "PAIR"])
                self.assertEqual(len(ids), 4)
            finally:
                release.set()
                if sock.exists():
                    await asyncio.to_thread(ask, sock, {"stop": True})
                await asyncio.wait_for(server, 3)
            self.assertFalse(sock.exists())


class StageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.envs = [{"DECODE_SOCKET": name} for name in ("first", "second")]

    def test_parallel_readback_keeps_one_processor_per_worker(self):
        shards = {self.root / str(i): [i] for i in range(4)}
        barrier = threading.Barrier(2, timeout=5)
        seen = {}

        def verify(folder, plan, *, allow_empty, processor):
            self.assertEqual(plan, shards[folder])
            self.assertTrue(allow_empty)
            seen[folder] = processor
            barrier.wait()

        with patch.dict(os.environ, STUDENT="local"), patch(
            "data_pipeline.verification_pool.ProcessPoolExecutor",
            side_effect=lambda max_workers, **kw: ThreadPoolExecutor(max_workers),
        ), patch("data_pipeline.verify.verify", verify), patch(
            "data_pipeline.verify.AutoProcessor.from_pretrained", side_effect=[object(), object()]
        ) as load:
            verify_many(shards, 2, allow_empty=True)
        self.assertEqual(seen.keys(), shards.keys())
        self.assertEqual(load.call_count, 2)
        self.assertEqual(len(set(seen.values())), 2)

    def test_readback_propagates_invalid_shard(self):
        folder = self.root / "bad"
        with patch.dict(os.environ, STUDENT="local"), patch(
            "data_pipeline.verify.AutoProcessor.from_pretrained"
        ), patch("data_pipeline.verify.verify", side_effect=AssertionError("invalid frame")):
            with self.assertRaisesRegex(AssertionError, "invalid frame"):
                verify_many({folder: []}, 1)
        self.assertFalse((folder / "verify.json").exists())

    def test_replica_limits(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="4,4"):
            with self.assertRaises(ValueError), engines(True, self.root, 2):
                self.fail()
        barrier = threading.Barrier(4, timeout=3)

        def work(env, job):
            barrier.wait()
            return env["DECODE_SOCKET"]

        self.assertCountEqual(list(dispatch(range(4), work, self.envs, 2)), ["first", "second"] * 2)

    def test_stop_drains_and_resume_uses_only_missing_jobs(self):
        stop = threading.Event()
        seen, ready = [], []
        jobs = [{"key": f"job{i}", "task": "t"} for i in range(4)]

        def write(cmd, **kwargs):
            seen.append(json.loads(cmd[-2])["key"])
            (Path(cmd[-1]) / "generation.json").write_text(
                json.dumps(dict(case=json.loads(cmd[-2])))
            )
            if len(seen) == 2:
                stop.set()

        with patch("data_pipeline.services.subprocess.run", side_effect=write):
            for n in (2, 4, 4):
                collect_many(
                    [(self.root, jobs)],
                    self.root,
                    running=self.envs[:1],
                    concurrency=1,
                    stop=stop.is_set,
                    on_ready=ready.append,
                )
                self.assertEqual(len(seen), n)
                if stop.is_set():
                    self.assertFalse(ready)
                    stop.clear()
        self.assertEqual(ready, [self.root, self.root])
        self.assertEqual(seen, [item["key"] for item in jobs])

    def test_collect_failure_leaves_no_completion_marker(self):
        def fail(cmd, **kwargs):
            (Path(cmd[-1]) / "generation.json").write_text("{}")
            raise RuntimeError("worker died")

        with patch("data_pipeline.services.subprocess.run", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "worker died"):
                collect_many(
                    [(self.root, [{"key": "x", "task": "t"}])], self.root, running=self.envs
                )
        self.assertFalse((self.root / "raw/x/generation.json").exists())

    def make_shard(self, name, keys):
        folder = self.root / name
        folder.mkdir()
        rows = [dict(case=dict(key=key), kind="rua", labels=[]) for key in keys]
        (folder / "replays.json").write_text(json.dumps(dict(records=rows)))
        msg = {"role": "assistant", "content": "<|action_start|>0"}
        rec = dict(messages=[{}, {}, msg, {}, msg])
        (folder / "stage1.jsonl").write_text((json.dumps(rec) + "\n") * len(rows))
        return folder

    @patch.dict(os.environ, ANNOTATOR="test")
    def test_histories_shard_order_and_no_depth_barrier(self):
        folders = [self.make_shard("one", ["a", "b"]), self.make_shard("two", ["c"])]
        c_started = threading.Event()
        order = []

        def request(folder, row, node, prev):
            key = row["case"]["key"]
            if node["tick"] == 2:
                self.assertEqual(prev["caption"], key + "1")
            return key + str(node["tick"]), {}

        def ask(socket, payload):
            (item,) = payload["batch"]
            if item == "a1":
                self.assertTrue(c_started.wait(4))
            if item == "c1":
                c_started.set()
            order.append(item)
            return dict(replies=[dict(text=item, finish="stop")])

        def nodes(row):
            return [dict(tick=i) for i in [1, 2]]

        with patch("data_pipeline.label.ask", side_effect=ask), patch(
            "data_pipeline.label.request", side_effect=request
        ), patch("data_pipeline.label.nodes", side_effect=nodes):
            label_many(folders, self.root, running=self.envs, concurrency=1)
            label_many(folders, self.root, running=self.envs, concurrency=1)
        self.assertEqual(len(order), 6)
        self.assertLess(order.index("b2"), order.index("a1"))
        for folder, keys in zip(folders, ["ab", "c"]):
            meta = json.loads((folder / "manifest.json").read_text())
            for i, (row, key) in enumerate(zip(meta["records"], keys, strict=True), 1):
                self.assertEqual(row["stage2_line"], i)
                self.assertEqual([v["caption"] for v in row["labels"]], [key + "1", key + "2"])

    @patch.dict(os.environ, ANNOTATOR="test")
    def test_label_failure_no_partial_publication(self):
        folder = self.make_shard("failed", ["a", "b"])
        with patch("data_pipeline.label.generate", side_effect=RuntimeError("lost engine")):
            with self.assertRaisesRegex(RuntimeError, "lost engine"):
                label_many([folder], self.root, running=self.envs, concurrency=1)
        self.assertFalse((folder / "manifest.json").exists())
        self.assertFalse((folder / "stage2.jsonl").exists())

    def test_build_interleaves_shards_with_bounded_work_and_stable_rows(self):
        a, b = self.root / "a", self.root / "b"
        a.mkdir()
        b.mkdir()
        plans = {a: [dict(key=k) for k in ("slow", "quick")], b: [dict(key="next")]}
        next_started = threading.Event()
        pools = []

        def pool(n, **kwargs):
            pools.append(n)
            return ThreadPoolExecutor(n)

        def work(job):
            i, c, folder = job
            if c["key"] == "slow":
                self.assertTrue(next_started.wait(3))
            if c["key"] == "next":
                next_started.set()
            return dict(case=c, stage1={"key": c["key"], "index": i})

        with patch("data_pipeline.build.ProcessPoolExecutor", side_effect=pool), patch(
            "data_pipeline.build.worker", side_effect=work
        ) as worker:
            build_many(plans, 2)
            build_many(plans, 2)
        self.assertEqual(worker.call_count, 3)
        self.assertEqual(pools, [2])
        for folder, plan in plans.items():
            rows = json.loads((folder / "replays.json").read_text())["records"]
            self.assertEqual([row["case"] for row in rows], plan)
            lines = (folder / "stage1.jsonl").read_text().splitlines()
            self.assertEqual(
                [json.loads(line)["index"] for line in lines], list(range(1, len(plan) + 1))
            )
            self.assertEqual([row["stage1_line"] for row in rows], list(range(1, len(plan) + 1)))

    def test_build_isolates_engines_and_enforces_global_limit(self):
        jobs = [
            dict(key=str(i), backend="mimicgen", engine=e)
            for i, e in enumerate(("v1", "v2", "v1", "v2"))
        ]
        live = set()
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=3)
        pools = []

        def pool(n, **kwargs):
            p = ThreadPoolExecutor(n, thread_name_prefix="runtime" + str(len(pools)))
            pools.append(p)
            return p

        def work(job):
            _, c, _ = job
            worker = threading.current_thread().name.split("_")[0]
            self.assertEqual(worker, "runtime" + str(int(c["key"]) % 2))
            with lock:
                live.add(c["key"])
                self.assertLessEqual(len(live), 2)
            barrier.wait()
            with lock:
                live.remove(c["key"])
            return dict(case=c, rejected="failed")

        with patch("data_pipeline.build.ProcessPoolExecutor", side_effect=pool), patch(
            "data_pipeline.build.worker", side_effect=work
        ):
            build_many({self.root: jobs}, 2, allow_empty=True)
        self.assertEqual(len(pools), 2)
        self.assertEqual((self.root / "stage1.jsonl").read_bytes(), b"")
        meta = json.loads((self.root / "replays.json").read_text())
        self.assertEqual([r["case"] for r in meta["rejected"]], jobs)

    def test_build_error_does_not_publish_partial_shard(self):
        def work(job):
            if job[0] == 2:
                raise RuntimeError("lost worker")
            return dict(case=job[1], stage1={})

        with patch(
            "data_pipeline.build.ProcessPoolExecutor",
            side_effect=lambda n, **kw: ThreadPoolExecutor(n),
        ), patch("data_pipeline.build.worker", side_effect=work), self.assertRaisesRegex(
            RuntimeError, "lost worker"
        ):
            build_many({self.root: [dict(key="a"), dict(key="b")]}, 1)
        self.assertFalse((self.root / "replays.json").exists())
        self.assertFalse((self.root / "stage1.jsonl").exists())

    def test_cli_shard_group_reuses_each_phase(self):
        folders = [self.root / name for name in ("a", "b")]
        for folder in folders:
            folder.mkdir()
            job = dict(key=folder.name, seed=1, task="libero_goal_t2")
            (folder / "plan.json").write_text(json.dumps([job]))
        args = [
            "data_pipeline",
            "run",
            str(folders[0]),
            "--also",
            str(folders[1]),
            "--replicas",
            "2",
            "--environments",
            "4",
            "--label-concurrency",
            "12",
        ]
        with patch.object(sys, "argv", args), patch("data_pipeline.stream.run") as run:
            main()
        run.assert_called_once()
        shards, _, opts = run.call_args.args
        self.assertEqual(list(shards), folders)
        self.assertEqual((opts.replicas, opts.environments, opts.label_concurrency), (2, 4, 12))

    def test_invalid_result_never_appears_complete(self):
        def bad(cmd, **kwargs):
            (Path(cmd[-1]) / "generation.json").write_text(json.dumps(dict(case={"key": "other"})))

        job = dict(key="x", task="t")
        with patch("data_pipeline.services.subprocess.run", side_effect=bad):
            with self.assertRaisesRegex(ValueError, "Wrong episode"):
                collect_many([(self.root, [job])], self.root, running=self.envs)
        self.assertFalse((self.root / "raw/x/generation.json").exists())
        with self.assertRaisesRegex(ValueError, "Duplicate episode"):
            collect_many([(self.root, [job, job])], self.root, running=self.envs)
        with self.assertRaisesRegex(ValueError, "Duplicate labeling shard"):
            label_many([self.root, self.root], self.root, running=self.envs)

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="4,5")
    def test_other_replica_exits_if_one_startup_fails(self):
        barrier = threading.Barrier(2, timeout=3)
        released = []

        @contextmanager
        def start(teacher, logs, *, devices):
            barrier.wait()
            if devices == ["5"]:
                raise RuntimeError("startup failed")
            try:
                yield {"CUDA_VISIBLE_DEVICES": devices[0]}
            finally:
                released.append(devices[0])

        with patch("data_pipeline.services.services", side_effect=start):
            with self.assertRaisesRegex(RuntimeError, "startup failed"), engines(
                True, self.root, 2
            ):
                self.fail()
        self.assertEqual(released, ["4"])

    @patch.dict(os.environ, ANNOTATOR="test")
    def test_paused_label_skips_partial_shard_and_resumes(self):
        first = self.make_shard("first", ["one"])
        second = self.make_shard("second", ["two", "three"])
        stop = threading.Event()
        seen = []

        def annotate(folder, socket, rows):
            key = rows[0]["case"]["key"]
            seen.append(key)
            if key == "two":
                stop.set()

        with patch("data_pipeline.label.generate", side_effect=annotate):
            label_many(
                [first, second], self.root, running=self.envs[:1], concurrency=1, stop=stop.is_set
            )
            self.assertTrue((first / "manifest.json").is_file())
            self.assertFalse((second / "manifest.json").exists())
            label_many([first, second], self.root, running=self.envs[:1], concurrency=1)
        self.assertEqual(seen, ["one", "two", "two", "three"])
        self.assertTrue((second / "manifest.json").is_file())
