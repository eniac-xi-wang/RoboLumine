"""Exercise planning, refill, rejection, deduplication and publication without CUDA."""

from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from data_pipeline import mix, recipe, offline
from data_pipeline.__main__ import validate
from data_pipeline.camera import offsets
from data_pipeline.codec import encode_actions
from data_pipeline.format import record
from data_pipeline.label import mixed


def config():
    with patch.dict(os.environ, TOOLARM_EXTERNAL="/tmp/fake"):
        return recipe.read_config(Path(__file__).parents[1] / "configs/train.yaml")


class RecipeTest(unittest.TestCase):
    def test_default_targets_and_reproducibility(self):
        c = config()
        rows = [r for n in c["sources"] for r in recipe.slots(c, n)]
        self.assertEqual(len(rows), 16000)
        self.assertEqual(len({r["slot"] for r in rows}), len(rows))
        self.assertEqual(
            Counter(r["cell"] for r in rows), dict(native=4000, gain=4000, view=4000, both=4000)
        )
        self.assertEqual(
            Counter(r["gain_type"] for r in rows if r["gain_type"]),
            dict(uniform=4000, xyz=2400, mixed=1600),
        )
        self.assertEqual(
            Counter(r["view_type"] for r in rows if r["view_type"]),
            dict(left=2400, right=2400, sway=1600, jump=800, wrist=800),
        )
        c["sources"]["rua"].update(
            count=11, batch=8, tasks={"libero_goal": [0]}, seeds={"fixed": [5, 15]}
        )
        used = set()
        jobs, n = recipe.plan(c, "rua", used, set(), 0)
        self.assertEqual(n, 10)
        self.assertEqual(jobs, recipe.plan(c, "rua", set(), set(), 0)[0])
        retry, n = recipe.plan(c, "rua", used, {s["slot"] for j, s in jobs[:4]}, 1)
        self.assertEqual(n, 2)
        self.assertFalse(set(s["slot"] for j, s in jobs[:4]) & set(s["slot"] for j, s in retry))
        self.assertEqual(len(used), 10)
        for j, s in jobs + retry:
            self.assertEqual(j["view"] != "native", s["cell"] in ("view", "both"))
            self.assertEqual(j["gain"] != [1] * 6, s["cell"] in ("gain", "both"))

    def test_shared_initial_command(self):
        a = np.zeros((32, 7))
        a[:, 0] = 0.43
        a[8:16, 6] = 1
        for origin in ["offline", "rua"]:
            if origin == "offline":
                stream = a.copy()
                stream[stream[:, 6] == 0, 6] = -1

                def run(g, lock):
                    return offline.encode(stream, g, lock_first=lock)["tokens"]

            else:

                def run(g, lock):
                    return encode_actions(a, [32], g, lock_first=lock)["tokens"]

            nominal = run([1] * 6, False)
            changed = run([2] * 6, False)
            locked = run([2] * 6, True)
            self.assertNotEqual(nominal[0], changed[0])
            self.assertEqual(locked[0], nominal[0])
            self.assertNotEqual(locked[1:], nominal[1:])
            self.assertEqual([x[-1] for x in locked], [x[-1] for x in nominal])

    def test_wait_for_real_control_effect(self):
        a = np.zeros((36, 7))
        a[:4, 4] = 0.155
        a[4:, 0] = 0.43
        gain = [2, 1, 1, 1, 1, 1]
        unit = encode_actions(a, [36], [1] * 6)["tokens"]
        locked = encode_actions(a, [36], gain, lock_first="until_effect")["tokens"]
        self.assertEqual(unit[:2], locked[:2])
        self.assertNotEqual(unit[2:], locked[2:])
        self.assertEqual(
            encode_actions(a, [36], [1, 3, 1, 1, 1, 1], lock_first="until_effect")["tokens"], unit
        )

    def test_view_and_source_validation(self):
        job = dict(key="a", offline="milk", seed=0, lock_first=True, gain=[0.9] * 6)
        view = dict(mode="jump", yaw=-18, start=13)
        validate([dict(job, view=view)])
        self.assertEqual(offsets(view, 12), (0, 0, 0))
        self.assertEqual(offsets(view, 13), (-18, 0, 0))
        self.assertAlmostEqual(offsets(dict(mode="sway", yaw=12, period=80, phase=0), 20)[0], 12)
        for override in [
            dict(view=dict(view, yaw=0)),
            dict(view=dict(view, start=-1)),
            dict(view=dict(view, start=3.2)),
            dict(view=dict(view, yaw=float("nan"))),
            dict(lock_first=1),
            dict(gain=[0] * 6),
            dict(root="relative"),
            dict(backend="missing"),
        ]:
            with self.assertRaises(ValueError):
                validate([{**job, **override}])

    def test_pro2_manifest_split_and_fingerprint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            c = config()
            s = c["sources"]["pro2"]
            s.update(root=temp, index="index", tasks={"libero_object": [7]})
            base = dict(
                suite="libero_object",
                task="task_7",
                case="S01",
                seed=12,
                init_state_id=10,
                keep_without_declared_fanout=True,
                hdf5_path="data.hdf5",
                fingerprint="orig",
            )
            (root / "data.hdf5").touch()
            records = [
                dict(base, demo=f"data/demo_{k}", **extra)
                for k, extra in enumerate(
                    [
                        {},
                        {},
                        dict(keep_without_declared_fanout=False),
                        dict(task="task_8"),
                        dict(init_state_id=41),
                        dict(case="D16"),
                        dict(hdf5_path="absent.hdf5"),
                    ]
                )
            ]
            (root / "index").write_text("".join(json.dumps(r) + "\n" for r in records))
            self.assertEqual(len(list(recipe.inputs(s))), 2)
            jobs, n = recipe.plan(c, "pro2", set(), set(), 0)
            self.assertEqual(n, 1)
            self.assertEqual(jobs[0][0]["reference"]["init"], 10)

    def test_refill_and_export(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            c = config()
            c["sources"] = {
                "rua": dict(
                    c["sources"]["rua"],
                    count=2,
                    batch=2,
                    shard=2,
                    tasks={"libero_goal": [0]},
                    seeds={"fixed": [5, 14]},
                )
            }
            mix.initialize(root, c)
            with self.assertRaises(ValueError):
                mix.initialize(root, dict(c, seed=42))

            def finish(d, ids):
                jobs = mix.load(d / "plan.json")
                records = []
                text = []
                for i, (raw, cmd) in enumerate(ids, 1):
                    name = f"frames/{i}.png"
                    (d / "frames").mkdir(exist_ok=True)
                    (d / name).touch()
                    text.append(json.dumps(record("test", [name], [[0] * 7])) + "\n")
                    records.append(
                        dict(
                            case=jobs[i - 1],
                            tokens=[[0] * 7],
                            masked_ticks=[],
                            stage1_line=i,
                            stage2_line=i,
                            init="initial",
                            source_sha256=raw,
                            cmd_sha256=cmd,
                        )
                    )
                mix.write(
                    d / "manifest.json",
                    dict(
                        records=records,
                        rejected=[dict(case=j, rejected="physics") for j in jobs[len(ids) :]],
                    ),
                )
                for stage in ("stage1", "stage2"):
                    replies = text if stage=="stage1" else [
                        json.dumps(mixed(json.loads(t), {"labels":[{"tick":1,"caption":"Reach."}]}))+"\n"
                        for t in text
                    ]
                    (d / (stage + ".jsonl")).write_text("".join(replies))
                mix.write(
                    d / "verify.json",
                    dict(
                        manifest_sha256=mix.checksum(d / "manifest.json"),
                        **{
                            s: dict(sha256=mix.checksum(d / (s + ".jsonl")))
                            for s in ("stage1", "stage2")
                        },
                    ),
                )

            for i, ids in enumerate(
                [[], [("r", "c"), ("r", "different")], [("new", "c")], [("new", "new")]]
            ):
                used, filled, pending, info = mix.scan(root, c)
                self.assertFalse(info["complete"])
                mix.next_round(root, c, ["rua"], used, filled)
                pending = mix.scan(root, c)[2]
                self.assertEqual(len(pending), 1)
                d = next(iter(pending))
                finish(d, ids)
            used, filled, pending, info = mix.scan(root, c)
            self.assertEqual(info["reasons"], {"physics": 2, "duplicate": 2})
            self.assertTrue(info["complete"])
            self.assertEqual(info["stage2"], 2)
            mix.export(root, filled)
            for row in (root / "stage2.jsonl").read_text().splitlines():
                path = json.loads(row)["messages"][1]["content"][1]["image"]
                self.assertTrue((root / path).exists())
            (d / "stage1.jsonl").write_text("mutated")
            with self.assertRaisesRegex(ValueError, "Changed after verification"):
                mix.scan(root, c)


if __name__ == "__main__":
    unittest.main()
