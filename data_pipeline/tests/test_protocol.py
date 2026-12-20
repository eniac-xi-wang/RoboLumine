"""The new writer and the offline migration must produce the same immutable example."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data_pipeline.convert import convert, convert_reply, hashes
from data_pipeline.format import record
from data_pipeline.label import mixed
from data_pipeline.protocol import ACTION_START, THOUGHT_START, decode_reply, encode_reply, VERSION


class StudentProtocol(unittest.TestCase):
    def test_reply(self):
        row = [2, 0, -3, 0, -4, 0, 1]
        action = ACTION_START + "X+2Z-3ry-4G+1"
        caption = "The rim is close. Lower the cup."
        self.assertEqual(encode_reply(row), action)
        self.assertEqual(encode_reply(row, caption), THOUGHT_START + caption + action)
        self.assertEqual(decode_reply(encode_reply(row, caption)), (caption, row))
        self.assertEqual(convert_reply("X+2 Z-3 Ry-4 G+1"), action)
        self.assertEqual(convert_reply("0"), ACTION_START + "0")
        for bad in (
            "X+2",
            action + action,
            "<think>x</think>" + action,
            THOUGHT_START + " " + action,
            THOUGHT_START + "x" + THOUGHT_START + action,
            ACTION_START + "X+1 Z+1",
            ACTION_START + "G+2",
            ACTION_START + "Rx+2",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode_reply(bad)

    def test_offline_and_writer(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            src, dst = root / "v1", root / "v2"
            frames = src / "shard" / "frames"
            frames.mkdir(parents=True)
            names = ["frames/a.png", "frames/b.png"]
            for name in names:
                (src / "shard" / name).touch()
            r = dict(
                case={"key": "test"},
                task="Move",
                paths=names,
                masked_ticks=[1],
                labels=[dict(tick=2, caption="Reach.")],
                tokens=[[0] * 7, [1, 0, 0, 0, -2, 0, 0]],
            )
            (src / "shard" / "manifest.json").write_text(json.dumps(dict(records=[r])))
            case = dict(
                key="test",
                folder="shard",
                stage1=1,
                stage2=1,
                stage1_merged_line=1,
                stage2_merged_line=1,
                ticks=2,
                supervised_ticks=1,
            )
            (src / "accepted.json").write_text(json.dumps([case]))
            for name in ("recipe.json", "status.json"):
                (src / name).write_text("{}")
            paths = ["shard/" + name for name in names]
            pure = record(r["task"], paths, r["tokens"], [1])
            old = json.loads(json.dumps(pure))
            old["messages"][0]["content"] = "old"
            old["messages"][2]["content"] = "0"
            old["messages"][4]["content"] = "X+1 Ry-2"
            (src / "stage1.jsonl").write_text(json.dumps(old) + "\n")
            old["messages"][4]["content"] = "<think>\nReach.\n</think>\n\nX+1 Ry-2"
            (src / "stage2.jsonl").write_text(json.dumps(old) + "\n")
            before = hashes(src)
            convert(src, dst)
            self.assertEqual(before, hashes(src))
            self.assertEqual(json.loads((dst / "protocol.json").read_text())["protocol"], VERSION)
            self.assertEqual(json.loads((dst / "stage1.jsonl").read_text()), pure)
            self.assertEqual(json.loads((dst / "stage2.jsonl").read_text()), mixed(pure, r))
            self.assertTrue((dst / paths[0]).samefile(src / paths[0]))
            with self.assertRaises(FileExistsError):
                convert(src, dst)
            with self.assertRaises(FileExistsError):
                convert(src, src)
