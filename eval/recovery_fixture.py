"""Physical regression only. Replay a known validation episode at its recorded intervention tick."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
from .evaluate import episode, intervention
from train.index import DEFAULT, config, read_index, save


def fixture(c):
    index = read_index(c)
    root = Path(c["dataset"])
    for a in json.loads((root / "accepted.json").read_bytes()):
        if a["source"] != "recovery" or a["cell"] != "native":
            continue
        rs = json.loads((root / a["folder"] / "manifest.json").read_bytes())["records"]
        r = next(x for x in rs if x["case"]["key"] == a["key"])
        if not index["initial"][r["init"]] or r["case"]["seed"] >= 50:
            continue
        masked = [r["tokens"][i - 1] for i in r["masked_ticks"]]
        if [x[-1] for x in masked] == [
            intervention(i)[-1] for i in range(c["evaluation"]["recovery_ticks"])
        ]:
            return r
    raise ValueError("No matching native validation fixture")


class Replay:
    def __init__(self, r):
        self.r = r
        self.t = 0

    def start(self, task):
        assert self.r["task"].strip() == task.strip()

    def act(self, frame, forced):
        a = self.r["tokens"][self.t]
        self.t += 1
        if forced is not None:
            assert forced[-1] == a[-1]  # preserve the recorded B+2 arm residuals
        return dict(action=a, plan=False)

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    c = config(args.config)
    r = fixture(c)
    case = r["case"]
    tick = r["masked_ticks"][0] - 1
    # Isolate forced action, post-drop recovery and the terminal test from trigger timing.
    with patch("eval.evaluate.drop_ready", lambda t, h, c: t == tick and h > c["lift_cm"]):
        out = episode(Replay(r), c["evaluation"], case["task"], case["seed"], "recovery", {})
    assert out["init"] == r["init"] and out["trigger"] == tick
    print(out["task"], tick, out["steps"], out["drop_cm"], out["success"])
    assert out["success"] and abs(out["drop_cm"] - r["b2_drop_cm"]) < 1e-3
    save(args.out, dict(kind="replay", result=out))


if __name__ == "__main__":
    main()
