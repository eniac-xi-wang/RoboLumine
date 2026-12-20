"""Optional CPU integration test. Run as a module with a local RUA YAML recipe."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from data_pipeline import build, camera, codec, online, recipe, refine
from data_pipeline.refine.physics import Branch


def check(case):
    build.cpu_init()
    from data_pipeline import simulation

    camera.install(dict(mode="fixed", yaw=12))
    with simulation.collection_budget(case):
        q = simulation.sim.LiberoSim(
            case["task"], profile="libero", camera_config="native", camera_view="native"
        )
    try:
        q.fresh_grip = q.rs.robots[0].gripper.current_action.copy()
        q.reset(case["seed"])
        q.actions = []
        simulation.control.Robot(q)
        initial = online.scene_hash(q)
        obs = q.observe()
        frame = build.image(q.rs.sim, getattr(q, "render_cams", None))
        assert set(obs["images"]) == {"agentview", "wrist"}
        controls = np.repeat(
            np.array([[0, 0.25, -0.125, 0, 0.1, 0, -1], [-0.2, 0, 0, 0, 0, 0.1, 1]]), 4, axis=0
        )
        gain = np.array([0.9] * 3 + [1] * 3)
        ep = refine.Episode(
            q,
            dict(case, gain=gain),
            camera.fingerprint(q),
            controls,
            dict(pad=0, tokens=[[0] * 7] * 2),
        )
        codec.set_gain(gain, ep)
        branch = Branch(ep)
        state = branch.save()

        def run(step):
            out = []
            for u in controls:
                step(u)
                out.append(np.r_[ep.d.qpos, ep.d.qvel])
            return np.array(out)

        reference = run(q.step)
        for _ in range(2):
            branch.load(state)
            np.testing.assert_array_equal(reference, run(branch.step))
        ep.reset()
        assert initial == online.scene_hash(q)
        assert frame == build.image(q.rs.sim, getattr(q, "render_cams", None))
        np.testing.assert_array_equal(reference, run(q.step))
        print("PASS", case["backend"], case["task"], case["seed"], flush=True)
    finally:
        q.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, nargs="?", default=Path(__file__).parents[1] / "configs/rua_pilot.yaml"
    )
    parser.add_argument("--case", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        check(json.loads(args.case))
        return
    sources = recipe.read_config(args.config)["sources"]
    for source in sources.values():
        if source["kind"] == "rua" and source.get("backend", "libero") != "libero":
            job, _ = next(recipe.inputs(source))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "data_pipeline.tests.check_scenes",
                    "--case",
                    json.dumps(job),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
