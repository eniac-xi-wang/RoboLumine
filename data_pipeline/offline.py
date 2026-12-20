"""Offline LIBERO. Reset from demonstration state and encode only the OSC commands."""

import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np

from .codec import GripperAlignmentError, edges, expand, levels, match, sha
from .terminal import check_open, passed

data = Path(os.environ["TOOLARM_SHARED"]) / "datasets/libero"
names = [
    "libero_object/pick_up_the_milk_and_place_it_in_the_basket_demo.hdf5",
    "libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5",
]
suites = dict(zip(["milk", "drawer"], names))


def read(suite, i, root=data):
    with h5py.File(root / suites.get(suite, suite), "r") as f:
        g = f["data"]
        r = g[f"demo_{i}"]
        title = json.loads(g.attrs["problem_info"])["language_instruction"]
        x = dict(
            a=r["actions"][:].astype(np.float64),
            init=r.attrs["init_state"],
            xml=r.attrs["model_file"],
            states=r["states"][:],
            goal=title,
            bddl=g.attrs["bddl_file_name"].split("bddl_files/")[-1],
            id=f"{suite}-{i:02d}",
        )
    assert np.array_equal(x["states"][0], x["init"]) and x["a"].shape == (len(x["states"]), 7)
    assert np.allclose(np.diff(x["states"][:, 0]), 0.05)
    return x


def align_distractor(tree, bddl):
    # Two living-room exports used the earlier salad bottle as a distractor.
    # Match the installed BDDL identifiers, retaining all original mesh files,
    # mass and contact geometry. Never rename the task's target bottle.
    if Path(bddl).stem not in {
        "LIVING_ROOM_SCENE4_pick_up_the_black_bowl_on_the_left_and_put_it_in_the_tray",
        "LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray",
    }:
        return
    if tree.find(".//body[@name='salad_dressing_1_main']") is None:
        return
    assert tree.find(".//body[@name='new_salad_dressing_1_main']") is None
    for element in tree.iter():
        for key, value in element.attrib.items():
            if key != "file" and value.startswith("salad_dressing_1_"):
                element.set(key, "new_" + value)


def adapted_xml(source, bddl="", *, extra_roots=None):
    import robosuite

    tree = ET.fromstring(source)
    align_distractor(tree, bddl)
    roots = {"/robosuite/": Path(robosuite.__file__).parent, "/chiliocosm/assets/": data / "assets"}
    # MimicGen assets also contain a nested models/robosuite/ path.
    roots = {**(extra_roots or {}), **roots}
    for el in tree.findall(".//*[@file]"):
        file = el.attrib["file"]
        key = next((k for k in roots if k in file), None)
        if key is None:
            raise ValueError(f"Unmapped asset path: {file}")
        # Some exports use .../robosuite/robosuite/models/... (repository + package).
        p = (roots[key] / file.rsplit(key, 1)[-1]).resolve()
        assert p.is_relative_to(roots[key].resolve()) and p.is_file(), p
        el.set("file", str(p))
    return ET.tostring(tree, encoding="unicode")


def instruction(bddl):
    name = Path(bddl).stem
    # LIBERO-90 uses a scene prefix in file names, absent in the demonstration.
    return re.sub(r"^(?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+_", "", name).replace("_", " ")


def create(x, render=False):
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    q = ControlEnv(
        bddl_file_name=str(Path(get_libero_path("bddl_files")) / x["bddl"]),
        camera_heights=224,
        camera_widths=224,
        has_offscreen_renderer=render,
        has_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        hard_reset=False,
        horizon=1000,
    )
    # Released BDDL text differs slightly from the demonstration caption.
    assert instruction(x["bddl"]) == x["goal"]
    return q


def reset_model(env, x, reuse_model, **kwargs):
    # A replay of the same demo already owns its compiled XML. Follow
    # reset_from_xml_string's deterministic reset path without recompiling it.
    if not reuse_model:
        env.reset_from_xml_string(adapted_xml(x["xml"], x.get("bddl", ""), **kwargs))
        return
    previous = env.deterministic_reset
    env.deterministic_reset = True
    try:
        env.reset()
    finally:
        env.deterministic_reset = previous


def restore(q, x, *, reuse_model=False):
    reset_model(q.env, x, reuse_model)
    q.sim.reset()
    q.set_init_state(x["init"])
    assert np.allclose(q.get_sim_state(), x["init"], rtol=0, atol=1e-12)
    assert np.allclose(q.robots[0].controller.output_max, [0.05] * 3 + [0.5] * 3)
    # These demonstrations start with open fingers after the five opening controls.
    assert x["init"][8] > 0.03 and x["init"][9] < -0.03 and x["a"][0, 6] == -1
    q.robots[0].gripper.current_action = np.array([1.0, -1.0])
    # set_init_state replaces MuJoCo state but leaves the OSC cache at the reset pose.
    q.robots[0].controller.update(force=True)
    # The controller holds its last orientation when the first command has zero rotation.
    q.robots[0].controller.reset_goal()
    assert not q.check_success()
    return sha(
        np.r_[
            q.get_sim_state(),
            q.sim.data.ctrl,
            q.sim.data._data.qacc_warmstart,
            q.robots[0].gripper.current_action,
        ]
    )


def encode(a, gain=None, *, lock_first=False):
    assert np.isfinite(a).all() and abs(a).max() <= 1 and np.all(np.isin(a[:, 6], [-1, 1]))
    g = edges(a)
    pad = int(-g[0] % 4) if len(g) else 0
    raw = np.pad(a, ((pad, 0), (0, 0)))
    raw[:pad, 6] = a[0, 6]
    idx = np.arange(0, len(raw), 4)
    dur = np.diff(np.r_[idx, len(raw)])
    avg = np.add.reduceat(raw, idx, axis=0) / dur[:, None]
    # Nearest tick for each edge. Ties go to the later boundary.
    ch = (g + pad + 2) // 4
    if len(ch) and (not np.all(np.diff(ch) > 0) or not 0 < ch[0] <= ch[-1] < len(idx)):
        raise GripperAlignmentError("incompatible demo edges")
    avg[:, 6] = a[0, 6]
    for j, k in zip(ch, g):
        avg[j:, 6] = a[k, 6]
    y = np.repeat(avg, dur, axis=0)
    assert len(edges(y)) == len(g) and np.array_equal(edges(y), ch * 4)
    shift = (ch * 4 - pad - g).tolist()
    assert all(abs(v) <= 2 for v in shift)
    end = np.unique(np.r_[ch, len(idx)])

    tokens = match((pad, avg, dur, end), gain, lock_first)
    return dict(b2=expand(tokens + [[0] * 7], levels(9)), pad=pad, offsets=shift, tokens=tokens)


def replay_raw(q, x):
    init = restore(q, x)
    for u in x["a"]:
        q.step(u)
        if q.check_success():
            break
    success = bool(q.check_success())
    result = dict(init=init, success=success, **check_open(q, success))
    result["stable"] = passed(result)
    return result
