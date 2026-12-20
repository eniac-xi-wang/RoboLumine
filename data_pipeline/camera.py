"""Physical MuJoCo camera variants, keeping actions, depth and rays in the same simulator."""

import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation


modes = ("native", "plus", "minus", "jump", "sway", "wrist")


def validate_view(view):
    if isinstance(view, str) and view in modes:
        return
    if not isinstance(view, dict):
        raise ValueError(f"Invalid view {view}")
    mode = view.get("mode")
    params = {
        "fixed": {"yaw"},
        "jump": {"yaw", "start"},
        "sway": {"yaw", "period", "phase"},
        "wrist": {"roll", "pitch"},
    }
    if not isinstance(mode, str) or mode not in params or set(view) != params[mode] | {"mode"}:
        raise ValueError(f"Invalid camera parameters {view}")
    if not all(type(view[k]) in (int, float) and math.isfinite(view[k]) for k in params[mode]):
        raise ValueError(f"Non-numeric camera parameters {view}")
    if mode == "jump" and (type(view["start"]) is not int or view["start"] < 1):
        raise ValueError("start must be a positive physical step")
    if mode == "sway" and view["period"] <= 0:
        raise ValueError("period must be positive")
    if not any(view.get(k) for k in ("yaw", "roll", "pitch")):
        raise ValueError("Empty camera perturbation")


def offsets(mode, t):
    if isinstance(mode, dict):
        kind = mode["mode"]
        if kind == "wrist":
            return 0.0, mode["roll"], mode["pitch"]
        angle = mode["yaw"]
        if kind == "jump" and t < mode["start"]:
            angle = 0.0
        if kind == "sway":
            angle *= np.sin(2 * np.pi * t / mode["period"] + mode["phase"])
        return float(angle), 0.0, 0.0
    assert mode in modes
    if mode == "plus":
        return 25.0, 0.0, 0.0
    if mode == "minus":
        return -25.0, 0.0, 0.0
    if mode == "jump":
        return (25.0 if t >= 20 else 0.0), 0.0, 0.0
    if mode == "sway":
        return 10.0 * np.sin(2 * np.pi * t / 80.0), 0.0, 0.0
    if mode == "wrist":
        return 0.0, 15.0, 5.0
    return 0.0, 0.0, 0.0


def fingerprint(q, gripper=None):
    if gripper is None:
        gripper = q.rs.robots[0].gripper
    a = np.concatenate(
        [
            q.data.qpos,
            q.data.qvel,
            q.data.ctrl,
            q.data.qacc_warmstart,
            gripper.current_action,
        ]
    )
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def change(q):
    import mujoco

    yaw, roll, pitch = offsets(q.variant, q.steps)
    if q.prev == (yaw, roll, pitch):
        return
    q.prev = (yaw, roll, pitch)
    main, hand = q.cam_ids["agentview"], q.cam_ids["wrist"]
    rz = Rotation.from_euler("z", yaw, degrees=True)
    p0, r0, r1 = q.initial_rig
    if yaw or not np.allclose(q.model.cam_pos[main], p0):
        q.model.cam_pos[main] = rz.apply(p0)
        q.model.cam_quat[main] = np.roll((rz * r0).as_quat(), 1)
    if roll or pitch:
        local = Rotation.from_euler("ZX", [roll, pitch], degrees=True)
        q.model.cam_quat[hand] = np.roll((r1 * local).as_quat(), 1)
    mujoco.mj_camlight(q.model, q.data)
    body = q.model.cam_bodyid[main]
    orient = q.data.xmat[body].reshape(3, 3)
    assert np.allclose(q.data.cam_xpos[main], q.data.xpos[body] + orient @ rz.apply(p0), atol=1e-9)
    assert np.allclose(
        q.data.cam_xmat[main].reshape(3, 3), orient @ (rz * r0).as_matrix(), atol=1e-9
    )


def init_rig(q, mode, *, gripper=None):
    q.variant = mode
    m = q.model
    main, hand = q.cam_ids["agentview"], q.cam_ids["wrist"]
    assert (
        (m.cam_bodyid[main] == 0 or q.backend == "robocasa")
        and m.cam_bodyid[hand] != 0
        and m.cam_mode[main] == m.cam_mode[hand] == 0
    )
    if not hasattr(q, "initial_rig"):
        q.initial_rig = (
            m.cam_pos[main].copy(),
            *[Rotation.from_quat(np.roll(m.cam_quat[i], -1)) for i in (main, hand)],
        )
    q.rig_reads = []
    q.fprint = fingerprint(q, gripper)
    q.prev = (0.0, 0.0, 0.0)
    change(q)
    assert q.fprint == fingerprint(q, gripper)


def record_observation(q, o):
    assert np.allclose(q.prev, offsets(q.variant, q.steps))
    for cam, frame in o["images"].items():
        i = q.cam_ids[cam]
        pose = np.linalg.inv(q.to_start) @ o["cameras"][cam]["pose"]
        assert np.allclose(pose[:3, 3], q.data.cam_xpos[i])
        assert np.allclose(pose[:3, :3], q.data.cam_xmat[i].reshape(3, 3))
        q.rig_reads.append(
            dict(
                step=q.steps,
                cam=cam,
                angles=q.prev,
                pose=pose[:3, :].round(8).tolist(),
                rgb=hashlib.sha256(frame.tobytes()).hexdigest()[:16],
            )
        )
    return o


def install(mode):
    from .simulation import sim

    validate_view(mode)
    S = sim.LiberoSim
    assert not getattr(S, "view_experiment", False)
    S.view_experiment = True
    ids, step, observe = S._ids, S.step, S.observe

    def new_ids(q):
        ids(q)
        init_rig(q, mode)

    def new_step(q, a):
        res = step(q, a)
        if (mode["mode"] if isinstance(mode, dict) else mode) in ("jump", "sway"):
            change(q)
        return res

    def new_observe(q, *a, **kw):
        o = observe(q, *a, **kw)
        return record_observation(q, o)

    S._ids, S.step, S.observe = new_ids, new_step, new_observe


def save_rig(q, folder):
    record = dict(mode=q.variant, init=q.fprint, reads=q.rig_reads)
    (folder / "rig.json").write_text(json.dumps(record, indent=1))
