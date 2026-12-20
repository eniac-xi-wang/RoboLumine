"""RoboCasa pretrain50 with a stationary PandaOmron and seven-dimensional arm commands."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .sources import _use_runtime
from .codec import GripperAlignmentError, edges

GRIP_SPEED = 0.2


def command(action):
    # PandaOmron HYBRID_MOBILE_BASE: arm and grip, zero base and torso, arm mode.
    a = np.asarray(action, dtype=float)
    if a.shape != (7,):
        raise ValueError("Expected seven arm and gripper controls")
    return np.r_[a, 0.0, 0.0, 0.0, 0.0, -1.0]


def saturate(actions):
    """Complete a whole tick at a hard limit without changing any gripper target."""
    out = actions.copy()
    level = 0.0
    log = []
    bounds = [0, *edges(actions).tolist(), len(actions)]
    for i, j in zip(bounds, bounds[1:]):
        g = int(actions[i, 6])
        if not g:
            continue
        for _ in range(j - i):
            level = min(1.0, max(-1.0, level + GRIP_SPEED * g))
        extra = (i - j) % 4
        if not extra:
            continue
        stop = j + extra
        if level != g or stop > len(actions) or np.any(actions[j:stop, 6]):
            raise GripperAlignmentError("cannot extend RoboCasa gripper pulse at saturation")
        out[j:stop, 6] = g
        log.append(dict(g=g, old=[i, j], new=[i, stop], saturated_steps=extra))
    return out, log


def activate(case):
    root = Path(case["runtime"])
    if (root / "extras").is_dir() and str(root / "extras") not in sys.path:
        sys.path.insert(0, str(root / "extras"))
    _use_runtime("robosuite", root / "robosuite")
    _use_runtime("robocasa", root / "robocasa")


def validate_robot(env):
    if env.action_dim != 12 or env.control_freq != 20:
        raise ValueError(
            f"Expected RoboCasa PandaOmron at 20 Hz, got {env.action_dim}, {env.control_freq}"
        )
    grip = env.robots[0].gripper["right"]
    if grip.speed != GRIP_SPEED or np.any(grip.current_action):
        raise ValueError("RoboCasa requires a centered Panda gripper with 0.2 increments")
    return grip


class Casa:
    def __init__(self, case, size):
        activate(case)
        from rua_harness.benches.robocasa import sim

        self.scene = sim.CasaSim(case["task"], size=size, split="pretrain50")
        self.native = self.scene.env
        self.cameras = (sim.P.CAMERAS["left"], sim.P.CAMERAS["wrist"])
        self.initial = self.scene.reset(case["seed"])
        validate_robot(self.native)

    def reset(self, seed):
        initial, self.initial = self.initial, None
        if initial and initial["seed"] == seed:
            return initial
        return self.scene.reset(seed)

    @property
    def env(self):
        return self

    def __getattr__(self, key):
        return getattr(self.native, key)

    @property
    def ignore_done(self):
        return self.native.ignore_done

    @ignore_done.setter
    def ignore_done(self, value):
        self.native.ignore_done = value

    @property
    def robots(self):
        robot = self.native.robots[0]
        return [
            SimpleNamespace(
                gripper=robot.gripper["right"],
                controller=robot.composite_controller.part_controllers["right"],
                eef_site_id=robot.eef_site_id["right"],
                _ref_gripper_joint_pos_indexes=robot._ref_gripper_joint_pos_indexes["right"],
            )
        ]

    def bind(self, q):
        r = self.scene
        for key in (
            "site_id",
            "link0_id",
            "shoulder_id",
            "finger_qpos",
            "finger_dof",
            "robot_geoms",
            "arm_qpos",
            "arm_dof",
            "arm_limits",
        ):
            setattr(q, key, getattr(r, key))
        q.cam_ids = dict(agentview=r.cam_ids["left"], wrist=r.cam_ids["wrist"])

    def step(self, action):
        return self.native.step(command(action))

    def check_success(self):
        return self.native._check_success()

    def close(self):
        self.scene.close()
