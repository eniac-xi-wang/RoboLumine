"""Read trusted local source files. Simulator imports are deferred to isolated build workers."""

import json
import sys
import hashlib
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from . import offline
from .codec import base_scale, sha


def load(case):
    backend = case.get("backend", "libero")
    root = Path(case.get("root", offline.data)).resolve()
    name = case["offline"]
    filename = offline.suites.get(name, name) if backend == "libero" else name
    path = (root / filename).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Source escapes dataset root")
    idx = case["seed"]
    if backend == "libero":
        x = offline.read(name, idx, root)
    else:
        with h5py.File(path, "r") as h:
            g = h["data"]
            demo = g[f"demo_{idx}"]
            cfg = json.loads(g.attrs["env_args"])
            x = dict(
                a=demo["actions"][:].astype(np.float64),
                cfg=cfg,
                runtime=Path(case["runtime"]).resolve(),
            )
            if backend == "mimicgen":
                for module in ("engine", "physics"):
                    if module in case:
                        x[module] = Path(case[module]).resolve()
                kw = cfg["env_kwargs"]
                ctrl = kw["controller_configs"]
                if (
                    kw["control_freq"] != 20
                    or kw["robots"] not in (["Panda"], ["Sawyer"])
                    or ctrl["type"] != "OSC_POSE"
                    or not ctrl["control_delta"]
                    or ctrl["input_max"] != 1
                    or ctrl["input_min"] != -1
                    or not np.allclose(ctrl["output_max"], base_scale)
                    or not np.allclose(ctrl["output_min"], -base_scale)
                ):
                    raise ValueError("MimicGen controller incompatible with the OSC codebook")
                states = demo["states"]
                assert len(states) == len(x["a"]) and np.allclose(np.diff(states[:, 0]), 0.05)
                x.update(init=states[0], xml=demo.attrs["model_file"], goal=case["instruction"])
            elif backend == "pro2":
                meta = json.loads(demo.attrs["source_metadata"])
                spec = meta["action_schema"]
                if any(
                    spec[k] != v
                    for k, v in dict(
                        controller="OSC_POSE",
                        control_mode="relative",
                        control_freq=20,
                        action_repeat=1,
                        shape=[7],
                        rotation_frame="world",
                        translation_frame="world",
                        rotation_representation="axis_angle",
                    ).items()
                ):
                    raise ValueError("Unsupported Pro2 control schema")
                variant = cfg["case_id"]
                assert meta.get("case_id", meta.get("variant", "")).upper() == variant
                assert all(meta[k] == cfg[k] for k in ("suite", "task_id", "control_mode"))
                ref = dict(
                    suite=cfg["suite"],
                    task=cfg["task_id"],
                    variant=variant,
                    seed=meta["seed"],
                    init=meta["init_state_id"],
                )
                if ref != case["reference"]:
                    raise ValueError("Pro2 manifest does not match demonstration")
                x.update(goal=meta["instruction"], ref=ref)
            else:
                raise ValueError(backend)
    a = x["a"]
    if not (a.shape == (len(a), 7) and len(a) > 0 and np.isfinite(a).all() and abs(a).max() <= 1):
        raise ValueError(f"Invalid OSC stream in {path}")
    return dict(x, backend=backend, path=str(path))


def provenance(x):
    if x["backend"] == "pro2":
        record = x["ref"]
    else:
        record = dict(xml=hashlib.sha256(x["xml"].encode()).hexdigest(), init=sha(x["init"]))
    record = dict(record, env=x.get("cfg"), instruction=x["goal"])
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _use_runtime(module, root):
    if not (root / module / "__init__.py").is_file():
        raise FileNotFoundError(root / module)
    if module in sys.modules and not Path(sys.modules[module].__file__).resolve().is_relative_to(
        root
    ):
        raise RuntimeError(f"Conflicting {module} simulators in a worker")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def pro2(x, render):
    base = x["runtime"]
    runtime = base / "simulator-source"
    _use_runtime("libero", runtime)
    # The upstream vector-env type annotations import gym. Only ControlEnv is used.
    if "gym" not in sys.modules:
        import gymnasium

        sys.modules["gym"] = gymnasium
    import torch
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    ref = x["ref"]
    suite = ref["suite"]
    task = benchmark.get_benchmark_dict()[suite]().get_task(ref["task"])
    x.setdefault("goal", task.language)
    variant = ref["variant"]
    pattern = f"*/{suite}/*/{variant}__{task.bddl_file}"
    (bddl,) = (base / "service-source/assets/bddl").glob(pattern)
    path = runtime / "libero/libero/init_files" / suite / task.init_states_file
    with torch.serialization.safe_globals(
        [
            (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            np.ndarray,
            np.dtype,
            type(np.dtype(float)),
        ]
    ):
        states = torch.load(path, map_location="cpu", weights_only=True)
    x["init"] = states[ref["init"]]
    x["bddl_sha256"] = hashlib.sha256(bddl.read_bytes()).hexdigest()
    return ControlEnv(
        bddl_file_name=str(bddl),
        use_camera_obs=False,
        has_offscreen_renderer=render,
        camera_heights=224,
        camera_widths=224,
        hard_reset=True,
    )


class MimicEnv:
    def __init__(self, x, render):
        if "physics" in x:
            _use_runtime("mujoco", x["physics"])
        if "engine" in x:
            _use_runtime("robosuite", x["engine"])
        _use_runtime("mimicgen", x["runtime"])
        from importlib import import_module

        import_module("mimicgen")  # register environments with robosuite
        import robosuite

        cfg = x["cfg"]
        if "engine" in x and robosuite.__version__ != cfg["env_version"]:
            raise ValueError(f"Need robosuite {cfg['env_version']}, got {robosuite.__version__}")
        kw = dict(
            cfg["env_kwargs"],
            has_renderer=False,
            has_offscreen_renderer=render,
            hard_reset=False,
            use_camera_obs=False,
            camera_heights=224,
            camera_widths=224,
        )
        self.env = robosuite.make(cfg["env_name"], **kw)

    @property
    def sim(self):
        return self.env.sim

    @property
    def robots(self):
        return self.env.robots

    def step(self, action):
        return self.env.step(action)

    def check_success(self):
        return self.env._check_success()

    def close(self):
        self.env.close()


def create(x, render):
    if x["backend"] == "libero":
        return offline.create(x, render)
    if x["backend"] == "mimicgen":
        return MimicEnv(x, render)
    return pro2(x, render)


def reset(q, x, *, reuse_model=False):
    if x["backend"] == "libero":
        return offline.restore(q, x, reuse_model=reuse_model)
    if x["backend"] == "pro2":
        seed = x["ref"]["seed"]
        q.seed(seed)
        q.set_perturbation_seed(seed)
        q.reset()
        q.set_init_state(x["init"])
        for _ in range(10):
            q.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
        q.set_perturbation_seed(seed)
        q.begin_perturbation_rollout()
        plan = q.get_perturbation_plan()
        assert plan["case_id"] == x["ref"]["variant"] and plan["seed"] == seed
        # Pixel/sensor transforms and takeover faults cannot be represented by direct RGB rendering.
        if set(plan["mechanisms"]) & {
            "observation",
            "observation_timing",
            "action_timing",
            "action_takeover",
            "camera",
            "camera_intrinsics",
            "dynamic_camera",
            "language",
            "calibration",
        }:
            raise ValueError(f"Unsupported Pro2 perturbation {plan['case_id']}")
        assert x.setdefault("perturbation", plan) == plan
    else:
        offline.reset_model(
            q.env,
            x,
            reuse_model,
            extra_roots={k: x["runtime"] / "mimicgen" for k in ("/mimicgen/", "/mimicgen_envs/")},
        )
        q.sim.reset()
        q.sim.set_state_from_flattened(x["init"])
        q.sim.forward()
        np.testing.assert_allclose(q.sim.get_state().flatten(), x["init"], rtol=0, atol=1e-12)
        robot = q.robots[0]
        robot.gripper.current_action = np.zeros(len(robot.gripper.actuators))
        robot.controller.update(force=True)
        robot.controller.reset_goal()
    ctrl = q.robots[0].controller
    assert ctrl.use_delta and np.allclose(ctrl.output_max, base_scale)
    assert not q.check_success()
    return sha(
        np.r_[
            q.sim.get_state().flatten(),
            q.sim.data.ctrl,
            q.sim.data._data.qacc_warmstart,
            q.robots[0].gripper.current_action,
        ]
    )


def rig(q):
    m = q.sim.model
    ids = {
        "agentview": m.camera_name2id("agentview"),
        "wrist": m.camera_name2id("robot0_eye_in_hand"),
    }
    assert m.cam_bodyid[ids["agentview"]] == 0 and m.cam_bodyid[ids["wrist"]] != 0
    return SimpleNamespace(rs=q.env, model=m._model, data=q.sim.data._data, cam_ids=ids, steps=0)
