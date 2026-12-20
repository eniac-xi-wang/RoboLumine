"""RUA scene providers. Load task definitions and initial states, never expert actions."""

from pathlib import Path
import pickle
import re
import runpy
import zipfile
import json
import hashlib
from types import SimpleNamespace

import h5py
import numpy as np

from . import sources
from .codec import base_scale


class _ArrayReader(pickle.Unpickler):
    """The official PRO .pruned_init is a protocol-4 NumPy array in a torch zip."""

    def find_class(self, module, name):
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module == "numpy.core.multiarray" and name == "_reconstruct":
            return np._core.multiarray._reconstruct
        raise pickle.UnpicklingError((module, name))


def pro_files(root, suite, index):
    names = runpy.run_path(str(root / "benchmark/libero_suite_task_map.py"))["libero_task_map"][
        suite
    ]
    stem = names[index]
    return root / "bddl_files" / suite / (stem + ".bddl"), root / "init_files" / suite / (
        stem + ".pruned_init"
    )


def pro_states(state):
    # Four tasks in the release contain empty arrays and cannot be replayed.
    with zipfile.ZipFile(state) as z, z.open("archive/data.pkl") as f:
        init = _ArrayReader(f).load()
    if (
        not isinstance(init, np.ndarray)
        or (len(init) and init.ndim != 2)
        or not np.isfinite(init).all()
    ):
        raise ValueError(f"Invalid PRO initial states {state}")
    return init


def pro_task(case, suite, index):
    bddl, state = pro_files(Path(case["runtime"]), suite, index)
    init = pro_states(state)
    if case["seed"] >= len(init):
        raise ValueError("PRO initial state index out of range")
    language = re.search(r"\(:language\s+([^)]+)\)", bddl.read_text()).group(1).strip()
    return SimpleNamespace(name=bddl.stem, language=language), init, str(bddl)


def mimic_scene(case):
    path = Path(case["root"]) / (case["task"] + ".hdf5")
    with h5py.File(path, "r") as f:
        g = f["data"]
        cfg = json.loads(g.attrs["env_args"])
        demo = g[f'demo_{case["seed"]}']
        x = dict(
            cfg=cfg,
            goal=case["instruction"],
            backend="mimicgen",
            runtime=Path(case["runtime"]),
            init=demo["states"][0],
            xml=demo.attrs["model_file"],
        )
    for module in ("engine", "physics"):
        if module in case:
            x[module] = Path(case[module])
    kw = cfg["env_kwargs"]
    ctrl = kw["controller_configs"]
    if not (
        kw["robots"] == ["Panda"]
        and kw["control_freq"] == 20
        and ctrl["type"] == "OSC_POSE"
        and ctrl["control_delta"]
        and ctrl["input_max"] == 1
        and ctrl["input_min"] == -1
        and np.allclose(ctrl["output_max"], base_scale)
        and np.allclose(ctrl["output_min"], -base_scale)
    ):
        raise ValueError("RUA requires Panda OSC_POSE at 20 Hz")
    return x


def create(case):
    from .simulation import prepare_renderer

    name = case["backend"]
    if name == "pro2":
        suite, idx = case["task"].rsplit("_t", 1)
        x = dict(
            backend=name,
            runtime=Path(case["runtime"]),
            ref=dict(
                suite=suite,
                task=int(idx),
                variant=case["variant"],
                seed=case["seed"],
                init=case["init"],
            ),
        )
        env = sources.pro2(x, True)
        prepare_renderer()
    elif name == "mimicgen":
        x = mimic_scene(case)
        env = sources.MimicEnv(x, True)
        prepare_renderer()
    else:
        raise ValueError(name)
    return x, env


def placement_body(q):
    """Use only the environment's task object for drop QA, never as teacher input."""
    if getattr(q, "backend", None) == "mimicgen":
        if q.task.startswith("stack_d"):
            return q.rs.cubeA.root_body
        return None
    if getattr(q, "backend", None) == "robocasa":
        return q.target_body
    return next((g[1] for g in q.rs.parsed_problem["goal_state"] if g[0] in ("on", "in")), None)


def position(q, obj):
    if getattr(q, "backend", None) in ("mimicgen", "robocasa"):
        return q.data.xpos[q.model.body(obj).id].copy()
    return q.rs.object_states_dict[obj].get_geom_state()["pos"].copy()


def scene_hash(q):
    h = hashlib.sha256()
    h.update(q.facts["instruction"].encode())
    for value in (q.model.body_pos, q.model.body_quat, q.model.geom_size, q.model.geom_pos):
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()
