"""Deterministic quota slots and eligible input inventory, without importing simulators."""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import runpy
import sysconfig

import h5py
import yaml

from .__main__ import validate


def read_config(path):
    # Expand only path fields, after YAML parsing. A comment, task text or
    # colon in an environment variable must not change the configuration.
    def expand(value):
        result = os.path.expandvars(value)
        if re.search(r"\$\{?\w+", result):
            raise ValueError(f"Unset environment variable in {value}")
        return result

    c = yaml.safe_load(path.read_text())
    if not isinstance(c, dict) or set(c) != {
        "seed",
        "lock_first",
        "cells",
        "gains",
        "views",
        "sources",
    }:
        raise ValueError("Expected seed, lock_first, cells, gains, views and sources")
    if (
        (type(c["lock_first"]) != bool and c["lock_first"] != "until_effect")
        or type(c["seed"]) != int
        or not c["sources"]
    ):
        raise ValueError("Invalid seed, lock_first or sources")
    if not set(c["cells"]) <= {"native", "gain", "view", "both"}:
        raise ValueError("Invalid control/view cell")
    for key, s in c["sources"].items():
        if not re.fullmatch("[a-zA-Z0-9_-]+", key) or type(s["count"]) != int or s["count"] <= 0:
            raise ValueError(key)
        if s["kind"] not in ("libero", "pro2", "mimicgen", "rua"):
            raise ValueError(s["kind"])
        common = {"kind", "count", "batch", "shard", "trials"}
        offline = {"root", "repository", "revision", "prefix"}
        params = {
            "libero": offline | {"demos", "tasks"},
            "pro2": offline | {"index", "runtime", "archives", "initial", "variants", "tasks"},
            "mimicgen": offline | {"files", "runtime", "engine", "physics", "robots", "demos"},
            "rua": {"tasks", "turns", "recovery", "recovery_steps", "seeds", "backend"},
        }
        if s["kind"] == "rua":
            backend = s.get("backend", "libero")
            backend_options = {
                "libero": set(),
                "liberopro": {"runtime"},
                "pro2": {"runtime", "variants"},
                "mimicgen": {"runtime", "root", "engine", "physics", "instructions"},
                "robocasa": {"runtime", "casa_mode"},
            }
            if backend not in backend_options:
                raise ValueError(f"Invalid RUA environment {backend}")
            params["rua"].update(backend_options[backend])
            if backend == "pro2" and (not isinstance(s.get("variants"), list) or not s["variants"]):
                raise ValueError("Supply one or more Pro2 variants")
        extra = set(s) - common - params[s["kind"]]
        if extra:
            raise ValueError(f"Unknown source parameters for {key}: {sorted(extra)}")
        bounds = (
            s["seeds"].values()
            if s["kind"] == "rua"
            else [s["initial" if s["kind"] == "pro2" else "demos"]]
        )
        for span in bounds:
            if len(span) != 2 or any(type(i) != int for i in span) or not 0 <= span[0] < span[1]:
                raise ValueError(f"Invalid half-open interval {span}")
        if any(type(s[k]) != int or s[k] < 1 for k in ("batch", "shard")):
            raise ValueError("Need positive batch and shard")
        if "archives" in s:
            s["archives"]["root"] = expand(s["archives"]["root"])
        if s["kind"] == "mimicgen":
            if "physics" in s:
                s["physics"] = {k: expand(v) for k, v in s["physics"].items()}
            if any(not Path(p).is_absolute() for p in s.get("physics", {}).values()):
                raise ValueError("Simulator packages must be absolute paths")
            if "robots" in s and (not isinstance(s["robots"], list) or not s["robots"]):
                raise ValueError("Select at least one robot")
        for k in ("root", "runtime", "engine") + (("physics",) if s["kind"] == "rua" else ()):
            if k not in s:
                continue
            s[k] = expand(s[k])
            if not Path(s[k]).is_absolute():
                raise ValueError("Source roots must be absolute")
        if type(s.get("trials", 1)) != int or s.get("trials", 1) < 1:
            raise ValueError("trials must be positive")
        if s["kind"] == "rua" and type(s["recovery"]) != bool:
            raise ValueError("recovery must be a boolean")
    return c


def apportion(weights, n):
    """Largest remainder with ties in configuration order."""
    if not weights or not all(
        type(v) in (float, int) and math.isfinite(v) and v > 0 for v in weights.values()
    ):
        raise ValueError("Weights must be positive finite numbers")
    raw = {k: v * n / sum(weights.values()) for k, v in weights.items()}
    counts = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: counts[k] - raw[k])[: n - sum(counts.values())]:
        counts[k] += 1
    return [k for k, n in counts.items() for _ in range(n)]


def slots(c, name):
    rng = random.Random(f"{c['seed']}/{name}/slots")
    cells = apportion(c["cells"], c["sources"][name]["count"])
    out = []

    def subtypes(key, n):
        if n == 0:
            return []
        items = apportion({k: v["weight"] for k, v in c[key].items()}, n)
        rng.shuffle(items)
        return items

    gs = subtypes("gains", sum(cell in ("gain", "both") for cell in cells))
    vs = subtypes("views", sum(cell in ("view", "both") for cell in cells))
    for i, cell in enumerate(cells):
        out.append(
            dict(
                slot=f"{name}-{i:06d}",
                cell=cell,
                gain_type=gs.pop() if cell in ("gain", "both") else None,
                view_type=vs.pop() if cell in ("view", "both") else None,
            )
        )
    rng.shuffle(out)
    return out


def sample(spec, rng):
    if isinstance(spec, (float, int)):
        return spec
    if isinstance(spec, list):
        return rng.choice(spec)
    if set(spec) == {"uniform"}:
        return round(rng.uniform(*spec["uniform"]), 6)
    if set(spec) == {"integer"}:
        return rng.randint(*spec["integer"])
    raise ValueError(f"Invalid sampling spec {spec}")


def options(c, slot, rng):
    gain = [1.0] * 6
    view = "native"
    if slot["gain_type"]:
        g = c["gains"][slot["gain_type"]]
        gain = (
            [sample(g["translation"], rng)] * 3
            if g["shared"]
            else [sample(g["translation"], rng) for _ in range(3)]
        )
        gain.extend(sample(g["rotation"], rng) for _ in range(3))
        if gain == [1] * 6:
            raise ValueError("Varied gain resolved to unit gain")
    if slot["view_type"]:
        v = c["views"][slot["view_type"]]
        view = dict(mode=v["mode"], **{k: sample(spec, rng) for k, spec in v["params"].items()})
    return dict(view=view, gain=gain, lock_first=c["lock_first"])


def task_names(s):
    # Resolve names in the same benchmark order as the runtime, without importing LIBERO.
    lib = Path(sysconfig.get_path("purelib")) / "libero/libero"
    if s.get("backend") == "liberopro":
        lib = Path(s["runtime"])
    catalog = runpy.run_path(str(lib / "benchmark/libero_suite_task_map.py"))["libero_task_map"]
    for suite, indices in s["tasks"].items():
        for i in indices:
            if type(i) != int or not 0 <= i < len(catalog[suite]):
                raise ValueError(f"Bad task {suite}/{i}")
            yield suite, i, catalog[suite][i]


def inputs(s):
    kind = s["kind"]
    if kind == "rua":
        backend = s.get("backend", "libero")
        if backend in ("robocasa", "mimicgen"):
            tasks = s["tasks"]
            if not isinstance(tasks, list):
                raise ValueError("Expected a list of task names")
        else:
            tasks = []
            for suite, i, stem in task_names(s):
                if backend == "liberopro":
                    root = Path(s["runtime"])
                    from .online import pro_states

                    states = root / "init_files" / suite / (stem + ".pruned_init")
                    if not states.is_file() or not len(pro_states(states)):
                        continue
                    if not (root / "bddl_files" / suite / (stem + ".bddl")).is_file():
                        continue
                tasks.append(f"{suite}_t{i}")
        for task in tasks:
            demos = None
            if backend == "mimicgen":
                if not re.fullmatch("[a-z0-9_]+", task):
                    raise ValueError(f"Invalid MimicGen task {task}")
                path = Path(s["root"]) / (task + ".hdf5")
                if not path.is_file():
                    continue
                with h5py.File(path) as file:
                    group = file["data"]
                    if json.loads(group.attrs["env_args"])["env_kwargs"]["robots"] != ["Panda"]:
                        raise ValueError("Online MimicGen requires a single Panda")
                    demos = set(group)
            variants = s["variants"] if backend == "pro2" else [None]
            for variant in variants:
                for layout, bounds in s["seeds"].items():
                    for seed in range(*bounds):
                        if demos is not None and f"demo_{seed}" not in demos:
                            continue
                        row = dict(task=task, seed=seed, layout=layout, recovery=s["recovery"])
                        for k in (
                            "turns",
                            "casa_mode",
                            "recovery_steps",
                            "backend",
                            "runtime",
                            "root",
                            "engine",
                            "physics",
                        ):
                            if k in s:
                                row[k] = s[k]
                        if backend == "mimicgen":
                            row["instruction"] = s["instructions"][task]
                        if backend == "pro2":
                            row.update(variant=variant, init=seed)
                        validate([dict(key="candidate", **row)])
                        yield row, None
        return
    root = Path(s["root"])
    if not root.is_dir():
        raise FileNotFoundError(root)
    if kind == "libero":
        for suite, i, name in task_names(s):
            path = f"{suite}/{name}_demo.hdf5"
            if (root / path).is_file():
                for seed in range(*s["demos"]):
                    yield dict(offline=path, root=str(root), backend=kind, seed=seed), None
    elif kind == "pro2":
        tasks = {(suite, i) for suite, i, _ in task_names(s)}
        available = set()
        seen = set()
        with (root / s["index"]).open() as f:
            for line in f:
                r = json.loads(line)
                if not r["keep_without_declared_fanout"] or r["case"] not in s["variants"]:
                    continue
                t = int(r["task"].removeprefix("task_"))
                if (r["suite"], t) not in tasks or r["init_state_id"] not in range(*s["initial"]):
                    continue
                path = r["hdf5_path"]
                if path not in seen:
                    seen.add(path)
                    if (root / path).is_file():
                        available.add(path)
                if path not in available:
                    continue
                ref = dict(
                    suite=r["suite"],
                    task=t,
                    variant=r["case"],
                    seed=r["seed"],
                    init=r["init_state_id"],
                )
                yield dict(
                    offline=path,
                    root=str(root),
                    backend=kind,
                    runtime=s["runtime"],
                    reference=ref,
                    seed=int(r["demo"].split("demo_")[-1]),
                ), r.get("fingerprint")
    elif kind == "mimicgen":
        for pattern, caption in s["files"].items():
            for path in sorted(root.glob(pattern)):
                with h5py.File(path) as h:
                    (robot,) = json.loads(h["data"].attrs["env_args"])["env_kwargs"]["robots"]
                    if "robots" in s and robot not in s["robots"]:
                        continue
                    keys = list(h["data"])
                packages = {}
                if "engine" in s:
                    packages["engine"] = s["engine"]
                if robot in s.get("physics", {}):
                    packages["physics"] = s["physics"][robot]
                for key in keys:
                    seed = int(key.removeprefix("demo_"))
                    if seed in range(*s["demos"]):
                        yield dict(
                            offline=str(path.relative_to(root)),
                            root=str(root),
                            backend=kind,
                            runtime=s["runtime"],
                            instruction=caption,
                            seed=seed,
                            **packages,
                        ), None


def identity(row, fingerprint):
    if "offline" in row:
        parent = ["offline", str((Path(row["root"]) / row["offline"]).resolve()), row["seed"]]
        if fingerprint:
            parent = ["fingerprint", fingerprint]
    else:
        parent = [row["layout"], row["task"], row["seed"], row["recovery"]]
        if row.get("backend", "libero") != "libero":
            parent.extend([row["backend"], row.get("variant"), row.get("init")])
    return hashlib.sha256(json.dumps(parent).encode()).hexdigest()


def candidates(c, name, used):
    pool = []
    seen = set()
    for row, fp in inputs(c["sources"][name]):
        parent = identity(row, fp)
        if parent in used or parent in seen:
            continue
        seen.add(parent)
        pool.append((parent, row))
    random.Random(f"{c['seed']}/{name}/parents").shuffle(pool)
    return pool


def plan(c, name, used, filled, round_id):
    pool = candidates(c, name, used)
    wanted = [s for s in slots(c, name) if s["slot"] not in filled]
    rng = random.Random(f"{c['seed']}/{name}/{round_id}")
    rng.shuffle(wanted)
    wanted = wanted * c["sources"][name].get("trials", 1)
    jobs = []
    for (parent, row), slot in zip(pool, wanted[: c["sources"][name]["batch"]]):
        job = dict(row, **options(c, slot, rng), key=f"{slot['slot']}-{parent[:12]}")
        jobs.append((job, dict(slot, source=name, parent=parent)))
        used.add(parent)
    if jobs:
        validate([j for j, _ in jobs])
    return jobs, len(pool)


def inventory(c):
    """Report local input ceilings separately from quotas after replay and annotation."""
    from collections import Counter

    report = {}
    used = set()
    for name, src in c["sources"].items():
        group = slots(c, name)
        candidates_here = candidates(c, name, used)
        used.update(k for k, _ in candidates_here)
        report[name] = dict(
            target=len(group),
            local_candidates=len(candidates_here),
            minimum_shortfall=max(0, len(group) - len(candidates_here)),
            cells=Counter(slot["cell"] for slot in group),
            gains=Counter(slot["gain_type"] or "unit" for slot in group),
            views=Counter(slot["view_type"] or "native" for slot in group),
        )
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    print(json.dumps(inventory(read_config(p.parse_args().config)), indent=2))
