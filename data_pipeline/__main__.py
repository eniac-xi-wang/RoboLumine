"""Run a plan, or split the stages across CPU and scheduled GPU jobs."""

import argparse
import json
import math
import re
from pathlib import Path


def validate(plan):
    if not isinstance(plan, list) or not plan:
        raise ValueError("Need a nonempty list")
    keys = set()
    for job in plan:
        k = job["key"]
        if k in keys or not re.fullmatch("[a-zA-Z0-9_-]+", k):
            raise ValueError(f"Invalid or duplicate key {k}")
        keys.add(k)
        if type(job["seed"]) is not int or job["seed"] < 0:
            raise ValueError(k)
        fields = {"key", "seed", "gain", "view", "lock_first"}
        from .camera import validate_view

        validate_view(job.get("view", "native"))
        gain = job.get("gain", [1] * 6)
        if (
            (type(job.get("lock_first", False)) is not bool and job["lock_first"] != "until_effect")
            or not isinstance(gain, list)
            or len(gain) != 6
            or not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in gain)
        ):
            raise ValueError(k)
        if "offline" in job:
            fields.update(["offline", "backend", "root"])
            backend = job.get("backend", "libero")
            if backend not in ("libero", "mimicgen", "pro2"):
                raise ValueError(k)
            if "root" in job and not Path(job["root"]).is_absolute():
                raise ValueError(k)
            if backend != "libero":
                fields.add("runtime")
                if "root" not in job or not Path(job.get("runtime", "")).is_absolute():
                    raise ValueError(k)
                if backend == "mimicgen":
                    fields.update(["instruction", "engine", "physics"])
                    if any(
                        k in job and not Path(job[k]).is_absolute() for k in ("engine", "physics")
                    ):
                        raise ValueError(k)
                    if (
                        not isinstance(job.get("instruction"), str)
                        or not job["instruction"].strip()
                    ):
                        raise ValueError(k)
                else:
                    fields.add("reference")
                    ref = job.get("reference", {})
                    if (
                        set(ref) != {"suite", "task", "variant", "seed", "init"}
                        or not re.fullmatch("libero_[a-z0-9]+", ref["suite"])
                        or not re.fullmatch("BASE|[SD][0-9]{2}", ref["variant"])
                        or any(
                            type(ref[f]) is not int or ref[f] < 0 for f in ("task", "seed", "init")
                        )
                    ):
                        raise ValueError(k)
            name = job["offline"]
            if name not in ("drawer", "milk") and not re.fullmatch(
                r"[\w/-]+\.hdf5", name.lstrip("/")
            ):
                raise ValueError(k)
            if name.startswith("/"):
                raise ValueError(k)
        else:
            fields.update(["task", "gain", "view", "turns", "recovery", "layout"])
            if job.get("layout", "fixed") not in ("fixed", "sampled"):
                raise ValueError(k)
            backend = job.get("backend", "libero")
            fields.add("backend")
            patterns = {
                "libero": r"libero_\w+_t\d+",
                "liberopro": r"libero_(?:spatial|object|goal|10)_(?:lan|object|swap|task)_t[0-9]",
                "pro2": r"libero_(?:spatial|object|goal)_t[0-9]",
                "mimicgen": r"[a-z0-9_]+",
                "robocasa": r"[A-Z][A-Za-z0-9]+",
            }
            if backend not in patterns or not re.fullmatch(patterns[backend], job["task"]):
                raise ValueError(k)
            if backend != "libero":
                fields.add("runtime")
                if (
                    job.get("layout", "fixed") != "fixed"
                    or not Path(job.get("runtime", "")).is_absolute()
                ):
                    raise ValueError(k)
            if backend == "liberopro" and job["seed"] >= 50:
                raise ValueError(k)
            if backend == "pro2":
                fields.update(["variant", "init"])
                if (
                    type(job.get("init")) is not int
                    or not 0 <= job["init"] < 50
                    or not re.fullmatch(r"BASE|[SD][0-9]{2}", job.get("variant", ""))
                ):
                    raise ValueError(k)
            if backend == "mimicgen":
                fields.update(["root", "instruction", "engine", "physics"])
                if (
                    not Path(job.get("root", "")).is_absolute()
                    or not isinstance(job.get("instruction"), str)
                    or not job["instruction"].strip()
                ):
                    raise ValueError(k)
                if any(
                    opt in job and not Path(job[opt]).is_absolute() for opt in ("engine", "physics")
                ):
                    raise ValueError(k)
                if job.get("recovery") and not job["task"].startswith("stack_d"):
                    raise ValueError("Recovery requires a supported placement task")
            if backend == "robocasa":
                fields.add("casa_mode")
                if job.get("casa_mode", "fixed_two") not in ("fixed_two", "fixed_three"):
                    raise ValueError("RoboCasa training requires a stationary base")
            if backend == "robocasa" and job.get("recovery"):
                raise ValueError("RoboCasa recovery is not supported")
            if "recovery_steps" in job:
                fields.add("recovery_steps")
                limits = {
                    "libero_spatial": 220,
                    "libero_object": 280,
                    "libero_goal": 300,
                    "libero_90": 400,
                }
                suite = job["task"].rsplit("_t", 1)[0]
                if backend == "liberopro":
                    suite = suite.rsplit("_", 1)[0]
                if backend in ("mimicgen", "pro2"):
                    limits[suite] = 400
                steps = job["recovery_steps"]
                if (
                    not job.get("recovery")
                    or type(steps) is not int
                    or not limits.get(suite, 521) <= steps <= 520
                ):
                    raise ValueError(k)
            if (
                type(job.get("recovery", False)) is not bool
                or type(job.get("turns", 14)) is not int
                or job.get("turns", 14) < 1
            ):
                raise ValueError(k)
        if set(job) - fields:
            raise ValueError(f"Unknown options for {k}: {set(job)-fields}")


def main():
    if not __debug__:
        raise RuntimeError("Run with Python checks enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["collect", "build", "label", "verify", "run"])
    p.add_argument("out", type=Path, help="Dataset directory. Use a fresh path for a new run.")
    p.add_argument("--plan", type=Path, help="JSON plan, required for a new directory")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--logs", type=Path)
    p.add_argument("--drain-workers", type=int, help="CPU limit after RUA collection")
    p.add_argument(
        "--also",
        type=Path,
        action="append",
        default=[],
        metavar="DIR",
        help="Another initialized shard to process with the same resident engines",
    )
    p.add_argument("--replicas", type=int, default=1, help="One replica per scheduled GPU when >1")
    p.add_argument("--environments", type=int, default=8, help="Live RUA episodes per replica")
    p.add_argument("--label-concurrency", type=int, default=16, help="Think histories per replica")
    p.add_argument("--verify-workers", type=int, default=4, help="CPU workers for shard readback")
    args = p.parse_args()
    if args.drain_workers is not None and args.drain_workers < 1:
        p.error("Need positive drain workers")
    if min(args.workers, args.verify_workers, args.replicas, args.environments, args.label_concurrency) < 1:
        p.error("All worker counts must be positive")
    out = args.out.resolve()
    logs = args.logs or out / "logs"
    planfile = out / "plan.json"
    if not args.plan and not planfile.exists():
        p.error("--plan is required for a new run")
    plan = json.loads((args.plan or planfile).read_text())
    validate(plan)
    if not planfile.exists():
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError(out)
        with planfile.open("x") as f:
            json.dump(plan, f, indent=2)
    elif plan != json.loads(planfile.read_text()):
        raise ValueError("Output directory belongs to another plan")

    shards = {out: plan}
    for path in args.also:
        path = path.resolve()
        if path in shards:
            p.error(f"Duplicate output directory {path}")
        extra = json.loads((path / "plan.json").read_text())
        validate(extra)
        shards[path] = extra

    if args.stage == "run":
        from .stream import run

        run(shards, logs, args)
        return

    if args.stage == "collect":
        from .services import collect_many

        collect_many(shards.items(), logs, replicas=args.replicas, concurrency=args.environments)
    if args.stage == "build":
        from .build import build_many

        build_many(shards, args.workers)
    if args.stage == "label":
        from .label import label_many

        label_many(shards, logs, replicas=args.replicas, concurrency=args.label_concurrency)
    if args.stage == "verify":
        from .verification_pool import verify_many

        verify_many(shards, args.verify_workers)


if __name__ == "__main__":
    main()
