"""CPU build: original 20 Hz controls -> B+2 -> sparse text -> closed-loop physics QA -> pre-action RGB."""

import ctypes
import hashlib
import io
import json
import os
import multiprocessing
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

from . import layout, offline, sources, refine, online
from .codec import (
    GripperAlignmentError,
    codes,
    encode_actions,
    expand,
    levels,
    set_gain,
    sha,
)
from .format import parse, put, record, sparse
from .terminal import RULE, check_open, passed


def read(path):
    return json.loads(path.read_text())


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class Reject(Exception):
    """A known quality failure. Unexpected errors stop the build."""


def require(ok, reason):
    if not ok:
        raise Reject(reason)


def mask_ticks(intervals, pad, n):
    # Half-open 20 Hz intervals. Mask every 5 Hz window with any overlap.
    return [
        i + 1
        for i in range(n)
        if any(i * 4 < hi + pad and i * 4 + 4 > lo + pad for lo, hi in intervals)
    ]


def decode(tokens):
    text = [sparse(x) for x in tokens]
    vec = [parse(s) for s in text]
    assert vec == tokens
    return expand(vec, levels(9))


def image(sim, cameras=None):
    views = [
        sim.render(width=224, height=224, camera_name=cam)[::-1]
        for cam in (cameras or ("agentview", "robot0_eye_in_hand"))
    ]
    assert all(x.shape == (224, 224, 3) and x.std() > 1 for x in views)
    buf = io.BytesIO()
    Image.fromarray(np.concatenate(views, axis=1)).save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


def from_demo(c):
    from .camera import change

    x = sources.load(c)
    view = c.get("view", "native")
    gain = np.array(c.get("gain", [1] * 6), float)
    if not np.isin(x["a"][:, 6], [-1, 1]).all():
        raise Reject("unsupported_gripper_stream")
    z = offline.encode(x["a"], gain, lock_first=c.get("lock_first", False))
    q = sources.create(x, False)
    try:
        init = sources.reset(q, x)
        for action in x["a"]:
            q.step(action)
            if q.check_success():
                break
        ok = bool(q.check_success())
        require(passed(dict(success=ok, **check_open(q, ok))), "offline_source_failed")
        episode = refine.Episode(q, c, init, x["a"], z, demo=x)
        planned, audit = refine.optimize(episode, c.get("lock_first", False))
    finally:
        q.close()

    # Only the selected stream is rendered, from a fresh environment.
    q = sources.create(x, True)
    try:
        require(sources.reset(q, x) == init, "offline_render_reset_mismatch")
        rig = sources.rig(q)
        setup_replay(rig, view, gain)
        # B+2 permits one extra neutral tick after the final full command.
        # Keep that tick and its own pre-action image if actually executed.
        candidates = planned + [[0] * 7]
        u = decode(candidates)

        frames = []
        for j, command in enumerate(u, 1):
            if (j - 1) % 4 == 0:
                rig.steps = j - 1
                change(rig)
                frames.append(image(q.sim))
            q.step(command)
            if q.check_success():
                break
        require(q.check_success(), "offline_replay_failed")
        require(j == audit["early"]["n"], "offline_render_timing_mismatch")
        tail = check_open(q, True)
        require(passed(dict(success=True, **tail)), "offline_release_failed")
    finally:
        q.close()
    tokens = candidates[: len(frames)]
    return (
        dict(
            kind="offline",
            task=x["goal"],
            init=init,
            source=x["path"],
            source_metadata_sha256=sources.provenance(x),
            **{k: x[k] for k in ("perturbation", "bddl_sha256") if k in x},
            source_sha256=sha(x["a"]),
            raw_steps=len(x["a"]),
            raw_pass=True,
            pad=z["pad"],
            cuts=[],
            masked_ticks=[],
            control_steps=j,
            neutral_steps=max(0, j - 4 * len(planned)),
            refinement=audit,
            release_tail=tail["release_tail"],
            test="post_success",
            gripper_offsets=z["offsets"],
            cmd_sha256=sha(u[:j]),
            tokens=tokens,
            view=view,
            gain=gain.tolist(),
            labels=[],
        ),
        frames,
    )


def source(c, out):
    require(c.get("casa_mode") != "mobile", "mobile_diagnostic_only")
    d = out / "raw" / c["key"]
    meta = read(d / "generation.json")
    assert meta["case"] == c
    if c.get("backend", "libero") != "libero":
        require(not meta.get("initially_solved"), "initially_solved")
    if c.get("layout") == "sampled":
        assert layout.digest(d / "layout.json") == meta["layout_sha256"]
        require(not meta["initially_solved"], "initially_solved")
    if "recovery_steps" in c:
        assert meta["horizon"] == c["recovery_steps"]
    require(not meta.get("context_exhausted"), "context_exhausted")
    require(not (meta.get("event") or {}).get("incomplete"), "incomplete_intervention")
    require(meta["success"], "teacher_failed")
    if meta["placement"]:
        require(meta["complete_programs"] and not meta["errors"], "incomplete_program")
    a = np.load(d / "actions.npy", allow_pickle=False)
    assert (
        sha(a) == meta["source_hash"]
        and a.shape == (len(a), 7)
        and np.isfinite(a).all()
        and np.abs(a).max() <= 1
    )
    trace = read(d / "trace.json")
    intervals = []
    if c.get("recovery"):
        ev = meta["event"]
        require(ev and meta["placement"], "no_intervention")
        assert (
            ev["mode"] == "drop"
            and ev["wait_ms"] == 400
            and ev["mask_end"] - ev["mask_begin"] == 20
        )
        intervals = [(ev["mask_begin"], ev["mask_end"])]
    spans = [
        (r["summary"]["begin"], r["summary"]["end"])
        for r in trace
        if r["summary"]["end"] > r["summary"]["begin"]
    ]
    cuts = []
    for start, end in sorted(spans + intervals):
        assert start == (cuts[-1] if cuts else 0)
        cuts.append(end)
    assert cuts[-1] == len(a)
    rig = read(d / "rig.json")
    assert rig["init"] == meta["init"] and rig["mode"] == c.get("view", "native")
    return (
        d,
        c["task"],
        c["seed"],
        meta["init"],
        a,
        cuts,
        meta if meta["placement"] else None,
        intervals,
        meta["source_hash"],
    )


def setup_replay(q, view, gain):
    from scipy.spatial.transform import Rotation

    from .camera import change

    q.variant = view
    set_gain(gain, q)
    main, hand = [q.cam_ids[k] for k in ("agentview", "wrist")]
    q.initial_rig = (
        q.model.cam_pos[main].copy(),
        *[Rotation.from_quat(np.roll(q.model.cam_quat[k], -1)) for k in (main, hand)],
    )
    q.prev = (0.0, 0.0, 0.0)
    change(q)


def normal_play(q, seed, init, u, frames=None, view="native", gain=None, *, observe=None):
    from .camera import change, fingerprint

    q.rs.ignore_done = False
    q.rs.robots[0].gripper.current_action = q.fresh_grip.copy()
    q.reset(seed)
    q.actions = []
    assert fingerprint(q) == init
    assert online.placement_body(q) is None, "placement requires a full program"
    if frames is not None:
        setup_replay(q, view, gain)
    if observe:
        observe(q.data)
    for k, cmd in enumerate(u):
        if q.over:
            break
        if frames is not None and k % 4 == 0:
            change(q)
            frames.append(image(q.rs.sim, getattr(q, "render_cams", None)))
        q.step(cmd)
        if observe:
            observe(q.data)
    require(q.success, "task_failed")
    n = q.steps
    assert np.array_equal(np.array(q.actions), u[:n])
    tail = check_open(q.env, True)
    require(passed(dict(success=True, **tail)), "post_success_failed")
    return dict(n=n, tail=tail["release_tail"], first=n, end=True, accepted=True)


def drop_distance(path, interval, pad):
    lo, hi = interval
    z = path[:, 2] * 100
    require(lo > 0 and hi + pad <= len(z), "incomplete_drop")
    peak = z[lo + pad - 1]
    fall = peak - z[hi + pad - 1]
    require(peak - z[0] > 4 and fall > 4, "drop_not_reproduced")
    return float(fall)


def regrasp(commands, raw, interval, pad, replay):
    lo, hi = interval
    assert np.array_equal(commands[lo + pad : hi + pad, 6], raw[lo:hi, 6])
    end = replay["release"]
    require(end >= hi + pad and np.any(commands[hi + pad : end, 6] > 0), "no_regrasp")


def from_teacher(c, out):
    d, task, seed, init, a, cuts, placement, intervals, expected = source(c, out)
    from .camera import change
    from .placement import play
    from .simulation import collection_budget, sim

    g = np.array(c.get("gain", [1] * 6), float)
    assert g.shape == (6,) and np.isfinite(g).all() and np.all(g > 0)
    z = encode_actions(
        a,
        cuts,
        g,
        intervals,
        lock_first=c.get("lock_first", False),
        backend=c.get("backend", "libero"),
    )
    pad, moves, tokens = z["pad"], z["gripper_moves"], z["tokens"]
    frames = []
    with collection_budget(c):
        q = sim.LiberoSim(task, profile="libero", camera_config="native", camera_view="native")
    q.fresh_grip = q.rs.robots[0].gripper.current_action.copy()
    view = c.get("view", "native")
    more = {}
    try:
        if c.get("layout") == "sampled":
            checksum = read(d / "generation.json")["layout_sha256"]
            layout.bind(q.env, d / "layout.json", checksum)
            more["layout_sha256"] = checksum
        if c.get("backend", "libero") != "libero":
            q.reset(seed)
            more["scene_sha256"] = online.scene_hash(q)
            assert more["scene_sha256"] == read(d / "generation.json")["scene_sha256"]
        masked = mask_ticks(intervals, pad, len(tokens))
        episode = refine.Episode(q, c, init, a, z, cuts=cuts)
        reference = refine.Reference(episode)
        if placement:
            raw, orig_obj = play(
                q,
                placement,
                a,
                after_reset=lambda env: reference.save(env.data),
                frames=lambda env, i, goal: reference.save(env.data),
            )
            require(raw["accepted"], "raw_placement_failed")
            if intervals:
                more["raw_drop_cm"] = drop_distance(orig_obj, intervals[0], 0)
        else:
            raw = normal_play(q, seed, init, a, observe=reference.save)
            assert raw["n"] == len(a)

        rendered = None

        def full_program(t, *, render=True):
            nonlocal rendered
            commands = expand(t, levels(9))
            pictures = []

            def before(env):
                setup_replay(env, view, g)
                pictures.append(image(env.rs.sim))

            def after(env, i, goal):
                if i < len(commands) and i % 4 == 0:
                    change(env)
                    pictures.append(image(env.rs.sim))

            if render:
                # A failed edit can fall back to the input program. Never apply
                # the view transform twice or keep frames from a rejected edit.
                pos, quat = q.model.cam_pos.copy(), q.model.cam_quat.copy()
                try:
                    check, path = play(
                        q, placement, commands, pad, frames=after, after_reset=before
                    )
                finally:
                    q.model.cam_pos[:] = pos
                    q.model.cam_quat[:] = quat
            else:
                check, path = play(
                    q, placement, commands, pad, after_reset=lambda env: set_gain(g, env)
                )
            if not check["accepted"]:
                return False
            if intervals:
                try:
                    fall = drop_distance(path, intervals[0], pad)
                    regrasp(commands, a, intervals[0], pad, check)
                except Reject:
                    return False
                if render:
                    more.update(b2_drop_cm=fall, wait_ms=400)
            if render:
                rendered = (check, pictures)
            return True

        if placement:
            require(full_program(tokens, render=False), "placement_failed")
        tokens, audit = refine.optimize(
            episode,
            c.get("lock_first", False),
            masked,
            program=full_program if placement else None,
            reference=reference,
        )
        candidates = tokens if placement else tokens + [[0] * 7]
        u = decode(candidates)
        if not placement:
            v = normal_play(q, seed, init, u, frames, view, g)
            assert v["n"] == audit["early"]["n"]
        else:
            if rendered is None:
                require(full_program(tokens), "placement_failed")
            v, frames = rendered
            assert np.array_equal(q.actions, u)
            more.update(
                release_step=v["release"],
                retreat_mm=v["retreat_mm"],
                raw_release_step=raw["release"],
            )
        instruction = q.facts["instruction"]
    finally:
        q.close()
    n = v["n"]
    assert len(frames) == (n + 3) // 4
    more["neutral_steps"] = max(0, n - 4 * len(tokens))
    tokens = candidates[: len(frames)]
    assert np.array_equal(decode(tokens)[:n], u[:n])
    return (
        dict(
            kind=(
                "recovery"
                if intervals
                else "placement" if placement else "view" if view != "native" else "rua"
            ),
            task=instruction,
            init=init,
            source=str(d / "actions.npy"),
            source_sha256=expected,
            raw_steps=len(a),
            raw_pass=raw["accepted"],
            raw_tail=raw["tail"],
            pad=pad,
            cuts=cuts,
            masked_ticks=mask_ticks(intervals, pad, len(tokens)),
            protected=intervals,
            control_steps=n,
            gripper_offsets=moves,
            refinement=audit,
            release_tail=v["tail"],
            first=v["first"],
            test="release" if placement else "post_success",
            cmd_sha256=sha(u[:n]),
            tokens=tokens,
            view=view,
            gain=g.tolist(),
            labels=[],
            **more,
        ),
        frames,
    )


def package(i, c, out):
    try:
        row, frames = from_demo(c) if "offline" in c else from_teacher(c, out)
    except (Reject, GripperAlignmentError, refine.RecodeFailure) as e:
        return dict(case=c, rejected=str(e))
    except Exception as e:
        if "offline" not in c:
            raise
        # robosuite's RandomizationError is not a RuntimeError. Its module
        # depends on the isolated worker's simulator and must not be imported
        # in the parent or passed through the process pool's result queue.
        if (
            type(e).__module__ == "robosuite.utils.errors"
            and type(e).__name__ == "RandomizationError"
            and str(e).startswith(("Cannot place all objects", "Failed to reset after "))
        ):
            return dict(case=c, rejected="offline_placement_failed")
        if c.get("backend") != "pro2" or not isinstance(e, RuntimeError):
            raise
        # The Pro2 simulator is only imported in its isolated workers. A scene
        # with no feasible placement cannot be replayed, even for a valid demo.
        if (
            type(e).__module__ == "libero.libero.envs.nonphysical_perturbations"
            and type(e).__name__ == "PerturbationValidationError"
            and (
                str(e).startswith("No collision-clear ")
                or str(e).endswith(
                    (" has no collision-clear placement", " has no collision-clear support position")
                )
                or str(e) in (
                    "D06 injected distractor initial pose is not collision-clear",
                    "No collision-free D20 robot displacement satisfies the configured limits",
                )
            )
        ):
            return dict(case=c, rejected="pro2_placement_failed")
        if str(e).startswith("Perturbation ") and str(e).endswith(
            (
                "makes the task successful at reset",
                "makes the task successful after loading its initial state",
            )
        ):
            return dict(case=c, rejected="pro2_initially_successful")
        raise
    from .camera import offsets

    angles = [offsets(row["view"], 4 * i) for i in range(len(frames))]
    if row["view"] != "native" and not np.any(np.abs(angles) > 1e-6):
        return dict(case=c, rejected="view_not_observed")
    row["camera_offsets"] = angles
    row.update(case=c, rule=RULE, frame_sha256=[hashlib.sha256(b).hexdigest() for b in frames])
    paths = [f"frames/{i:03}/{k:03}.png" for k in range(1, len(frames) + 1)]
    rec = record(row["task"], paths, row["tokens"], row["masked_ticks"])
    for path, frame in zip(paths, frames, strict=True):
        put(out / path, frame)
    row["paths"] = paths
    row["stage1"] = rec
    return row


def worker(arg):
    i, c, out = arg
    start = time.monotonic()
    r = package(i, c, out)
    r["build_seconds"] = time.monotonic() - start
    print(
        c["key"],
        r.get("rejected", "pass"),
        len(r.get("tokens", [])),
        "ticks",
        r.get("masked_ticks"),
        round(time.monotonic() - start, 1),
        "s",
        flush=True,
    )
    return r


def cpu_init():
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        MUJOCO_GL="osmesa",
        PYOPENGL_PLATFORM="osmesa",
        MUJOCO_EGL_DEVICE_ID="0",
        LP_NUM_THREADS="2",
    )
    rt = Path(os.environ["CONDA_PREFIX"]) / "glibc/lib/x86_64-linux-gnu/librt.so.1"
    if rt.exists():
        ctypes.CDLL(str(rt))


def publish(out, rows, allow_empty):
    """Publish only complete shards, in plan order even if the workers finish out of order."""
    meta = dict(
        rule=RULE,
        codec=refine.VERSION,
        gear_levels=codes[9],
        physics_hz=20,
        policy_hz=5,
        records=[],
        rejected=[],
    )
    tmp = out / "stage1.tmp"
    with tmp.open("w") as f:
        for row in rows:
            if "rejected" in row:
                meta["rejected"].append(row)
                continue
            f.write(dump(row.pop("stage1")) + "\n")
            meta["records"].append(row)
            row["stage1_line"] = len(meta["records"])
    if not meta["records"] and not allow_empty:
        raise ValueError("No passing episodes: " + dump(meta["rejected"]))
    tmp.replace(out / "stage1.jsonl")
    put(out / "replays.json", dump(meta).encode())


def runtime_key(case):
    return (
        case.get("backend", "libero"),
        case.get("runtime"),
        case.get("engine"),
        case.get("physics"),
    )


class Pools(ExitStack):
    """Only the central dispatcher issues work. Keep incompatible simulator imports apart."""

    def __init__(self, workers):
        super().__init__()
        self.workers = workers
        self.pools = {}

    def submit(self, job):
        key = runtime_key(job[1])
        if key not in self.pools:
            self.pools[key] = self.enter_context(
                ProcessPoolExecutor(
                    self.workers,
                    initializer=cpu_init,
                    mp_context=multiprocessing.get_context("spawn"),
                )
            )
        return self.pools[key].submit(worker, job)


def scheduled(jobs, workers):
    # RUA recovery can take much longer than a typical offline demo. Start it
    # early. Interleave runtimes, never sharing their simulator module caches.
    queues = {}
    for job in sorted(jobs, key=lambda j: (not j[1].get("recovery"), "offline" in j[1])):
        c = job[1]
        key = runtime_key(c)
        queues.setdefault(key, deque()).append(job)
    ready = deque(queues)
    active = {}
    with Pools(workers) as pools:
        while ready or active:
            while ready and len(active) < workers:
                key = ready.popleft()
                job = queues[key].popleft()
                active[pools.submit(job)] = job
                if queues[key]:
                    ready.append(key)
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                i, _, out = active.pop(future)
                yield out, i, future.result()


def build_many(shards, workers, *, allow_empty=False):
    """Share a global CPU work limit across shards, retaining per-shard resume markers."""
    if workers < 1:
        raise ValueError("Need at least one worker")
    jobs = []
    results = {}
    left = {}
    for out, plan in shards.items():
        if (out / "replays.json").exists():
            if read(out / "replays.json")["codec"] != refine.VERSION:
                raise ValueError("Different action codec. Use a fresh output directory.")
            print("Using completed replays", out)
            continue
        if not plan:
            raise ValueError("Empty shard")
        results[out] = [None] * len(plan)
        left[out] = len(plan)
        jobs.extend((i, c, out) for i, c in enumerate(plan, 1))
    for out, i, row in scheduled(jobs, workers):
        results[out][i - 1] = row
        left[out] -= 1
        if not left[out]:
            publish(out, results.pop(out), allow_empty)


def build(plan, out, workers, *, allow_empty=False):
    build_many({out: plan}, workers, allow_empty=allow_empty)
