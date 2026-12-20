"""Paired LIBERO evaluation. The policy only sees pixels, instruction and executed replies."""

import argparse
from pathlib import Path
import random
import time
import numpy as np
import torch
from data_pipeline.protocol import ACTION_START, THOUGHT_START, render
from data_pipeline.codec import expand, levels
from data_pipeline.terminal import classify, check_open, passed
from train.index import config, DEFAULT, read_index, save


def intervention(tick):
    return [0] * 6 + [-1 if tick < 2 else 0]


def capture_frame(q):
    images = [
        q.rs.sim.render(width=224, height=224, camera_name=c)[::-1]
        for c in ("agentview", "robot0_eye_in_hand")
    ]
    return torch.from_numpy(np.concatenate(images, axis=1))


def placement_body(q):
    # Access to the simulator goal is restricted to the recovery trigger and scoring.
    return next((g[1] for g in q.rs.parsed_problem["goal_state"] if g[0] in ("on", "in")), None)


def position(q, obj):
    return q.rs.object_states_dict[obj].get_geom_state()["pos"].copy()


def released(goals, start):
    if start is None or len(goals) < start + 12:
        return False
    checks = classify(goals[start : start + 12])
    return bool(goals[-1] and all(checks["release_tail"]))


def drop_ready(tick, height_cm, c):
    return height_cm > c["lift_cm"]


def episode(policy, c, task, seed, group, known):
    from data_pipeline.simulation import sim
    from data_pipeline.build import setup_replay
    from data_pipeline.camera import fingerprint, change

    random.seed(seed)
    np.random.seed(seed)
    q = sim.LiberoSim(task, profile="libero", camera_config="native", camera_view="native")
    started = False
    try:
        q.rs.ignore_done = False
        q.reset(seed)
        q.actions = []
        init = fingerprint(q)
        if init in known:
            raise ValueError(f"Initial state already in SFT corpus: {task} seed {seed}")
        view = c["view"] if group in ("view", "both") else "native"
        gain = c["gain"] if group in ("gain", "both") else [1.0] * 6
        setup_replay(q, view, np.asarray(gain))
        obj = placement_body(q)
        if group == "recovery" and obj is None:
            raise ValueError("Recovery requires a placement task")
        if obj is not None:
            q.program_goals = []
            z0 = float(position(q, obj)[2])
        policy.start(q.info.language)
        started = True
        book = levels(9)
        trace = []
        drop_start = drop_cm = release = None
        closed = False
        stable = False
        for k in range(c["horizon"]):
            if q.over:
                break
            start = time.perf_counter()
            change(q)
            frame = capture_frame(q)
            if group == "recovery" and drop_start is None and closed:
                z = float(position(q, obj)[2])
                if drop_ready(k, 100 * (z - z0), c):
                    drop_start = k
                    z_drop = z
            override = None
            if drop_start is not None and k - drop_start < c["recovery_ticks"]:
                override = intervention(k - drop_start)
            r = policy.act(frame, override)
            a = r["action"]
            if a[6] > 0:
                closed = True
                release = None
            elif a[6] < 0:
                if closed and override is None:
                    release = q.steps
                closed = False
            for command in expand([a], book):
                if q.over:
                    break
                q.step(command)
            if drop_start is not None and k - drop_start == c["recovery_ticks"] - 1:
                drop_cm = 100 * (z_drop - float(position(q, obj)[2]))
            trace.append(
                dict(
                    action=a,
                    think=r["plan"],
                    forced=override is not None,
                    seconds=time.perf_counter() - start,
                    text=r.get("text"),
                    accepted=r.get("accepted", 0),
                    proposed=r.get("proposed", 0),
                    mtp_rounds=r.get("mtp_rounds", 0),
                    mtp_proposed=r.get("mtp_proposed", 0),
                    mtp_accepted=r.get("mtp_accepted", 0),
                    mtp_committed=r.get("mtp_committed", 0),
                )
            )
            if obj is not None:
                stable = released(q.program_goals, release)
                if stable:
                    break
            elif q.success:
                stable = passed(dict(success=True, **check_open(q.env, True)))
                break
        valid_drop = drop_cm is not None and drop_cm > c["drop_cm"]
        success = stable and (group != "recovery" or valid_drop)
        return dict(
            group=group,
            task=task,
            seed=seed,
            init=init,
            gain=gain,
            view=view,
            success=success,
            trigger=drop_start,
            drop_cm=drop_cm,
            valid_drop=valid_drop,
            steps=q.steps,
            release=release,
            trace=trace,
        )
    finally:
        if started:
            policy.close()
        q.close()


def metrics(rows):
    out = {}
    for group in sorted({r["group"] for r in rows}):
        tests = [r for r in rows if r["group"] == group]
        ticks = [x for r in tests for x in r["trace"] if not x["forced"]]
        delays = {}
        for think in (False, True):
            times = [x["seconds"] * 1000 for x in ticks if x["think"] == think]
            if times:
                delays["plan" if think else "direct"] = np.percentile(times, [50, 95]).tolist()
        proposals = sum(t.get("mtp_proposed", 0) for t in ticks)
        rounds = sum(t.get("mtp_rounds", 0) for t in ticks)
        out[group] = dict(
            episodes=len(tests),
            successes=sum(r["success"] for r in tests),
            triggered=sum(r["trigger"] is not None for r in tests),
            verified_drops=sum(r["valid_drop"] for r in tests),
            ticks=len(ticks),
            think=sum(t["think"] for t in ticks),
            latency_ms_p50_p95=delays,
            mtp_proposed=proposals,
            mtp_acceptance=sum(t["mtp_accepted"] for t in ticks) / proposals if proposals else None,
            mtp_per_round=sum(t["mtp_committed"] for t in ticks) / rounds if rounds else None,
        )
    return out


@torch.inference_mode()
def verify_override(policy, ticks):
    # Exercise the control override even when a short, untrained rollout never lifts an object.
    policy.start("Pick up the object.")
    try:
        frame = torch.zeros((224, 448, 3), dtype=torch.uint8)
        for i in range(ticks):
            policy.act(frame, intervention(i))
        anchors, recent = policy.replies()
        assert not anchors and recent == [
            ACTION_START + render(intervention(i)) for i in range(ticks)
        ]
        reply = policy.act(frame, None)
        assert len(reply["action"]) == 7
        thought = policy.act(frame, mode="plan")
        direct = policy.act(frame, mode="direct")
        assert thought["text"].startswith(THOUGHT_START) and direct["text"].startswith(ACTION_START)
        anchors, recent = policy.replies()
        assert anchors[-1] == thought["text"] and recent == [direct["text"]]
        print("forced history and next action verified", ticks)
    finally:
        policy.close()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--backend", choices=("sash", "vllm"), default="sash")
    ap.add_argument("--no-speculation", action="store_true")
    ap.add_argument("--think-decoder", choices=("auto", "mtp", "graph", "original"), default="auto")
    ap.add_argument("--mode", choices=["auto", "direct"], default="auto")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", type=int, help="one task/seed, cap ticks per condition")
    args = ap.parse_args()
    if args.smoke is not None and args.smoke < 1:
        ap.error("--smoke must be positive")
    if args.think_decoder != "auto" and (args.backend != "sash" or args.no_speculation):
        ap.error("Explicit Think decoder requires SASH speculation")
    cfg = config(args.config)
    c = cfg["evaluation"]
    if args.smoke:
        c.update(seeds=c["seeds"][:1], tasks=c["tasks"][:1], horizon=args.smoke)
    initial = read_index(cfg)["initial"]
    if args.backend == "sash":
        from model.policy import Policy

        policy = Policy(
            args.checkpoint,
            args.mode,
            cfg["history"],
            speculate=not args.no_speculation,
            think_decoder=args.think_decoder,
        )
    else:
        from model.vllm_policy import VLLMPolicy

        policy = VLLMPolicy(
            args.checkpoint, args.mode, cfg["history"], verify_prompt=bool(args.smoke)
        )
    if args.smoke:
        verify_override(policy, c["recovery_ticks"])
    rows = []
    for task in c["tasks"]:
        for seed in c["seeds"]:
            paired = None
            for group in c["groups"]:
                r = episode(policy, c, task, seed, group, initial)
                if paired is not None and paired != r["init"]:
                    raise ValueError("Unpaired initial state")
                paired = r["init"]
                rows.append(r)
                report = dict(
                    checkpoint=args.checkpoint,
                    mode=args.mode,
                    backend=args.backend,
                    think_decoder=policy.target.think_decoder if args.backend == "sash" else None,
                    speculation=args.backend == "sash" and not args.no_speculation,
                    smoke=args.smoke,
                    config=c,
                    metrics=metrics(rows),
                    episodes=rows,
                )
                save(args.out, report)
                print(group, task, seed, report["metrics"][group])


if __name__ == "__main__":
    main()
