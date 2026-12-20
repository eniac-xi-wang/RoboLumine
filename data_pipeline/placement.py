"""Finish the entire placement program before applying the release criterion."""

import numpy as np

from .camera import fingerprint
from . import online
from .terminal import TAIL, classify


def opening(u):
    change = np.flatnonzero((u[:, 6] < 0) & np.r_[True, u[:-1, 6] >= 0])
    return int(change[-1]) if len(change) else None


def placement_passed(r, replay):
    # Retreat height is diagnostic. Only the window and completed task determine acceptance.
    complete = r["complete_programs"] and not r["errors"] and replay["complete"]
    return bool(complete and replay["end"] and len(replay["tail"]) == TAIL and all(replay["tail"]))


def play(q, r, u, pad=0, frames=None, *, after_reset=None):
    q.rs.ignore_done = False
    q.rs.robots[0].gripper.current_action = q.fresh_grip.copy()
    q.reset(r["seed"])
    q.actions = []
    assert fingerprint(q) == r["init"]
    if after_reset is not None:
        after_reset(q)
    q.program_goals = []
    ts = []
    xyz = []
    obj = online.placement_body(q)
    assert obj is not None
    for i, x in enumerate(u, 1):
        if q.over:
            break
        q.step(x)
        goal = q.program_goals[-1]
        ts.append(q.tcp()[:3, 3].copy())
        xyz.append(online.position(q, obj))
        if frames:
            frames(q, i, goal)
    goals = q.program_goals
    q.program_goals = None
    n = len(ts)
    assert len(goals) == n and q.steps == n
    t0 = opening(u[:n])
    if t0 is not None and not np.any(u[:t0, 6] > 0):
        t0 = None
    # j=0 means the first release command, and goals[j] is at +50 ms.
    window = goals[t0 : t0 + 12] if t0 is not None else []
    end_open = next((x["end"] + pad for x in reversed(r["motions"]) if x["op"] == "gripper"), None)

    check = classify(window if len(window) == 12 else [])
    v = dict(
        n=n,
        first=next((i for i, v in enumerate(goals, 1) if v), None),
        end=bool(goals[-1]),
        complete=n == len(u),
        release=t0,
        tail=check["release_tail"],
    )
    if t0 is not None:
        # A combined goto/grip may have no separate gripper motion entry.
        if end_open is None or end_open <= t0:
            end_open = next((i for i in range(t0, n) if u[i, 6] >= 0), n)
        start = min(n - 1, end_open - 1)
        v["retreat_mm"] = 1000 * float(ts[-1][2] - ts[start][2])
    v["accepted"] = placement_passed(r, v)
    return v, np.array(xyz)
