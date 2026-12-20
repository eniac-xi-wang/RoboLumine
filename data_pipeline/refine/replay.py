"""Independent early and whole-tick replay and bounded terminal rescheduling."""

from dataclasses import dataclass, field

import numpy as np
from .. import codec
from ..terminal import check_open, passed, STEPS, TAIL
from .physics import Branch, RecodeFailure, book
from .events import infer
from .plan import approach, candidates
from .sparsify import OPEN, snapshot


@dataclass
class ReplayTrace:
    """Only the selected, unedited whole replay supplies sparse search checkpoints."""

    states: np.ndarray | None = None
    checkpoints: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    released: dict = field(default_factory=dict)


def verify(q, tokens, whole, trace=None):
    q.reset()
    env = q.env
    y = codec.expand(np.vstack([tokens, np.zeros((1, 7), int)]), codec.levels(9))
    assert len(y) <= q.horizon
    first = None
    trajectory = []
    capture = whole and trace is not None
    if capture:
        branch = Branch(q)
        trace.checkpoints.append(branch.save())
    for k, u in enumerate(y, 1):
        # Use the ordinary environment step even after a mid-tick success.
        if capture and k % 4 == 0:
            prev = q.d.site_xpos[q.site].copy()
        env.step(u)
        if capture and k % 4 == 0:
            trace.checkpoints.append(branch.save())
            trace.frames.append((snapshot(q), q.pose()[2], prev))
        ok = bool(env.check_success())
        trajectory.append(np.r_[q.d.qpos.copy(), q.d.qvel.copy()])
        if ok and first is None:
            first = k
        if first and (not whole or k % 4 == 0):
            break
    tail = check_open(env, ok)
    if trace is not None and ok:
        trace.released["whole" if whole else "early"] = snapshot(q)
    result = dict(
        first=first,
        hit=ok,
        n=k,
        stable=passed(dict(success=ok, **tail)),
        tail=list(map(int, tail["release_history"])),
    )
    return result, np.array(trajectory)


def pair(q, t, *, capture=True):
    trace = ReplayTrace()
    cache = trace if capture else None
    e, a = verify(q, t, False, cache)
    if not e["hit"]:
        trace.states = a
        return e, dict(e), trace
    w, b = verify(q, t, True, cache)
    if getattr(q, "rua", False):
        np.testing.assert_array_equal(a, b[: len(a)])
    elif not np.array_equal(a, b[: len(a)]):
        raise RecodeFailure("dual_replay_diverged")
    trace.states = b
    return e, w, trace


def retry(q, x, t, edges, e, states, locked):
    # Only the two commands ending at the first hit may move. Preserve gripper changes.
    hi = min(len(t), (e["first"] + 3) // 4)
    lo = hi - 2
    if lo < locked or t[lo, 6] != t[lo + 1, 6]:
        return None, 0
    vec = approach(x, dict(spans=infer(x)[1]), round(edges[hi]))
    axis = int(np.argmax(abs(vec)))
    sign = int(np.sign(vec[axis])) or 1
    q.reset()
    b = Branch(q)
    if lo:
        for u in codec.expand(t[:lo], book):
            b.step(u)
        if not np.array_equal(np.r_[q.d.qpos, q.d.qvel], states[lo * 4 - 1]):
            raise RecodeFailure("terminal_replay_diverged")
    anchor = b.save()

    def check(seg, whole):
        b.load(anchor)
        hit = False
        for k, u in enumerate(codec.expand(seg, book), 1):
            b.step(u)
            ok = q.env.check_success()
            hit = hit or ok
            if hit and (not whole or k % 4 == 0):
                break
        if not ok:
            return False
        checks = []
        for _ in range(STEPS):
            b.step(OPEN)
            checks.append(bool(q.env.check_success()))
        return all(checks[-TAIL:])

    n = 0
    for cmd in candidates(t[lo:hi], axis, sign):
        y = np.vstack([t[:lo], cmd, t[hi:]])
        if 4 * (len(y) + 1) > x["native_horizon"]:
            continue
        seg = np.vstack([y[lo:], np.zeros((1, 7), int)])[: len(cmd) + 1]
        n += 1
        if check(seg, True) and check(seg, False):
            early, whole, both = pair(q, y)
            if early["stable"] and whole["stable"]:
                changed = np.r_[
                    edges[:lo], np.linspace(edges[lo], edges[hi], 1 + len(cmd)), edges[hi + 1 :]
                ]
                assert len(changed) == len(y) + 1 and np.all(np.diff(changed) > 0)
                return (y, changed, early, whole, both), n
    return None, n
