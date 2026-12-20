"""Task-agnostic event detection and a monotone clock for a 5 Hz command stream."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation, Slerp
from .. import codec


@dataclass
class Timeline:
    ticks: np.ndarray
    source: np.ndarray
    weights: np.ndarray
    roles: np.ndarray
    edges: np.ndarray


def windows(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def infer(x):
    """Contacts refer to independently mobile links. Robot contacts are in row -1."""
    p, c, cloud, g = x["pos"], x["contact"], x["cloud"], x["group"]
    a = x["a"]
    end = len(a)
    limit = len(p) - 1
    dyn = x["dynamic"]
    loose = x["rigid"]
    events = []
    spans = []

    def event(t, name):
        events.append((int(t), name))

    for t in codec.edges(a):
        event(t, "close" if a[t, 6] > 0 else "open" if a[t, 6] < 0 else "hold")
    for t in x["cuts"]:
        event(t, "decision")
    event(end, "end")
    changes = codec.edges(a)
    starts = [k for k in [0, *changes] if a[k, 6] > 0]
    for start in starts:
        stop = next((k for k in changes if k > start and a[k, 6] < 0), end)
        if stop - start < 4 or not len(dyn):
            continue
        # Associate by sustained contact early in the grasp, with proximity as a tie break.
        s0 = min(start + 3, stop - 1)
        s1 = min(start + 26, stop)
        hits = c[s0:s1, -1, dyn].sum(0)
        dist = np.linalg.norm(p[start, dyn] - x["p"][start], axis=1)
        obj = int(dyn[(hits - 0.4 * np.minimum(dist, 0.4)).argmax()])
        touched = np.flatnonzero(c[start:stop, -1, obj]) + start
        if len(touched) < 3:
            continue
        held = int(touched[0])
        event(held, "touch")
        movable = obj in loose
        motion = np.linalg.norm(p[held:stop, obj] - p[held, obj], axis=-1)
        delta = (p[held:stop, obj, 2] - p[held, obj, 2]) if movable else motion
        lifted = np.flatnonzero(delta > 0.009)
        lift = int(held + lifted[0]) if len(lifted) else held
        if len(lifted):
            event(lift, "lift" if movable else "articulation")
        goal = 0
        engage = int(stop)
        closest = int(stop)
        if movable and len(lifted):
            # Score NEW contacts near placement and proximity to collision shapes.
            # Persistent supports have no evidence of a new interaction.
            finish = min(stop, limit)
            low = max(lift + 2, stop - 25)
            high = min(stop + 12, limit + 1)
            peers = []
            oc = g == obj
            for v in np.unique(g):
                if v == obj or not oc.any():
                    continue
                vc = g == v
                d = cdist(cloud[finish, oc], cloud[finish, vc]).min()
                origin = cdist(cloud[start, oc], cloud[start, vc]).min()
                duration = c[low:high, obj, v].sum()
                continuing = c[max(0, start - 5) : start + 1, obj, v].any()
                fresh = duration >= 2 and not continuing
                if not fresh and (d > 0.14 or origin - d < 0.025):
                    continue
                peers.append(
                    (d - 0.15 * fresh + 0.10 * continuing - 0.002 * min(8, duration), int(v))
                )
            if peers:
                goal = min(peers)[1]
                gc = g == goal
                dist = np.array(
                    [cdist(cloud[k, oc], cloud[k, gc]).min() for k in range(lift, finish + 1)]
                )
                closest = int(lift + dist.argmin())
                contact = np.flatnonzero(c[lift : finish + 1, obj, goal]) + lift
                near = np.flatnonzero(dist <= min(dist.min() + 0.042, 0.095)) + lift
                engage = int(contact[0]) if len(contact) else int(near[0]) if len(near) else closest
                event(engage, "interaction" if len(contact) else "approach")
                event(closest, "closest")
        spans.append(
            dict(
                start=int(start),
                stop=int(stop),
                touch=held,
                lift=lift,
                obj=obj,
                goal=goal,
                engage=engage,
                closest=closest,
                free=bool(movable),
            )
        )
    # Ungrasped links can move too (drawer, hinged lid).
    for k in dyn:
        if k in loose:
            continue
        for lo, hi in windows(c[:, -1, k]):
            if hi - lo < 4 or any(
                s["obj"] == k and lo <= s["stop"] and hi >= s["start"] for s in spans
            ):
                continue
            event(lo, "link_touch")
            event(min(hi, end), "link_leave")
    return sorted(set(events)), spans


def relation_roles(grid, spans, w=None):
    """Map the inferred contacts onto any source-time grid, including a frozen sparse plan."""
    roles = np.zeros((len(grid), 3), int)
    for s in spans:
        held, lift, goal, at = s["touch"], s["lift"], s["goal"], s["engage"]
        phase = np.where(
            grid < held,
            1,
            np.where(grid < lift + 2, 2, np.where((grid >= at - 13) & bool(goal), 4, 3)),
        )
        valid = (grid >= s["start"] - 9) & (grid <= s["stop"] + 3)
        roles[valid] = np.stack(
            [np.full(len(grid), s["obj"]), np.full(len(grid), goal), phase], axis=1
        )[valid]
        if goal and w is not None:
            w[valid & (phase == 4)] = np.maximum(w[valid & (phase == 4)], 1.25)
    return roles


def timeline(x, gain, locked):
    """Resample the integral of the source OSC inputs. Source ticks are never resampled as poses."""
    a = x["a"]
    pad = int(x["pad"])
    tokens = x["tokens"]
    m = len(tokens)
    e = codec.edges(a)
    ge = codec.edges(tokens)
    assert len(e) == len(ge)
    events, spans = infer(x)

    def tick(z):
        return int(np.clip((z + pad + 2) // 4, 0, m))

    # Replanning is offline only. Keep the gain-blind prefix on its original grid.
    assert not len(x["cuts"])
    lock = np.arange(m) < locked
    hard = np.r_[0, ge, m]
    orig = np.interp(np.arange(m + 1), hard, np.r_[-pad, e, len(a)])
    points = {0, m, *ge.tolist()}
    points.add(locked)
    tight = np.zeros(m, dtype=float)

    def slow(lo, hi, factor):
        l = max(0, lo)
        r = min(m, hi)
        if r > l:
            tight[l:r] = np.maximum(tight[l:r], factor)

    for k in ge:
        if tokens[k, 6] != 0:
            slow(k - 3, k, 0.35)
    slow(m - 4, m, 0.27)
    for t, name in events:
        k = tick(t)
        points.add(k)
        if name in ("interaction", "approach", "closest", "link_touch"):
            slow(k - 3, k + 2, 0.42)
        if name in ("lift", "link_leave", "articulation"):
            slow(k - 1, k + 1, 0.20)
    points.update((np.flatnonzero(np.diff(tight) != 0) + 1).tolist())
    points = sorted(points)

    def warp(scale):
        src = [0.0]
        for lo, hi in zip(points, points[1:]):
            n = hi - lo
            duration = n
            if not lock[lo:hi].any():
                if tight[lo]:
                    duration += int(np.floor(0.5 + n * tight[lo] * scale))
                elif n >= 7 and scale > 0:
                    # Shorten only smooth motion with actuator headroom.
                    u = a[max(0, int(orig[lo])) : int(orig[hi]), :6]
                    if (
                        np.abs(u).max() < 0.76
                        and np.max(np.linalg.norm(np.diff(u, axis=0), axis=1)) < 0.44
                    ):
                        duration -= min(n - 2, round(0.14 * scale * n))
            src.extend(np.linspace(lo, hi, duration + 1)[1:])
        return np.array(src)

    native = int(x["native_horizon"])
    src = warp(1.0)
    if 4 * len(src) > native:
        src = warp(0.0)
    assert 4 * len(src) <= native and (np.diff(src) > 0).all()
    edges = np.interp(src, np.arange(m + 1), orig)
    ticks = len(src) - 1
    # A pulse or an edge on the source grid is never averaged into a neighbouring phase.
    mid = np.floor((src[1:] + src[:-1]) / 2).astype(int)
    gripper = tokens[mid, 6]
    assert np.array_equal(
        gripper[np.r_[0, np.flatnonzero(np.diff(gripper)) + 1]], a[np.r_[0, e], 6]
    )
    cum = np.vstack([np.zeros(6), np.cumsum(a[:, :6], axis=0)])
    integral = np.array([np.interp(edges, np.arange(len(cum)), v) for v in cum.T]).T
    u = np.diff(integral, axis=0) / 4.0
    np.testing.assert_allclose(u.sum(0) * 4.0, cum[-1], atol=1e-10)
    mapped = [
        (int(np.floor(0.5 + np.interp(t, edges, np.arange(ticks + 1)))), name, int(t))
        for t, name in events
    ]
    anchors = {k for k, n, _ in mapped if k}
    anchors.update(np.flatnonzero(np.diff(gripper)) + 1)
    plan = np.array(
        codec.search(
            (0, np.c_[u, gripper], np.ones(ticks), np.array(sorted(anchors))),
            codec.levels(9) * gain[:, None],
            prefix=tokens[:locked, :6],
        )
    )
    grid = np.interp(np.arange(1, ticks * 4 + 1) / 4, np.arange(ticks + 1), edges)
    d = np.min(
        np.abs(grid[:, None] - np.array([t for t, name in events if name != "decision"])), axis=1
    )
    w = 0.47 + 1.65 * np.exp(-0.5 * (d / 3.4) ** 2)
    roles = relation_roles(grid, spans, w)
    return Timeline(plan, grid, w, roles, edges)


def interpolate(x, grid):
    """20 Hz target sampler, continuous translation plus shortest-arc SO(3)."""
    n = len(x["p"])
    grid = np.clip(grid, 0, n - 1)
    i = np.floor(grid).astype(int)
    j = np.minimum(i + 1, n - 1)

    def lerp(key):
        a = x[key]
        f = (grid - i).reshape((-1,) + (1,) * (a.ndim - 1))
        return a[i] + f * (a[j] - a[i])

    def rot(r):
        return Slerp(np.arange(n), Rotation.from_matrix(r))(grid).as_matrix()

    return dict(
        p=lerp("p"),
        gap=lerp("gap"),
        r=rot(x["r"]),
        pos=lerp("pos"),
        joints=lerp("joints"),
        rot=np.stack([rot(v) for v in x["rot"].transpose(1, 0, 2, 3)], axis=1),
    )
