"""One-tick MPC using a source clock, event constraints and SE(3) relations.
No success predicates, task identities, or ground truth from the evaluation replay.
"""

import itertools

import numpy as np
from scipy.spatial.transform import Rotation
from .physics import Branch, book, values, gears, ax, signal_regularizer
from .events import interpolate, timeline


def rel(p, r, o, a):
    return r.T @ (o - p), r.T @ a


def residual(p, r, p0, r0):
    return np.r_[1000 * (p - p0), 100 * Rotation.from_matrix(r @ r0.T).as_rotvec()]


def goal_relation(ref, k, role, o, a, g, h):
    """Object in the target frame, plus world drift of the target itself."""
    obj, goal, phase = role
    assert phase >= 3 and goal
    u, v = ref["pos"][k, obj], ref["rot"][k, obj]
    target = rel(ref["pos"][k, goal], ref["rot"][k, goal], u, v)
    err = residual(*rel(g, h, o, a), *target)
    drift = residual(g, h, ref["pos"][k, goal], ref["rot"][k, goal])
    weight = 2.6 if phase == 4 else 0.44
    cost = weight * (min(75.0**2, err @ err) + 0.55 * min(40.0**2, drift @ drift))
    return cost, target


def relation(q, ref, k, role):
    """Relative frame cost. Also return the implied world error at the hand for proposal generation."""
    obj, goal, phase = role
    d = q.d
    p = d.site_xpos[q.site]
    r = d.site_xmat[q.site].reshape(3, 3)
    o = d.xpos[obj]
    a = d.xmat[obj].reshape(3, 3)
    f = ref["p"][k]
    b = ref["r"][k]
    u = ref["pos"][k, obj]
    v = ref["rot"][k, obj]
    # Object-in-gripper alignment is most important during acquisition.
    actual = rel(p, r, o, a)
    wanted = rel(f, b, u, v)
    e = residual(*actual, *wanted)
    cost = (0.0, 0.85, 1.25, 0.32, 0.12)[phase] * np.minimum(e @ e, 65.0**2)
    correction = None
    if phase == 1:
        # Relative eef target if the object has shifted during approach.
        rot = a @ v.T
        correction = residual(p, r, o + rot @ (f - u), rot @ b)
    if phase >= 3 and goal:
        g = d.xpos[goal]
        h = d.xmat[goal].reshape(3, 3)
        goal_cost, target = goal_relation(ref, k, role, o, a, g, h)
        cost += goal_cost
        # Keep the measured grasp transform when deriving the next hand target.
        rot = h @ target[1] @ a.T
        correction = residual(p, r, g + h @ target[0] + rot @ (p - o), rot @ r)
    return cost, correction


def plan(q, x, locked):
    line = timeline(x, q.gain, locked)
    target = interpolate(x, line.source)
    q.p, q.r, q.gap = target["p"], target["r"], target["gap"]
    q.hinges = target["joints"]
    q.objects = target["pos"][:, q.ids]
    # 200 ms prediction with the same discrete OSC codebook as B+2.
    cmds = line.ticks.copy()
    b = Branch(q)
    predicted = []
    w = np.r_[0.57 * np.array([0.08, 0.16, 0.26, 0.50]), 0.43]
    response = np.array([0.105, 0.293, 0.503, 0.72])[:, None] * 50.0
    for t, nom in enumerate(line.ticks):
        k = 4 * t + 3
        ix = np.arange(k - 3, k + 1)
        scale = line.weights[ix]
        coast = 1.35 if t + 1 < len(cmds) else 0.0
        resp = np.vstack([response, response[-1] + coast * (response[-1] - response[-2])])
        last = cmds[t - 1, :6] if t else np.zeros(6, int)
        prev = cmds[t - 2, :6] if t >= 2 else np.zeros(6, int)
        reg = signal_regularizer(prev[:, None], last[:, None], t, gears, nom[:6, None], 1.7)
        if t + 1 < len(cmds):
            nxt = line.ticks[t + 1, :6, None]
            reg += 1.7 * (0.50 * (gears != nxt) + 0.8 * (gears * nxt < 0))
        start = b.save()
        role = line.roles[k]
        use = role[0] > 0

        def evaluate(cmd):
            err, other, state, path = b.run(cmd, ix)
            ex = np.vstack([err, err[-1] + coast * (err[-1] - err[-2])])
            cost = float(
                (w * np.r_[scale, scale[-1]]) @ np.sum(ex**2, axis=1)
                + ((w[:4] + [0.0, 0.0, 0.0, 0.43]) * scale) @ other
            )
            cost += reg[ax, cmd[:6] + 4].sum()
            penalty = 0.0
            if use:
                penalty, delta = relation(q, target, k, role)
                cost += penalty
                if delta is not None:
                    ex += (0.70 if role[2] == 4 else 0.32) * np.clip(delta - err[-1], -18, 18)
            return cost, cmd.copy(), state, path, ex, float(penalty)

        orig = evaluate(nom)
        best = orig
        movement = (book - values(nom)[:, None]) * q.gain[:, None]
        limit = np.abs(gears - nom[:6, None]) <= 2
        unique = {tuple(nom)}
        for gain in () if t < locked else (1.0, 0.60, 1.55):
            error = orig[4][:, :, None] + gain * resp[:, :, None] * movement
            loss = ((w * np.r_[scale, scale[-1]])[:, None, None] * error**2).sum(0) + reg
            loss[~limit] = np.inf
            cmd = nom.copy()
            cmd[:6] = loss.argmin(1) - 4
            if tuple(cmd) in unique:
                continue
            unique.add(tuple(cmd))
            b.load(start)
            trial = evaluate(cmd)
            if trial[0] < best[0] - 1e-8:
                best = trial
        b.load(best[2])
        predicted.extend(best[3])
        cmds[t] = best[1]
    assert np.array_equal(cmds[:, 6], line.ticks[:, 6])
    return cmds, line.edges, np.array(predicted)


def approach(x, info, t):
    a = max(0, t - 10)
    b = min(t, len(x["p"]) - 1)
    for span in info["spans"]:
        o, g = span["obj"], span["goal"]
        if g and span["lift"] <= b <= span["stop"] + 3:
            r = x["rot"][:, g]
            u = x["pos"][:, o] - x["pos"][:, g]
            return r[b] @ (r[b].T @ u[b] - r[a].T @ u[a])
    return x["p"][b] - x["p"][a]


def candidates(last, axis, sign):
    # Reschedule the last 400 ms across one, two or three 200 ms ticks.
    # A one-level transverse adjustment is tested only on the native two-tick grid.
    for n in (2, 1, 3):
        raw = np.vstack([np.zeros(6), np.cumsum([values(v) for v in last], axis=0)])
        z = np.array([np.interp(np.linspace(0, 2, n + 1), np.arange(3), v) for v in raw.T]).T
        levels = abs(np.diff(z, axis=0)[:, :, None] - book[None, :, :]).argmin(-1) - 4
        tmp = np.c_[levels, np.full(n, last[-1, 6])]
        for i, j in itertools.product(range(5) if n > 1 else (0,), range(1, 5)):
            u = tmp.copy()
            if n > 1:
                u[-2, axis] = sign * i
            u[-1, axis] = sign * j
            yield u
    for transverse in range(3):
        if transverse == axis:
            continue
        for dx, i, j in itertools.product((-1, 1), range(5), range(1, 5)):
            u = last.copy()
            u[-2:, axis] = [sign * i, sign * j]
            u[-1, transverse] += dx
            if abs(u[-1, transverse]) <= 4:
                yield u
