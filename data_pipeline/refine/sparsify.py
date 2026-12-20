"""Bounded three/five-tick edits with two release checks and relative pose constraints."""

from collections import Counter
import numpy as np
from .. import codec
from ..terminal import STEPS, TAIL
from .physics import Branch, book
from .events import relation_roles
from .plan import relation, goal_relation
from .windows import WIDTHS, FIELDS, metrics, propose, windows, changed

OPEN = np.r_[np.zeros(6), -1.0]
LIMIT = 16.0
BUDGET = (8, 10)


def roles_for(src):
    # The simulator may have one neutral grace tick. Do not count it as a policy action.
    ticks = np.arange(1, src["stop"] // 4 + 1)
    grid = src["edges"][np.minimum(ticks, src["n"])]
    return relation_roles(grid, src["spans"])


def terminal_role(src):
    # Keep the last interacting object and its identified target even if the
    # gripper has released it earlier in the plan (e.g. operating a lid).
    if not src["spans"]:
        return None
    s = src["spans"][-1]
    return (s["obj"], s["goal"], 4) if s["goal"] else None


def snapshot(q):
    d = q.d
    return dict(
        p=d.site_xpos[q.site].copy(),
        r=d.site_xmat[q.site].reshape(3, 3).copy(),
        pos=d.xpos.copy(),
        rot=d.xmat.reshape(-1, 3, 3).copy(),
    )


def stack(frames):
    return {k: np.stack([v[k] for v in frames]) for k in frames[0]}


def released_cost(q, ref, role):
    obj, goal, _ = role
    d = q.d
    a = d.xmat.reshape(-1, 3, 3)
    return goal_relation(ref, 0, role, d.xpos[obj], a[obj], d.xpos[goal], a[goal])[0]


def errors(state, ref):
    # metres and rotation-matrix chord distances (normalised to ~radians).
    p, r, gap, vel, obj, rot, hand = state

    def mx(x):
        return float(np.sqrt(np.max((x * x).sum(-1), initial=0.0)))

    return np.array(
        [
            np.linalg.norm(p - ref[0]),
            np.linalg.norm(r - ref[1]) / np.sqrt(2),
            abs(gap - ref[2]),
            np.linalg.norm(vel - ref[3]),
            mx(obj - ref[4]),
            mx((rot - ref[5]).reshape(-1, 9)) / np.sqrt(2),
            mx(hand - ref[6]),
        ]
    )


# Endpoint and next tick give a dynamic continuity test. All subsequent event
# samples are checked against the original, even after multiple replacements.
EVENT = np.array([0.011, 0.080, 0.005, 0.125, 0.012, 0.19, 0.014])
END = np.array([0.012, 0.100, 0.006, 0.165, 0.014, 0.24, 0.017])
TRANSIT = np.array([0.034, 0.225, 0.012, 0.42, 0.035, 0.45, 0.039])


class Physics:
    def __init__(self, q, src):
        self.q = q
        self.roles = roles_for(src)
        self.final = terminal_role(src)
        self.src = src
        self.b = Branch(q)
        self.env = q.env
        trace = src["trace"]
        self.cps = trace.checkpoints.copy()
        self.stop = src["stop"]
        self.bodies = src["ids"]
        self.held = []
        for k in range(1, self.stop // 4 + 1):
            t = src["edges"][min(k, src["n"])]
            self.held.append([s["obj"] for s in src["spans"] if s["touch"] <= t <= s["stop"] + 2])
        self.steps = 0
        assert len(self.cps) == len(trace.frames) + 1 == self.stop // 4 + 1
        self.ref = stack([s for s, _, _ in trace.frames])
        self.fixed = [
            self.frame(tick, prev, s["p"], s["r"], gap, s["pos"], s["rot"])
            for tick, (s, gap, prev) in enumerate(trace.frames, 1)
        ]
        self.ends = {}
        if self.final:
            for key in ("whole", "early"):
                assert self.stop - 4 < src[key]["n"] <= self.stop
                self.ends[key] = stack([trace.released[key]])

    def frame(self, tick, prev, p, r, gap, pos, rot):
        rel = (pos[self.held[tick - 1]] - p) @ r
        return (p, r, gap, (p - prev) / 0.05, pos[self.bodies], rot[self.bodies], rel)

    def release(self):
        checks = []
        for _ in range(STEPS):
            self.b.step(OPEN)
            self.steps += 1
            checks.append(bool(self.env.check_success()))
        return all(checks[-TAIL:])

    def test(self, tokens, lo, hi):
        """Reuse only the unchanged prefix. Cache the suffix only after both releases pass."""
        self.b.load(self.cps[lo])
        last = self.stop // 4
        y = codec.expand(np.vstack([tokens, np.zeros((1, 7), int)])[lo:last], book)
        assert len(y) == self.stop - lo * 4
        cps = []
        first = None
        at_first = None
        path_score = 0.0
        settled = {}
        for k, u in enumerate(y, 4 * lo + 1):
            if k % 4 == 0:
                prev = self.q.pose()[0]
            self.b.step(u)
            self.steps += 1
            ok = bool(self.env.check_success())
            if ok and first is None:
                first = k
                if k <= self.stop - 4:
                    return "timing", None
                at_first = self.b.save()
            if k % 4:
                continue
            tick = k // 4
            d = self.q.d
            current = self.frame(tick, prev, *self.q.pose(), d.xpos, d.xmat.reshape(-1, 3, 3))
            delta = errors(current, self.fixed[tick - 1])
            role = self.roles[tick - 1]
            if role[0]:
                cost, _ = relation(self.q, self.ref, tick - 1, role)
                path_score = max(path_score, float(np.sqrt(cost)))
                if path_score > LIMIT:
                    return "relative", None
            if tick in self.src["anchors"] or tick == last:
                tol = EVENT
            elif tick == hi or tick == hi + 1:
                tol = END
            else:
                tol = TRANSIT
            if not np.all(delta <= tol):
                return ("local" if tick <= hi + 1 else "drift"), None
            cps.append(self.b.save())
        if first is None or not ok:
            return "miss", None
        if not self.release():
            return "full_release", None
        if self.ends:
            settled["whole"] = float(np.sqrt(released_cost(self.q, self.ends["whole"], self.final)))
        if first != self.stop:
            self.b.load(at_first)
            if not self.release():
                return "early_release", None
        if self.ends:
            settled["early"] = float(np.sqrt(released_cost(self.q, self.ends["early"], self.final)))
        self.cps[lo + 1 :] = cps
        return "pass", dict(path_score=path_score, settled=settled)


def sparsify(q, src):
    """Search through dual-stable edits, returning the last geometrically feasible prefix."""
    sim = Physics(q, src)
    plan = src["original"].copy()
    n = src["n"]
    t = plan[:n]
    used = set()
    selected = plan.copy()
    edits = []
    keep = 0
    attempts = 0
    # Two neighbours on each side contribute to isolated pulse and bounce counts.
    for width, cap in zip(WIDTHS, BUDGET):
        pool = {}
        tried = Counter()

        def refresh(low, high):
            for lo, hi in windows(n, width, src["bounds"], src["locked"]):
                if hi + 2 <= low or lo - 2 >= high:
                    continue
                cands = propose(t, lo, hi)
                # Retain top three and the best scalar retreat if all three are joint.
                choices = cands[:3]
                if choices and all(len(e.axes) > 1 for e in choices):
                    choices += next(([e] for e in cands if len(e.axes) == 1), [])
                pool[lo] = choices

        refresh(0, n)
        for _ in range(cap):
            best = None
            for lo, items in pool.items():
                if tried[lo] >= 3:
                    continue
                for e in items:
                    score = e.score / (1 + 0.4 * tried[lo])
                    if best is not None and score <= best[0]:
                        break
                    seq = plan.copy()
                    seq[e.lo : e.hi] = e.commands
                    key = seq.tobytes()
                    if key in used:
                        continue
                    best = (score, e, seq, key)
                    break
            if best is None:
                break
            _, edit, seq, key = best
            used.add(key)
            tried[edit.lo] += 1
            idx = changed(edit, t)
            lo = int(idx[0])
            hi = int(idx[-1]) + 1
            outcome, trace = sim.test(seq, lo, edit.hi)

            attempts += 1
            if outcome != "pass":
                continue
            before = metrics(t)
            after = metrics(seq[:n])
            assert all(after[f] <= before[f] for f in (*FIELDS, "ids"))
            assert any(after[f] < before[f] for f in FIELDS)
            edits.append(dict(lo=edit.lo, commands=edit.commands.tolist(), **trace))
            plan[:] = seq
            # Every step is non-increasing on all sparsity and chatter counts.
            if max(trace["settled"].values(), default=0) <= LIMIT:
                selected = plan.copy()
                keep = len(edits)
            refresh(lo, hi)
    return selected, edits[:keep], attempts
