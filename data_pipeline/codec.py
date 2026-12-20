"""B+2. Search in the physical gain-scaled codebook, emit nominal action levels."""

import hashlib

import numpy as np

codes = {9: ([0.05, 0.17, 0.43, 0.92], [0.012, 0.047, 0.155, 0.46])}


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def edges(a):
    return np.flatnonzero(np.diff(a[:, 6])) + 1


def levels(k):
    return np.array([np.r_[-np.array(x[::-1]), 0, x] for x in codes[k] for _ in range(3)])


def blocks(a, cuts, step, align=True):
    changes = edges(a)
    pad = int(-changes[0] % step) if len(changes) and align else 0
    raw = np.pad(a, ((pad, 0), (0, 0)))
    offsets = np.arange(0, len(raw), step)
    dur = np.diff(np.r_[offsets, len(raw)])
    mean = np.add.reduceat(raw, offsets, axis=0) / dur[:, None]
    mean[:, -1] = raw[offsets + dur - 1, -1]
    # Protect significant boundary errors. The rate stays constant throughout.
    end = np.unique(
        np.minimum(len(mean), np.maximum(1, (np.r_[changes, cuts] + pad + step // 2) // step))
    )
    if align:
        assert np.array_equal(np.repeat(mean[:, -1], dur), raw[:, -1])
    return pad, raw, mean, dur, end


def beam(
    x, g, w, end, strength, width=128, back=1.35, terminal=18.0, nonzero=2.0, pulse=2.0, prefix=()
):
    """Six parallel scalar trellises. Stage switches/singletons scored at their real boundaries."""
    n = x.shape[1]
    m = g.shape[1]
    total = np.zeros((6, 1))
    dev = total.copy()
    prev = np.zeros((6, 1), int)
    prev2 = prev.copy()
    route = []
    ix = np.arange(6)[:, None]
    jj = np.arange(m)[None, None, :]
    # One small step in each channel sets the scale of the regularizer.
    unit = np.array([0.065] * 3 + [0.018] * 3)[:, None, None]
    for t in range(n):
        u = g[:, None, :]
        d = u - x[:, t, None, None]
        ne = dev[:, :, None] + d * w[t]
        wt = terminal if t + 1 in end else 0.42
        c = total[:, :, None] + d * d * w[t] + wt * ne**2
        if np.any(strength):
            reg = nonzero * (u != 0)
            if t >= 1:
                change = jj != prev[:, :, None]
                reg = reg + change + 1.75 * (u * g[ix, prev][:, :, None] < 0)
                if t >= 2:
                    reg += back * (change & (jj == prev2[:, :, None]))
                    if pulse:
                        # Score only completed 0 -> nonzero -> 0 triples, with no implicit boundary padding.
                        started = (g[ix, prev2] == 0) & (g[ix, prev] != 0)
                        reg += pulse * (started[:, :, None] & (u == 0))
            c += strength * (unit**2) * reg
        flat = c.reshape(6, -1)
        count = min(width, flat.shape[1])
        if t < len(prefix):
            # Constrain the initial gear *inside* the search. Its physical error
            # and switching costs must propagate into all subsequent ticks.
            best = np.asarray(prefix[t], dtype=int).reshape(6, 1) + 4
        else:
            best = np.argsort(flat, kind="stable", axis=1)[:, :count]
        total = flat[ix, best]
        dev = ne.reshape(6, -1)[ix, best]
        parent, new = np.divmod(best, m)
        route.append((parent, new))
        prev2 = prev[ix, parent]
        prev = new
    answer = []
    idx = np.zeros(6, int)
    for par, lev in route[::-1]:
        answer.append(g[np.arange(6), lev[np.arange(6), idx]])
        idx = par[np.arange(6), idx]
    return np.array(answer[::-1])


class GripperAlignmentError(ValueError):
    """An exact or duration-preserving 4-step representation does not exist."""


def align_gripper(a, *, protected=()):
    """Return a copy with rigidly shifted G pulses, and a source-time audit trail.

    Anchor the phase to the first gripper edge. Ties go to the later tick.
    protected intervals (20 Hz, half-open) are frozen, e.g. forced interventions.
    The function never reads poses, task identities, or replay outcomes.
    """
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[1] != 7 or not len(a) or not np.isin(a[:, 6], [-1, 0, 1]).all():
        raise GripperAlignmentError("invalid gripper commands")
    shifted = a.copy()
    changes = edges(a)
    if not len(changes) or not np.any((changes - changes[0]) % 4):
        return shifted, []
    # An initial whole-tick pulse already pins phase zero. Keep it in place and
    # align the later pulses normally, preserving their lengths and protected steps.
    if a[0, 6] != 0 and changes[0] % 4:
        raise GripperAlignmentError("initial gripper pulse is not a whole tick")
    phase = int(changes[0]) % 4
    shifted[:, 6] = 0
    audit = []
    bounds = [0, *changes.tolist(), len(a)]
    prev_stop = -1
    last = 0
    for i, j in zip(bounds, bounds[1:]):
        g = int(a[i, 6])
        if not g:
            continue
        if (j - i) % 4:
            raise GripperAlignmentError("pulse length is not a multiple of four")
        delta = (phase - i + 1) % 4 - 1  # 0, +1, +2 or -1
        lo, hi = i + delta, j + delta
        if lo < 0 or hi > len(a):
            raise GripperAlignmentError("pulse would leave the trajectory")
        if lo < prev_stop or (lo == prev_stop and g == last):
            raise GripperAlignmentError("pulse overlap or merge")
        if delta and any(min(i, lo) < right and max(j, hi) > left for left, right in protected):
            raise GripperAlignmentError("would change a protected interval")
        shifted[lo:hi, 6] = g
        if delta:
            audit.append(dict(g=g, old=[i, j], new=[lo, hi], steps=delta))
        prev_stop, last = hi, g
    if np.any((edges(shifted) - phase) % 4):
        raise GripperAlignmentError("inconsistent phase")
    return shifted, audit


base_scale = np.array([0.05] * 3 + [0.5] * 3)


def set_gain(g, q):
    c = q.rs.robots[0].controller
    np.testing.assert_allclose(c.input_max, np.ones(6))
    np.testing.assert_allclose(c.input_min, -np.ones(6))
    np.testing.assert_allclose(c.output_max, base_scale)
    np.testing.assert_allclose(c.output_min, -base_scale)
    c.output_max = g * base_scale
    c.output_min = -c.output_max
    c.action_scale = None
    np.testing.assert_allclose(c.scale_action(np.ones(6)), g * base_scale)
    np.testing.assert_allclose(c.scale_action(-np.ones(6)), -g * base_scale)


def expand(tokens, decoder):
    tokens = np.asarray(tokens, dtype=int)
    assert np.abs(tokens[:, :6]).max() <= 4 and np.abs(tokens[:, 6]).max() <= 1
    xyzrot = decoder[np.arange(6), tokens[:, :6] + 4]
    return np.repeat(np.column_stack([xyzrot, tokens[:, 6]]), 4, axis=0)


def search(prepared, book, strength=4.0, *, prefix=()):
    _, mean, duration, ends = prepared
    # Keep B+2 penalties in the original units for all direct comparisons.
    chosen = beam(
        mean[:, :6].T, book, duration / 4, ends, strength, nonzero=2.0, pulse=2.0, prefix=prefix
    )
    matches = chosen[:, :, None] == book[None, :, :]
    assert np.all(matches.sum(-1) == 1)
    tokens = np.column_stack([matches.argmax(-1) - 4, mean[:, 6]]).astype(int)
    return tokens.tolist()


def match(prepared, gain=None, lock_first=False):
    nominal = levels(9)
    if gain is None or np.array_equal(gain, np.ones(6)):
        return search(prepared, nominal)
    prefix = []
    if lock_first:
        # Before the first affected command, the images carry no evidence of
        # the hidden gain. Include that command in the common prefix.
        affected = np.asarray(gain) != 1
        for tick in search(prepared, nominal):
            prefix.append(tick[:6])
            if lock_first is True or np.any(np.asarray(tick[:6])[affected]):
                break
    return search(prepared, nominal * np.asarray(gain)[:, None], prefix=prefix)


def encode_actions(a, cuts, gain, protected=(), *, lock_first=False, backend="libero"):
    extensions = []
    if backend == "robocasa":
        from .casa import saturate

        if protected:
            raise GripperAlignmentError("RoboCasa intervention pulses are not supported")
        a, extensions = saturate(a)
    adjusted, moves = align_gripper(a, protected=protected)
    moves = extensions + moves
    pad, _, mean, duration, ends = blocks(adjusted, np.array(cuts), 4)
    tokens = match((pad, mean, duration, ends), gain, lock_first)
    y = expand(tokens, levels(9))
    assert np.array_equal(y[pad : pad + len(a), 6], adjusted[:, 6])
    return dict(tokens=tokens, pad=pad, gripper_moves=moves, y=y)
