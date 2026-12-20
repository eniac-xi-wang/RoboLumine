"""Search compact 5 Hz motion windows in the original 9-level codebook.

No robot, task or success signal enters this module. Candidates are hypotheses
only. A separate physics check determines whether they can replace the window.
"""

from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from ..codec import levels


# 0.001 controller units. Integer arithmetic makes the exact-sum condition precise.
BOOK = np.rint(1000 * levels(9)[[0, 3]]).astype(int)
assert np.allclose(BOOK / 1000, levels(9)[[0, 3]], atol=1e-12)
WIDTHS = (3, 5)
FIELDS = ("nonzero", "switches", "aba", "flip", "pulse")
WEIGHT = np.array([1.0, 0.35, 1.35, 1.6, 0.60])


def metrics(tokens):
    a = dict(zip(FIELDS, complexity(tokens[:, :6].T).sum(axis=0).tolist()))
    # Three IDs per active field (including G), one for an empty row, two delimiters.
    z = np.count_nonzero(tokens, axis=1)
    a["ids"] = int(2 * len(z) + 3 * z.sum() + (z == 0).sum())
    a["same"] = int(np.all(tokens[1:] == tokens[:-1], axis=1).sum())
    a["same_mask"] = int(np.all((tokens[1:] != 0) == (tokens[:-1] != 0), axis=1).sum())
    return a


@lru_cache(None)
def catalog(n, rotation):
    """Index 9**n scalar windows by signed, decoded input integral."""
    digits = (np.arange(9**n)[:, None] // (9 ** np.arange(n - 1, -1, -1)) % 9 - 4).astype(np.int8)
    work = BOOK[rotation, digits + 4].cumsum(1)
    order = np.argsort(work[:, -1], kind="stable")
    return digits[order], work[order], work[order, -1]


def complexity(x):
    """Per-scalar-sequence counts including two ticks of left/right context."""
    a = x[:, :-2]
    b = x[:, 1:-1]
    c = x[:, 2:]
    aba = (a == c) & (a != b)
    return np.stack(
        [
            (x != 0).sum(1),
            (x[:, 1:] != x[:, :-1]).sum(1),
            aba.sum(1),
            (x[:, 1:] * x[:, :-1] < 0).sum(1),
            (aba & (a == 0)).sum(1),
        ],
        axis=1,
    )


@dataclass
class Edit:
    lo: int
    hi: int
    commands: np.ndarray
    axes: tuple
    score: float
    integral: tuple


def scalar_options(t, lo, hi, k, limit=4):
    """Lookup and rank scalar edits, allowing at most small endpoint discrepancies."""
    x = t[lo:hi, k]
    if not x.any():
        return []
    rot = int(k >= 3)
    digits, work, sums = catalog(len(x), rot)
    ref = BOOK[rot, x + 4].cumsum()
    radius = 52 if rot else 135
    l, r = np.searchsorted(sums, [ref[-1] - radius, ref[-1] + radius + 1])
    err = work[l:r] - ref
    # Bound motion anywhere inside the window, to avoid a detour-and-return solution.
    ix = np.flatnonzero(
        (np.abs(err).max(1) <= (170 if rot else 555)) & (np.abs(digits[l:r] - x).max(1) <= 5)
    )
    if not ix.size:
        return []
    w = digits[ix + l]
    left = t[max(0, lo - 2) : lo, k]
    right = t[hi : hi + 2, k]
    old = complexity(np.r_[left, x, right][None, :])[0]

    def wide(v):
        return np.broadcast_to(v, (len(ix), len(v)))

    diff = old - complexity(np.column_stack([wide(left), w, wide(right)]))
    # Do not buy fewer nonzeros with more chatter, or vice versa.
    good = np.flatnonzero((diff >= 0).all(1) & (diff.sum(1) > 0))
    if not len(good):
        return []
    prefix = err[ix[good]] / (45.0 if rot else 155.0)
    # Final integral error, timing (integral of residual) and peak deviation.
    risk = (
        0.45 * prefix[:, -1] ** 2
        + 0.075 * np.mean(prefix, axis=1) ** 2
        + 0.022 * np.max(np.abs(prefix), axis=1) ** 2
    )
    gain = diff[good] @ WEIGHT
    priority = gain / (1.0 + risk)
    rank = np.argsort(-priority, kind="stable")[:limit]
    return [(float(priority[j]), k, w[good[j]], int(err[ix[good[j]], -1])) for j in rank]


def propose(t, lo, hi, beam=14):
    assert hi - lo in WIDTHS
    # Always retain a single-axis alternative. Up to three simultaneous axis edits.
    partial = [(0.0, ())]
    singles = []
    for k in range(6):
        opts = scalar_options(t, lo, hi, k)
        if not opts:
            continue
        singles.extend([(o[0], (o,)) for o in opts])
        add = [(s + o[0], edits + (o,)) for s, edits in partial if len(edits) < 3 for o in opts]
        partial = sorted(partial + add, key=lambda v: -v[0])[:beam]
        if partial[-1][1]:
            partial.append((0.0, ()))
    combos = [p for p in partial if len(p[1]) > 1] + singles
    # Compare actual token lengths; neutral rows cost one ID.
    before = t[lo:hi]
    bzero = (~before.any(axis=1)).sum()
    output = []
    for value, ops in combos:
        after = before.copy()
        for _, axis, seq, _ in ops:
            after[:, axis] = seq
        saved = (
            3 * (np.count_nonzero(before) - np.count_nonzero(after))
            + bzero
            - (~after.any(axis=1)).sum()
        )
        if saved < 0:
            continue
        # Do not replace a previously active command with a completely idle tick.
        if np.any(before.any(axis=1) & ~after.any(axis=1)):
            continue
        priority = (value + 0.09 * saved) / (1 + 0.24 * (len(ops) - 1))
        output.append(
            Edit(lo, hi, after, tuple(o[1] for o in ops), float(priority), tuple(o[3] for o in ops))
        )
    return sorted(output, key=lambda x: -x.score)


def changed(edit, old):
    return np.flatnonzero(np.any(edit.commands != old[edit.lo : edit.hi], axis=1)) + edit.lo


def windows(n, width, bounds, locked):
    for lo in range(locked, n - width - 1):
        hi = lo + width
        if not any(lo < v < hi for v in bounds):
            yield lo, hi
