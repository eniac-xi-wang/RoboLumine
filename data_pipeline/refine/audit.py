"""Reconstruct the final command stream and check it against the source and replay log."""

import numpy as np

from .. import codec
from ..terminal import STEPS, TAIL
from . import boundaries, grid, locked_prefix
from .sparsify import BUDGET, LIMIT
from .windows import FIELDS, WIDTHS, metrics, propose


def checked_ticks(values):
    ticks = np.asarray(values)
    assert ticks.dtype.kind in "iu" and ticks.ndim == 2 and ticks.shape[1] == 7 and len(ticks)
    assert np.max(abs(ticks[:, :6])) <= 4 and np.max(abs(ticks[:, 6])) <= 1
    return ticks


def base_retry(base, edges, t, clock, locked):
    # Exactly two adjacent equal-grip commands can become one, two or three.
    width = len(t) - len(base) + 2
    assert width in (1, 2, 3)
    for lo in range(locked, len(base) - 1):
        hi = lo + 2
        if base[lo, 6] != base[lo + 1, 6] or not np.all(t[lo : lo + width, 6] == base[lo, 6]):
            continue
        if not np.array_equal(base[:lo], t[:lo]) or not np.array_equal(base[hi:], t[lo + width :]):
            continue
        expected = np.r_[edges[:lo], np.linspace(edges[lo], edges[hi], width + 1), edges[hi + 1 :]]
        if np.array_equal(expected, clock):
            return True
    return False


def reconstruct(row, raw, encoded):
    a = row["refinement"]
    base = checked_ticks(encoded["tokens"])
    assert codec.sha(base) == a["base_sha256"]
    case = row["case"]
    locked = locked_prefix(base, row["gain"], case.get("lock_first", False))
    assert a["locked"] == locked
    t = checked_ticks(a["input"]).copy()
    assert np.array_equal(t[:locked], base[:locked])
    pad = encoded["pad"]
    clock = np.asarray(a["source_at_tick"])
    edges = grid(base, pad, len(raw))
    assert clock.shape == (len(t) + 1,) and (np.diff(clock) > 0).all()
    assert clock[0] == -pad and clock[-1] == len(raw)
    method = a["method"]
    if method == "base":
        assert np.array_equal(clock, edges) and np.array_equal(t, base)
    else:
        assert "offline" in case and not row["cuts"] and not row["masked_ticks"]
        if method == "base_retry":
            assert base_retry(base, edges, t, clock, locked)
        else:
            assert method in ("relative", "relative_retry")
            before, after = codec.edges(raw), codec.edges(t)
            assert np.array_equal(t[np.r_[0, after], 6], raw[np.r_[0, before], 6])
            np.testing.assert_allclose(clock[after], before, rtol=0, atol=1e-9)
    e, w = a["early"], a["whole"]
    for replay in (e, w):
        assert replay["hit"] and replay["stable"] and replay["first"] == e["n"]
        assert len(replay["tail"]) == STEPS and replay["tail"][-TAIL:] == [1] * TAIL
    assert e["n"] > 0 and w["n"] == 4 * ((e["n"] + 3) // 4) <= 4 * (len(t) + 1)
    n = min(w["n"] // 4, len(t))
    assert metrics(t[:n]) == a["before"]
    assert a["fallback"] in (None, "dual", "program") and not (a["fallback"] and a["edits"])
    assert len(a["edits"]) <= a["attempts"] <= sum(BUDGET)
    bounds = boundaries(t, row["cuts"], pad, row["masked_ticks"])
    remaining = dict(zip(WIDTHS, BUDGET))
    for edit in a["edits"]:
        u = checked_ticks(edit["commands"])
        lo = edit["lo"]
        hi = lo + len(u)
        assert len(u) in remaining and remaining[len(u)] > 0
        remaining[len(u)] -= 1
        assert locked <= lo < hi <= n - 2 and not any(lo < k < hi for k in bounds)
        assert any(np.array_equal(u, v.commands) for v in propose(t[:n], lo, hi))
        assert 0 <= edit["path_score"] <= LIMIT
        assert set(edit["settled"]) in (set(), {"early", "whole"})
        t[lo:hi] = u
    if a["edits"]:
        assert all(0 <= v <= LIMIT for v in a["edits"][-1]["settled"].values())
    assert metrics(t[:n]) == a["after"]
    assert all(a["after"][k] <= a["before"][k] for k in (*FIELDS, "ids"))
    assert codec.sha(t) == a["final_sha256"]
    if row["masked_ticks"]:
        ix = np.asarray(row["masked_ticks"]) - 1
        np.testing.assert_array_equal(t[ix], base[ix])
    if row["test"] == "release":
        assert method == "base" and row["control_steps"] == 4 * len(t)
        assert row["first"] == e["first"]
    else:
        assert row["control_steps"] == e["n"]
    assert row["neutral_steps"] == max(0, row["control_steps"] - 4 * len(t))
    return t.tolist()
