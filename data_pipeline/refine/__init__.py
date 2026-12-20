"""Upgrade a gain-matched B+2 stream and retain a verifiable edit history."""

import numpy as np

from .. import codec
from .events import infer
from .physics import Episode, RecodeFailure, Reference, ref_data
from .plan import plan
from .replay import pair, retry
from .sparsify import sparsify
from .windows import metrics

__all__ = ["Episode", "Reference", "RecodeFailure", "VERSION", "optimize"]

VERSION = "B+2-relative-late16-v1"


def locked_prefix(tokens, gain, lock):
    # The final command of the prefix is the first one whose effect can reveal the gain.
    affected = np.asarray(gain) != 1
    if not lock or not affected.any():
        return 0
    if lock is True:
        return 1
    active = np.flatnonzero(tokens[:, :6][:, affected].any(axis=1))
    return int(active[0] + 1) if len(active) else len(tokens)


def grid(tokens, pad, steps):
    return np.minimum(4 * np.arange(len(tokens) + 1) - pad, steps)


def boundaries(tokens, cuts, pad, masked):
    # Freeze each masked tick, including both partial ticks of an off-grid intervention.
    bounds = set(codec.edges(tokens).tolist())
    for end in cuts:
        bounds.add((int(end) + pad + 2) // 4)
        bounds.add((int(end) + pad) // 4)
    bounds.update(masked)
    bounds.update(k - 1 for k in masked)
    return sorted(bounds)


def select(q, x, locked):
    """Only offline actions can change duration. RUA preserves its decision clock."""
    t = q.tokens
    edges = grid(t, q.pad, len(q.a))
    for method in ("base", "relative"):
        if method == "relative":
            q.reset()
            t, edges, predicted = plan(q, x, locked)
        early, whole, trace = pair(q, t)
        if method == "relative":
            n = min(len(predicted), len(trace.states))
            # A simulated branch can diverge from an independent replay under
            # perturbations. Reject that candidate before stability or retry.
            if not np.array_equal(predicted[:n], trace.states[:n]):
                raise RecodeFailure("offline_prediction_diverged")
        if early["stable"] and whole["stable"]:
            return method, (t, edges, early, whole, trace)
        if q.rua:
            raise RecodeFailure("rua_dual_failed")
        if early["hit"]:
            found, _ = retry(q, x, t, edges, early, trace.states, locked)
            if found is not None:
                return method + "_retry", found
    raise RecodeFailure("offline_recode_failed")


def optimize(q, lock, masked=(), *, program=None, reference=None):
    if 4 * (len(q.tokens) + 1) > q.horizon:
        raise RecodeFailure("replay_horizon")
    locked = locked_prefix(q.tokens, q.gain, lock)
    x = ref_data(q) if reference is None else reference.finish()
    method, (t, edges, early, whole, trace) = select(q, x, locked)
    n = min(len(t), whole["n"] // 4)
    events, spans = infer(x)
    bounds = boundaries(t, q.cuts, q.pad, masked)
    anchors = set(bounds)
    for k, event in events:
        if event != "decision":
            anchors.add(int(np.floor(0.5 + np.interp(k, edges, np.arange(len(edges))))))
    src = dict(
        n=n,
        stop=whole["n"],
        bounds=bounds,
        anchors=anchors,
        edges=edges,
        ids=x["dynamic"],
        spans=spans,
        original=t,
        early=early,
        whole=whole,
        trace=trace,
        locked=locked,
    )
    result, edits, attempts = t, [], 0
    fallback = None
    if n - locked >= 5:
        result, edits, attempts = sparsify(q, src)
    if edits:
        # Always re-enter the real environment independently of the branch cache.
        e, w, _ = pair(q, result, capture=False)
        if not (e["stable"] and w["stable"] and w["n"] == whole["n"]):
            fallback = "dual"
        elif program is not None and not program(result):
            fallback = "program"
        if fallback:
            result, edits = t, []
        else:
            early, whole = e, w
    assert np.array_equal(result[:locked], q.tokens[:locked])
    assert np.array_equal(result[:, 6], t[:, 6])
    if masked:
        ix = np.array(masked) - 1
        np.testing.assert_array_equal(result[ix], q.tokens[ix])
    audit = dict(
        method=method,
        base_sha256=codec.sha(q.tokens),
        locked=locked,
        source_at_tick=edges.tolist(),
        input=t.tolist(),
        edits=edits,
        attempts=attempts,
        fallback=fallback,
        early=early,
        whole=whole,
        before=metrics(t[:n]),
        after=metrics(result[:n]),
        final_sha256=codec.sha(result),
    )
    return result.tolist(), audit
