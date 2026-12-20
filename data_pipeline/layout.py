"""Capture a fresh LIBERO reset before settling and restore it for both replays."""

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json

import numpy as np

capture_path = ContextVar("capture_path", default=None)


@contextmanager
def capture(path):
    token = capture_path.set(path)
    try:
        yield
    finally:
        capture_path.reset(token)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(env, path, expected=None):
    """The harness resets fixtures before calling set_init_state on every reset.

    Its usual init vector would overwrite the object placement sampled by LIBERO.
    Save the sampled vector and fixture transforms instead. Replay must use
    exactly the saved values, even if the placement sampler is nondeterministic.
    """
    original = env.set_init_state
    model = env.env.sim.model._model
    if expected is not None:
        if digest(path) != expected:
            raise ValueError("Layout checksum mismatch")
        saved = json.loads(path.read_bytes())

    def reset(_):
        current = (env.get_sim_state(), model.body_pos, model.body_quat)
        if expected is None:
            if path.exists():
                raise ValueError("Expected one initial state per teacher episode")
            path.write_text(json.dumps([a.tolist() for a in current], allow_nan=False))
            return original(current[0])
        values = [np.asarray(item, dtype=np.float64) for item in saved]
        for x, y in zip(current, values, strict=True):
            if x.shape != y.shape or not np.isfinite(y).all():
                raise ValueError("Incompatible layout")
        model.body_pos[:] = values[1]
        model.body_quat[:] = values[2]
        return original(values[0])

    env.set_init_state = reset
