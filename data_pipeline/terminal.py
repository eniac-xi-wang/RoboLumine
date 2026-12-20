"""Post-success 600 ms diagnostic, separate from generated actions and the task horizon."""

import numpy as np

STEPS = 12  # 20 Hz
TAIL = 6
RULE = "release-last6-600ms"


def classify(checks):
    if len(checks) not in (0, STEPS):
        raise ValueError("expected a complete 600 ms check")
    checks = list(map(bool, checks))
    return dict(
        release12=sum(checks),
        release_end=bool(checks and checks[-1]),
        release_tail=checks[-TAIL:],
        release_history=checks,
        release_rule=RULE,
    )


def check_open(env, success):
    checks = []
    if success:
        previous = env.env.ignore_done
        env.env.ignore_done = True
        try:
            for _ in range(STEPS):
                env.step(np.r_[np.zeros(6), -1.0])
                checks.append(bool(env.check_success()))
        finally:
            env.env.ignore_done = previous
    return classify(checks)


def passed(record):
    if not record["success"]:
        return False
    seq = record["release_history"] if "release_history" in record else []
    if len(seq) != STEPS or list(seq[-TAIL:]) != record["release_tail"]:
        raise ValueError("invalid release window")
    return all(seq[-TAIL:])
