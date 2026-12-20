"""Token-level draft proposals for the native ToolArm action suffix, after first-token routing."""

from dataclasses import dataclass

from data_pipeline.protocol import ACTION_START, AXES, THOUGHT_START, register_tokens


@dataclass(frozen=True)
class State:
    axis: int = -1
    sign: int = 0
    complete: bool = False


class ActionFSM:
    """Grammar checks and optional speculation are independent. No access to future actions."""

    def __init__(self, tok):
        def one(text):
            encoded = tok.encode(text, add_special_tokens=False)
            (token,) = getattr(encoded, "ids", encoded)
            return token

        register_tokens(tok)
        self.action_start = one(ACTION_START)
        self.think_start = one(THOUGHT_START)
        self.route_ids = (self.think_start, self.action_start)
        self.axis_ids = [one(a) for a in AXES]
        self.signs = {1: one("+"), -1: one("-")}
        self.levels = {n: one(str(n)) for n in range(1, 5)}
        self.neutral = one("0")
        self.end = one("<|im_end|>")
        self.grip = AXES.index("G")
        assert self.grip == len(AXES) - 1
        assert len(set(self.axis_ids + [self.neutral])) == len(AXES) + 1

    def transitions(self, state):
        if state.axis == -1:
            return {self.neutral: State(self.grip, complete=True)} | {
                token: State(i) for i, token in enumerate(self.axis_ids)
            }
        if state.complete:
            return {self.end: None} | {
                token: State(i) for i, token in enumerate(self.axis_ids) if i > state.axis
            }
        if not state.sign:
            return {token: State(state.axis, sign) for sign, token in self.signs.items()}
        return {
            token: State(state.axis, complete=True)
            for level, token in self.levels.items()
            if state.axis != self.grip or level == 1
        }

    def advance(self, state, token):
        options = self.transitions(state)
        if token not in options:
            raise ValueError((state, token))
        return options[token]

    def draft(self, state, previous, mode="motion", window=3):
        """Return a legal candidate only. The caller must verify before accepting any token."""
        if mode not in ("syntax", "axis", "motion") or window < 1:
            raise ValueError((mode, window))
        out = []
        for _ in range(window):
            options = self.transitions(state)
            # No benefit from drafting a lone EOS. Let the verifier generate it.
            if len(options) == 1:
                candidate = next(iter(options))
            elif previous is None or mode == "syntax" or state.axis < 0:
                break
            elif state.complete:
                # Predict the next active motion axis, never a new gripper command.
                candidate = next(
                    (self.axis_ids[i] for i in range(state.axis + 1, self.grip) if previous[i]),
                    None,
                )
            elif mode == "motion" and state.axis != self.grip and previous[state.axis]:
                value = previous[state.axis]
                sign = 1 if value > 0 else -1
                if state.sign and state.sign != sign:
                    break
                candidate = self.levels[abs(value)] if state.sign else self.signs[sign]
            else:
                break
            if candidate is None or candidate == self.end:
                break
            state = options[candidate]
            out.append(candidate)
        return out


def verify_greedy(draft, target, end):
    """Target selections at each draft position plus one bonus. Return output and matched count."""
    if len(target) != len(draft) + 1:
        raise ValueError("Expected a target selection for each draft token and a bonus")
    for i, token in enumerate(draft):
        if token != target[i] or token == end:
            return list(target[: i + 1]), i + int(token == target[i])
    return list(target), len(draft)


def whitespace_tokens(tok):
    """Whitespace-only leading pieces are not valid thought content."""
    return [
        i
        for token, i in tok.get_vocab().items()
        if not token.strip("ĠĊĉč")
        or (token.startswith(("Â", "â", "ã", "á")) and not tok.decode([i]).strip())
    ]
