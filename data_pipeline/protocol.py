"""ToolArm student protocol. The teacher and captioner keep their native templates."""

import re

VERSION = "toolarm-thought-v2"
ACTION_START = "<|action_start|>"
THOUGHT_START = "<|thought_start|>"
ACTION_START_ID = 248077
THOUGHT_START_ID = 248078
PLAN_LIMIT = 64
AXES = ("X", "Y", "Z", "rx", "ry", "rz", "G")
FIELD = re.compile(r"(rx|ry|rz|X|Y|Z|G)([+-][1-4])")
MARKERS = ((ACTION_START, ACTION_START_ID), (THOUGHT_START, THOUGHT_START_ID))

_PREFIX = "Control the arm at 5 Hz using the scene on the left and the wrist view on the right. "
_RULES = (
    f"Start each action with {ACTION_START} and concatenate active axes in X Y Z rx ry rz G order without spaces. "
    "Use signed levels 1 to 4 for motion. Omitted axes are zero. G+1 closes the gripper, "
    "G-1 opens it, and omitting G holds it. Write 0 for a completely neutral action."
)
system = _PREFIX + "Return only one action per image. " + _RULES
mixed_prompt = (
    _PREFIX + "Return one action per image. At a decision point, first write "
    f"{THOUGHT_START} followed by a short visual plan. " + _RULES
)


def validate_tokens(tok):
    for text, idx in MARKERS:
        if (
            tok.encode(text, add_special_tokens=False) != [idx]
            or tok.decode([idx], skip_special_tokens=True) != ""
        ):
            raise ValueError(f"Checkpoint needs {VERSION} tokenizer with {text} = {idx}")


def register_tokens(tok):
    for text, idx in MARKERS:
        if tok.convert_tokens_to_ids(text) is None:
            if len(tok) != idx:
                raise ValueError(f"Expected Qwen3.5-9B token position {idx}, got {len(tok)}")
            tok.add_tokens([text], special_tokens=True)
    validate_tokens(tok)


def render(row):
    parts = []
    for axis, value in zip(AXES, row, strict=True):
        if abs(value) > (1 if axis == "G" else 4):
            raise ValueError((axis, value))
        if value:
            parts.append(f"{axis}{value:+d}")
    return "".join(parts) or "0"


def parse(text):
    row = [0] * len(AXES)
    if text != "0":
        for axis, value in FIELD.findall(text):
            row[AXES.index(axis)] = int(value)
        if render(row) != text:
            raise ValueError(text)
    return row


def thought_prefix(plan):
    if not plan.strip() or any(x in plan for x in ("<|", "<think>", "</think>")):
        raise ValueError("Empty thought or embedded protocol marker")
    return THOUGHT_START + plan


def encode_reply(row, plan=None):
    return (thought_prefix(plan) if plan is not None else "") + ACTION_START + render(row)


def split_reply(reply):
    prefix, marker, action = reply.partition(ACTION_START)
    if not marker or ACTION_START in action:
        raise ValueError("Expected exactly one action")
    if not prefix:
        return "", action
    if not prefix.startswith(THOUGHT_START):
        raise ValueError("Expected a thought or an action")
    plan = prefix[len(THOUGHT_START) :]
    thought_prefix(plan)
    return plan, action


def decode_reply(reply):
    plan, action = split_reply(reply)
    return plan, parse(action)
