"""No task names, phase taxonomy, examples or manual action references."""

import json
from copy import deepcopy

MARKER = "Before the tool call, you may use"
RULE = """Make exactly one native tool call: python, or finish if it is available and you are ending the episode. In every call, supply the required intent argument FIRST, before the other arguments. Use one short English sentence stating your immediate intention for this turn. Describe only what you intend to do or find out next. Do not assume the outcome. Put this sentence in intent only."""


def instruction(original):
    assert original.count(MARKER) == 1
    return original.split(MARKER)[0] + RULE


def schema(original):
    t = deepcopy(original)
    for tool in t:
        p = tool["function"]["parameters"]
        p["properties"] = {
            "intent": {
                "type": "string",
                "description": "One short English sentence stating your immediate intention for this turn. Supply it first.",
            },
            **p["properties"],
        }
        p["required"] = ["intent", *p["required"]]
    return t


def setup(session, folder):
    sys = session.convo.messages[0]
    sys["content"] = instruction(sys["content"])
    tools = schema(session.tools())
    session.tools = lambda: deepcopy(tools)
    (folder / "tools.json").write_text(json.dumps(tools, indent=2))


def fields(calls):
    args = [c["function"]["arguments"] for c in calls]
    intents = [a.get("intent", "").strip() for a in args]
    text = intents[0] if intents else ""
    first = all(next(iter(a), "") == "intent" for a in args)
    missing = bool(args) and not all(intents)
    return dict(
        intent=text,
        intent_present=bool(text and args),
        intent_first=bool(args and text and first),
        missing_required=missing,
    )
