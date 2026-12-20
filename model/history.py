"""ToolArm training views. Keep the task, completed plans and current execution segment."""

from copy import deepcopy
from dataclasses import dataclass

from data_pipeline.protocol import split_reply as action_parts


@dataclass(frozen=True)
class History:
    mode: str = "sash"
    rounds: int = 15
    frames: int = 120

    def __post_init__(self):
        if self.mode not in ("sash", "full") or self.rounds < 0 or self.frames <= 0:
            raise ValueError(self)

    def split(self, replies):
        """An annotated thought closes the current sample and only then enters history.

        At the training horizon, end the segment without fabricating an annotation.
        """
        anchors, recent = [], []
        for t, reply in enumerate(replies, 1):
            recent.append(t)
            if self.mode == "full":
                continue
            plan, _ = action_parts(reply)
            if plan or len(recent) == self.frames:
                yield anchors[:], recent
                if plan and self.rounds:
                    anchors = (anchors + [t])[-self.rounds :]
                recent = []
        if recent:
            yield anchors, recent


def views(record, history=History()):
    """Yield a record, the one-based prefix ticks and the new ticks. All old targets are masked."""
    messages = record["messages"]
    replies = [m["content"] for m in messages[2::2]]
    for anchors, live in history.split(replies):
        if any(messages[t * 2].get("loss", 1) for t in live):
            yield sample(messages, anchors, live), anchors, live


def sample(messages, anchors, recent):
    # Keep the instruction even if the first user image is later evicted.
    system = deepcopy(messages[0])
    system["content"] = system["content"] + "\nTask: " + messages[1]["content"][0]["text"].strip()
    result = [system]
    for t in anchors + recent:
        u, a = deepcopy(messages[2 * t - 1 : 2 * t + 1])
        u["content"] = [p for p in u["content"] if p["type"] == "image"]
        if t in anchors:
            a["loss"] = 0
        result.extend([u, a])
    return {"messages": result}
