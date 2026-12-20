"""CPU regression tests for ToolArm's SASH training history."""

from copy import deepcopy
import unittest

from model.history import History, views
from data_pipeline.protocol import ACTION_START, THOUGHT_START

THINK = THOUGHT_START + "Move closer." + ACTION_START + "X+1"


def example(replies, masked=()):
    messages = [{"role": "system", "content": "Control the arm."}]
    for t, reply in enumerate(replies, 1):
        obs = [{"type": "image", "image": f"{t}.png"}]
        if t == 1:
            obs.insert(0, {"type": "text", "text": "Pick up the cup."})
        messages.append({"role": "user", "content": obs})
        messages.append({"role": "assistant", "content": reply, "loss": int(t not in masked)})
    return {"messages": messages}


class SashTest(unittest.TestCase):
    def test_consecutive_thoughts_and_tail(self):
        self.assertEqual(
            list(History().split([ACTION_START + "0", THINK, THINK, ACTION_START + "Z-2"])),
            [([], [1, 2]), ([2], [3]), ([2, 3], [4])],
        )

    def test_recent_fifteen_thoughts(self):
        chunks = list(History().split([THINK] * 17))
        self.assertEqual(len(chunks), 17)
        self.assertEqual(chunks[-1], (list(range(2, 17)), [17]))

    def test_horizon_without_thought(self):
        ticks = list(range(1, 121))
        self.assertEqual(
            list(History().split([ACTION_START + "0"] * 121)), [([], ticks), ([], [121])]
        )
        self.assertEqual(
            list(History().split([ACTION_START + "0"] * 119 + [THINK, ACTION_START + "0"])),
            [([], ticks), ([120], [121])],
        )

    def test_prefix_and_intervention_masks(self):
        row = example(
            [ACTION_START + "Z+1", THINK, ACTION_START + "G-1", ACTION_START + "0"], masked=[3]
        )
        original = deepcopy(row)
        first, last = list(views(row))
        self.assertEqual(first[0]["messages"][-1]["loss"], 1)
        record, old, live = last
        self.assertEqual((old, live), ([2], [3, 4]))
        messages = record["messages"]
        self.assertIn("Pick up the cup.", messages[0]["content"])
        self.assertEqual([m["loss"] for m in messages[2::2]], [0, 0, 1])
        self.assertEqual(
            [m["content"] for m in messages[2::2]],
            [THINK, ACTION_START + "G-1", ACTION_START + "0"],
        )
        self.assertEqual(row, original)
        self.assertEqual(list(views(row, History("full")))[0][1:], ([], [1, 2, 3, 4]))

    def test_no_empty_loss_sample(self):
        row = example([THINK, ACTION_START + "0", ACTION_START + "G-1"], masked=[2, 3])
        self.assertEqual([live for _, _, live in views(row)], [[1]])


if __name__ == "__main__":
    unittest.main()
