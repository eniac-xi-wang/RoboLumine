"""Offline checks against the local native tokenizer and canonical B+2 parser."""

from itertools import combinations
import os
import unittest

import torch
from transformers import AutoTokenizer
from model.device_grammar import DeviceGrammar

from data_pipeline.protocol import ACTION_START, AXES, parse, render, register_tokens
from model.fsm import ActionFSM, State, verify_greedy


class TestActionFSM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(os.environ["STUDENT"], local_files_only=True)
        cls.fsm = ActionFSM(cls.tokenizer)

    def ids(self, s):
        return self.tokenizer.encode(s, add_special_tokens=False)

    def test_route(self):
        before = len(self.tokenizer)
        register_tokens(self.tokenizer)
        self.assertEqual(len(self.tokenizer), before)
        self.assertEqual(self.fsm.route_ids, (248078, 248077))
        self.assertEqual(self.ids(ACTION_START + "0"), [248077, self.fsm.neutral])
        self.assertEqual(self.tokenizer.decode([248077], skip_special_tokens=True), "")

    def read(self, text):
        state = State()
        for token in self.ids(text):
            state = self.fsm.advance(state, token)
        return state

    def test_native_tokens(self):
        fields = [
            a + f"{v:+d}" for a in AXES for v in range(-4, 5) if v and (a != "G" or abs(v) == 1)
        ]
        texts = ["0", "X+1Y+3Z-4rx-1ry-2rz+2G-1", *fields]
        texts += [a + b for a, b in combinations(fields, 2) if a[:-2] != b[:-2]]
        for text in texts:
            row = parse(text)
            self.assertEqual(render(row), text)
            self.assertEqual(len(self.ids(text)), 3 * sum(bool(i) for i in row) or 1)
            self.assertIsNone(self.read(text + "<|im_end|>"), text)

    def test_invalid_output(self):
        for text in (
            "",
            "0X+1",
            "Y-1X+2",
            "Z+1Z-1",
            "G+2",
            "X-0",
            "X+5",
            "R",
            "X+",
            "X+1G+1G-1",
            "X+1 Z-2",
            "Ry+2",
            "X+1ry-2 ",
        ):
            with self.assertRaises(ValueError, msg=text):
                parse(text)
            with self.assertRaises(ValueError, msg=text):
                self.read(text + "<|im_end|>")

    def test_no_speculative_routing_or_gripper_switch(self):
        prev = parse("X+2Z-3G+1")
        self.assertEqual(self.fsm.draft(State(), prev), [])
        self.assertEqual(self.fsm.draft(self.read("X"), prev), self.ids("+2Z"))
        self.assertEqual(self.fsm.draft(self.read("X-"), prev), [])
        self.assertEqual(self.fsm.draft(self.read("Z-3"), prev), [])
        self.assertEqual(self.fsm.draft(self.read("G"), prev), [])
        self.assertEqual(self.fsm.draft(self.read("G-"), prev), self.ids("1"))

    def test_device_rejection_at_each_position(self):
        # One-hot head makes each target choice deterministic. All four slots
        # contain legal logits, including those after an incorrect proposal.
        grammar = DeviceGrammar(self.fsm, torch.zeros(len(self.tokenizer), 15))
        grammar.head = torch.eye(len(grammar.ids))
        state = self.read("X")
        draft, tokens, rows = grammar.inputs(state, self.ids("X")[0], parse("X+2Z-3"), True)
        self.assertEqual(draft, self.ids("+2Z"))
        for count, text in enumerate(("-2Z-", "+1Z-", "+2Y-", "+2Z-")):
            choice = self.ids(text)
            idx = [grammar.ids.tolist().index(i) for i in choice]
            out = grammar.verify(
                grammar.head[idx],
                torch.tensor(rows),
                torch.tensor(tokens),
                torch.tensor(len(draft)),
            )
            self.assertEqual(out.tolist(), [count, *choice])
            # Padded positions cannot produce an extra accepted token.
            out = grammar.verify(
                grammar.head[idx], torch.tensor(rows), torch.tensor(tokens), torch.tensor(1)
            )
            self.assertEqual(out[0].item(), min(count, 1))

    def test_verified_prefix_and_correction(self):
        draft = self.ids("+2Z")
        for expected, matched in [("-1", 0), ("+1", 1), ("+2Y", 2), ("+2Z-", 3)]:
            targets = self.ids(expected)
            valid = targets[: matched + 1]
            targets = valid + [999] * (len(draft) + 1 - len(valid))
            self.assertEqual(verify_greedy(draft, targets, self.fsm.end), (valid, matched))
        end = self.fsm.end
        self.assertEqual(verify_greedy(draft, draft[:2] + [end, 999], end), (draft[:2] + [end], 2))


if __name__ == "__main__":
    unittest.main()
