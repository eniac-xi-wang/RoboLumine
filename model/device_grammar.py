"""Compile the action grammar into a device transition table and a 15-row LM head."""

import torch
import torch.nn.functional as F
from .fsm import State


class DeviceGrammar:
    def __init__(self, fsm, weight):
        self.fsm = fsm
        self.device = weight.device
        self.states = [State()]
        alphabet = set()
        for s in self.states:
            for token, dest in fsm.transitions(s).items():
                alphabet.add(token)
                if dest is not None and dest not in self.states:
                    self.states.append(dest)
        ids = sorted(alphabet)
        self.ids = torch.tensor(ids, device=self.device)
        self.head = weight.index_select(0, self.ids)
        self.route_ids = torch.tensor(sorted(fsm.route_ids), device=self.device)
        self.route_head = weight.index_select(0, self.route_ids)
        transitions = torch.full((len(self.states), len(ids)), -2, dtype=torch.long)
        for i, s in enumerate(self.states):
            for token, dest in fsm.transitions(s).items():
                transitions[i, ids.index(token)] = -1 if dest is None else self.states.index(dest)
        self.transitions = transitions.to(self.device)
        self.legal = self.transitions.ne(-2)
        assert len(ids) == 15

    def route(self, hidden):
        return self.route_ids.index_select(0, F.linear(hidden, self.route_head).argmax(-1))

    def inputs(self, state, last, previous, speculate):
        """Prepare the per-position DFA states. Padding can never be committed."""
        draft = self.fsm.draft(state, previous) if speculate else []
        rows = [self.states.index(state)]
        for token in draft:
            state = self.fsm.advance(state, token)
            rows.append(self.states.index(state))
        tokens = [last, *draft] + [self.fsm.end] * (3 - len(draft))
        return draft, tokens, rows + [0] * (4 - len(rows))

    def choose(self, hidden, rows):
        scores = F.linear(hidden, self.head)
        scores.masked_fill_(~self.legal.index_select(0, rows), -torch.inf)
        return self.ids.index_select(0, scores.argmax(-1))

    def verify(self, hidden, rows, tokens, ndraft):
        """Device-side masked target selection and accepted prefix length."""
        choices = self.choose(hidden, rows)
        good = (choices[:3] == tokens[1:]).long().cumprod(0)
        matched = torch.minimum(good.sum().view(1), ndraft)
        return torch.cat((matched, choices))
