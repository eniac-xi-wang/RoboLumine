"""Stateful SASH session, greedy target verification and async history maintenance."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import torch
import torch.nn.functional as F

from data_pipeline.protocol import decode_reply, encode_reply, PLAN_LIMIT
from .fsm import State, whitespace_tokens
from .target import cuda


@dataclass
class Turn:
    embedding: torch.Tensor
    reply: list[int]


class Session:
    def __init__(self, target, system, rounds=15, frames=120, overflow="segment"):
        self.t = target
        self.rounds, self.frames = rounds, frames
        assert rounds > 0 and frames > 0
        if overflow not in ("segment", "slide"):
            raise ValueError(overflow)
        self.overflow = overflow
        self.tok = tok = target.tok
        self.fsm = target.fsm
        (self.newline,) = tok.encode("\n", add_special_tokens=False)
        if target.whitespace is None:
            target.whitespace = cuda(whitespace_tokens(tok))
        self.reserved = cuda(list(tok.get_added_vocab().values()))
        self.n_tokens = len(tok)
        self.prefix = tok.encode(system, add_special_tokens=False)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="sash")
        self.bg = torch.cuda.Stream()
        self.pending = None
        self.reset()

    def reset(self):
        self.wait()
        self.recent, self.anchors = [], []
        self.previous = None
        self.t.clear()
        self.t.prefill(self.prefix)
        self.system = self.boundary = self.t.save()

    def wait(self):
        if self.pending:
            self.pending.result()
            self.pending = None

    def close(self):
        try:
            self.wait()
        finally:
            self.pool.shutdown()

    def _think(self):
        t = self.t
        ids = [self.fsm.think_start]
        hidden = t.force(ids)
        for i in range(PLAN_LIMIT):
            logits = F.linear(hidden, t.head)
            start = logits[self.fsm.action_start].clone()
            logits[self.n_tokens :] = -torch.inf
            logits.index_fill_(0, self.reserved, -torch.inf)
            if i:
                logits[self.fsm.action_start] = start
            else:
                logits.index_fill_(0, t.whitespace, -torch.inf)
            token = logits.argmax().item()
            if token == self.fsm.action_start:
                break
            ids.append(token)
            hidden = t.force([token])
        # _action consumes action_start once, including at the generation limit.
        return ids

    def _action(self, speculate):
        fsm, t = self.fsm, self.t
        ids = [fsm.action_start]
        state = State()
        rounds = []
        while state is not None:
            draft, tokens, rows = t.grammar.inputs(state, ids[-1], self.previous, speculate)
            t.step(tokens, rows, len(draft))
            matched, *choices = t.dv.tolist()
            count = matched + 1
            t.commit(count)
            for token in choices[:count]:
                state = fsm.advance(state, token)
                ids.append(token)
            rounds.append((len(draft), matched))
        return ids, rounds

    def _rebuild(self, turns):
        # This only runs at eviction or after restoring a clean thought boundary.
        # Reuse image embeddings, including for an entire sliding-window rebuild.
        ids, images = [], []
        for turn in turns:
            images.append((len(ids) + self.t.px, turn.embedding))
            ids.extend(self.t.frame_ids)
            ids.extend(turn.reply)
            ids.append(self.newline)
        if ids:
            self.t.prefill(ids, images)

    @torch.inference_mode()
    def _compact(self, event, turn, think):
        start = time.perf_counter()
        t = self.t
        with torch.cuda.stream(self.bg):
            self.bg.wait_event(event)
            if think:
                self.anchors.append(turn)
                if len(self.anchors) > self.rounds:
                    self.anchors = self.anchors[-self.rounds :]
                    t.restore(self.system)
                    self._rebuild(self.anchors)
                    op = "slide_anchor"
                elif self.recent:
                    t.restore(self.boundary)
                    self._rebuild([turn])
                    op = "compact"
                else:
                    t.force([self.fsm.end, self.newline])
                    op = "anchor"
                self.recent.clear()
                self.boundary = t.save()
            else:
                self.recent.append(turn)
                if len(self.recent) >= self.frames and self.overflow == "segment":
                    # Match the no-Think training horizon in model.history.History.split.
                    self.recent.clear()
                    t.restore(self.boundary)
                    op = "end_segment"
                elif len(self.recent) >= self.frames:
                    self.recent = self.recent[1:]
                    t.restore(self.boundary)
                    self._rebuild(self.recent)
                    op = "slide_frame"
                else:
                    t.force([self.fsm.end, self.newline])
                    op = "append"
            self.bg.synchronize()
        return dict(
            op=op,
            kv=t.pos,
            rope=t.rope,
            anchors=len(self.anchors),
            recent=len(self.recent),
            duration=time.perf_counter() - start,
        )

    @torch.inference_mode()
    def override(self, frame, values):
        """Commit the actual external control and discard the preceding draft."""
        text = encode_reply(values)
        self.wait()
        self.previous = None
        emb = self.t.vision(frame)
        self.t.observe(emb)
        ids = self.tok.encode(text, add_special_tokens=False)
        for i in range(0, len(ids), 4):
            self.t.force(ids[i : i + 4])
        ids.append(self.fsm.end)
        self.pending = self.pool.submit(
            self._compact, torch.cuda.current_stream().record_event(), Turn(emb, ids), False
        )
        return dict(action=values, plan=False, text=text, ids=ids)

    @torch.inference_mode()
    def act(self, frame, mode="auto", speculate=True, intervention=False):
        """Pass intervention=True after a control override to forget the previous draft."""
        if mode not in ("auto", "plan", "direct"):
            raise ValueError(mode)
        if intervention:
            self.previous = None
        t = self.t
        emb = t.vision(frame)
        self.wait()
        hidden = t.observe(emb)
        plan = mode == "plan" or (
            mode == "auto" and t.grammar.route(hidden).item() == self.fsm.think_start
        )
        self.mtp_stats = []
        if plan and speculate and t.think_graph is not None:
            ids = t.think_graph.generate(self)
        else:
            ids = self._think() if plan else []
        action, rounds = self._action(speculate)
        ids.extend(action)
        assert ids[-1] == self.fsm.end
        text = self.tok.decode(ids[:-1], skip_special_tokens=False)
        thought, values = decode_reply(text)
        assert bool(thought) == plan
        self.previous = values
        self.pending = self.pool.submit(
            self._compact, torch.cuda.current_stream().record_event(), Turn(emb, ids), plan
        )
        return dict(
            action=values,
            plan=plan,
            ids=ids,
            text=text,
            mtp_rounds=len(self.mtp_stats),
            mtp_proposed=len(self.mtp_stats) * getattr(t.think_graph, "hops", 0),
            mtp_accepted=sum(m for m, _ in self.mtp_stats),
            mtp_committed=sum(n for _, n in self.mtp_stats),
            rounds=len(rounds),
            proposed=sum(d for d, m in rounds),
            accepted=sum(m for d, m in rounds),
            rejected=sum(d > m for d, m in rounds),
            path=rounds,
        )
