"""Greedy grammar for vLLM smoke runs. No speculative dispatch or cache manipulation."""

from transformers import AutoTokenizer
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from data_pipeline.protocol import PLAN_LIMIT, validate_tokens
from .fsm import ActionFSM, State, whitespace_tokens


class ActionGrammar(AdapterLogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)
        tok = AutoTokenizer.from_pretrained(
            vllm_config.model_config.tokenizer, local_files_only=True
        )
        validate_tokens(tok)
        self.fsm = ActionFSM(tok)
        self.whitespace = whitespace_tokens(tok)
        self.tok = tok
        self.n_tokens = len(tok)
        self.reserved = list(tok.get_added_vocab().values())

    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        mode = (params.extra_args or {}).get("arm_mode")
        if not mode:
            return None
        fsm = self.fsm
        starts = {"auto": fsm.route_ids, "direct": [fsm.action_start], "plan": [fsm.think_start]}
        prefix, state = (), State()

        def mask(ids, logits):
            nonlocal prefix, state
            if not ids:
                allowed = starts[mode]
            elif fsm.end in ids:
                allowed = [fsm.end]
            elif fsm.action_start in ids:
                suffix = tuple(ids[ids.index(fsm.action_start) + 1 :])
                if suffix[: len(prefix)] != prefix:
                    prefix, state = (), State()
                for token in suffix[len(prefix) :]:
                    state = fsm.advance(state, token)
                prefix = suffix
                allowed = list(fsm.transitions(state))
            elif len(ids) >= PLAN_LIMIT + 1:
                allowed = [fsm.action_start]
            else:
                score = logits[fsm.action_start].clone()
                logits[self.n_tokens :] = -float("inf")
                logits[self.reserved] = -float("inf")
                if len(ids) > 1:
                    logits[fsm.action_start] = score
                else:
                    logits[self.whitespace] = -float("inf")
                return logits
            allowed = list(allowed)
            keep = logits[allowed]
            logits.fill_(-float("inf"))
            logits[allowed] = keep
            return logits

        return mask
