"""vLLM 0.32 MRv2 reference path. All sampling constraints stay on device."""

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor


class ArmV2(LogitsProcessor):
    mode = {None: 0, "auto": 1, "direct": 2, "plan": 3}

    def __init__(self, vllm_config, req_states):
        import torch
        from transformers import AutoTokenizer
        from .fsm import ActionFSM, State, whitespace_tokens
        from data_pipeline.protocol import PLAN_LIMIT, validate_tokens

        self.req = req_states
        tok = AutoTokenizer.from_pretrained(
            vllm_config.model_config.tokenizer, local_files_only=True
        )
        validate_tokens(tok)
        self.limit = PLAN_LIMIT
        fsm = ActionFSM(tok)
        self.start = fsm.action_start
        self.end = fsm.end
        # Mask row indices below are independent of the slot used by the scheduler.
        rows = [
            [],
            fsm.route_ids,
            [self.start],
            [fsm.think_start],
            [],
            [],
            fsm.transitions(State()),
            fsm.transitions(State(fsm.grip, complete=True)),
        ]
        vocab = req_states.vocab_size
        table = torch.zeros((len(rows) + 21, vocab), dtype=torch.bool)
        axis = torch.zeros(vocab, dtype=torch.long)
        for i, token in enumerate(fsm.axis_ids):
            axis[token] = 8 + 3 * i
            rows.extend(
                [
                    fsm.transitions(State(i)),
                    fsm.transitions(State(i, 1)),
                    fsm.transitions(State(i, complete=True)),
                ]
            )
        table[0] = True
        for row, ids in enumerate(rows):
            table[row, list(ids)] = True
        table[5, : len(tok)] = True
        table[5, list(tok.get_added_vocab().values())] = False
        table[4] = table[5]
        table[4, whitespace_tokens(tok)] = False
        table[5, self.start] = True
        self.masks, self.axis = table.to(req_states.device), axis.to(req_states.device)
        self.slot = torch.zeros(req_states.max_num_reqs, dtype=torch.long, device=req_states.device)
        self.col = torch.arange(96, device=req_states.device)

    def add_request(self, req_idx, sampling_params):
        mode = self.mode[(sampling_params.extra_args or {}).get("arm_mode")]
        self.slot[req_idx] = mode
        return mode != 0

    def apply(self, logits, ctx):
        import torch

        slot = ctx.expanded_idx_mapping.long()
        pos = ctx.pos.long()
        base = self.req.prompt_len.gpu[slot].long()
        # This processor serves the non-speculative vLLM baseline. The dedicated
        # T=4 target uses DeviceGrammar for draft-dependent masks.
        n = pos + 1 - base
        cols = self.col[None, :]
        hist = self.req.all_token_ids.gpu
        ids = hist[slot[:, None], (base[:, None] + cols).clamp_max(hist.shape[-1] - 1)].long()
        ids = torch.where(cols < n[:, None], ids, 0).clamp_min_(0)
        start = torch.where(ids == self.start, cols, -1).amax(1)
        rows = torch.where(n == 1, 4, 5)
        rows = torch.where(n >= self.limit + 1, 2, rows)
        # The last axis uniquely identifies the sign, level or transition state.
        a = self.axis[ids]
        last = torch.where((a > 0) & (cols > start[:, None]), cols, -1).amax(1)
        v = a.gather(1, last.clamp_min(0)[:, None])[:, 0]
        action = torch.where(last >= 0, v + n - 1 - last, torch.where(start == n - 1, 6, 7))
        rows = torch.where(start >= 0, action, rows)
        # Async decode may speculatively advance a finished request before the
        # host sees im_end. Keep terminal rows on the end-only mask, including G.
        rows = torch.where((ids == self.end).any(1), 7, rows)
        mode = self.slot[slot]
        rows = torch.where((n == 0) | (mode == 0), mode, rows)
        return logits.masked_fill_(~self.masks.index_select(0, rows), -torch.inf)
