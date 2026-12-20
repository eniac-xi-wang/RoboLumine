"""Asynchronous vLLM reference policy with the same SASH history as training."""

from PIL import Image

from data_pipeline.protocol import decode_reply, encode_reply, validate_tokens
from .prompt import FRAME, prefix


class VLLMPolicy:
    def __init__(self, checkpoint, mode, history, *, verify_prompt=False):
        from transformers import AutoProcessor
        from vllm import LLM

        self.mode = mode
        self.rounds = history["rounds"]
        self.frames = history["frames"]
        self.verify_prompt = verify_prompt
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.tok = self.processor.tokenizer
        validate_tokens(self.tok)
        self.stop = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.llm = LLM(
            model=str(checkpoint),
            dtype="bfloat16",
            max_model_len=24576,
            max_num_batched_tokens=4096,
            gpu_memory_utilization=0.68,
            max_num_seqs=1,
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            enforce_eager=False,
            async_scheduling=True,
            limit_mm_per_prompt={
                "image": dict(count=self.rounds + self.frames, width=448, height=224),
                "video": 0,
            },
            logits_processors=["model.vllm_grammar:ArmV2"],
            generation_config="vllm",
            disable_log_stats=True,
            seed=1216,
        )

    def start(self, task):
        self.system = prefix(task, self.mode)
        self.anchors = []
        self.recent = []

    def replies(self):
        return [s for _, s in self.anchors], [s for _, s in self.recent]

    def close(self):
        self.anchors.clear()
        self.recent.clear()

    def generate(self, image, mode):
        from vllm import SamplingParams

        if mode not in ("auto", "direct", "plan"):
            raise ValueError(mode)
        history = self.anchors + self.recent
        prompt = self.system + "".join(FRAME + text + "<|im_end|>\n" for _, text in history) + FRAME
        images = [im for im, _ in history] + [image]
        params = SamplingParams(
            temperature=0,
            max_tokens=96,
            stop_token_ids=[self.stop],
            skip_special_tokens=False,
            extra_args={"arm_mode": mode},
        )
        result = self.llm.generate(
            [dict(prompt=prompt, multi_modal_data={"image": images})], params, use_tqdm=False
        )[0]
        if self.verify_prompt:
            expected = (
                self.processor(text=[prompt], images=images, return_tensors="pt")
                .input_ids[0]
                .tolist()
            )
            if list(result.prompt_token_ids) != expected:
                raise ValueError("vLLM and training processor prompt tokens diverged")
        ids = list(result.outputs[0].token_ids)
        if not ids or ids[-1] != self.stop:
            raise ValueError("Unterminated vLLM action")
        return self.tok.decode(ids[:-1], skip_special_tokens=False)

    def act(self, frame, forced=None, *, mode=None):
        image = Image.fromarray(frame.cpu().numpy())
        text = (
            encode_reply(forced) if forced is not None else self.generate(image, mode or self.mode)
        )
        thought, action = decode_reply(text)
        if thought:
            self.anchors.append((image, text))
            self.anchors = self.anchors[-self.rounds :]
            self.recent.clear()
        else:
            self.recent.append((image, text))
            if len(self.recent) >= self.frames:
                self.recent.clear()
        return dict(text=text, plan=bool(thought), action=action)
