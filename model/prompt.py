"""Student prompt shared by both inference backends."""

from data_pipeline.protocol import mixed_prompt, system

FRAME = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"
IMAGE_TOKENS = 98


def prefix(task, mode):
    if mode not in ("auto", "direct", "plan"):
        raise ValueError(mode)
    prompt = system if mode == "direct" else mixed_prompt
    return "<|im_start|>system\n" + prompt + "\nTask: " + task.strip() + "<|im_end|>\n"


def frame_ids(tokenizer):
    frame = FRAME.replace("<|image_pad|>", "<|image_pad|>" * IMAGE_TOKENS)
    return tokenizer.encode(frame, add_special_tokens=False)
