"""Local Unix socket adapter for continuous batching in vLLM."""

import asyncio
import base64
import io
import itertools
import json
import os
import time
import traceback
from pathlib import Path


def prepare(tok, d):
    from PIL import Image

    images = []
    for m in d["messages"]:
        if isinstance(m["content"], list):
            for i, p in enumerate(m["content"]):
                if p["type"] == "image_url":
                    data = base64.b64decode(p["image_url"]["url"].split(",", 1)[1])
                    with Image.open(io.BytesIO(data)) as img:
                        images.append(img.convert("RGB"))
                    m["content"][i] = {"type": "image", "image": "x"}
        for item in m.get("tool_calls") or ():
            f = item["function"]
            if isinstance(f["arguments"], str):
                f["arguments"] = json.loads(f["arguments"])
    prompt = tok.apply_chat_template(
        d["messages"],
        tools=d["tools"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return dict(prompt=prompt, multi_modal_data={"image": images})


async def serve(sockpath, infer, ready, timeout):
    """A connection owns its replies. A slow request never blocks socket intake."""
    stop = asyncio.Event()
    clients = set()
    ids = itertools.count()
    idle = None

    async def client(reader, writer):
        nonlocal idle
        task = asyncio.current_task()
        clients.add(task)
        idle.cancel()
        try:
            try:
                req = json.loads(await asyncio.wait_for(reader.readline(), 90))
                if req.get("stop"):
                    stop.set()
                    return
                start = time.monotonic()
                replies = await asyncio.gather(
                    *(infer(str(next(ids)), item) for item in req["batch"]),
                    return_exceptions=True,
                )
                for reply in replies:
                    if isinstance(reply, BaseException):
                        raise reply
                response = dict(replies=replies, sec=time.monotonic() - start, init=ready)
            except Exception as exc:
                traceback.print_exc()
                response = dict(error=str(exc)[:600])
            writer.write(json.dumps(response).encode() + b"\n")
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
            clients.remove(task)
            if not clients:
                idle = asyncio.get_running_loop().call_later(timeout, stop.set)

    idle = asyncio.get_running_loop().call_later(timeout, stop.set)
    try:
        async with await asyncio.start_unix_server(
            client, path=str(sockpath), limit=65_000_000, backlog=128
        ):
            os.chmod(sockpath, 0o600)
            await stop.wait()
        if clients:
            await asyncio.gather(*clients)
    finally:
        idle.cancel()
        sockpath.unlink(missing_ok=True)


async def run():
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    model = os.environ.get("THINK_MODEL") or os.environ["TEACHER"]
    print("model", model, flush=True)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    start = time.monotonic()
    args = AsyncEngineArgs(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=int(os.getenv("THINK_CONTEXT", "24576")),
        gpu_memory_utilization=float(os.getenv("THINK_GPU_RATIO", ".91")),
        enable_prefix_caching=True,
        max_num_seqs=int(os.getenv("THINK_SEQS", "8")),
        max_num_batched_tokens=4096,
        safetensors_load_strategy="eager",
        limit_mm_per_prompt={"image": dict(count=20, width=512, height=512), "video": 0},
        mamba_cache_mode="align",
        mm_processor_cache_gb=2,
        disable_log_stats=True,
        generation_config="vllm",
        seed=42,
    )
    llm = AsyncLLMEngine.from_engine_args(args)
    ready = time.monotonic() - start
    print("ready", ready, flush=True)

    async def infer(uid, item):
        data = await asyncio.to_thread(prepare, tok, item)
        sampling = SamplingParams(
            temperature=0,
            max_tokens=int(os.environ.get("THINK_TOKENS", 768)),
            skip_special_tokens=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        begin = time.monotonic()
        async for x in llm.generate(data, sampling, uid):
            if x.finished:
                result = dict(
                    text=x.outputs[0].text,
                    finish=x.outputs[0].finish_reason,
                    input=len(x.prompt_token_ids),
                    cached=x.num_cached_tokens or 0,
                    tokens=len(x.outputs[0].token_ids),
                )
        print(
            "request",
            uid,
            begin,
            time.monotonic(),
            result["input"],
            result["tokens"],
            result["cached"],
            flush=True,
        )
        return result

    try:
        await serve(
            Path(os.environ["DECODE_SOCKET"]),
            infer,
            ready,
            int(os.environ.get("THINK_TIMEOUT", 630)),
        )
    finally:
        llm.shutdown()


def main():
    asyncio.run(run())


if __name__ == "__main__":
    main()
