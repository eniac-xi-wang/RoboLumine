"""Load local Qwen shards concurrently in RAM, with vLLM's original eager deserializer and order."""

import os

if os.environ.get("THINK_MODEL") and os.getenv("PARALLEL_WEIGHT_READ", "1") == "1":
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    from vllm.model_executor.model_loader import default_loader, weight_utils

    def read_shards(
        hf_weights_files,
        use_tqdm_on_load,
        safetensors_load_strategy=None,
        local_expert_ids=None,
        **prefetch_options,
    ):
        original = weight_utils.safetensors_weights_iterator
        if safetensors_load_strategy != "eager" or local_expert_ids is not None:
            yield from original(
                hf_weights_files,
                use_tqdm_on_load,
                safetensors_load_strategy,
                local_expert_ids,
                **prefetch_options,
            )
            return

        def get_file(p):
            return list(original([p], False, "eager", **prefetch_options))

        paths = iter(sorted(hf_weights_files, key=weight_utils._natural_sort_key))
        workers = min(6, len(hf_weights_files))
        with ThreadPoolExecutor(workers) as pool:
            queue = deque(pool.submit(get_file, next(paths)) for _ in range(workers))
            count = 0
            while queue:
                item = queue.popleft().result()
                count += 1
                print("read shard", count, "/", len(hf_weights_files), flush=True)
                p = next(paths, None)
                if p is not None:
                    queue.append(pool.submit(get_file, p))
                yield from item
                del item

    default_loader.safetensors_weights_iterator = read_shards
if __name__ == "__main__":
    from .decoder import main

    main()
