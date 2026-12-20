"""Use the same decoder with concurrent reads of the two local shared-volume shards.
Only worker-local eager reads change. No changes to the installed package or checkpoints.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class Shard:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read(self):
        size = self.path.stat().st_size
        n = 8
        buf = bytearray(size)

        def read_part(i):
            start, stop = size * i // n, size * (i + 1) // n
            view = memoryview(buf)
            with open(self.path, "rb", buffering=0) as f:
                f.seek(start)
                while start < stop:
                    k = f.readinto(view[start : min(start + (16 << 20), stop)])
                    if not k:
                        raise EOFError(self.path)
                    start += k

        with ThreadPoolExecutor(n) as pool:
            list(pool.map(read_part, range(n)))
        assert self.path.stat().st_size == size
        print("eager shard ready", self.path.name, size, flush=True)
        return bytes(buf)


def open_weights(path, mode="r", *args, **kwargs):
    if mode == "rb" and not args and not kwargs and isinstance(path, (str, Path)):
        p = Path(path)
        if p.parent == Path(os.environ["TEACHER"]) and p.name in {
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        }:
            return Shard(p)
    return open(path, mode, *args, **kwargs)


if __name__ in ("__main__", "__mp_main__") and os.getenv("PARALLEL_WEIGHT_READ", "1") == "1":
    from vllm.model_executor.model_loader import weight_utils

    weight_utils.open = open_weights
if __name__ == "__main__":
    from .decoder import main

    main()
