"""Read back independent shards with one local processor per CPU worker."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing
import os
import threading


_state = threading.local()


def _init_cpu():
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    import torch

    torch.set_num_threads(1)


def verify_one(folder, plan, allow_empty):
    from .verify import AutoProcessor, verify

    if not hasattr(_state, "processor"):
        _state.processor = AutoProcessor.from_pretrained(os.environ["STUDENT"], local_files_only=True)
    try:
        verify(folder, plan, allow_empty=allow_empty, processor=_state.processor)
    except Exception as exc:
        exc.add_note(f"Verification failed for {folder}")
        raise
    # The full report stays in verify.json. Only send the path back to the caller.
    return folder


def verification_pool(workers):
    if workers < 1:
        raise ValueError("Need positive verification workers")
    if workers == 1:
        return ThreadPoolExecutor(max_workers=1)
    return ProcessPoolExecutor(
        max_workers=workers, initializer=_init_cpu, mp_context=multiprocessing.get_context("spawn")
    )


def verify_many(shards, workers, *, allow_empty=False):
    if not shards:
        return
    with verification_pool(min(workers, len(shards))) as pool:
        futures = [
            pool.submit(verify_one, folder, plan, allow_empty) for folder, plan in shards.items()
        ]
        for n, future in enumerate(as_completed(futures), 1):
            print("Verified shard", n, "/", len(futures), future.result(), flush=True)
