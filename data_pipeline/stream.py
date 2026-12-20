"""Resident RUA collection with a shared CPU budget, then resident Think labeling."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import os
import time

from . import build, services, label
from .verification_pool import verification_pool, verify_one


def collect_build(
    initial,
    logs,
    args,
    *,
    refill=None,
    allow_empty=False,
    on_online_ready=None,
    on_offline_ready=None,
):
    """Refill receives a complete replay shard and may enqueue more shards of that source."""
    shards = {}
    incoming = deque(initial.items())
    collect, priority, offline = deque(), deque(), deque()
    results, left, active, running = {}, {}, {}, {}
    online_pending = set()
    online_shards = {}
    free = []
    drain = args.drain_workers or args.workers
    startup = None
    closed = False
    peak = 0
    start = time.monotonic()

    def finish(folder, meta):
        if meta["codec"] != build.refine.VERSION:
            raise ValueError("Different action codec. Use a fresh output directory.")
        if folder in online_pending:
            online_pending.remove(folder)
        elif on_offline_ready:
            on_offline_ready(folder, shards[folder], meta)
        if refill:
            incoming.extend(refill(folder, meta).items())

    def accept(folder, plan):
        if not plan or folder in shards:
            raise ValueError(f"Empty or duplicate shard {folder}")
        shards[folder] = plan
        if any("offline" not in case for case in plan):
            online_pending.add(folder)
            online_shards[folder] = plan
        if (folder / "replays.json").exists():
            finish(folder, build.read(folder / "replays.json"))
            return
        results[folder] = [None] * len(plan)
        left[folder] = len(plan)
        for i, case in enumerate(plan, 1):
            item = (i, case, folder)
            if "offline" in case:
                offline.append(item)
            elif services.completed(folder / "raw" / case["key"], case):
                priority.append(item)
            else:
                collect.append(item)

    # On failure drain the episode threads before releasing their services.
    with build.Pools(max(drain, args.workers)) as pools, ExitStack() as teacher, ThreadPoolExecutor(
        args.replicas * args.environments + 1
    ) as episodes:
        while True:
            while incoming:
                accept(*incoming.popleft())
            if not closed and (collect or startup is not None) and getattr(refill, "oversample", False):
                idle = args.replicas * args.environments - len(running) - len(collect)
                for folder, plan in refill.fill_idle(idle).items():
                    accept(folder, plan)
            if collect and startup is None:
                if closed:
                    raise RuntimeError("Cannot refill RUA from an offline-only source")
                options = services.teacher_options(
                    c for plan in online_shards.values() for c in plan
                )
                startup = episodes.submit(
                    teacher.enter_context, services.engines(True, logs, args.replicas, **options)
                )
            if startup and startup.done() and not free and not running and not closed:
                free.extend(startup.result() * args.environments)
            while free and collect:
                env = free.pop()
                job = collect.popleft()
                running[episodes.submit(services.episode, env, (job[2], job[1]))] = (env, job)
            # CPU replay can still trigger teacher top-ups until the last online shard finishes.
            online = collect or running or (refill and online_pending)
            if startup and not online and not closed:
                teacher.close()
                closed = True
                print("RUA released", round(time.monotonic() - start, 2), flush=True)
            if not online_pending and on_online_ready:
                if online_shards:
                    on_online_ready(online_shards.copy())
                on_online_ready = None
            limit = args.workers if online else drain
            while len(active) < limit and (priority or offline):
                job = (priority or offline).popleft()
                active[pools.submit(job)] = job
                peak = max(peak, len(active))
            waiting = [*active, *running]
            if collect and not running:
                waiting.append(startup)
            if not waiting:
                break
            done, _ = wait(waiting, return_when=FIRST_COMPLETED)
            for f in done:
                if f is startup:
                    f.result()
                elif f in running:
                    env, job = running.pop(f)
                    f.result()
                    free.append(env)
                    priority.append(job)
                else:
                    i, _, folder = active.pop(f)
                    results[folder][i - 1] = f.result()
                    left[folder] -= 1
                    if not left[folder]:
                        rows = results.pop(folder)
                        build.publish(folder, rows, allow_empty)
                        finish(folder, build.read(folder / "replays.json"))
                        print(
                            "Replay shard", folder, round(time.monotonic() - start, 2), flush=True
                        )
    assert not results
    print(
        "Replay complete",
        len(shards),
        "shards, peak",
        peak,
        "workers",
        round(time.monotonic() - start, 2),
        "s",
        flush=True,
    )
    return shards


def run(initial, logs, args, *, refill=None, allow_empty=False):
    pending = []
    labeling = None
    workers = getattr(args, "verify_workers", 1)
    with verification_pool(workers) as verifier, ThreadPoolExecutor(1) as annotator:

        def offline_ready(folder, plan, meta):
            if not (folder / "manifest.json").exists():
                label.publish(folder, meta)
            pending.append(verifier.submit(verify_one, folder, plan, allow_empty))

        def online_ready(shards):
            nonlocal labeling

            def annotate():
                checks = []

                def ready(folder):
                    checks.append(verifier.submit(verify_one, folder, shards[folder], allow_empty))

                label.label_many(
                    shards,
                    logs,
                    replicas=args.replicas,
                    concurrency=args.label_concurrency,
                    on_ready=ready,
                )
                return checks

            labeling = annotator.submit(annotate)

        collect_build(
            initial,
            logs,
            args,
            refill=refill,
            allow_empty=allow_empty,
            on_online_ready=online_ready,
            on_offline_ready=offline_ready,
        )
        if labeling is not None:
            pending.extend(labeling.result())
        for future in pending:
            future.result()
