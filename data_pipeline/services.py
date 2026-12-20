"""Local inference services. The caller provides the GPU allocation."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from pathlib import Path


def ask(model, request):
    with socket.socket(socket.AF_UNIX) as c:
        c.settimeout(210)
        c.connect(str(model))
        c.sendall(json.dumps(request).encode() + b"\n")
        if request.get("stop"):
            return
        resp = json.loads(c.makefile("rb").readline())
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp


@contextmanager
def worker(command, env, log, stop_socket=None):
    print(f"Starting {command[0]} {log}", flush=True)
    with log.open("w") as out:
        p = subprocess.Popen(
            [sys.executable, *command], stdout=out, stderr=subprocess.STDOUT, env=env
        )
        try:
            yield p
        finally:
            if stop_socket and stop_socket.exists() and p.poll() is None:
                try:
                    ask(stop_socket, {"stop": True})
                    p.wait(timeout=35)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def ready(p, test, log, timeout=1100):
    end = time.monotonic() + timeout
    while not test():
        if p.poll() is not None or time.monotonic() > end:
            raise RuntimeError(f"Service unavailable, see {log}\n{log.read_text()[-1200:]}")
        time.sleep(1)


@contextmanager
def services(teacher, logs, *, devices=None, context=24576):
    gpus = devices or os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not gpus[0] or gpus[0] == "-1":
        raise RuntimeError("Provide scheduled GPUs via CUDA_VISIBLE_DEVICES")
    logs.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="arm-") as tmp, ExitStack() as stack:
        sock = Path(tmp) / "model.sock"
        env = dict(
            os.environ,
            DECODE_SOCKET=str(sock),
            CUDA_VISIBLE_DEVICES=gpus[0],
            MUJOCO_EGL_DEVICE_ID=gpus[0],
            THINK_TIMEOUT="900",
            THINK_TOKENS="768" if teacher else "112",
            THINK_CONTEXT=os.getenv("RUA_CONTEXT", str(context)) if teacher else "24576",
            THINK_SEQS=os.getenv("RUA_SEQS" if teacher else "LABEL_SEQS", "8" if teacher else "24"),
            THINK_GPU_RATIO=".78" if teacher else ".84",
            THINK_MODEL=os.environ["TEACHER" if teacher else "ANNOTATOR"],
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
        )
        name = "teacher_server" if teacher else "label_server"
        log = logs / (name + ".log")
        server = stack.enter_context(worker(["-m", "data_pipeline." + name], env, log, sock))
        if teacher:
            with socket.socket() as port_sock:
                port_sock.bind(("127.0.0.1", 0))
                port = port_sock.getsockname()[1]
            env["SAM_URL"] = f"http://127.0.0.1:{port}"
            cmd = [
                str(Path(env["RUA_HARNESS"]) / "services/sam3_server.py"),
                "--port",
                str(port),
                "--checkpoint",
                env["SAM_CHECKPOINT"],
                "--pid-file",
                tmp + "/sam.pid",
                "--cache-images",
                "96",
            ]
            sam_log = logs / "sam.log"
            sam_env = dict(
                env,
                PYTHONPATH=env["CONDA_PREFIX"] + "/rua-deps",
                CUDA_VISIBLE_DEVICES=gpus[-1],
                MUJOCO_EGL_DEVICE_ID=gpus[-1],
            )
            if len(gpus) == 1:
                ready(server, sock.exists, log)
            sam = stack.enter_context(worker(cmd, sam_env, sam_log))
            ready(
                sam, lambda: "listening on " + env["SAM_URL"] in sam_log.read_text(), sam_log, 250
            )
        ready(server, sock.exists, log)
        # Long CPU replays between two top-ups should not trip the decoder's orphan timeout.
        idle = threading.Event()

        def keep_alive():
            while not idle.wait(180):
                try:
                    ask(sock, {"batch": []})
                except (OSError, ValueError, RuntimeError):
                    return

        thread = threading.Thread(target=keep_alive, daemon=True)
        thread.start()
        try:
            yield env
        finally:
            idle.set()
            thread.join(timeout=2)


def teacher_options(cases):
    # Size the resident service once. A 40-turn kitchen episode can exceed
    # the short LIBERO window even after evicting all but the pinned images.
    if any(c.get("backend") == "robocasa" and "offline" not in c for c in cases):
        return {"context": 65536}
    return {}


@contextmanager
def engines(teacher, logs, replicas=1, running=None, *, context=None):
    """One independent server per GPU, or the original single/split GPU layout."""
    if running is not None:
        yield [running] if isinstance(running, dict) else running
        return
    options = {} if context is None else {"context": context}
    if replicas == 1:
        with services(teacher, logs, **options) as env:
            yield [env]
        return
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if replicas < 1 or replicas != len(devices) or len(set(devices)) != replicas or "" in devices:
        raise ValueError("Use one replica per distinct scheduled GPU")
    with ExitStack() as stack:
        with ThreadPoolExecutor(replicas) as pool:
            launches = [
                pool.submit(
                    stack.enter_context(ExitStack()).enter_context,
                    services(teacher, logs / f"gpu-{d}", devices=[d], **options),
                )
                for d in devices
            ]
            envs = [future.result() for future in launches]
        yield envs


def dispatch(items, work, envs, concurrency, stop=None):
    """Keep a bounded number of episodes on each replica. Drain submitted work on stop."""
    if concurrency < 1 or not envs:
        raise ValueError("Need positive concurrency and at least one engine")
    items = iter(items)
    free = list(envs) * concurrency
    busy = {}
    with ThreadPoolExecutor(len(free)) as pool:
        while True:
            while free and not (stop and stop()):
                item = next(items, None)
                if item is None:
                    break
                env = free.pop()
                busy[pool.submit(work, env, item)] = env
            if not busy:
                return
            done, _ = wait(busy, return_when=FIRST_COMPLETED)
            for future in done:
                free.append(busy.pop(future))
                yield future.result()


def completed(folder, job):
    marker = folder / "generation.json"
    if not marker.exists():
        return False
    if json.loads(marker.read_text())["case"] != job:
        raise ValueError(f"Wrong episode in {marker}")
    return True


def episode(env, item):
    out, job = item
    d = out / "raw" / job["key"]
    d.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        subprocess.run(
            [sys.executable, "-m", "data_pipeline.teacher", json.dumps(job), tmp],
            env=env,
            check=True,
            timeout=1200,
        )
        if not completed(Path(tmp), job):
            raise RuntimeError(f"Missing generation result for {job['key']}")
        # Publish the completion marker after all the raw files.
        for path in sorted(Path(tmp).iterdir(), key=lambda p: p.name == "generation.json"):
            if path.is_file() and path.suffix in (".json", ".npy"):
                path.replace(d / path.name)
    gpu = env.get("CUDA_VISIBLE_DEVICES")
    print(f"episode {job['key']} {gpu} {start} {time.monotonic()}", flush=True)
    return out, job


def collect_many(
    shards, logs, *, running=None, replicas=1, concurrency=8, stop=None, on_ready=None
):
    pending = {}
    todo = []
    seen = set()
    for out, plan in shards:
        if out in seen:
            raise ValueError(f"Duplicate shard {out}")
        seen.add(out)
        jobs = [job for job in plan if "task" in job]
        if len({job["key"] for job in jobs}) != len(jobs):
            raise ValueError(f"Duplicate episode in {out}")
        missing = [job for job in jobs if not completed(out / "raw" / job["key"], job)]
        if missing:
            pending[out] = len(missing)
            todo.extend((out, job) for job in missing)
        elif on_ready:
            on_ready(out)
    if not todo or (stop and stop()):
        return
    options = teacher_options(job for _, job in todo)
    with engines(True, logs, replicas, running, **options) as envs:
        for out, job in dispatch(todo, episode, envs, concurrency, stop):
            pending[out] -= 1
            if not pending[out] and on_ready:
                on_ready(out)


def collect(plan, out, logs, *, running=None, concurrency=8, replicas=1):
    collect_many([(out, plan)], logs, running=running, concurrency=concurrency, replicas=replicas)
