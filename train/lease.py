"""Use the node's cooperative scheduler. No CUDA context before all leases."""

import os, sys, time, argparse
from pathlib import Path


def main():
    s = Path(os.environ["TOOLARM_SCHEDULER"])
    if not s.is_file() and os.getenv("TOOLARM_DEDICATED_GPUS") != "1":
        sys.exit(f"Missing GPU scheduler {s}. Set TOOLARM_SCHEDULER.")
    p = argparse.ArgumentParser()
    p.add_argument("gpu_list", help="Comma separated physical GPUs")
    p.add_argument("name")
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    ids = sorted(int(i) for i in args.gpu_list.split(","))
    if (
        not ids
        or len(set(ids)) != len(ids)
        or min(ids) < 0
        or not args.command
        or not args.name.replace("-", "").isalnum()
    ):
        p.error("Specify distinct GPU IDs, a job name and a command")
    lease = Path(os.environ["TOOLARM_LOG_DIR"]) / "leases" / f"{args.name}-{time.time_ns()}"
    lease.mkdir(parents=True)
    public = Path(os.environ["TOOLARM_SCHEDULER_ROOT"])
    for gpu in ids:
        for d in [public, *(Path(x) for x in os.getenv("TOOLARM_LEASE_DIRS", "").split(os.pathsep) if x)]:
            if (d / f"request_{gpu}.json").exists():
                sys.exit(f"GPU {gpu} already requested")
    cmd = [
        "env",
        "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, ids)),
        f"MUJOCO_EGL_DEVICE_ID={ids[0]}",
        *args.command,
    ]
    if not s.is_file():
        # Only for user-owned hardware with a dedicated allocation.
        if os.environ["TOOLARM_SCHEDULER"]:
            sys.exit("Configured scheduler unavailable")
        os.execvp(cmd[0], cmd)
    for gpu in reversed(ids):
        cmd = [
            sys.executable,
            str(s),
            "--gpu",
            str(gpu),
            "--lease",
            str(lease / f"gpu-{gpu}.json"),
            "--",
            *cmd,
        ]
    print("Scheduler receipts:", lease, flush=True)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
