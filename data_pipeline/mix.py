"""Run or resume quota-based dataset generation. Only verified episodes consume a slot."""

import argparse
import random
from collections import Counter, defaultdict, deque
import fcntl
import hashlib
import heapq
import json
from pathlib import Path

from . import recipe
from .format import put
from .protocol import VERSION, mixed_prompt, system


def load(path):
    return json.loads(path.read_text())


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True)


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(encode(value) + "\n")
    tmp.replace(path)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize(root, config):
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "recipe.json"
    if not dest.exists() and any(x.name != ".mix.lock" for x in root.iterdir()):
        raise FileExistsError(f"Use a fresh recipe output directory: {root}")
    if dest.exists() and load(dest) != config:
        raise ValueError("Recipe changed. Choose another output directory.")
    marker = root / "protocol.json"
    if dest.exists():
        if not marker.exists() or load(marker) != {"protocol": VERSION}:
            raise ValueError("Use a new generation directory for " + VERSION)
    else:
        write(marker, {"protocol": VERSION})
    put(dest, encode(config).encode())


def next_index(root):
    ids = (int(d.name[6:]) for d in root.glob("round-*") if d.is_dir() and d.name[6:].isdigit())
    return max(ids, default=-1) + 1


def write_shards(folder, name, jobs, size):
    # The parent directory becomes resumable only once queue.json is published.
    queue = {}
    for start in range(0, len(jobs), size):
        chunk = jobs[start : start + size]
        shard = f"{name}-{start//size:05d}"
        path = folder / shard / "plan.json"
        put(path, encode([job for job, _ in chunk]).encode())
        queue[shard] = dict(
            plan_sha256=checksum(path), slots={job["key"]: slot for job, slot in chunk}
        )
    return queue


def next_round(root, c, names, used, filled):
    index = next_index(root)
    folder = root / f"round-{index:05d}"
    queue = {}
    for name in names:
        jobs, total = recipe.plan(c, name, used, filled, index)
        print(name, "untried parents", total, "scheduled", len(jobs), flush=True)
        queue.update(write_shards(folder, name, jobs, c["sources"][name]["shard"]))
    if queue:
        put(folder / "queue.json", encode(queue).encode())
    return bool(queue)


def hashes(row):
    return {(field, row["init"], row[field]) for field in ("source_sha256", "cmd_sha256")}


def scan(root, c):
    used = set()
    filled = {}
    pending = {}
    duplicates = set()
    reasons = Counter()
    for path in sorted(root.glob("round-*/queue.json")):
        for name, entry in load(path).items():
            d = path.parent / name
            if checksum(d / "plan.json") != entry["plan_sha256"]:
                raise ValueError(f"Plan changed {d}")
            plan = load(d / "plan.json")
            slots = entry["slots"]
            for job in plan:
                parent = slots[job["key"]]["parent"]
                if parent in used:
                    raise ValueError("Duplicate input episode")
                used.add(parent)
            if not (d / "verify.json").is_file():
                pending[d] = plan
                continue
            report = load(d / "verify.json")
            for f, sha in (
                ("manifest.json", report["manifest_sha256"]),
                ("stage1.jsonl", report["stage1"]["sha256"]),
                ("stage2.jsonl", report["stage2"]["sha256"]),
            ):
                if checksum(d / f) != sha:
                    raise ValueError(f"Changed after verification {d/f}")
            manifest = load(d / "manifest.json")
            reasons.update(r["rejected"] for r in manifest["rejected"])
            jobs = {j["key"]: j for j in plan}
            for row in manifest["records"]:
                key = row["case"]["key"]
                slot = slots[key]
                src = c["sources"][slot["source"]]
                assert jobs[key] == row["case"]
                if src["kind"] == "rua" and not row.get("stage2_line"):
                    reasons["missing_think"] += 1
                    continue
                signatures = hashes(row)
                if slot["slot"] in filled:
                    reasons["surplus"] += 1
                elif signatures & duplicates:
                    reasons["duplicate"] += 1
                else:
                    duplicates.update(signatures)
                    filled[slot["slot"]] = dict(
                        slot,
                        key=key,
                        folder=str(d.relative_to(root)),
                        stage1=row["stage1_line"],
                        stage2=row.get("stage2_line"),
                        ticks=len(row["tokens"]),
                        supervised_ticks=len(row["tokens"]) - len(row["masked_ticks"]),
                    )
    report = dict(
        attempts=len(used),
        accepted=len(filled),
        pending_shards=len(pending),
        reasons=reasons,
        gain_types=Counter(v["gain_type"] or "unit" for v in filled.values()),
        view_types=Counter(v["view_type"] or "native" for v in filled.values()),
        supervised_ticks=sum(v["supervised_ticks"] for v in filled.values()),
        stage2=sum(bool(v["stage2"]) for v in filled.values()),
        cells=Counter(v["cell"] for v in filled.values()),
        sources={},
    )
    for name, spec in c["sources"].items():
        counts = Counter(v["cell"] for v in filled.values() if v["source"] == name)
        targets = Counter(s["cell"] for s in recipe.slots(c, name))
        report["sources"][name] = dict(
            target=spec["count"],
            accepted=sum(counts.values()),
            cells=counts,
            missing=targets - counts,
        )
    report["complete"] = not pending and all(not v["missing"] for v in report["sources"].values())
    write(root / "status.json", report)
    print(encode(report), flush=True)
    return used, filled, pending, report


def export(root, filled):
    # Keep image paths relative to the combined dataset. Never copy or relabel frames.
    items = sorted(filled.values(), key=lambda v: (v["folder"], v["stage1"]))
    for stage in ("stage1", "stage2"):
        tmp = root / (stage + ".tmp")
        cached = None
        i = 0
        with tmp.open("w") as out:
            for slot in items:
                if not slot[stage]:
                    continue
                folder = Path(slot["folder"])
                if cached != folder:
                    lines = (root / folder / (stage + ".jsonl")).read_text().splitlines()
                    cached = folder
                i += 1
                slot[stage + "_merged_line"] = i
                row = json.loads(lines[slot[stage] - 1])
                expected = system if stage == "stage1" else mixed_prompt
                if row["messages"][0]["content"] != expected:
                    raise ValueError(f"Wrong student protocol in {folder}/{stage}.jsonl")
                for msg in row["messages"]:
                    if msg["role"] == "user":
                        for part in msg["content"]:
                            if part["type"] == "image":
                                path = folder / part["image"]
                                if not (root / path).is_file():
                                    raise FileNotFoundError(path)
                                part["image"] = str(path)
                out.write(encode(row) + "\n")
        tmp.replace(root / (stage + ".jsonl"))
    write(root / "accepted.json", items)


class Refill:
    """Bound in-flight attempts per source. Reserve slots until replay, count only after verification."""

    def __init__(self, root, config, names, used, filled, pending, rounds, *, oversample=False):
        self.root, self.config, self.used = root, config, used
        self.oversample = oversample
        self.online_slots = {}
        self.index = next_index(root)
        self.specs = {n: config["sources"][n] for n in names}
        self.done = set(filled)
        self.hashes = set()
        by_folder = defaultdict(set)
        for v in filled.values():
            by_folder[v["folder"]].add(v["key"])
        for folder, keys in by_folder.items():
            for row in load(root / folder / "manifest.json")["records"]:
                if row["case"]["key"] in keys:
                    self.hashes.update(hashes(row))
        self.active = Counter()
        self.reserved = Counter()
        self.entries = {}
        for folder, plan in pending.items():
            slots = load(folder.parent / "queue.json")[folder.name]["slots"]
            self.entries[folder] = slots
            for item in slots.values():
                self.active[item["source"]] += 1
                self.reserved[item["slot"]] += 1
        self.wanted = {}
        self.pool = {}
        self.remaining = {}
        for name, s in self.specs.items():
            slots = recipe.slots(config, name)
            if oversample and s["kind"] == "rua":
                self.online_slots[name] = slots
            self.wanted[name] = deque(
                slot
                for trial in range(s.get("trials", 1))
                for slot in slots
                if slot["slot"] not in self.done and trial >= self.reserved[slot["slot"]]
            )
            self.pool[name] = (
                deque(recipe.candidates(config, name, used))
                if any(slot["slot"] not in self.done for slot in slots)
                else deque()
            )
            self.remaining[name] = (
                s["batch"] * rounds - self.active[name] if rounds else len(self.pool[name])
            )

    def enqueue(self, name):
        return self._issue(name, self.wanted[name], self.specs[name]["shard"])

    def _issue(self, name, waiting, shard_size):
        src = self.specs[name]
        available = min(src["batch"] - self.active[name], self.remaining[name])
        jobs = []
        pool = self.pool[name]
        while waiting and pool and len(jobs) < available:
            if waiting[0]["slot"] in self.done:
                waiting.popleft()
                continue
            parent, row = pool.popleft()
            if parent in self.used:
                continue
            self.used.add(parent)
            slot = waiting.popleft()
            rng = random.Random(f"{self.config['seed']}/{name}/{parent}")
            job = dict(
                row, **recipe.options(self.config, slot, rng), key=f"{slot['slot']}-{parent[:12]}"
            )
            jobs.append((job, dict(slot, source=name, parent=parent)))
            self.reserved[slot["slot"]] += 1
        if not jobs:
            return {}
        self.remaining[name] -= len(jobs)
        self.active[name] += len(jobs)
        recipe.validate([j for j, _ in jobs])
        folder = self.root / f"round-{self.index:05d}"
        self.index += 1
        queue = write_shards(folder, name, jobs, shard_size)
        put(folder / "queue.json", encode(queue).encode())
        self.entries.update({folder / key: v["slots"] for key, v in queue.items()})
        return {folder / key: load(folder / key / "plan.json") for key in queue}

    def fill_idle(self, capacity):
        """Use idle teacher environments for alternative parents of outstanding RUA slots."""
        if capacity <= 0 or not self.online_slots:
            return {}
        limits = {}
        heap = []
        for name, slots in self.online_slots.items():
            limits[name] = min(
                self.specs[name]["batch"] - self.active[name],
                self.remaining[name],
                len(self.pool[name]),
            )
            if limits[name] <= 0:
                continue
            for i, item in enumerate(slots):
                slot = item["slot"]
                if slot not in self.done and self.reserved[slot]:
                    heap.append((self.reserved[slot], i, name))
        heapq.heapify(heap)
        extra = defaultdict(deque)
        while capacity and heap:
            count, i, name = heapq.heappop(heap)
            if limits[name] <= 0:
                continue
            extra[name].append(self.online_slots[name][i])
            limits[name] -= 1
            capacity -= 1
            heapq.heappush(heap, (count + 1, i, name))
        issued = {}
        for name, slots in extra.items():
            # One result can close a slot immediately, even when a sibling runs long.
            issued.update(self._issue(name, slots, 1))
        return issued

    def __call__(self, folder, meta):
        slots = self.entries.pop(folder)
        name = next(iter(slots.values()))["source"]
        self.active[name] -= len(slots)
        for row in meta["records"]:
            slot = slots[row["case"]["key"]]["slot"]
            if slot not in self.done and not self.hashes.intersection(hashes(row)):
                if name in self.online_slots:
                    from .label import decision_group

                    # Unparseable histories cannot consume a Stage 2 quota. Keep
                    # collecting while the teacher is still resident.
                    _, error = decision_group(row)
                    if error:
                        continue
                self.done.add(slot)
                self.hashes.update(hashes(row))
        for item in slots.values():
            slot = item["slot"]
            self.reserved[slot] -= 1
            if slot not in self.done and self.reserved[slot] == 0:
                self.wanted[name].append(
                    {k: v for k, v in item.items() if k not in ("parent", "source")}
                )
        return self.enqueue(name)


def run_stream(root, c, names, args):
    from .stream import run

    used, filled, pending, status = scan(root, c)
    if status["complete"]:
        export(root, filled)
        return
    selected = {d: jobs for d, jobs in pending.items() if d.name.rsplit("-", 1)[0] in names}
    refill = Refill(
        root, c, names, used, filled, selected, args.rounds, oversample=args.oversample
    )
    for name in names:
        selected.update(refill.enqueue(name))
    if not selected:
        raise RuntimeError("No unused candidates for the selected deficits. Check status.json.")
    run(selected, args.logs or root / "logs", args, refill=refill, allow_empty=True)
    _, filled, _, status = scan(root, c)
    if status["complete"]:
        export(root, filled)
    else:
        print("Dataset incomplete. See status.json for remaining quotas.", flush=True)


def execute(root, shards, args):
    logs = args.logs or root / "logs"
    if args.stage == "collect":
        from .services import collect_many

        collect_many(shards.items(), logs, replicas=args.replicas, concurrency=args.environments)
    if args.stage == "build":
        from .build import build_many

        build_many(shards, args.workers, allow_empty=True)
    if args.stage == "label":
        from .label import label_many

        label_many(shards, logs, replicas=args.replicas, concurrency=args.label_concurrency)
    if args.stage == "verify":
        from .verification_pool import verify_many

        verify_many(shards, args.verify_workers, allow_empty=True)


def drive(args):
    root = args.out.resolve()
    c = recipe.read_config(args.config)
    names = args.sources or list(c["sources"])
    if not set(names) <= set(c["sources"]) or len(set(names)) != len(names):
        raise ValueError("Invalid source selection")
    initialize(root, c)
    if args.stage == "run":
        return run_stream(root, c, names, args)
    used, filled, pending, status = scan(root, c)
    if args.stage == "status":
        return
    if status["complete"]:
        export(root, filled)
        return
    if args.stage == "export":
        raise RuntimeError("Missing accepted episodes. See status.json")
    if not pending and args.stage == "plan":
        if not next_round(root, c, names, used, filled):
            raise RuntimeError(
                "No more local candidates for selected sources. Check status.json and data paths."
            )
        _, _, pending, _ = scan(root, c)
    if args.stage == "plan":
        return
    if not pending:
        raise RuntimeError("Run plan before executing a stage")
    selected = {d: jobs for d, jobs in pending.items() if d.name.rsplit("-", 1)[0] in names}
    if not selected:
        raise RuntimeError("Finish outstanding shards before planning a new round")
    execute(root, selected, args)
    _, filled, _, status = scan(root, c)
    if status["complete"]:
        export(root, filled)
        return


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["plan", "run", "collect", "build", "label", "verify", "status", "export"]
    )
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sources", nargs="+")
    p.add_argument(
        "--oversample", action="store_true",
        help="In run, use idle RUA environments for more attempts per unfilled slot.",
    )
    p.add_argument("--logs", type=Path)
    p.add_argument(
        "--rounds",
        type=int,
        help="For run, cap each source at batch × N attempts including pending work. Default refills until quota or exhaustion.",
    )
    p.add_argument(
        "--drain-workers",
        type=int,
        help="Global CPU replay limit after RUA. Defaults to --workers.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Global replay limit shared by offline and generated episodes.",
    )
    p.add_argument(
        "--replicas",
        type=int,
        default=1,
        help="One resident service replica per scheduled GPU when >1.",
    )
    p.add_argument(
        "--environments", type=int, default=8, help="Simultaneous live RUA episodes per replica."
    )
    p.add_argument(
        "--label-concurrency",
        type=int,
        default=16,
        help="Concurrent causal Think histories per Qwen replica.",
    )
    p.add_argument("--verify-workers", type=int, default=4, help="CPU workers for shard readback")
    args = p.parse_args()
    limits = (
        args.verify_workers,
        args.rounds,
        args.drain_workers,
        args.workers,
        args.replicas,
        args.environments,
        args.label_concurrency,
    )
    if any(x is not None and x < 1 for x in limits):
        p.error("All worker and round counts must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".mix.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        drive(args)


if __name__ == "__main__":
    main()
