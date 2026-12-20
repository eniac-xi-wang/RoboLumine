"""V11 C for the actual encoded frames. No hand-written action descriptions, future frames or success flags."""

import base64
import hashlib
import io
import json
import os
import re
from itertools import chain
from pathlib import Path

from PIL import Image

from .feedback import commands, feedback, home_target, targets
from .format import put
from .protocol import mixed_prompt, decode_reply, encode_reply
from .services import ask, dispatch, engines

prompt = Path(__file__).with_name("prompt.txt").read_text().strip()

legend = """Readings in meters, z up. xyz is hand position. gap is finger spacing, contact_gap the spacing at reported contact. errors are past residuals in mm and degrees. regions list [id,center x,y,z,top z,size x,y,z]. points are unlabeled depth samples. Missing readings are unknown.
Command rows run in order. xyz is the target, delta is its displacement [x,y,z] in meters from the preceding position. When both are present they describe the same motion. Angles in degrees, positive yaw counterclockwise from above. jaw -1 opens, +1 closes, 0 keeps the setting. No other commands occur in this segment."""


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def num(x):
    def validate(v):
        if isinstance(v, dict):
            assert set(v) <= {
                "xyz",
                "gap",
                "contact_gap",
                "regions",
                "points",
                "errors",
                "delta",
                "pitch",
                "yaw",
                "roll",
                "jaw",
            }
            for val in v.values():
                validate(val)
        elif isinstance(v, list):
            for val in v:
                validate(val)
        else:
            assert v is None or type(v) in (int, float)

    validate(x)
    return dump(x)


def line(t):
    return dict(type="text", text=t)


def nodes(row):
    folder = Path(row["source"]).parent
    trace = json.loads((folder / "trace.json").read_text())
    states = json.loads((folder / "states.json").read_text())
    pending = []
    pending_plans = []
    initial_feedback = None
    history = []
    centers = []
    for cell in trace:
        s = cell["summary"]
        start = s["begin"]
        if not cell["operations"] and start == s["end"]:
            continue
        (op,) = cell["operations"]
        history.append(op["code"])
        fb = op["feedback"]
        if start == s["end"]:
            pending.append(fb)
            continue
        calls = op["calls"]
        moving = [
            i
            for i, c in enumerate(calls)
            if c["name"] in ("gripper", "home")
            or (c["name"] == "goto" and "dry_run=True" not in c["args"])
        ]
        # A teacher may look again between lowering and opening the fingers.
        # Keep the whole command group. Feedback after motion begins is
        # available only at the next decision.
        observations = {"measure", "state", "look", "to_world", "to_pixel", "find", "task"}
        if not moving or any(
            i not in moving and c["name"] not in observations and c["name"] != "goto"
            for i, c in enumerate(calls)
        ):
            raise ValueError("unsupported teacher action")
        boundary = re.search(r"^(Move|Grip|Home):", fb, re.M)
        if moving[0] and boundary:
            pending.append(fb[: boundary.start()])
        readings = "\n".join(pending)
        if start == 0:
            initial_feedback = readings
        sensor = feedback(readings, start, states, measurements=centers)
        pending = [fb[boundary.start() :] if boundary else fb]
        tick = (start + row["pad"]) // 4 + 1
        assert "<parameter=intent>\n" + s["intent"] + "\n</parameter>" in cell["response"]
        if tick in row["masked_ticks"]:
            # A real replan can begin immediately after the intervention but
            # fall in a 200 ms window which also contains forced controls.
            if any(hi <= start and hi + 4 > start for lo, hi in row["protected"]):
                pending_plans.append(s["intent"])
            continue
        assert tick <= len(row["tokens"])
        moves = [dict(calls[i]) for i in moving]
        for c in moves:
            # Speed is not a field in V11. Keep the numeric position and gripper targets.
            c["args"] = re.sub(r", speed=[.0-9]+(?=, dry_run=)", "", c["args"])
        home = None
        if any(c["name"] == "home" for c in moves):
            # Express all home targets in the base frame observed before this decision.
            # The stationary mount can drift on contact. Reading it again mid-program
            # would expose an outcome of the preceding commands in this same cell.
            before = states[start - 1] if start else {"base": [0, 0, 0]}
            home = home_target(initial_feedback, before)
        goals, _ = targets(moves, history[:-1], centers, op["code"], home=home)
        yield dict(
            tick=tick,
            source_step=start,
            lead_steps=start + row["pad"] - 4 * (tick - 1),
            intent=s["intent"],
            targets=commands(goals, sensor["xyz"]),
            sensor=sensor,
            **(dict(previous_drafts=pending_plans) if pending_plans else {}),
        )
        pending_plans = []


def pictures(folder, row, tick):
    blob = (folder / row["paths"][tick - 1]).read_bytes()
    assert sha(blob) == row["frame_sha256"][tick - 1]
    with Image.open(io.BytesIO(blob)) as im:
        assert im.size == (448, 224)
        for x in (0, 224):
            b = io.BytesIO()
            im.crop((x, 0, x + 224, 224)).save(b, format="PNG")
            yield dict(
                type="image_url",
                image_url=dict(
                    url="data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
                ),
            )


def request(folder, row, node, prev):
    parts = [line("Task: " + row["task"]), line(legend)]
    if prev:
        assert prev["tick"] < node["tick"]
        parts.extend(
            [
                line("Your earlier lines in order:\n" + prev["caption"]),
                line("Previous scene and wrist:"),
                *pictures(folder, row, prev["tick"]),
                line("Previous readings: " + num(prev["sensor"])),
                line("Previous commands: " + num(prev["targets"])),
            ]
        )
    for draft in node.get("previous_drafts", []):
        parts.append(line("Previous draft plan: " + draft))
    parts.extend(
        [
            line("Current scene and wrist:"),
            *pictures(folder, row, node["tick"]),
            line("Current readings: " + num(node["sensor"])),
            line("Draft plan: " + node["intent"]),
            line("Upcoming commands: " + num(node["targets"])),
        ]
    )
    msg = dict(
        messages=[dict(role="system", content=prompt), dict(role="user", content=parts)], tools=None
    )
    text = [p.get("text", "<image>") for p in parts]
    assert not any(
        k in "\n".join(text)
        for k in (
            "robot.",
            "libero_",
            "SUCCESS",
            "dry_run",
            "<|",
            "Thing#",
            "mask_begin",
            "intervention",
        )
    )
    return msg, dict(parts=text, request_sha256=sha(dump(msg).encode()))


def decision_group(row):
    """Check the existing Think alignment rules without starting the annotator."""
    try:
        group = list(nodes(row))
        ticks = [n["tick"] for n in group]
        if not group or ticks != sorted(set(ticks)):
            raise ValueError("missing or overlapping decision ticks")
    except (AssertionError, ValueError, KeyError, IndexError, TypeError, AttributeError, SyntaxError) as exc:
        return [], "unsupported_trace: " + type(exc).__name__
    return group, None


def generate(folder, service, rows):
    """Finish each history in order. Independent rows run on different worker threads."""
    for row in rows:
        group, error = decision_group(row)
        if error:
            row["label_error"] = error
            continue
        prev = None
        for node in group:
            try:
                msg, audit = request(folder, row, node, prev)
            except AssertionError:
                row["label_error"] = "invalid_request"
                break
            (res,) = ask(service, {"batch": [msg]})["replies"]
            cap = res["text"].removesuffix("<|im_end|>").strip()
            if not cap or res["finish"] != "stop" or "<" in cap or ">" in cap:
                row["label_error"] = "malformed_reply"
                break
            node.update(caption=cap, **audit, **res)
            print(f"{row['case']['key']} {node['tick']} {cap}", flush=True)
            prev = node
        else:
            row["labels"] = group


def mixed(record, row):
    import copy

    result = copy.deepcopy(record)
    result["messages"][0]["content"] = mixed_prompt
    for label in row["labels"]:
        m = result["messages"][label["tick"] * 2]
        assert m.get("loss", 1) and m["role"] == "assistant"
        previous, action = decode_reply(m["content"])
        if previous:
            raise ValueError("Duplicate caption tick")
        m["content"] = encode_reply(action, label["caption"])
    return result


def publish(folder, meta):
    """Preserve stage1 order even when requests completed out of order."""
    count = 0
    tmp = folder / "stage2.tmp"
    with (folder / "stage1.jsonl").open() as f, tmp.open("w") as out:
        for line, row in zip(f, meta["records"], strict=True):
            if not row["labels"]:
                continue
            out.write(dump(mixed(json.loads(line), row)) + "\n")
            count += 1
            row["stage2_line"] = count
    tmp.replace(folder / "stage2.jsonl")
    put(folder / "manifest.json", dump(meta).encode())
    print("Mixed episodes", count, "/", len(meta["records"]))


def label_many(
    folders, logs, *, running=None, replicas=1, concurrency=16, stop=None, on_ready=None
):
    """Feed a shared pool from successive shards, keeping only active manifests in RAM."""
    folders = list(folders)
    if len(set(folders)) != len(folders):
        raise ValueError("Duplicate labeling shard")
    active = {}

    def items():
        for folder in folders:
            if stop and stop():
                return
            if (folder / "manifest.json").exists():
                print("Using completed annotations", folder)
                if on_ready:
                    on_ready(folder)
                continue
            meta = json.loads((folder / "replays.json").read_text())
            rows = [r for r in meta["records"] if r["kind"] != "offline"]
            if not rows:
                publish(folder, meta)
                if on_ready:
                    on_ready(folder)
                continue
            meta["annotator"] = os.environ["ANNOTATOR"]
            meta["prompt_sha256"] = sha(prompt.encode())
            active[folder] = (meta, len(rows))
            for row in rows:
                yield folder, row

    def annotate(env, item):
        folder, row = item
        generate(folder, env["DECODE_SOCKET"], [row])
        return folder

    work = items()
    first = next(work, None)
    if first is None:
        return
    with engines(False, logs, replicas, running) as envs:
        for folder in dispatch(chain([first], work), annotate, envs, concurrency, stop):
            meta, remaining = active[folder]
            if remaining == 1:
                publish(folder, meta)
                del active[folder]
                if on_ready:
                    on_ready(folder)
            else:
                active[folder] = (meta, remaining - 1)


def label(folder, logs, *, running=None, replicas=1, concurrency=16):
    label_many([folder], logs, running=running, replicas=replicas, concurrency=concurrency)
