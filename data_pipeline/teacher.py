"""Generate a fresh teacher episode in a dedicated simulator process."""

import ast
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from . import camera, layout, online
from .intent import fields, setup
from .services import ask
from .simulation import collection_budget, new

timer = time.monotonic

# Accept only numerical computations and robot API calls in the upstream sandbox.
fn = set(
    "print len abs list tuple dict min max sum all any float int bool enumerate zip round sorted range str map reversed".split()
)
methods = set(
    "goto arc gripper home wait find measure to_world to_pixel task state image depth look camera things push_arc array asarray norm cross dot clip arctan2 degrees radians sin cos pi sqrt arccos arcsin atan2 reshape flatten mean min max round argmin argmax min max sort argsort append copy astype tolist median percentile std abs zeros ones stack vstack hstack where nonzero argwhere linspace append split join get keys values items count index lower upper strip squeeze flatten flatten sum any all".split()
)


def allow(code, casa_mode=None):
    allowed = methods
    if casa_mode:
        allowed = methods | {"rim_pick"}
        if casa_mode == "mobile":
            allowed.add("drive")
    tree = ast.parse(code)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            if isinstance(n, ast.ImportFrom) or any(
                x.name not in ("math", "numpy") for x in n.names
            ):
                return False
        if isinstance(n, ast.Attribute) and (
            n.attr.startswith("_")
            or n.attr
            in (
                "ctypes",
                "base",
                "data",
                "lib",
                "os",
                "sys",
                "builtins",
                "globals",
                "flags",
                "f_locals",
            )
        ):
            return False
        if isinstance(n, ast.Name) and n.id.startswith("_") and n.id != "_":
            return False
        if isinstance(
            n,
            (
                ast.ClassDef,
                ast.FunctionDef,
                ast.With,
                ast.While,
                ast.Delete,
                ast.Global,
                ast.Nonlocal,
            ),
        ):
            return False
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id in fn:
                continue
            if isinstance(n.func, ast.Attribute) and n.func.attr in allowed:
                continue
            return False
    return True


def parse(text):
    clean = text.replace("<|im_end|>", "").strip()
    if "</think>" in clean:
        clean = clean.split("</think>")[-1].strip()
    parts = re.findall(
        r"<tool_call>\s*<function=(python|finish)>(.*?)</function>\s*</tool_call>", clean, re.S
    )
    if not parts:
        return clean, []
    public = clean.split("<tool_call>")[0].strip()
    calls = []
    for index, (kind, inner) in enumerate(parts):
        params = {
            a: b.strip("\n")
            for a, b in re.findall(r"<parameter=([a-z]+)>(.*?)</parameter>", inner, re.S)
        }
        if kind == "python" and not params.get("code"):
            return public, []
        calls.append(
            {"id": f"c{index}", "type": "function", "function": {"name": kind, "arguments": params}}
        )
    return public, calls


def execute(s, reply, k):
    start = timer()
    public, calls = parse(reply["text"])
    row = dict(
        turn=k,
        input=reply["input"],
        cached=reply["cached"],
        tokens=reply["tokens"],
        finish=reply["finish"],
        parsed=bool(calls),
        explanation_chars=len(public),
        begin=s.step,
        errors=[],
        tools=[],
        pictures=0,
        python=0,
    )
    row.update(fields(calls))
    s.pics.clear()
    for i, c in enumerate(calls):
        c["id"] = f"{k}_{i}"
    s.convo.assistant(public, calls)
    if not calls:
        from rua_harness.runtime.episode import NUDGE

        s.convo.user(NUDGE)
    trace = dict(response=reply["text"], reported=public, operations=[])
    for c in calls:
        if row["missing_required"]:
            row["errors"].append("Missing required intent")
            s.convo.tool(
                c["id"],
                "Call not executed. The required intent argument is missing. Provide it first and retry.",
            )
            continue
        f = c["function"]
        if f["name"] == "finish":
            s.finished = True
            break
        code = f["arguments"]["code"]
        row["python"] += 1
        try:
            if not allow(code, getattr(s, "casa_mode", None)):
                raise ValueError("Only basic numerical calculations and robot methods are allowed.")
            res = s.kernel.run(code)
            feedback = res.output or ""
            if res.error and (not s.over or s.placement_finish is not None):
                feedback += "\n" + res.error
                row["errors"].append(res.error[-230:])
            row["tools"] += [x["name"] for x in res.calls]
            trace["operations"].append(dict(code=code, calls=res.calls, feedback=feedback))
        except (SyntaxError, ValueError) as e:
            feedback = str(e)
            row["errors"].append(feedback[:200])
        s.convo.tool(c["id"], feedback[:16000] or "No output.")
        if s.over:
            break
    if s.pics:
        pictures = [s.convo.picture(im, caption) for im, caption in s.pics[-8:]]
        s.convo.user("", pictures)
        row["pictures"] = len(pictures)
    s.convo.trim()
    row.update(end=s.step, success=bool(s.status["success"]), elapsed=timer() - start)
    trace["summary"] = row
    s.trace.append(trace)
    print(
        "turn",
        k,
        s.task,
        reply["tokens"],
        "intent",
        row["intent"][:320],
        row["tools"],
        row["errors"][:1],
        s.step,
        "success",
        s.status["success"],
        flush=True,
    )
    return row


def inject(s):
    """Interrupt a held-object episode once. Keep the live dialog and kernel."""
    q = s.server.sim
    first = s.step
    robot = s.server.robot
    native = robot.grip

    def burst(opening):
        robot.grip = native
        assert float(opening) == 1.0
        robot.set_grip(opening)
        result = robot.wait(8)
        return dict(**result, width=q.finger_width(), level=robot.level(), goal=robot.grip_goal)

    last = int(np.flatnonzero(np.array(q.actions)[:, 6] > 0)[0])
    pause = (last - first) % 4
    if pause:
        s.host._wait(pause)
    robot.grip = burst
    try:
        s.host._gripper("open")
    finally:
        robot.grip = native
    s.host._wait(4 - pause)
    # Settle for a further 400 ms without synthetic failure cues.
    s.host._wait(8)
    if first <= s.step < first + 20:
        # The goal can become true while the forced release is still running.
        # This supplies no complete observation/regrasp interval to supervise.
        return dict(mode="drop", incomplete=True, mask_begin=first, mask_end=s.step)
    if s.step != first + 20:
        raise RuntimeError("invalid intervention step count")
    frames = s.frames()
    status = str(s.host._state())
    s.convo.user(status, [s.convo.picture(im, cam) for cam, im in frames.items()])
    s.convo.trim()
    return dict(
        mask_begin=first,
        mask_end=s.step,
        start=first + pause,
        end=first + pause + 8,
        wait_ms=400,
        observed_state=status,
        mode="drop",
    )


def next_reply(s):
    """On a context overflow, evict old unpinned images using the native RUA window.

    Keep task pictures, recent observations and all tool text. If even the
    reduced conversation overflows, reject just this episode.
    """
    convo = s.convo
    retried = False
    while True:
        payload = dict(messages=convo.messages, tools=s.tools())
        try:
            (reply,) = ask(os.environ["DECODE_SOCKET"], {"batch": [payload]})["replies"]
            # vLLM may return an error result on a multimodal cache miss
            # after rejecting an oversized request. Never count it as a turn.
            if isinstance(reply, dict) and reply.get("finish") == "error":
                if retried:
                    raise RuntimeError("Persistent teacher decoder error")
                retried = True
                print("retry decoder error", s.task, flush=True)
                continue
            return reply
        except RuntimeError as exc:
            # The renderer validates text first, then the engine validates
            # the expanded multimodal prompt (including image patches).
            error = str(exc)
            text_limit = "maximum context length" in error and "input tokens" in error
            multimodal_limit = (
                "prompt (length" in error and "longer than the maximum model length" in error
            )
            if not (text_limit or multimodal_limit):
                raise
            count, _ = convo.live_counts()
            if count <= 4:
                return None
            saved = convo.images_max, convo.images_low
            try:
                convo.images_max = convo.images_low = max(4, count - 6)
                removed = convo.trim()
            finally:
                convo.images_max, convo.images_low = saved
            if not removed:
                return None
            print("context retry", s.task, "removed pictures", removed, flush=True)


def generate(job, d):
    kitchen = job.get("backend") == "robocasa"
    if not kitchen:
        camera.install(job.get("view", "native"))
    path = d / "layout.json" if job.get("layout") == "sampled" else None
    with layout.capture(path), collection_budget(job):
        s = new(job["task"], job["seed"], d, os.environ["SAM_URL"])
    try:
        s.trace = []
        setup(s, d)
        event = None
        q = s.server.sim
        external = job.get("backend", "libero") != "libero"
        scene_hash = online.scene_hash(q) if external else None
        if kitchen:
            already_solved = bool(q.env._check_success())
        else:
            already_solved = bool(q.env.check_success()) if external or path is not None else False
        overflow = False
        placement = online.placement_body(q) is not None
        turns = job.get("turns", s.reply_budget if kitchen else 14)
        for k in range(1, turns + 1):
            if s.over or already_solved:
                break
            reply = next_reply(s)
            if reply is None:
                overflow = True
                break
            row = execute(s, reply, k)
            if (
                job.get("recovery")
                and not event
                and not s.over
                and "gripper" in row["tools"]
                and s.host.holding
                and q.steps + 20 < q.horizon
            ):
                event = inject(s)
                if event.get("incomplete"):
                    break
        assert len(q.actions) == len(s.rec.states) == s.step
        actions = np.asarray(q.actions)
        if kitchen:
            actions = actions.reshape(-1, 12 if s.casa_mode == "mobile" else 7)
        camera.save_rig(q, d)
        np.save(d / "actions.npy", actions, allow_pickle=False)
        (d / "trace.json").write_text(json.dumps(s.trace, ensure_ascii=False))
        (d / "states.json").write_text(json.dumps(s.rec.states))
        errors = [e for t in s.trace for e in t["summary"]["errors"]]
        meta = dict(
            case=job,
            seed=job["seed"],
            init=q.fprint,
            success=bool(s.status["success"]),
            placement=placement,
            complete_programs=bool(s.placement_finish and not s.placement_finish["at_limit"]),
            finish=s.placement_finish,
            errors=errors,
            motions=s.server.motions,
            event=event,
            source_hash=hashlib.sha256(actions.tobytes()).hexdigest(),
        )
        if kitchen:
            meta.update(
                casa_mode=s.casa_mode,
                cameras=list(s.cams),
                horizon=q.horizon,
                reply_budget=turns,
                layout_id=q.facts["layout_id"],
                style_id=q.facts["style_id"],
            )
        if external:
            meta.update(scene_sha256=scene_hash, initially_solved=already_solved)
        if path is not None:
            meta.update(layout_sha256=layout.digest(path), initially_solved=already_solved)
        if overflow:
            meta["context_exhausted"] = True
        if "recovery_steps" in job:
            assert q.horizon == job["recovery_steps"]
            meta["horizon"] = q.horizon
        (d / "generation.json").write_text(json.dumps(meta, indent=2))
    finally:
        s.kernel.close()
        s.close()


if __name__ == "__main__":
    generate(json.loads(sys.argv[1]), Path(sys.argv[2]))
