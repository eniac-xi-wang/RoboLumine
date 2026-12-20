"""Reopen the published two-stage JSONL, verifying labels against the replayed commands."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor

from . import layout, offline, sources
from .camera import offsets
from .build import source
from .codec import encode_actions, levels, sha
from .collate import iter_stream
from .protocol import mixed_prompt, system, register_tokens, decode_reply, ACTION_START_ID, THOUGHT_START_ID, PLAN_LIMIT
from .label import nodes, prompt, request
from .label import sha as digest
from .terminal import RULE
from .refine import VERSION
from .refine.audit import reconstruct


def verify_source(folder, row):
    """Re-encode original controls. The stored commands alone cannot prove the gain or timing."""
    case = row["case"]
    assert row["gain"] == case.get("gain", [1] * 6) and row["view"] == case.get("view", "native")
    if "camera_offsets" in row:
        angles = [offsets(row["view"], 4 * i) for i in range(len(row["tokens"]))]
        np.testing.assert_allclose(row["camera_offsets"], angles)
        assert row["view"] == "native" or np.any(np.abs(angles) > 1e-6)
    if "offline" in case:
        demo = sources.load(case)
        assert Path(row["source"]).resolve() == Path(demo["path"])
        if "source_metadata_sha256" in row or "backend" in case:
            assert row["source_metadata_sha256"] == sources.provenance(demo)
        if case.get("backend") == "pro2":
            ref = case["reference"]
            assert (
                row["perturbation"]["case_id"] == ref["variant"]
                and row["perturbation"]["seed"] == ref["seed"]
            )
        raw = demo["a"]
        encoded = offline.encode(raw, row["gain"], lock_first=case.get("lock_first", False))
        assert row["task"] == demo["goal"]
        assert row["gripper_offsets"] == encoded["offsets"]
    else:
        d, _, _, init, raw, cuts, placement, intervals, _ = source(case, folder)
        assert Path(row["source"]) == d / "actions.npy"
        if case.get("backend", "libero") != "libero":
            assert (
                row["scene_sha256"]
                == json.loads((d / "generation.json").read_text())["scene_sha256"]
            )
        if case.get("layout") == "sampled":
            assert layout.digest(d / "layout.json") == row["layout_sha256"]
        assert init == row["init"] and cuts == row["cuts"]
        assert bool(placement) == (row["test"] == "release")
        assert [list(span) for span in intervals] == row["protected"]
        encoded = encode_actions(
            raw,
            cuts,
            row["gain"],
            intervals,
            lock_first=case.get("lock_first", False),
            backend=case.get("backend", "libero"),
        )
        assert row["gripper_offsets"] == encoded["gripper_moves"]
        if intervals:
            event = placement["event"]
            lo, hi = intervals[0]
            assert lo <= event["start"] < event["end"] <= hi
            assert np.all(raw[event["start"] : event["end"], 6] == -1)
            assert np.array_equal(
                encoded["y"][lo + encoded["pad"] : hi + encoded["pad"], 6], raw[lo:hi, 6]
            )
    assert len(raw) == row["raw_steps"] and sha(raw) == row["source_sha256"]
    assert row["pad"] == encoded["pad"]
    commands = reconstruct(row, raw, encoded) if "refinement" in row else encoded["tokens"]
    if row["neutral_steps"]:
        commands = commands + [[0] * 7]
    assert commands[: len(row["tokens"])] == row["tokens"]


def validate(rec, r, stage, info, batch, processor):
    m = rec["messages"]
    assert set(rec) == {"messages"} and m[0] == dict(
        role="system", content=system if stage == "stage1" else mixed_prompt
    )
    n = len(r["paths"])
    assert len(m) == 2 * n + 1 and n == info["images"] == (r["control_steps"] + 3) // 4
    assert r["rule"] == RULE and r["release_tail"] == [True] * 6
    think = {v["tick"]: v["caption"] for v in r["labels"]} if stage != "stage1" else {}
    assert list(think) == info["think_ticks"]
    if stage == "stage2":
        assert len(think) == len(r["labels"])
    assert (stage != "stage1") == bool(think)
    assert not set(think).intersection(r["masked_ticks"])
    mask = []
    for lo, hi in r.get("protected", []):
        mask.extend(sorted({(j + r["pad"]) // 4 + 1 for j in range(lo, hi)}))
    assert mask == r["masked_ticks"] == info["masked_ticks"]
    motion = []
    expected = torch.full_like(batch.input_ids, -100)
    for i, (path, (a, b)) in enumerate(zip(r["paths"], info["spans"], strict=True), 1):
        parts = [dict(type="image", image=path)]
        if i == 1:
            parts.insert(0, dict(type="text", text=r["task"] + "\n"))
        assert m[i * 2 - 1] == dict(role="user", content=parts)
        response = m[i * 2]
        text = response["content"]
        caption, action = decode_reply(text)
        assert caption == think.get(i, "")
        assert batch.input_ids[0, a].item() == (THOUGHT_START_ID if caption else ACTION_START_ID)
        if caption:
            assert len(processor.tokenizer.encode(caption, add_special_tokens=False)) <= PLAN_LIMIT
        motion.append(action)
        assert response == dict(
            role="assistant", content=response["content"], **({"loss": 0} if i in mask else {})
        )
        if i not in mask:
            expected[0, a:b] = batch.input_ids[0, a:b]
        assert batch.input_ids[0, b - 1].item() == processor.tokenizer.convert_tokens_to_ids(
            "<|im_end|>"
        )
    assert torch.equal(batch.labels, expected) and torch.isfinite(batch.pixel_values).all()
    assert motion == r["tokens"]
    v = np.array(motion)
    vals = levels(9)[np.arange(6), v[:, :6] + 4]
    cmds = np.repeat(np.c_[vals, v[:, 6]], 4, axis=0)[: r["control_steps"]]
    assert sha(cmds) == r["cmd_sha256"]
    if r["neutral_steps"]:
        assert motion[-1] == [0]*7 and 1 <= r["neutral_steps"] <= 4
    if r["test"] == "release":
        k = r["release_step"]
        assert np.all(cmds[k : k + 8, 6] == -1) and len(cmds) >= k + 12
        assert r["raw_pass"] and r["raw_tail"] == [True] * 6
    if r["kind"] == "recovery":
        assert r["raw_drop_cm"] > 4 and r["b2_drop_cm"] > 4 and r["wait_ms"] == 400
        assert any(v[t - 1, 6] == -1 for t in mask)
        assert any(t > max(mask) and x == 1 and t not in mask for t, x in enumerate(v[:, 6], 1))
    return {k: v for k, v in info.items() if k != "spans"}


def verify(folder, plan, *, allow_empty=False, processor=None):
    meta = json.loads((folder / "manifest.json").read_text())
    data = meta["records"]
    assert data or allow_empty
    assert meta["codec"] in ("B+2-strong", VERSION)
    if meta["codec"] == VERSION:
        built = json.loads((folder / "replays.json").read_text())
        assert built["codec"] == VERSION and meta["rejected"] == built["rejected"]
        for record, original in zip(data, built["records"], strict=True):
            assert "refinement" in record
            assert all(record[k] == v for k, v in original.items() if k != "labels")
    else:
        assert not any("refinement" in r for r in data)
    assert sorted([r["case"] for r in data + meta["rejected"]], key=lambda c: c["key"]) == sorted(
        plan, key=lambda c: c["key"]
    )
    assert meta["rule"] == RULE and meta["physics_hz"] == 20 and meta["policy_hz"] == 5
    if any("task" in r["case"] for r in data):
        assert meta["prompt_sha256"] == digest(prompt.encode())
        if not allow_empty and not any(r["labels"] for r in data):
            raise ValueError("No usable captions for the passing RUA episodes")
    for r in data:
        assert r["raw_pass"] and "stage1_line" in r
        assert ("stage2_line" in r) == bool(r["labels"])
        verify_source(folder, r)
        if r["kind"] == "offline":
            assert "offline" in r["case"] and not r["labels"]
            continue
        assert (r["kind"] == "recovery") == r["case"].get("recovery", False)
        assert r["gain"] == r["case"].get("gain", [1] * 6) and r["view"] == r["case"].get(
            "view", "native"
        )
        if "label_error" in r:
            assert not r["labels"]
            continue
        prev = None
        for x, n in zip(r["labels"], nodes(r), strict=True):
            assert all(x[k] == v for k, v in n.items())
            _, audit = request(folder, r, n, prev)
            assert x["request_sha256"] == audit["request_sha256"] and x["parts"] == audit["parts"]
            assert (
                x["finish"] == "stop"
                and x["caption"] == x["text"].removesuffix("<|im_end|>").strip()
            )
            prev = x
    proc = processor or AutoProcessor.from_pretrained(os.environ["STUDENT"], local_files_only=True)
    register_tokens(proc.tokenizer)
    report = {}
    for r in data:
        for path, h in zip(r["paths"], r["frame_sha256"], strict=True):
            assert hashlib.sha256((folder / path).read_bytes()).hexdigest() == h
    for stage in ["stage1", "stage2"]:
        path = folder / (stage + ".jsonl")
        info = {}
        selected = [r for r in data if stage + "_line" in r]
        for i, (line, r, (batch, stats)) in enumerate(
            zip(path.read_text().splitlines(), selected, iter_stream(path, proc), strict=True), 1
        ):
            assert i == r[stage + "_line"]
            info[r["case"]["key"]] = validate(json.loads(line), r, stage, stats, batch, proc)
        counts = {
            k: sum(v[k] for v in info.values())
            for k in ["images", "visual_tokens", "total_tokens", "supervised"]
        }
        counts.update(
            episodes=len(info),
            thinks=sum(len(v["think_ticks"]) for v in info.values()),
            masked=sum(len(v["masked_ticks"]) for v in info.values()),
        )
        print(stage, counts)
        report[stage] = dict(
            totals=counts, details=info, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
    report["rejected"] = meta["rejected"]

    report["label_errors"] = {
        r["case"]["key"]: r["label_error"] for r in data if "label_error" in r
    }
    print("Rejected", report["rejected"], "label errors", report["label_errors"])
    report["manifest_sha256"] = digest((folder / "manifest.json").read_bytes())
    tmp = folder / "verify.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    tmp.replace(folder / "verify.json")
    return report
