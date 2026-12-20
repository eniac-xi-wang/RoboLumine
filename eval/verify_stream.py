"""SASH regression with held-out images. Forced routes test cache mechanics, not task skill."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from model.policy import Policy
from train.index import DEFAULT, config, read_index, save


def example(c):
    root = Path(c["dataset"])
    rows = read_index(c)["data"]["stage2"]
    row = next(r for r in rows if r["val"])
    with (root / "stage2.jsonl").open("rb") as stream:
        stream.seek(row["offset"])
        messages = json.loads(stream.readline())["messages"]
    frames = []
    for turn in messages[1::2]:
        (path,) = (part["image"] for part in turn["content"] if part["type"] == "image")
        with Image.open(root / path) as image:
            frames.append(torch.from_numpy(np.array(image.convert("RGB"))))
    return messages[1]["content"][0]["text"], frames


def verify_think(policy, task, images):
    """Compare committed SASH state after both accepted and rejected draft prefixes."""
    t = policy.target
    saved = []
    rows = []
    graph = t.think_graph
    if graph is None:
        return rows
    try:
        for decoder in (None, graph):
            t.think_graph = decoder
            policy.start(task)
            try:
                for i, mode in enumerate(("plan", "direct", "override", "plan", "plan")):
                    image = images[i % len(images)]
                    if mode == "override":
                        reply = policy.act(image, [1, 0, 0, 0, 0, 0, -1])
                    else:
                        reply = policy.act(image, mode=mode)
                    policy.session.wait()
                    keys = (reply["ids"], t.pos, t.rope)
                    state = (t.rec, t.conv, t.cache[:, :, : t.pos])
                    if decoder is None:
                        saved.append((keys, [x.clone() for x in state]))
                    else:
                        assert keys == saved[i][0], (mode, i)
                        assert all(
                            torch.equal(x, y) for x, y in zip(state, saved[i][1], strict=True)
                        )
                        if mode == "plan":
                            rows.append({k: v for k, v in reply.items() if k.startswith("mtp_")})
            finally:
                policy.close()
    finally:
        t.think_graph = graph
    if t.think_decoder == "mtp":
        assert all(row["mtp_rounds"] > 0 for row in rows)
    return rows


@torch.inference_mode()
def verify(c, checkpoint):
    task, images = example(c)
    policy = Policy(checkpoint, "auto", c["history"])
    checked = verify_think(policy, task, images)
    # Compare the two verifier paths from identical empty sessions, including rejected drafts.
    results = []
    for speculate in (False, True):
        policy.speculate = speculate
        policy.start(task)
        try:
            results.append([policy.act(im, mode="direct") for im in images[:16]])
        finally:
            policy.close()
    reference, observed = results
    assert [r["ids"] for r in reference] == [r["ids"] for r in observed]
    assert all(r["proposed"] == 0 for r in reference)

    policy.start(task)
    session = policy.session
    target = policy.target
    calls = target.vision.calls
    try:
        # Overflow both buffers. Immediately after segment eviction the target
        # must be at the last thought, including convolution and GDN state.
        plans = []
        for i in range(session.rounds + 1):
            reply = policy.act(images[i % len(images)], mode="plan")
            plans.append(reply["text"])
        assert policy.replies() == (plans[1:], [])
        boundary = target.save()
        for i in range(session.frames + 1):
            policy.act(images[i % len(images)], mode="direct")
            session.wait()
            assert len(session.anchors) == session.rounds
            assert len(session.recent) == (i + 1) % session.frames
            if i + 1 == session.frames:
                assert (target.pos, target.rope) == (boundary.kv, boundary.rope)
                assert torch.equal(target.rec, boundary.rec)
                assert torch.equal(target.conv, boundary.conv)
        assert target.vision.calls - calls == session.rounds + session.frames + 2
        return dict(
            checkpoint=str(checkpoint),
            matched_actions=len(observed),
            think_decoder=target.think_decoder,
            think_verified=checked,
            proposed=sum(r["proposed"] for r in observed),
            accepted=sum(r["accepted"] for r in observed),
            anchors=session.rounds,
            horizon=session.frames,
            vision_calls=target.vision.calls - calls,
            restored=True,
        )
    finally:
        policy.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(config(args.config), args.checkpoint)
    save(args.out, result)
    print("PASS", result)
