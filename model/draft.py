"""MTP weights use Qwen's native mtp.* keys in the HF shard index."""

import json
from pathlib import Path
from safetensors import safe_open

MANIFEST = "toolarm_mtp.json"


def base_weights(checkpoint):
    path = Path(checkpoint)
    index = json.loads((path / "model.safetensors.index.json").read_bytes())["weight_map"]
    names = [k for k in index if k.startswith("mtp.")]
    tensors = {}
    for file in sorted({index[k] for k in names}):
        with safe_open(path / file, framework="pt", device="cpu") as st:
            for k in names:
                if index[k] == file:
                    tensors[k.removeprefix("mtp.")] = st.get_tensor(k)
    if len(tensors) != 15 or sum(t.numel() for t in tensors.values()) != 243290624:
        raise ValueError(f"Missing or incompatible Qwen3.5-9B MTP weights in {checkpoint}")
    return tensors


def settings(checkpoint):
    path = Path(checkpoint) / MANIFEST
    if not path.exists():
        return None
    spec = json.loads(path.read_bytes())
    if spec["version"] != 1 or spec["hops"] not in (1, 2, 3):
        raise ValueError("Unknown draft format")
    ids = spec["ids"]
    if len(set(ids)) != len(ids) or len(ids) != spec["shortlist"]:
        raise ValueError("Invalid draft shortlist")
    return spec
