import re

from .protocol import system, mixed_prompt, encode_reply, decode_reply


axes = ("X", "Y", "Z", "Rx", "Ry", "Rz", "G")


def sparse(row):
    return " ".join(f"{axis}{v:+d}" for axis, v in zip(axes, row, strict=True) if v) or "0"


def parse(line):
    out = [0] * 7
    if line != "0":
        for s in line.split():
            m = re.fullmatch(r"(Rx|Ry|Rz|X|Y|Z|G)([+-][1-4])", s)
            if not m:
                raise ValueError(line)
            j = axes.index(m[1])
            out[j] = int(m[2])
    if sparse(out) != line or abs(out[6]) > 1:
        raise ValueError(line)
    return out


def record(task, frames, tokens, masked_ticks=()):
    msgs = [dict(role="system", content=system)]
    for i, (f, v) in enumerate(zip(frames, tokens, strict=True)):
        text = encode_reply(v)
        assert decode_reply(text) == ("", v)
        user = [] if i else [dict(type="text", text=task + "\n")]
        user.append(dict(type="image", image=f))
        msgs.extend([dict(role="user", content=user), dict(role="assistant", content=text)])
    for tick in masked_ticks:
        if not 1 <= tick <= len(tokens):
            raise ValueError("Intervention tick out of range")
        msgs[2 * tick]["loss"] = 0
    rec = dict(messages=msgs)
    assert len(msgs) == 2 * len(tokens) + 1
    return rec


def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == content, path
    else:
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(content)
        tmp.replace(path)
