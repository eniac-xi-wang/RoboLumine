"""Rebuild the teacher's numeric inputs from observations and recorded instructions.
No task lookup, program execution, use of labels, or extrapolation from final poses.
"""

import ast
import re

import numpy as np

number = r"-?\d+\.\d+"
vec = r"\(" + number + ", " + number + ", " + number + r"\)"
obj = re.compile(
    r"^Thing#(\d+) '[^']+' +center ("
    + vec
    + r") +top ("
    + number
    + r") +size ("
    + number
    + r"×"
    + number
    + r"×"
    + number
    + ")",
    re.M,
)


def triples(s):
    return [float(v) for v in s.strip("()").split(",")]


def feedback(f, t, states, *, measurements=None):
    f = re.sub(r"^\w+ (Thing#)", r"\1", f, flags=re.M)
    # Native RGB-D can report the counter's depth through glass. Preserve
    # the failed slot for references but do not treat that plane as an object.
    f = re.sub(
        r"^(Thing#\d+ '[^'\n]+') +⚠ its depth points lie (?:level with the surface around it|on the surface behind it)[^\n]*$",
        r"\1 NOT FOUND:",
        f,
        flags=re.M,
    )
    centers = [
        [int(k), *triples(x), float(z), *map(float, size.split("×"))]
        for k, x, z, size in obj.findall(f)
    ]
    if measurements is not None:
        # A failed detection still consumes its assignment. Keep a private empty
        # slot so the next visible region cannot be attributed to that name.
        slots = [(m.start(), c) for m, c in zip(obj.finditer(f), centers, strict=True)]
        misses = re.finditer(r"^(?:\w+ )?Thing(?:#\d+)? '[^']+' +NOT FOUND:", f, re.M)
        slots.extend((m.start(), None) for m in misses)
        measurements.extend(c for _, c in sorted(slots))
    pts = [triples(p) for p in re.findall("Spot (" + vec + r")", f)]
    assert len(centers) == f.count("center (") and len(pts) == f.count("Spot (")
    if t:
        st = states[t - 1]
        assert st["step"] == t
        tcp = st["tcp"]
        gap = st["width"]
    else:
        (p,) = set(re.findall("arm: grasp point (" + vec + r")", f))
        tcp = triples(p)
        gap = None
    sensor = dict(xyz=tcp, gap=gap)
    if centers:
        sensor["regions"] = centers
    if pts:
        sensor["points"] = pts
    widths = re.findall(r"^Grip: closed on something ~([0-9.]+) cm wide", f, re.M)
    if widths:
        sensor["contact_gap"] = [round(float(z) * 0.01, 5) for z in widths]
    err = re.findall(r"^Move: .*?(?:±|, )(\d+) mm (?:/ )?(\d+)°", f, re.M)
    if err:
        sensor["errors"] = [[int(x), int(y)] for x, y in err]
    return sensor


def numeric(n, env):
    if isinstance(n, ast.Constant) and type(n.value) in (float, int):
        return n.value
    if isinstance(n, ast.Name):
        return env[n.id]
    if isinstance(n, ast.Attribute) and n.attr in ("center", "top"):
        return numeric(n.value, env)[n.attr]
    if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
        a, b = numeric(n.left, env), numeric(n.right, env)
        return a + b if isinstance(n.op, ast.Add) else a - b
    if isinstance(n, ast.Subscript):
        return numeric(n.value, env)[numeric(n.slice, env)]
    if isinstance(n, (ast.Tuple, ast.List)):
        return [numeric(x, env) for x in n.elts]
    if isinstance(n, ast.Call) and ast.unparse(n.func) == "np.array" and len(n.args) == 1:
        return numeric(n.args[0], env)
    raise ValueError(ast.dump(n))


def live_goto(x):
    return (
        isinstance(x, ast.Call)
        and ast.unparse(x.func) == "robot.goto"
        and not any(
            k.arg == "dry_run" and isinstance(k.value, ast.Constant) and k.value.value is True
            for k in x.keywords
        )
    )


def reconstruct(history, current, centers, index=0):
    """Resolve a logged array-valued target using only previously printed measurements.

    Process assignments in lexical order and never execute teacher code. Unsupported
    expressions invalidate the binding instead of reusing a stale measurement.
    """
    env = {}
    n = 0
    for code, is_current in [(c, False) for c in history] + [(current, True)]:
        nodes = (v for v in ast.walk(ast.parse(code)) if isinstance(v, (ast.Assign, ast.Call)))
        for x in sorted(nodes, key=lambda v: (v.lineno, v.col_offset)):
            if isinstance(x, ast.Call):
                if not is_current or not live_goto(x):
                    continue
                if index:
                    index -= 1
                    continue
                if n != len(centers):
                    raise ValueError("measurement history does not match visible observations")
                return [round(v, 6) for v in numeric(x.args[0], env)]
            if len(x.targets) != 1 or not isinstance(x.targets[0], ast.Name):
                continue
            name = x.targets[0].id
            if isinstance(x.value, ast.Call) and ast.unparse(x.value.func) == "robot.measure":
                if n >= len(centers):
                    raise ValueError("missing measurement")
                c = centers[n]
                n += 1
                env[name] = None if c is None else dict(center=c[1:4], top=c[4])
            else:
                try:
                    env[name] = numeric(x.value, env)
                except (KeyError, IndexError, TypeError, ValueError):
                    env.pop(name, None)
    raise ValueError("no position expression")


def home_target(initial_feedback, state):
    """Native home is the start pose relative to the base at the decision boundary."""
    pose = re.search(
        r"^Start pose of the arm: grasp point ("
        + vec
        + r") pitch (-?[0-9.]+) yaw (-?[0-9.]+) roll (-?[0-9.]+)",
        initial_feedback,
        re.M,
    )
    if not pose or "base" not in state:
        raise ValueError("No observed home pose and base for this motion")
    x, y, z = triples(pose[1])
    dx, dy, heading = state["base"]
    c, s = np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))
    xyz = np.round([dx + c * x - s * y, dy + s * x + c * y, z], 6).tolist()
    return dict(
        xyz=xyz, pitch=float(pose[2]), yaw=round(float(pose[3]) + heading, 3), roll=float(pose[4])
    )


def targets(calls, previous_code, previous_centers, code, *, home=None):
    out = []
    recovered = False
    goto_index = 0
    for c in calls:
        args = c["args"]
        if c["name"] == "home":
            if args or home is None:
                raise ValueError("Home needs a known pre-motion base pose")
            out.append(home)
            continue
        if "<array" in args:
            assert c["name"] == "goto"
            if not recovered:
                # Loops or skipped branches make positional matching ambiguous.
                if sum(live_goto(x) for x in ast.walk(ast.parse(code))) != sum(
                    call["name"] == "goto" for call in calls
                ):
                    raise ValueError("ambiguous position expressions")
            pos = reconstruct(previous_code, code, previous_centers, goto_index)
            boundary = re.search(r", (?=[a-z_]+=)", args)
            if not boundary:
                raise ValueError("missing goto options")
            args = repr(tuple(pos)) + args[boundary.start() :]
            recovered = True
        a = ast.parse("f(" + args + ")", mode="eval").body
        (v,) = map(ast.literal_eval, a.args)
        kw = {k.arg: ast.literal_eval(k.value) for k in a.keywords}
        g = None
        if c["name"] == "gripper":
            g = v
            v = None
        else:
            assert c["name"] == "goto" and kw.pop("dry_run") is False
            goto_index += 1
            g = kw.pop("grip", None)
        q = {}
        if v is not None:
            q["xyz"] = list(v)
        if "by" in kw:
            q["delta"] = list(kw.pop("by"))
        assert set(kw) <= {"pitch", "yaw", "roll"}
        q.update(kw)
        if g is not None:
            q["jaw"] = {"close": 1, "open": -1}[g]
        assert q
        out.append(q)
    return out, recovered


def commands(goals, tcp):
    # Absolute and relative forms are two numeric encodings of the same target.
    # No gripper instruction means maintain the previous setting (0).
    cur = np.array(tcp)
    out = []
    for g in goals:
        item = dict(g)
        if "xyz" in g:
            new = np.array(g["xyz"])
            item["delta"] = (new - cur).round(6).tolist()
            cur = new
        elif "delta" in g:
            cur = cur + g["delta"]
        item.setdefault("jaw", 0)
        out.append(item)
    return out
