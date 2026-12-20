"""Native RoboCasa teacher. Keep the base fixed for seven-channel training episodes."""

import re
import sys

import numpy as np

from . import camera, casa
from .simulation import LocalCalls, system_prompt
from rua_harness.benches.robocasa import host, protocol, server, session


def record_command(action, mobile):
    a = np.asarray(action, dtype=float)
    if a.shape != (12,) or not np.isfinite(a).all():
        raise ValueError("Expected a finite PandaOmron action")
    if mobile:
        return a.tolist()
    if not np.array_equal(a, casa.command(a[:7])):
        raise ValueError("Cannot encode base or torso motion with seven controls")
    return a[:7].tolist()


class FixedHost(host.CasaHost):
    public = tuple(name for name in host.PUBLIC if name != "drive")
    unreachable_note = "from this fixed base try another pitch or height"
    stalled_advice = stretched_advice = "try another reachable pose"
    jammed_advice = "check for contact and try a different angle"


class TwoCameraHost(FixedHost):
    cams = ("left", "wrist")


class KitchenServer(LocalCalls, server.Server):
    def __init__(self, case, cams):
        super().__init__()
        self.case = case
        self.mobile = case.get("casa_mode") == "mobile"
        self.cams = cams

    def open(self, **kwargs):
        casa.activate(self.case)
        result = super().open(**kwargs)
        q = self.sim
        q.backend = "robocasa"
        q.target_body = None
        grip = casa.validate_robot(q.env)
        # The replay adapter names the left camera agentview.
        q.cam_ids["agentview"] = q.cam_ids["left"]
        view = self.case.get("view", "native")
        camera.validate_view(view)
        camera.init_rig(q, view, gripper=grip)
        step = q.step

        def recorded(action):
            if q.over:
                return False
            cmd = record_command(action, self.mobile)
            alive = step(action)
            q.actions.append(cmd)
            camera.change(q)
            return alive

        q.step = recorded
        return result

    def op_observe(self, cams=None, robot_mask=True):
        selected = cams or self.cams
        if not set(selected).issubset(self.cams):
            raise server.Refused("Camera unavailable for this episode")
        obs = self.sim.observe(selected, robot_mask=robot_mask)
        return {"obs": camera.record_observation(self.sim, obs)}

    def op_drive(self, *args, **kwargs):
        if not self.mobile:
            raise server.Refused("The base is fixed")
        return super().op_drive(*args, **kwargs)


def fixed_prompt(original, two):
    """Remove incompatible instructions by section anchors in the upstream tool manual."""
    text = original.replace("one-arm mobile robot", "one-arm robot with a fixed base")
    text = text.replace("a wheeled base", "a locked base")

    def section(start, end, replacement=""):
        nonlocal text
        begin = text.index(start)
        stop = text.index(end, begin)
        text = text[:begin] + replacement + text[stop:]

    section(
        "- A wheeled base",
        "- Three cameras",
        "- The base is locked. Only the arm and gripper can move.\n",
    )
    section("Reach: the arm", "`robot.goto(..., dry_run=True)`", "Reach: ")
    section("```\nDrive: base", "\n\n")
    section("- The left and right cameras ride", "- The robot's own pixels")
    section("The base:\n", "The gripper:\n")
    section("- A tall door with an upright hinge", "- Doors with a hinge")
    text = re.sub(r"^\| `robot\.drive.*\n", "", text, flags=re.M)
    for old, new in (
        ("; after a turn of the base, turned with\n  it", ""),
        (", or a drive,", ""),
        ("Drive the base closer or turn it toward the target, or ask for", "Ask for"),
        ("; driving the base 1 m\n  about 60-70 steps, turning it 90 degrees about 45", ""),
        ("Grip, Drive and", "Grip and"),
        ("Move, Drive or", "Move or"),
        ("Move, Grip and Drive", "Move and Grip"),
        ("while the base drives", "throughout the episode"),
        ("a drive, ", ""),
        ("drive the base closer", "try another pose"),
        ("drive closer for fine work", "check fine work visually"),
        ("before a drive and for", "and"),
        (" with a short\n  drive", ""),
        ("or where the base stands", "or approach angle"),
        ("the arm and the base move", "the arm moves"),
    ):
        text = text.replace(old, new)
    if two:
        section(
            "- Three cameras",
            "**wrist** sits",
            "- Two cameras: **left** is high behind the base on its left, looking ahead and down. ",
        )
        text = text.replace("'left', 'right' and 'wrist'", "'left' and 'wrist'")
        text = text.replace("three cameras", "two cameras").replace(
            "three start pictures", "two start pictures"
        )
        text = text.replace("(left, right)", "(left, wrist)")
    return text


class KitchenSession(session.CasaSession):
    def __init__(self, case):
        self.case = case
        self.casa_mode = case.get("casa_mode", "fixed_two")
        self.host_class = {
            "fixed_two": TwoCameraHost,
            "fixed_three": FixedHost,
            "mobile": host.CasaHost,
        }[self.casa_mode]
        super().__init__(
            dict(task_name=case["task"], eval_seed=case["seed"], split="pretrain50"),
            python=sys.executable,
        )
        self.reply_budget = case.get("turns", protocol.REPLIES[protocol.task_set(self.task)])

    def card(self, settings):
        text, used = super().card(settings)
        return (
            text
            + f"\nYou have up to {self.reply_budget} replies. The simulation stands still while you think.\n",
            used,
        )

    def start_server(self, log_path):
        self.server = KitchenServer(self.case, self.cams)

    def prompt(self):
        original = system_prompt("robocasa")
        if self.casa_mode == "mobile":
            return original
        return fixed_prompt(original, self.casa_mode == "fixed_two")
