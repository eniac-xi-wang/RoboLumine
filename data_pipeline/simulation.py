"""Fast-RUA native LIBERO harness, adapting the robosuite 1.4 Panda OSC interface."""

import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import layout, online

active_case = ContextVar("active_case", default=None)

sys.path.insert(0, str(Path(os.environ["RUA_HARNESS"]) / "src"))
from rua_harness.benches import arm, armserver
from rua_harness.benches.libero import control, protocol, sim
from rua_harness.benches.libero.server import Server
from rua_harness.benches.libero.session import LiberoSession
from rua_harness.benches.session import SimRefused
from rua_harness.kernel.host import Kernel
from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.conversation import Conversation

# Fast-RUA only budgets the evaluation suites. Use a local, 20 s collection
# horizon for LIBERO-90, shared by the teacher and both physics replays.
protocol.OFFICIAL_STEPS.setdefault("libero_90", 400)


@contextmanager
def collection_budget(case):
    token = active_case.set(case)
    try:
        with _budget(case):
            yield
    finally:
        active_case.reset(token)


@contextmanager
def _budget(case):
    """Scope a longer recovery budget to construction of a single training environment.

    Teachers run in dedicated processes. Replay workers build one environment
    at a time. The harness copies the limit at creation into the sim and wrapper.
    """
    if "recovery_steps" not in case or case.get("backend", "libero") != "libero":
        yield
        return
    suite, _ = protocol.parse_task(case["task"])
    limits = protocol.OFFICIAL_STEPS
    old = limits[suite]
    if not case.get("recovery") or not old <= case["recovery_steps"] <= 520:
        raise ValueError("Invalid recovery collection budget")
    try:
        limits[suite] = case["recovery_steps"]
        yield
    finally:
        limits[suite] = old


def task_of(name, index):
    case = active_case.get() or {}
    if case.get("backend") == "liberopro":
        return online.pro_task(case, name, index)
    from libero.libero import benchmark

    b = benchmark.get_benchmark_dict()[name]()
    return b.get_task(index), b.get_task_init_states(index), b.get_task_bddl_file_path(index)


def prepare_renderer():
    from robosuite.utils.binding_utils import MjRenderContext

    if not hasattr(MjRenderContext, "raw_read"):
        MjRenderContext.raw_render = MjRenderContext.render

        def activate(ctx, *args, **kw):
            ctx.gl_ctx.make_current()
            return ctx.raw_render(*args, **kw)

        MjRenderContext.render = activate
        MjRenderContext.raw_read = MjRenderContext.read_pixels

        def pixels(ctx, width, height, depth=False, segmentation=False):
            if not segmentation:
                return ctx.raw_read(width, height, depth, False)
            assert not depth
            rgb = ctx.raw_read(width, height, False, False).astype(np.int32)
            ids = rgb @ np.array([1, 256, 65536], np.int32)
            ids[ids > ctx.scn.ngeom] = 0
            lookup = np.full((ctx.scn.ngeom + 1, 2), -1, dtype=np.int32)
            for g in ctx.scn.geoms[: ctx.scn.ngeom]:
                if g.segid >= 0:
                    lookup[g.segid + 1] = (g.objtype, g.objid)
            return lookup[ids]

        MjRenderContext.read_pixels = pixels


def make(bddl, steps, size, **kwargs):
    from libero.libero.envs import OffScreenRenderEnv

    prepare_renderer()
    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_names=list(protocol.CAMERAS.values()),
        camera_heights=size,
        camera_widths=size,
        use_camera_obs=False,
        horizon=steps + 11,
        render_gpu_device_id=int(os.environ["MUJOCO_EGL_DEVICE_ID"]),
        hard_reset=False,
    )
    path = layout.capture_path.get()
    if path is not None:
        layout.bind(env, path)
    return env


def controller(self, s, log=None):
    r = s.rs.robots[0]
    osc = r.controller
    if s.backend != "robocasa":
        assert osc.name == "OSC_POSE" and osc.use_delta
        osc.input_type = "delta"
        osc.origin_ori = np.eye(3)
    arm.Arm.__init__(self, s, osc, r.gripper, log=log)


class SceneSim(sim.LiberoSim):
    """Keep the native fixed-arm tool API and use the selected scene's own reset and success."""

    def __init__(self, task, **kw):
        case = active_case.get() or {}
        self.backend = case.get("backend", "libero")
        if self.backend in ("libero", "liberopro"):
            super().__init__(task, **kw)
            if self.backend == "liberopro" and "recovery_steps" in case:
                self.horizon = case["recovery_steps"]
                self.rs.horizon = self.horizon + 11
            return
        self.task = task
        self.profile = self.backend
        self.embodiment = "panda"
        self.size = int(kw.get("size", 512))
        self.calibration = self.calibrated_cameras = None
        self.steps = 0
        self.success = self.drawn = False
        self.timings = {"physics_s": 0.0, "observation_s": 0.0}
        self.facts = {}
        if self.backend == "robocasa":
            from .casa import Casa

            self.env = Casa(case, self.size)
            self.render_cams = self.env.cameras
            self.horizon = self.env.scene.horizon
            self.target_body = None
            return
        self.scene, self.env = online.create(case)
        self.horizon = case.get("recovery_steps", 400)

    def _ids(self):
        if self.backend == "robocasa":
            self.env.bind(self)
        else:
            super()._ids()

    def picture(self, cam, **kw):
        if self.backend == "robocasa":
            return self.env.scene.picture("left" if cam == "agentview" else cam, **kw)
        return super().picture(cam, **kw)

    def reset(self, seed):
        if self.backend in ("libero", "liberopro"):
            return super().reset(seed)
        from . import sources

        np.random.seed(seed)
        if self.backend == "robocasa":
            facts = self.env.reset(seed)
            self.scene = {"goal": facts["instruction"]}
        else:
            sources.reset(self.env, self.scene)
        self.model = self.rs.sim.model._model
        self.data = self.rs.sim.data._data
        self.steps = 0
        self.success = self.drawn = False
        self.to_start = np.linalg.inv(
            self.body_world("robot0_link0" if self.backend == "robocasa" else sim.BASE_BODY)
        )
        self._ids()
        arm.check_tool_axes(self.model, self.data, self.site_id, arm.PANDA_SITE_TO_TOOL)
        self.facts = dict(
            task=self.task,
            seed=seed,
            instruction=self.scene["goal"],
            horizon=self.horizon,
            step_s=protocol.STEP_S,
            environment=self.backend,
            embodiment="panda",
            robot="Panda",
            eef=self.eef_info(),
            camera_calibration=None,
        )
        return self.facts


sim.LiberoSim = SceneSim
sim.task_of = task_of
sim.make = make
sim.GRIP_SITE = "gripper0_grip_site"
sim.FINGER_JOINTS = ("gripper0_finger_joint1", "gripper0_finger_joint2")
check_orig = arm.check_tool_axes


def axes(m, d, site, rot):
    if m.site(site).name == "gripper0_right_grip_site":
        return check_orig(m, d, site, rot)
    check_orig(
        m,
        d,
        site,
        rot,
        pads=("gripper0_finger1_pad_collision", "gripper0_finger2_pad_collision"),
        hand="gripper0_right_gripper",
    )


arm.check_tool_axes = axes
control.Robot.__init__ = controller
step_original = sim.LiberoSim.step


def keep(self, action):
    if self.over:
        return False
    self.actions.append(np.asarray(action).tolist())
    alive = step_original(self, action)
    events = getattr(self, "program_goals", None)
    if events is None:
        return alive
    # An intermediate pose may satisfy On/In with the object still held.
    # Continue this Python call only. The official task horizon remains active.
    events.append(bool(self.success))
    self.success = False
    return not self.over


sim.LiberoSim.step = keep


def finish_program(s, code):
    q = s.server.sim
    start = q.steps
    q.program_goals = []
    try:
        return s.kernel_run(code)
    finally:
        flags = q.program_goals
        q.program_goals = None
        # Some PRO goals become true on entering a basket with the gripper closed.
        # Let the teacher finish its own release in a subsequent call. Never append commands.
        waiting_for_release = False
        if any(flags) and getattr(q, "backend", "libero") != "libero":
            grip = np.asarray(q.actions)[:, 6]
            changed = np.flatnonzero(grip)
            waiting_for_release = bool(len(changed) and grip[changed[-1]] > 0)
        if any(flags) and not waiting_for_release:
            s.placement_finish = dict(
                first=start + flags.index(True) + 1,
                end=q.steps,
                success=flags[-1],
                at_limit=q.steps >= q.horizon,
            )
            q.success = flags[-1]
            s.status = dict(q.status())
            s.finished = True


class LocalCalls:
    def call(self, op, **kw):
        before = self.sim.steps if op != "open" and getattr(self, "sim", None) is not None else 0
        try:
            reply = self.handle(op, kw)
        except armserver.Refused as e:
            raise SimRefused(str(e)) from None
        if op == "open":
            q = self.sim
            if q.backend == "mimicgen":
                # Table height in the fixed arm frame changes with the robot mount.
                table = (q.to_start @ np.r_[q.rs.table_offset, 1.0])[2]
                self.floor_z = table + control.FLOOR_Z
            self.sim.actions = []
            self.motions = []
        elif self.sim is not None and self.sim.steps > before:
            result = reply.get("result", {})
            fields = ("reached", "blocked", "jammed", "stalled", "err_m", "steps", "over", "width")
            self.motions.append(
                dict(
                    op=op,
                    begin=before,
                    end=self.sim.steps,
                    result={
                        k: result[k] for k in fields if isinstance(result, dict) and k in result
                    },
                )
            )
        reply["status"] = self.status()
        return reply

    def close(self):
        if self.sim is not None:
            self.sim.close()


class Local(LocalCalls, Server):
    pass


class Session(LiberoSession):
    def start_server(self, log_path):
        self.server = Local()


class Rec:
    def __init__(self, d):
        self.dir = d
        self.states = []
        self.events = []

    def event(self, e):
        self.events.append(e)

    def state(self, x):
        self.states.append(x)


def new(task, seed, path, sam=None, *, finish_placement=True):
    backend = (active_case.get() or {}).get("backend", "libero")
    if backend == "robocasa":
        from .casa_teacher import KitchenSession

        s = KitchenSession(active_case.get())
        prompt = s.prompt()
    else:
        prompt = system_prompt("libero")
        # Upstream parses a LIBERO identifier during construction, before open_args().
        external = backend == "mimicgen"
        s = Session(
            dict(task_name="libero_external_t0" if external else task, eval_seed=seed),
            python=sys.executable,
            profile="libero",
        )
        if external:
            s.task, s.suite = task, backend
    settings = SimpleNamespace(skills=False, sam3_url=sam)
    rec = Rec(path)
    s.pics = []
    s.open(settings, rec, lambda kind, img, caption: s.pics.append((img, caption)))
    if sam:
        assert s.perception, s.errors
    card, _ = s.card(settings)
    s.convo = Conversation(prompt, images_max=20, images_low=14)
    s.convo.user(
        card.replace("LIBERO-PRO", backend.upper()),
        [s.convo.picture(im, c + " at the start", pinned=True) for c, im in s.start_pictures()],
    )
    s.kernel = Kernel(path / "work", s.dispatch, proxy=s.proxy, cpu_s=20, idle_s=20, total_s=50)
    s.kernel.start()
    s.placement_finish = None
    if finish_placement and online.placement_body(s.server.sim) is not None:
        s.kernel_run = s.kernel.run
        s.kernel.run = lambda code: finish_program(s, code)
    print(task, seed, s.kernel.sandbox_note, s.status["step"], s.instruction, flush=True)
    return s
