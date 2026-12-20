"""MuJoCo checkpoints and a source trajectory in physical coordinates."""

from copy import deepcopy
import numpy as np
import h5py
from scipy.spatial.transform import Rotation

from .. import codec, sources
from ..camera import fingerprint

book = codec.levels(9)
ax = np.arange(6)
gears = np.arange(-4, 5)[None, :]


class RecodeFailure(ValueError):
    """A known physics rejection, as opposed to a broken simulator or audit."""


def values(cmd):
    return book[ax, cmd[:6] + 4]


def signal_regularizer(a, b, t, c, ref, s):
    # b=previous and a=second previous gear on this axis. No fictitious samples at the edges.
    v = 0.65 * (c != 0) + 0.50 * (c != ref) + 0.12 * (c - ref) ** 2
    if t >= 1:
        v = v + 1.1 * (c != b) + 2.4 * (b * c < 0)
    if t >= 2:
        v = v + 2.1 * ((c == a) & (c != b)) + 2.0 * ((a == 0) & (b != 0) & (c == 0))
    return s * v


class Branch:
    def __init__(self, q):
        self.q = q
        self.mj = q.mj
        self.spec = q.mj.mjtState.mjSTATE_INTEGRATION
        self.size = q.mj.mj_stateSize(q.m, self.spec)
        self.rounds = int(q.rs.control_timestep / q.rs.model_timestep)
        assert self.rounds == 25
        self.pro2 = q.backend == "pro2"
        self.casa = q.backend == "robocasa"

    def save(self):
        q = self.q
        a = np.empty(self.size)
        self.mj.mj_getState(q.m, q.d, a, self.spec)
        extra = None
        if self.pro2:
            # The Pro2 runtime owns delayed actions, dynamic poses, RNG and step counters.
            r = q.rs
            extra = (
                deepcopy(r.perturbation_runtime),
                r._perturbation_step,
                r.timestep,
                r.cur_time,
                r.done,
                q.d.site_xpos.copy(),
                q.m.body_pos.copy(),
                q.m.body_quat.copy(),
            )
        if self.casa:
            parts = q.rs.native.robots[0].composite_controller.part_controllers
            controllers = {k: v.__dict__.copy() for k, v in parts.items() if v is not q.ctrl}
            r = q.rs.native
            extra = (controllers, r.timestep, r.cur_time, r.done)
        return a, q.robot.gripper.current_action.copy(), q.ctrl.__dict__.copy(), extra

    def load(self, st):
        q = self.q
        self.mj.mj_setState(q.m, q.d, st[0], self.spec)
        q.robot.gripper.current_action = st[1].copy()
        q.ctrl.__dict__.update(st[2])
        if self.casa:
            parts = q.rs.native.robots[0].composite_controller.part_controllers
            r = q.rs.native
            controllers, r.timestep, r.cur_time, r.done = st[3]
            for k, params in controllers.items():
                parts[k].__dict__.update(params)
        if self.pro2:
            r = q.rs
            runtime, r._perturbation_step, r.timestep, r.cur_time, r.done, site, pos, quat = st[3]
            r.perturbation_runtime = deepcopy(runtime)
            q.d.site_xpos[:] = site
            q.m.body_pos[:] = pos
            q.m.body_quat[:] = quat

    def step(self, u):
        # Same OSC set_goal/update/hold and internal integration as robosuite.
        # No observation rendering, rewards, or early termination inside the search.
        if self.pro2 or self.casa:
            self.q.env.step(u)
            return
        sim = self.q.sim
        pre = self.q.rs._pre_action
        for k in range(self.rounds):
            sim.forward()
            pre(u, policy_step=(k == 0))
            sim.step()

    def run(self, cmd, idx):
        q = self.q
        u = np.r_[values(cmd), cmd[6]]
        ps = []
        rs = []
        fs = []
        states = []
        obj = []
        for _ in range(4):
            self.step(u)
            p, r, f = q.pose()
            ps.append(p)
            rs.append(r)
            fs.append(f)
            states.append(np.concatenate((q.d.qpos, q.d.qvel)))
            if q.objects is not None:
                obj.append(q.d.xpos[q.ids].copy())
        ep = (np.asarray(ps) - q.p[idx]) * 1000
        er = Rotation.from_matrix(np.asarray(rs) @ q.r[idx].transpose(0, 2, 1)).as_rotvec() * 100.0
        ef = (np.asarray(fs) - q.gap[idx]) * 1000.0
        err = np.column_stack([ep, er])
        state = np.array(states)
        other = 0.14 * np.minimum(ef**2, 20**2)
        if q.objects is not None:
            # Position of dynamic bodies in mm; cap distant, lost objects' influence.
            sq = ((np.asarray(obj) - q.objects[idx]) ** 2).sum(axis=2) * 1e6
            other = other + 0.55 * np.sum(np.minimum(sq, 35.0**2), axis=1)
            if q.hinges is not None and q.hinges.shape[1]:
                scales = np.where(
                    q.m.jnt_type[np.searchsorted(q.m.jnt_qposadr, q.extra)] == 3, 70.0, 1000.0
                )
                dr = (state[:, q.extra] - q.hinges[idx]) * scales
                other += 0.25 * np.sum(np.minimum(dr**2, 25**2), axis=1)
        return err, other, self.save(), state


class Episode:
    """Bind one simulator. Reset the original controller before each independent replay."""

    def __init__(self, env, case, init, raw, encoded, *, demo=None, cuts=()):
        import mujoco

        self.mj = mujoco
        self.q = env
        self.rua = demo is None
        self.backend = case.get("backend", "libero")
        self.rs = env.rs if self.rua else env.env
        self.env = env.env if self.rua else env
        self.x = demo
        self.seed = case["seed"]
        self.a = raw
        self.init = init
        self.cuts = np.asarray(cuts, dtype=int)
        self.gain = np.array(case.get("gain", [1] * 6), float)
        self.pad = encoded["pad"]
        self.tokens = np.asarray(encoded["tokens"], int)
        self.horizon = env.horizon if self.rua else self.rs.horizon
        self.bind()

    def bind(self):
        self.sim = self.rs.sim
        self.robot = self.rs.robots[0]
        self.m = self.sim.model._model
        self.d = self.sim.data._data
        self.ctrl = self.robot.controller
        self.site = self.robot.eef_site_id
        self.fingers = np.asarray(self.robot._ref_gripper_joint_pos_indexes)
        free = np.flatnonzero(self.m.jnt_type == 0)
        self.ids = self.m.jnt_bodyid[free].astype(int)
        self.extra = np.array(
            [
                k
                for k in range(max(self.fingers) + 1, self.m.nq)
                if not any(v <= k < v + 7 for v in self.m.jnt_qposadr[free])
            ],
            int,
        )

    def reset(self, *, native=False):
        if self.rua:
            self.q.program_goals = None
            self.rs.ignore_done = False
            self.robot.gripper.current_action = self.q.fresh_grip.copy()
            self.q.reset(self.seed)
            self.q.actions = []
            assert fingerprint(self.q) == self.init
        else:
            if sources.reset(self.env, self.x, reuse_model=True) != self.init:
                raise RecodeFailure("offline_reset_mismatch")
        self.bind()
        if not native:
            codec.set_gain(self.gain, self)

    def pose(self):
        return (
            self.d.site_xpos[self.site].copy(),
            self.d.site_xmat[self.site].reshape(3, 3).copy(),
            float(self.d.qpos[self.fingers[0]] - self.d.qpos[self.fingers[1]]),
        )


class Reference:
    """Collect native poses and contacts during an existing replay when available."""

    def __init__(self, q):
        self.q = q
        m = q.m
        robot = m.body_rootid[m.site_bodyid[q.site]]
        # Each independently moving link is an object frame. Merge welded children.
        ids = np.arange(m.nbody)
        for k in range(1, m.nbody):
            if m.body_rootid[k] == robot:
                ids[k] = -1
            elif m.body_parentid[k] and not m.body_jntnum[k]:
                ids[k] = ids[m.body_parentid[k]]
        geom = ids[m.geom_bodyid]
        coll = np.flatnonzero((geom > 0) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
        joint = np.flatnonzero((ids > 0) & (m.body_jntnum > 0))
        self.geom, self.coll, self.joint = geom, coll, joint
        self.samples = []

    def save(self, d):
        q = self.q
        m, geom, coll = q.m, self.geom, self.coll
        c = np.zeros((m.nbody + 1, m.nbody + 1), bool)
        if d.ncon:
            pairs = geom[np.column_stack((d.contact.geom1, d.contact.geom2))]
            u, v = pairs.T
            c[u, v] = True
            c[v, u] = True
        self.samples.append(
            (
                d.site_xpos[q.site].copy(),
                d.site_xmat[q.site].reshape(3, 3).copy(),
                d.qpos[q.fingers[0]] - d.qpos[q.fingers[1]],
                d.xpos.copy(),
                d.xmat.reshape(-1, 3, 3).copy(),
                d.geom_xpos[coll].copy(),
                c,
                d.qpos[q.extra].copy(),
            )
        )

    def finish(self):
        q = self.q
        geom, coll, joint, samples = self.geom, self.coll, self.joint, self.samples
        n = len(q.a) + int(q.rua or q.x["backend"] == "pro2")
        assert len(samples) == n
        fields = "p r gap pos rot cloud contact joints".split()
        result = dict(zip(fields, map(np.asarray, zip(*samples))))
        result.update(
            group=geom[coll],
            dynamic=joint,
            rigid=q.ids.copy(),
            cuts=q.cuts,
            tokens=q.tokens,
            pad=q.pad,
            a=q.a,
            native_horizon=q.horizon,
        )
        return result


def ref_data(q):
    live = q.rua or q.x["backend"] == "pro2"
    if live:
        q.reset(native=True)
    ref = Reference(q)
    if live:
        # Reconstruct under the native controller, including Pro2 perturbation callbacks.
        ref.save(q.d)
        for u in q.a:
            q.env.step(u)
            ref.save(q.d)
    else:
        states = q.x.get("states")
        if states is None:
            with h5py.File(q.x["path"], "r") as f:
                states = f[f"data/demo_{q.seed}/states"][:]
        d = q.mj.MjData(q.m)
        for s in states:
            d.qpos[:] = s[1 : 1 + q.m.nq]
            q.mj.mj_forward(q.m, d)
            ref.save(d)
    return ref.finish()
