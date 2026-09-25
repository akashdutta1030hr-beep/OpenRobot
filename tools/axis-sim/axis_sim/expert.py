"""Scripted experts for AXIS drawer tasks, using privileged sim state.

Self-play cannot teach the long drawer tasks (34/37/55): the policy succeeds too
rarely to learn from its own wins. These experts read exact object/drawer poses
from the MjData, plan tool-centre-point (TCP) waypoints, solve joint targets with
damped-least-squares IK, and emit 9D absolute joint targets at the evaluator's
5 Hz — the same action space the policy outputs — so their rollouts can be
recorded as demonstrations (and later queried from policy-visited states, DAgger).
"""

from __future__ import annotations

import mujoco
import numpy as np

ARM = [f"franka/panda_joint{i}" for i in range(1, 8)]
TCP_OFFSET = np.array([0.0, 0.0, 0.1034])  # hand frame → point between the fingertips
OPEN, CLOSED = 0.04, 0.0


class IK:
    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "franka/panda_hand")
        self.jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ARM]
        self.qadr = [model.jnt_qposadr[j] for j in self.jid]
        self.dadr = [model.jnt_dofadr[j] for j in self.jid]
        self.lo = model.jnt_range[self.jid, 0]
        self.hi = model.jnt_range[self.jid, 1]

    def tcp(self, data) -> tuple[np.ndarray, np.ndarray]:
        R = data.xmat[self.hand].reshape(3, 3)
        return data.xpos[self.hand] + R @ TCP_OFFSET, R

    def solve(self, qpos_full: np.ndarray, target: np.ndarray, yaw, iters: int = 150) -> np.ndarray:
        """Joint angles putting the TCP at `target`. `yaw` (float): gripper pointing down, fingers opening
        along that horizontal angle; or a 3x3 rotation matrix (columns = hand x, y, z in world)."""
        m, d = self.m, self.d
        d.qpos[:] = qpos_full
        Rd = np.asarray(yaw, dtype=float) if np.ndim(yaw) == 2 else down(yaw)
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p, R = self.tcp(d)
            ep = target - p
            Re = Rd @ R.T
            er = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1]) + np.cross(R[:, 2], Rd[:, 2]))
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                break
            mujoco.mj_jac(m, d, jacp, jacr, p, self.hand)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            e = np.concatenate([ep, 0.5 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.array([d.qpos[a] for a in self.qadr]) + np.clip(dq, -0.2, 0.2)
            q = np.clip(q, self.lo, self.hi)
            for a, v in zip(self.qadr, q):
                d.qpos[a] = v
        del Re
        return np.array([d.qpos[a] for a in self.qadr])


def down(yaw: float) -> np.ndarray:
    """Gripper pointing straight down, fingers opening along horizontal angle `yaw`."""
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([np.cross(y, z), y, z], axis=1)


def facing(direction, finger_axis) -> np.ndarray:
    """Gripper pointing along `direction`, fingers opening along `finger_axis` (both world vectors)."""
    z = np.asarray(direction, float) / np.linalg.norm(direction)
    y = np.asarray(finger_axis, float)
    y = y - z * (y @ z)
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def interpolate(q_from: np.ndarray, q_to: np.ndarray, grip: float, max_step: float = 0.12, min_steps: int = 1) -> list:
    """Joint-space segment at ≤ max_step rad per 0.2 s control step; returns 9D targets [f1,f2,j1..j7]."""
    n = max(min_steps, int(np.ceil(np.max(np.abs(q_to - q_from)) / max_step)))
    return [np.concatenate([[grip, grip], q_from + (q_to - q_from) * (k / n)]) for k in range(1, n + 1)]


def body_pos(model, data, name: str) -> np.ndarray:
    return data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)].copy()


def geom_pos(model, data, gid: int) -> np.ndarray:
    return data.geom_xpos[gid].copy()


def handle_geom(model, drawer_body: str) -> int:
    """The drawer's handle bar: the collidable box on the drawer body with the largest single extent
    among the small ones (standoffs are tiny cubes, panels are big)."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, drawer_body)
    best, score = -1, -1.0
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != bid or model.geom_contype[g] == 0 or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        s = np.sort(model.geom_size[g])
        if s[1] <= 0.012 and s[2] > score:  # thin in two axes, long in one → a bar
            best, score = g, s[2]
    return best


class Planner:
    """Joint-space waypoint planner that tracks the arm configuration across phases."""

    def __init__(self, env):
        self.env, self.m, self.d = env, env.model, env.data
        self.ik = IK(self.m)
        self.q = np.array([self.d.qpos[a] for a in self.ik.qadr])
        self.out: list = []

    def goto(self, p, yaw, grip, max_step=0.12, min_steps=1):
        full = self.d.qpos.copy()
        for a, v in zip(self.ik.qadr, self.q):
            full[a] = v
        q_new = self.ik.solve(full, p, yaw)
        self.out.extend(interpolate(self.q, q_new, grip, max_step, min_steps))
        self.q = q_new

    def hold(self, grip, n):
        self.out.extend([np.concatenate([[grip, grip], self.q])] * n)

    def take(self) -> list:
        out, self.out = self.out, []
        return out


def drawer_pull_dir(model, data, cabinet: str, level: str) -> np.ndarray:
    """World direction the drawer slides out: slide joints range ~[-0.16, 0.01], so opening = -axis."""
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{cabinet}/{level}_level")
    R = data.xmat[model.jnt_bodyid[j]].reshape(3, 3)
    v = -(R @ model.jnt_axis[j])
    v[2] = 0.0
    return v / np.linalg.norm(v)


def open_drawer_phase(pl, m, d, cabinet: str, level: str, pull: float, J) -> None:
    """Queue the drawer-opening waypoints on planner `pl`. Two techniques, both from the human demos:
      top hook   (drawer slides toward the robot; tasks 34/52/55): gripper down, fingers along the pull axis,
                 fingertip centre 1.2 cm above the bar, close, pull slowly;
      front hook (drawer slides away from the robot, cabinet beside it; tasks 31/37): reach round to the
                 drawer front, gripper pointing back into the face tilted ~17° down, fingers along the bar,
                 fingertip centre ~2 cm above it, close, pull away."""
    u = drawer_pull_dir(m, d, cabinet, level)
    handle = geom_pos(m, d, handle_geom(m, f"{cabinet}/cabinet_{level}"))
    bar = np.array([-u[1], u[0], 0.0])
    PRE = 0.012
    if u[:2] @ handle[:2] > 0:  # pulling away from the robot base
        tilt = np.radians(17)
        R_f = facing(-u * np.cos(tilt) + np.array([0, 0, -np.sin(tilt)]), bar)
        hook = handle + np.array([0.0, 0.0, 0.02]) - 0.02 * bar + J()
        pl.goto(hook + 0.12 * u + [0, 0, 0.12], R_f, 0.03)
        pl.goto(hook + 0.06 * u + [0, 0, 0.02], R_f, 0.03, max_step=0.06)
        pl.goto(hook, R_f, 0.03, max_step=0.04)
        pl.hold(0.03, 2)
        pl.hold(CLOSED, 3)
        # near the edge of the workspace the hand twists and slips during the pull (task 31: the drawer
        # stalls ~8 cm): overshoot the stroke and go slower so the checker's 10 cm is cleared anyway.
        pl.goto(hook + (pull + 0.04) * u, R_f, CLOSED, max_step=0.03, min_steps=22)
        pl.hold(OPEN, 2)
        pl.goto(hook + (pull + 0.08) * u + [0, 0, 0.10], R_f, OPEN)
        return
    yaw_h = float(np.arctan2(u[1], u[0]))
    hook = handle + 0.006 * u + 0.01 * bar + np.array([0.0, 0.0, 0.012]) + J()
    pl.goto(hook + [0, 0, 0.10], yaw_h, PRE)
    pl.goto(hook, yaw_h, PRE, max_step=0.04)
    pl.hold(PRE, 2)
    pl.hold(CLOSED, 3)
    pl.goto(hook + pull * u, yaw_h, CLOSED, max_step=0.04, min_steps=16)
    pl.hold(OPEN, 2)
    pl.goto(hook + (pull + 0.06) * u + [0, 0, 0.12], yaw_h, OPEN)


def run_drawer_place(env, obj: str, cabinet: str, level: str, pull: float = 0.15, step_cb=None,
                     place_front: float | None = None, release_dz: float | None = None,
                     record=None, noise_std: float = 0.0, jitter: float = 0.0, rng=None):
    """Open `cabinet`'s `level` drawer by its handle, then put `obj` inside. Each phase is planned from
    the live sim state (closed loop between phases). Executes on `env`; returns the executed targets.

    Techniques copied from the evaluator's recorded human demos:
      drawer — gripper down, fingers along the pull axis, fingertip centre 1.2 cm above the handle bar,
               close (hooks the bar), pull slowly (slide damping 50 N·s/m vs a ~8 N finger squeeze);
      bowl   — top-down pinch of the rim, TCP ~2.7 cm off-centre along the finger axis, ~1.8 cm up;
      tall objects (ketchup) — centre grasp; released near the drawer's front wall, where they lean and
               sit low enough for the checker box (dead centre an upright ketchup misses it by <1 mm).
    """
    m, d = env.model, env.data
    executed: list = []
    is_bowl = "bowl" in obj
    if place_front is None:
        place_front = 0.0 if is_bowl else 0.03
    if release_dz is None:
        release_dz = 0.06 if is_bowl else 0.08

    rng = rng or np.random.default_rng()
    J = (lambda: rng.uniform(-jitter, jitter, 3) * np.array([1, 1, 0.5])) if jitter else (lambda: np.zeros(3))

    def run(targets):
        for t in targets:
            if record is not None:
                record(t)  # observation before the step + the clean expert label
            executed_t = t.copy()
            if noise_std:
                executed_t[2:] += rng.normal(0.0, noise_std, 7)  # DART: perturb execution, keep the label clean
            env.step(executed_t)
            executed.append(t)
            if step_cb:
                step_cb(t)

    pl = Planner(env)
    jq_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{cabinet}/{level}_level")]
    # state-aware (DAgger handover): skip phases the state already satisfies
    # 1. open the drawer — unless it already is (checker-relevant opening ≈ 10 cm)
    u = drawer_pull_dir(m, d, cabinet, level)
    if abs(d.qpos[jq_adr]) < 0.10:
        open_drawer_phase(pl, m, d, cabinet, level, pull, J)
    run(pl.take())

    # 2. pick the object where it actually is now — unless it is already held (lifted, between the fingers)
    o = body_pos(m, d, f"{obj}/")
    held = o[2] > 0.06 and np.linalg.norm(o - pl.ik.tcp(d)[0]) < 0.07
    if is_bowl:
        toward_robot = -o[:2] / np.linalg.norm(o[:2])
        yaw_o = float(np.arctan2(toward_robot[1], toward_robot[0]))
        grasp = o + np.array([*(0.027 * toward_robot), 0.018]) + J()
    else:
        yaw_o = 0.0
        grasp = o + np.array([0.0, 0.0, 0.015]) + J()
    if held:
        pl.goto(pl.ik.tcp(d)[0] + [0, 0, 0.08], yaw_o, CLOSED, max_step=0.06)
    else:
        pl.goto(grasp + [0, 0, 0.12], yaw_o, OPEN)
        pl.goto(grasp, yaw_o, OPEN, max_step=0.05)
        pl.hold(OPEN, 2)
        pl.hold(CLOSED, 4)
        pl.goto(grasp + [0, 0, 0.20], yaw_o, CLOSED, max_step=0.06)
    run(pl.take())

    # 3. place into the drawer at its actual opening (the region site rides on the drawer body)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{cabinet}/{level}_region")
    region = d.site_xpos[site].copy() + place_front * u + J()
    # bowls are held off-centre (rim grasp): put the *bowl* on target. Tall objects are held centred;
    # their release point is tuned on the TCP (task 55), so no correction there.
    held_off = body_pos(m, d, f"{obj}/") - pl.ik.tcp(d)[0] if is_bowl else np.zeros(3)
    held_off[2] = 0.0
    tgt = region - held_off
    pl.goto(tgt + [0, 0, 0.14], yaw_o, CLOSED)
    pl.goto(tgt + [0, 0, release_dz], yaw_o, CLOSED, max_step=0.05)
    pl.hold(CLOSED, 1)
    pl.hold(OPEN, 3)
    pl.goto(tgt + [0, 0, 0.18], yaw_o, OPEN)
    run(pl.take())
    return executed


def run_drawer_open(env, cabinet: str, level: str, pull: float = 0.15, record=None, noise_std: float = 0.0,
                    jitter: float = 0.0, rng=None, step_cb=None):
    """Just the drawer-opening phase of run_drawer_place (tasks like 31 'Open Cabinet Bottom Drawer')."""
    m, d = env.model, env.data
    rng = rng or np.random.default_rng()
    J = (lambda: rng.uniform(-jitter, jitter, 3) * np.array([1, 1, 0.5])) if jitter else (lambda: np.zeros(3))
    executed: list = []
    pl = Planner(env)
    open_drawer_phase(pl, m, d, cabinet, level, pull, J)
    for t in pl.take():
        if record is not None:
            record(t)
        et = t.copy()
        if noise_std:
            et[2:] += rng.normal(0.0, noise_std, 7)
        env.step(et)
        executed.append(t)
        if step_cb:
            step_cb(t)
    return executed


def plan_drawer_place(env, obj: str, cabinet: str, level: str, pull: float = 0.15) -> list:
    """Open `cabinet`'s `level` drawer by its handle, then put `obj` inside. Open-loop plan from env's state."""
    m, d = env.model, env.data
    ik = IK(m)
    q0_full = d.qpos.copy()
    q_arm = np.array([d.qpos[a] for a in ik.qadr])
    handle = geom_pos(m, d, handle_geom(m, f"{cabinet}/cabinet_{level}"))
    targets: list = []

    def goto(p, yaw, grip, max_step=0.12, min_steps=1):
        nonlocal q_arm, q0_full
        full = q0_full.copy()
        for a, v in zip(ik.qadr, q_arm):
            full[a] = v
        q_new = ik.solve(full, p, yaw)
        targets.extend(interpolate(q_arm, q_new, grip, max_step, min_steps))
        q_arm = q_new

    def hold(grip, n):
        targets.extend([np.concatenate([[grip, grip], q_arm])] * n)

    # 1. open the drawer — the recorded human demos' technique (evaluator replays, task 55): gripper
    #    pointing down, fingers opening along the pull axis (yaw -90°), fingertip centre ~1.8 cm above
    #    the handle bar; close (the fingers settle behind/over the bar and hook it), then pull back
    #    slowly. A pinch does not work here: the finger PD only squeezes ~4-5 N and the slide has
    #    50 N·s/m of damping.
    #    Fingers only 1.2 cm open: fully open, the back finger lands on the cabinet's top plate
    #    (grid search over offsets/openings, task 55: this opens the drawer the full 15 cm).
    yaw_h = -np.pi / 2
    PRE = 0.012
    hook = handle + np.array([0.01, -0.006, 0.012])
    goto(hook + [0, 0, 0.10], yaw_h, PRE)
    goto(hook, yaw_h, PRE, max_step=0.04)
    hold(PRE, 2)
    hold(CLOSED, 3)
    goto(hook + [0, -pull, 0.0], yaw_h, CLOSED, max_step=0.04, min_steps=16)
    hold(OPEN, 2)
    goto(hook + [0, -pull, 0.12], yaw_h, OPEN)

    # 2. pick the object from above at its centre
    o = body_pos(m, d, f"{obj}/")
    yaw_o = 0.0
    grasp = o + np.array([0.0, 0.0, 0.015])
    goto(grasp + [0, 0, 0.12], yaw_o, OPEN)
    goto(grasp, yaw_o, OPEN, max_step=0.05)
    hold(OPEN, 2)
    hold(CLOSED, 4)
    goto(grasp + [0, 0, 0.20], yaw_o, CLOSED, max_step=0.06)

    # 3. carry over the opened drawer's interior and drop it in
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{cabinet}/{level}_region")
    region = d.site_xpos[site].copy() + np.array([0.0, -pull, 0.0])
    goto(region + [0, 0, 0.14], yaw_o, CLOSED)
    goto(region + [0, 0, 0.07], yaw_o, CLOSED, max_step=0.06)
    hold(OPEN, 3)
    goto(region + [0, 0, 0.20], yaw_o, OPEN)
    return targets
