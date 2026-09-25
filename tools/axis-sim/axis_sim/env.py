"""AXIS task environment matching the evaluator's published runtime contract.

From the evaluator manifest (axis-v13.0, protocol
axis_historical_expansion_osmesa_120steps_replan10_v1): MuJoCo 3.11.0, OSMesa,
camera `camera0` at 256x256, control period 0.2 s, 5 settle control steps,
absolute joint-position targets in observation_joint_order
[finger_joint1, finger_joint2, panda_joint1..7], up to 120 control steps.

camera0's pose is NOT public (only task 22 defines one, `camera0_custom`); the
evaluator injects it. `CAMERA0_DEFAULT` is task 22's pose and is the thing to
calibrate — pass `camera=` to override.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
# llvmpipe starts ~3 threads per core per process; with one sim process per core that
# thrashes (load 50+ on 20 cores). One render thread each keeps the CPU for physics.
os.environ.setdefault("LP_NUM_THREADS", "1")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from . import checkers  # noqa: E402

OBS_JOINTS = ["franka/panda_finger_joint1", "franka/panda_finger_joint2"] + [
    f"franka/panda_joint{i}" for i in range(1, 8)
]
FRANKA_READY_QPOS = dict(zip(
    [f"franka/panda_joint{i}" for i in range(1, 8)] + ["franka/panda_finger_joint1", "franka/panda_finger_joint2"],
    [0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398, 0.04, 0.04],
))
CONTROL_PERIOD_S = 0.2
SETTLE_STEPS = 5
MAX_STEPS = 120
DEFAULT_ROOT = Path("/data/axis/sim_assets")


@dataclass(frozen=True)
class Camera:
    pos: tuple[float, float, float] = (1.5, -1.5, 1.5)
    xyaxes: tuple[float, ...] = (0.70710678118654746, 0.70710678118654746, 0.0,
                                 -0.40824829046386296, 0.40824829046386296, 0.81649658092772592)
    fovy: float = 47.168554019879465

    def xml(self, name: str = "camera0") -> str:
        return (f'<camera name="{name}" mode="fixed" fovy="{self.fovy}" pos="{" ".join(map(str, self.pos))}" '
                f'xyaxes="{" ".join(map(str, self.xyaxes))}"/>')


CAMERA0_DEFAULT = Camera()


def load_task(task_id: int, root: Path = DEFAULT_ROOT) -> dict:
    tasks = {int(t["id"]): t for t in json.loads((root / "tasks_config.json").read_text())["tasks"]}
    return tasks[task_id]


class AxisEnv:
    def __init__(self, task_id: int, root: Path = DEFAULT_ROOT, camera: Camera | None = CAMERA0_DEFAULT,
                 size: int = 256, render: bool = True):
        self.task_id = task_id
        self.task = load_task(task_id, root)
        self.instruction = self.task["name"]
        src = root / "tasks" / f"{task_id}.xml"
        xml = src.read_text()
        if camera is not None:
            # Written next to the original so `../` asset paths still resolve.
            xml = xml.replace("<worldbody>", "<worldbody>" + camera.xml(), 1)
            src = root / "tasks" / f"{task_id}.camera0.xml"
            src.write_text(xml)
        self.model = mujoco.MjModel.from_xml_path(str(src))
        self.data = mujoco.MjData(self.model)
        self.substeps = int(round(CONTROL_PERIOD_S / self.model.opt.timestep))
        self.qadr = [self.model.jnt_qposadr[self._jid(j)] for j in OBS_JOINTS]
        self.act = [self._aid(j) for j in OBS_JOINTS]
        self.initial = json.loads(self.task["initial_state"]) if self.task.get("initial_state") else {}
        self.checker = checkers.build(json.loads(self.task["checker_config"]), self.model, self.initial)
        self.size = size
        self.renderer = mujoco.Renderer(self.model, size, size) if render and camera is not None else None
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "camera0") if camera else -1

    def _jid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if i < 0:
            raise KeyError(f"joint {name!r} missing in task {self.task_id}")
        return i

    def _aid(self, joint: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint)
        if i >= 0:
            return i
        jid = self._jid(joint)
        for a in range(self.model.nu):
            if self.model.actuator_trnid[a, 0] == jid:
                return a
        raise KeyError(f"no actuator drives {joint!r}")

    # ── initial state ─────────────────────────────────────

    def _apply_initial_state(self, rng: np.random.Generator | None, pos_jitter: float) -> None:
        m, d = self.model, self.data
        # AXIS web framework's FRANKA_READY_QPOS (AxisWebInfra utils/robot_config.js); a task's
        # own initial_state overrides it. Without it the arm starts straight up at qpos0.
        for j, v in FRANKA_READY_QPOS.items():
            d.qpos[m.jnt_qposadr[self._jid(j)]] = v
        for robot in self.initial.get("robots", {}).values():
            prefix = robot.get("mjcf", {}).get("body", "franka/")
            for j, v in robot.get("dof_pos", {}).items():
                d.qpos[m.jnt_qposadr[self._jid(prefix + j)]] = v
        for name, obj in self.initial.get("objects", {}).items():
            mj = obj.get("mjcf", {})
            body = mj.get("body", name + "/")
            prefix = mj.get("jointPrefix", name) + "/"
            for j, v in obj.get("dof_pos", {}).items():
                jn = j if j.startswith(prefix) else prefix + j
                d.qpos[m.jnt_qposadr[self._jid(jn)]] = v
            if "pos" in obj or "rot" in obj:
                self._place_body(body, obj.get("pos"), obj.get("rot"))
        if rng is not None and pos_jitter > 0:
            self._jitter_free_objects(rng, pos_jitter)

    def _place_body(self, body: str, pos, rot) -> None:
        m, d = self.model, self.data
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        jnt = m.body_jntadr[bid]
        if jnt >= 0 and m.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE:
            a = m.jnt_qposadr[jnt]
            if pos is not None:
                d.qpos[a:a + 3] = pos
            if rot is not None:
                d.qpos[a + 3:a + 7] = rot
        else:
            if pos is not None:
                m.body_pos[bid] = pos
            if rot is not None:
                m.body_quat[bid] = rot

    def _jitter_free_objects(self, rng, scale: float) -> None:
        """Our own robustness knob (the v13 evaluator has randomization off)."""
        m, d = self.model, self.data
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                a = m.jnt_qposadr[j]
                d.qpos[a:a + 2] += rng.uniform(-scale, scale, size=2)

    # ── episode API ───────────────────────────────────────

    def reset(self, rng: np.random.Generator | None = None, pos_jitter: float = 0.0) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        self._apply_initial_state(rng, pos_jitter)
        mujoco.mj_forward(self.model, self.data)
        hold = self.state()
        for _ in range(SETTLE_STEPS):
            self.step(hold)
        self.t = 0
        return self.obs()

    def state(self) -> np.ndarray:
        return np.array([self.data.qpos[a] for a in self.qadr], dtype=np.float64)

    def image(self) -> np.ndarray | None:
        if self.renderer is None:
            return None
        self.renderer.update_scene(self.data, camera=self.cam_id)
        return self.renderer.render().copy()

    def obs(self) -> dict:
        return {"image": self.image(), "state": self.state().astype(np.float32), "prompt": self.instruction}

    def step(self, target: np.ndarray) -> None:
        self.data.ctrl[self.act] = np.asarray(target, dtype=np.float64)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.t = getattr(self, "t", 0) + 1

    def success(self) -> dict:
        return self.checker(self.data)
