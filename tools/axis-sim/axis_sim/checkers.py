"""AXIS success checkers, reimplemented from their self-describing configs.

The evaluator's implementation is private. Semantics here are pinned by the
checker *outputs* recorded in the baseline checkpoint's `axis_vla_metadata.json`
(local_position / lower / upper / dz / xy_distance / value per replay), and
`tools/axis-sim/replay_validate.py` checks them against those records.

Configs mix snake_case and camelCase keys (`obj_name` / `objName`), so every
lookup goes through `_get`.
"""

from __future__ import annotations

import re

import mujoco
import numpy as np


def _snake(k: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", k).lower()


def _get(cfg: dict, key: str, default=None):
    for k, v in cfg.items():
        if _snake(k) == key:
            return v
    return default


def _body_id(model, name: str) -> int:
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if i < 0:
        raise KeyError(f"body {name!r} not in model")
    return i


def _frame(model, data, name: str, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """World position + rotation matrix of a body ('object') or site."""
    if kind == "site":
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        if i < 0:
            raise KeyError(f"site {name!r} not in model")
        return data.site_xpos[i].copy(), data.site_xmat[i].reshape(3, 3).copy()
    i = _body_id(model, name)
    return data.xpos[i].copy(), data.xmat[i].reshape(3, 3).copy()


def _joint_qpos(model, data, name: str) -> float:
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if i < 0:
        raise KeyError(f"joint {name!r} not in model")
    return float(data.qpos[model.jnt_qposadr[i]])


def _quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
    return m.reshape(3, 3)


class Checker:
    def __init__(self, cfg: dict, model, initial: dict):
        self.cfg, self.model, self.initial = cfg, model, initial

    def __call__(self, data) -> dict:
        raise NotImplementedError


class CompositeChecker(Checker):
    def __init__(self, cfg, model, initial):
        super().__init__(cfg, model, initial)
        self.subs = [build(c, model, initial) for c in cfg.get("checkers", [])]
        self.op = cfg.get("operator", "AND").upper()

    def __call__(self, data):
        res = [s(data) for s in self.subs]
        passed = all(r["passed"] for r in res) if self.op == "AND" else any(r["passed"] for r in res)
        return {"checker_type": "CompositeChecker", "operator": self.op, "passed": passed, "sub_results": res}


class JointThresholdChecker(Checker):
    def __call__(self, data):
        name = _get(self.cfg, "joint_name")
        value = _joint_qpos(self.model, data, name)
        thr, mode = float(_get(self.cfg, "threshold")), _get(self.cfg, "mode", "gt")
        passed = value < thr if mode == "lt" else value > thr
        return {"checker_type": "JointThresholdChecker", "joint_name": name, "mode": mode,
                "passed": bool(passed), "threshold": thr, "value": value}


class SamplePositionDeltaChecker(Checker):
    def __call__(self, data):
        body = _get(self.cfg, "sample_body_name")
        p = data.xpos[_body_id(self.model, body)]
        delta = p - np.asarray(_get(self.cfg, "initial_position"), dtype=np.float64)
        passed = True
        for axis, key in enumerate(("min_delta_x", "min_delta_y", "min_delta_z")):
            lim = _get(self.cfg, key)
            if lim is not None and delta[axis] < float(lim):
                passed = False
        return {"checker_type": "SamplePositionDeltaChecker", "passed": passed, "position": delta.tolist()}


class FrameBBoxChecker(Checker):
    def __call__(self, data):
        obj = data.xpos[_body_id(self.model, _get(self.cfg, "obj_name"))]
        fp, fr = _frame(self.model, data, _get(self.cfg, "frame_name"), _get(self.cfg, "frame_type", "object"))
        local = fr.T @ (obj - fp)
        lo, hi = np.asarray(_get(self.cfg, "lower")), np.asarray(_get(self.cfg, "upper"))
        passed = bool(np.all(local >= lo) and np.all(local <= hi))
        return {"checker_type": "FrameBBoxChecker", "local_position": local.tolist(),
                "lower": lo.tolist(), "passed": passed, "upper": hi.tolist()}


class DrawerBBoxChecker(Checker):
    """Box fixed to a sliding drawer: cabinet frame + base_offset, shifted by the
    drawer joint's displacement along `displacement_axis`, rotated by relative_quat."""

    def __init__(self, cfg, model, initial):
        super().__init__(cfg, model, initial)
        cab = _get(cfg, "cabinet_name")
        jname = _get(cfg, "joint_name")
        if jname is None:
            # jointIndex counts the cabinet's joints by *name* order (bottom_level, middle_level,
            # top_level): task 49 "bottom drawer" uses 0 and task 55 "top drawer" uses 2.
            bid = _body_id(model, cab)
            joints = sorted(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)
                            if _is_descendant(model, model.jnt_bodyid[j], bid) and j != model.body_jntadr[bid])
            jname = joints[int(_get(cfg, "joint_index", 0))]
        elif not jname.startswith(cab):
            jname = cab + jname
        self.joint = jname

    def __call__(self, data):
        cab_p, cab_r = _frame(self.model, data, _get(self.cfg, "cabinet_name"), "object")
        disp = np.zeros(3)
        disp[int(_get(self.cfg, "displacement_axis", 1))] = _joint_qpos(self.model, data, self.joint)
        center = cab_p + cab_r @ (np.asarray(_get(self.cfg, "base_offset"), dtype=np.float64) + disp)
        box_r = cab_r @ _quat_mat(_get(self.cfg, "relative_quat", [1, 0, 0, 0]))
        obj = data.xpos[_body_id(self.model, _get(self.cfg, "obj_name"))]
        local = box_r.T @ (obj - center)
        half = np.asarray(_get(self.cfg, "half_size"), dtype=np.float64)
        passed = bool(np.all(np.abs(local) <= half))
        return {"checker_type": "DrawerBBoxChecker", "local_position": local.tolist(),
                "lower": (-half).tolist(), "passed": passed, "upper": half.tolist()}


class RelativeCylinderChecker(Checker):
    def __call__(self, data):
        obj = data.xpos[_body_id(self.model, _get(self.cfg, "obj_name"))]
        rp, _ = _frame(self.model, data, _get(self.cfg, "ref_name"), _get(self.cfg, "ref_type", "object"))
        xy = float(np.linalg.norm(obj[:2] - rp[:2]))
        dz = float(obj[2] - rp[2])
        r, hmin, hmax = (float(_get(self.cfg, k)) for k in ("xy_radius", "height_min", "height_max"))
        passed = xy <= r and hmin <= dz <= hmax
        return {"checker_type": "RelativeCylinderChecker", "dz": dz, "height_max": hmax, "height_min": hmin,
                "passed": bool(passed), "xy_distance": xy, "xy_radius": r}


def _is_descendant(model, body: int, ancestor: int) -> bool:
    while body > 0:
        if body == ancestor:
            return True
        body = model.body_parentid[body]
    return ancestor == 0


REGISTRY = {c.__name__: c for c in (CompositeChecker, JointThresholdChecker, SamplePositionDeltaChecker,
                                     FrameBBoxChecker, DrawerBBoxChecker, RelativeCylinderChecker)}


def build(cfg: dict, model, initial: dict | None = None) -> Checker:
    if "checker" in cfg:
        cfg = cfg["checker"]
    try:
        return REGISTRY[cfg["type"]](cfg, model, initial or {})
    except KeyError as e:
        raise NotImplementedError(f"checker type {cfg.get('type')!r}") from e
