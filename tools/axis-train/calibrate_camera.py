#!/usr/bin/env python3
"""
Coordinate-descent refinement of the camera0 estimate.

Each round perturbs one parameter at a time around the current best (target x/y/z,
distance, azimuth, elevation, fovy), renders the candidates along the evaluator's
replays (camera_probe.py, sim venv) and scores them by baseline action-prediction
error (camera_score.py, openpi venv). Step sizes halve when a round finds nothing
better. Writes <out>/best_camera.json (a Camera(**...) dict + its spherical params).

    python3 tools/axis-train/calibrate_camera.py --start '{"target":[0.45,0,0.1],"dist":1.8,"az":-60,"el":35,"fovy":45}'
"""

import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SIM_PY = "/data/axis-sim/.venv/bin/python"
PI_PY = "/data/openpi-axis/.venv/bin/python"
STEPS = {"tx": 0.08, "ty": 0.08, "tz": 0.08, "dist": 0.2, "az": 6.0, "el": 5.0, "fovy": 4.0}


def to_param(v: dict) -> dict:
    return {"target": [v["tx"], v["ty"], v["tz"]], "dist": v["dist"], "az": v["az"], "el": v["el"], "fovy": v["fovy"]}


def evaluate(cands: list[dict], out: Path, args) -> list[float]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "cands.json").write_text(json.dumps([to_param(c) for c in cands]))
    subprocess.run([SIM_PY, str(REPO / "tools/axis-sim/camera_probe.py"), "--grid", str(out / "cands.json"),
                    "--every", str(args.every), "--replays", str(args.replays), "--workers", "10",
                    "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([PI_PY, str(REPO / "tools/axis-train/camera_score.py"), "--probe", str(out)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    err = json.loads((out / "scores.json").read_text())["err"][:-1]
    for f in out.glob("task*.npz"):
        f.unlink()  # rendered views are large; keep only scores
    return err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=json.loads, required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--replays", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("/data/axis/camprobe/refine"))
    a = ap.parse_args()
    s = a.start
    best = {"tx": s["target"][0], "ty": s["target"][1], "tz": s["target"][2],
            "dist": s["dist"], "az": s["az"], "el": s["el"], "fovy": s["fovy"]}
    steps = dict(STEPS)
    best_err = None
    for r in range(a.rounds):
        cands = [dict(best)]
        for k, st in steps.items():
            for sign in (-2, -1, 1, 2):
                c = dict(best)
                c[k] = round(best[k] + sign * st, 4)
                cands.append(c)
        err = evaluate(cands, a.out / f"round{r}", a)
        i = min(range(len(err)), key=err.__getitem__)
        improved = best_err is None or err[i] < best_err - 1e-4
        best_err = err[0] if best_err is None else best_err
        if err[i] < best_err:
            best, best_err = cands[i], err[i]
        print(f"round {r}: best err {best_err:.4f} {json.dumps(to_param(best))}", flush=True)
        if not improved:
            steps = {k: v / 2 for k, v in steps.items()}
    import sys
    sys.path.insert(0, str(REPO / "tools/axis-sim"))
    from camera_probe import spherical

    p = to_param(best)
    cam = spherical(p["target"], p["dist"], p["az"], p["el"], p["fovy"])
    cam["err"] = best_err
    (a.out / "best_camera.json").write_text(json.dumps(cam, indent=1))
    print("best camera:", json.dumps(cam))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
