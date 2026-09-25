#!/usr/bin/env python3
"""
Fetch the AXIS task definitions + every mesh/texture they reference.

The evaluator's manifest (axis-v13.0) pins the historical task export
`AxisAIOrg/AxisDataCleaning@a5a2efa2 tasks_config.json` and serves assets from
https://assets.axisrobotics.ai/. Each task's MJCF references assets as
`../<path>`, i.e. relative to a directory one level below the asset root, so the
layout written here is:

    <root>/tasks_config.json
    <root>/tasks/<id>.xml         (the task MJCF, so `../` lands on <root>)
    <root>/<path>                 (every referenced asset)

Only the 22 kitchen tasks ship MJCF in the public export; 501-506/514/757 need
an AXIS Hub login and are skipped.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import urllib.request
from pathlib import Path

TASKS_URL = ("https://raw.githubusercontent.com/AxisAIOrg/AxisDataCleaning/"
             "a5a2efa2baff8b91818871fd9418e8d1925511d6/tasks_config.json")
TASKS_SHA256 = "d1eaceb587e1c0b0f5b4c20147bd8b3eb5e97b6d8ae45d49703cd08830d0a775"
ASSET_BASE = "https://assets.axisrobotics.ai/"
KITCHEN = [22, 31, 33, 34, 35, 37, 40, 41, 42, 43, 44, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57]


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "axis-sim/1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def asset_refs(xml: str) -> set[str]:
    return {f[3:] for f in re.findall(r'file="([^"]+)"', xml) if f.startswith("../")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=Path("/data/axis/sim_assets"))
    ap.add_argument("--tasks", type=int, nargs="*", default=KITCHEN)
    args = ap.parse_args()
    root = args.root
    (root / "tasks").mkdir(parents=True, exist_ok=True)

    cfg_path = root / "tasks_config.json"
    if not cfg_path.exists():
        raw = fetch(TASKS_URL)
        assert hashlib.sha256(raw).hexdigest() == TASKS_SHA256, "tasks_config.json does not match the evaluator pin"
        cfg_path.write_bytes(raw)
    tasks = {int(t["id"]): t for t in json.loads(cfg_path.read_text())["tasks"]}

    refs: set[str] = set()
    for tid in args.tasks:
        xml = tasks[tid].get("mjcf_xml")
        if not xml:
            print(f"task {tid}: no MJCF in the public export, skipped")
            continue
        (root / "tasks" / f"{tid}.xml").write_text(xml)
        refs |= asset_refs(xml)
        # An included MJCF (e.g. includes/franka_panda_latest.xml) references its own assets.
    todo = sorted(refs)
    print(f"{len(todo)} referenced assets")

    def get(rel: str) -> tuple[str, str]:
        dst = root / rel
        if dst.exists() and dst.stat().st_size > 0:
            return rel, "cached"
        try:
            data = fetch(ASSET_BASE + rel)
        except Exception as e:  # noqa: BLE001 — report and keep going
            return rel, f"FAILED {e}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        return rel, f"{len(data)} B"

    failed = []
    with cf.ThreadPoolExecutor(16) as pool:
        for rel, status in pool.map(get, todo):
            if status.startswith("FAILED"):
                failed.append((rel, status))

    # Second pass: assets referenced from included MJCFs, relative to the include's own directory.
    for inc in [r for r in todo if r.endswith(".xml")]:
        inc_path = root / inc
        if not inc_path.exists():
            continue
        for f in re.findall(r'file="([^"]+)"', inc_path.read_text()):
            rel = str((Path(inc).parent / f)).replace("\\", "/")
            rel = str(Path(rel).resolve().relative_to(Path("/").resolve())) if rel.startswith("/") else rel
            if ".." in Path(rel).parts:
                rel = str(Path(*[p for p in (root / rel).resolve().relative_to(root.resolve()).parts]))
            _, status = get(rel)
            if status.startswith("FAILED"):
                failed.append((rel, status))

    print(f"done; {len(failed)} failed")
    for rel, status in failed[:40]:
        print("  ", rel, status)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
