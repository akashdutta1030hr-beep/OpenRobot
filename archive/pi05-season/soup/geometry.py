#!/usr/bin/env python3
"""
geometry.py — pairwise weight-space distances across every downloaded checkpoint.

Two questions this answers before we spend GPU hours:

  1. Is everyone fine-tuning the same public base? If all pairwise cosines are
     ~0.9999 then every leaderboard model lives in one basin, linear combinations
     of any subset are meaningful, and a *scored* set of models defines a usable
     coordinate system.

  2. What does the challenger's iteration path look like? The 3cYofFKyNaP2 repo
     holds six successive uploads. If consecutive distances shrink, the run was
     converging and averaging late checkpoints is the right move; if they stay
     flat, the author was still exploring and the last one is not special.

Distances are reported as relL2 = ||A-B|| / ||A||, i.e. percent of weight norm,
because absolute L2 on a 3.6B-parameter model is unreadable.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib

import torch
from safetensors import safe_open


def norms_and_dot(a: pathlib.Path, b: pathlib.Path) -> tuple[float, float, float]:
    """Return (cos, relL2, diff_norm) over all shared tensors, streaming."""
    fa = safe_open(str(a / "model.safetensors"), framework="pt", device="cpu")
    fb = safe_open(str(b / "model.safetensors"), framework="pt", device="cpu")
    shared = sorted(set(fa.keys()) & set(fb.keys()))
    dot = na = nb = dd = 0.0
    for name in shared:
        x = fa.get_tensor(name).reshape(-1).to(torch.float64)
        y = fb.get_tensor(name).reshape(-1).to(torch.float64)
        if x.shape != y.shape:
            continue
        dot += torch.dot(x, y).item()
        na += torch.dot(x, x).item()
        nb += torch.dot(y, y).item()
        d = x - y
        dd += torch.dot(d, d).item()
        del x, y, d
    cos = dot / ((na ** 0.5) * (nb ** 0.5))
    return cos, (dd ** 0.5) / (na ** 0.5), dd ** 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="/root/OpenRobot/soup/models")
    ap.add_argument("--json-out", default="/root/OpenRobot/soup/geometry.json")
    args = ap.parse_args()

    root = pathlib.Path(args.models_dir)
    tags = sorted(
        d.name for d in root.iterdir()
        if d.is_dir() and (d / ".fetch_complete").exists() and (d / "model.safetensors").exists()
    )
    print(f"models: {', '.join(tags)}\n")

    cos: dict[tuple[str, str], float] = {}
    rel: dict[tuple[str, str], float] = {}
    for x, y in itertools.combinations(tags, 2):
        c, r, _ = norms_and_dot(root / x, root / y)
        cos[(x, y)] = cos[(y, x)] = c
        rel[(x, y)] = rel[(y, x)] = r
        print(f"  {x:14} vs {y:14}  cos={c:.6f}  relL2={r * 100:6.3f}%", flush=True)

    def table(title: str, data: dict, fmt: str, scale: float = 1.0) -> None:
        print(f"\n{title}")
        print("".ljust(14) + "".join(t[:13].rjust(14) for t in tags))
        for x in tags:
            cells = []
            for y in tags:
                cells.append("     —".rjust(14) if x == y else format(data[(x, y)] * scale, fmt).rjust(14))
            print(x.ljust(14) + "".join(cells))

    table("cosine similarity", cos, ".6f")
    table("relL2 distance (% of weight norm)", rel, ".3f", 100.0)

    pathlib.Path(args.json_out).write_text(json.dumps({
        "tags": tags,
        "cos": {f"{a}|{b}": v for (a, b), v in cos.items()},
        "relL2": {f"{a}|{b}": v for (a, b), v in rel.items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
