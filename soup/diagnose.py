#!/usr/bin/env python3
"""
diagnose.py — is weight-space averaging even legal between two checkpoints?

Averaging only helps when the parents sit in the same loss basin. Two independent
runs from different inits are near-orthogonal in weight space and their mean is
garbage; two fine-tunes of a shared ancestor are linearly connected and their mean
is usually better than either. The cheap tell is per-tensor cosine similarity plus
the count of bitwise-identical tensors (a frozen vision tower shared by both parents
is near-proof of common ancestry).

Reports, per tensor and aggregated by module family:
  cos       cosine similarity of the flattened weights
  relL2     ||A-B|| / ||A||, i.e. how far B moved from A
  identical bitwise equality

Usage:
  python3 soup/diagnose.py --a soup/models/king --b soup/models/julius3-v6
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

import torch
from safetensors import safe_open

FAMILIES = (
    ("vision", re.compile(r"vision_tower|vision_model|image")),
    ("lm_attn", re.compile(r"(?<!gemma_expert\.)language_model.*(q_proj|k_proj|v_proj|o_proj)")),
    ("lm_mlp", re.compile(r"(?<!gemma_expert\.)language_model.*(gate_proj|up_proj|down_proj)")),
    ("expert_attn", re.compile(r"gemma_expert.*(q_proj|k_proj|v_proj|o_proj)")),
    ("expert_mlp", re.compile(r"gemma_expert.*(gate_proj|up_proj|down_proj)")),
    ("action_head", re.compile(r"action_in_proj|action_out_proj|time_mlp|state_proj")),
    ("norm", re.compile(r"norm|layernorm|rms")),
    ("embed", re.compile(r"embed|lm_head")),
)


def family_of(name: str) -> str:
    for label, pat in FAMILIES:
        if pat.search(name):
            return label
    return "other"


def open_ckpt(d: pathlib.Path):
    f = d / "model.safetensors"
    if not f.exists():
        raise SystemExit(f"missing {f}")
    return safe_open(str(f), framework="pt", device="cpu")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--show-worst", type=int, default=15)
    args = ap.parse_args()

    da, db = pathlib.Path(args.a), pathlib.Path(args.b)
    fa, fb = open_ckpt(da), open_ckpt(db)
    ka, kb = set(fa.keys()), set(fb.keys())

    only_a, only_b = sorted(ka - kb), sorted(kb - ka)
    shared = sorted(ka & kb)
    print(f"A = {da}   ({len(ka)} tensors)")
    print(f"B = {db}   ({len(kb)} tensors)")
    print(f"shared {len(shared)}   only-A {len(only_a)}   only-B {len(only_b)}")
    if only_a[:5] or only_b[:5]:
        print(f"  only-A sample: {only_a[:5]}")
        print(f"  only-B sample: {only_b[:5]}")

    rows = []
    fam: dict[str, dict] = {}
    # Global cosine accumulated over every shared element, without ever holding
    # both full models in RAM.
    dot = na = nb = 0.0
    n_identical = 0
    total_params = 0

    for name in shared:
        ta = fa.get_tensor(name)
        tb = fb.get_tensor(name)
        if ta.shape != tb.shape:
            rows.append({"name": name, "family": family_of(name), "shape_mismatch": True})
            continue
        identical = torch.equal(ta, tb)
        a = ta.reshape(-1).to(torch.float64)
        b = tb.reshape(-1).to(torch.float64)
        an, bn = torch.linalg.vector_norm(a).item(), torch.linalg.vector_norm(b).item()
        d = torch.dot(a, b).item()
        dot += d
        na += an * an
        nb += bn * bn
        cos = d / (an * bn) if an > 0 and bn > 0 else float("nan")
        rel = (torch.linalg.vector_norm(a - b).item() / an) if an > 0 else float("nan")
        total_params += a.numel()
        n_identical += int(identical)

        f = family_of(name)
        agg = fam.setdefault(f, {"n": 0, "identical": 0, "params": 0, "cos_sum": 0.0, "rel_max": 0.0, "rel_sum": 0.0})
        agg["n"] += 1
        agg["identical"] += int(identical)
        agg["params"] += a.numel()
        agg["cos_sum"] += cos
        agg["rel_sum"] += rel
        agg["rel_max"] = max(agg["rel_max"], rel)
        rows.append(
            {"name": name, "family": f, "cos": cos, "relL2": rel,
             "identical": identical, "numel": a.numel()}
        )
        del ta, tb, a, b

    global_cos = dot / ((na ** 0.5) * (nb ** 0.5)) if na > 0 and nb > 0 else float("nan")

    print()
    print(f"total shared params : {total_params / 1e9:.3f} B")
    print(f"bitwise-identical   : {n_identical}/{len(shared)} tensors")
    print(f"GLOBAL cosine       : {global_cos:.6f}")
    print()
    print(f"{'family':14}{'tensors':>9}{'identical':>11}{'params':>12}{'mean cos':>11}{'mean relL2':>12}{'max relL2':>11}")
    print("-" * 80)
    for f in sorted(fam, key=lambda x: -fam[x]["params"]):
        a = fam[f]
        print(f"{f:14}{a['n']:9d}{a['identical']:11d}{a['params'] / 1e6:11.1f}M"
              f"{a['cos_sum'] / a['n']:11.6f}{a['rel_sum'] / a['n']:12.5f}{a['rel_max']:11.5f}")

    moved = [r for r in rows if not r.get("identical") and "cos" in r]
    moved.sort(key=lambda r: r["cos"])
    print()
    print(f"{args.show_worst} lowest-cosine tensors (most divergent):")
    for r in moved[: args.show_worst]:
        print(f"  {r['cos']:9.6f}  relL2={r['relL2']:8.5f}  {r['name']}")

    verdict = (
        "SAME BASIN — averaging is safe" if global_cos > 0.99
        else "MARGINAL — average with care, expect interpolation not synergy" if global_cos > 0.95
        else "DIFFERENT BASINS — naive averaging will destroy the model"
    )
    print()
    print(f"VERDICT: {verdict}   (global cos {global_cos:.6f})")

    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps({
            "a": str(da), "b": str(db),
            "global_cos": global_cos,
            "total_params": total_params,
            "n_shared": len(shared),
            "n_identical": n_identical,
            "only_a": only_a, "only_b": only_b,
            "families": {k: {**v, "mean_cos": v["cos_sum"] / v["n"],
                             "mean_rel": v["rel_sum"] / v["n"]} for k, v in fam.items()},
            "worst": moved[:40],
            "verdict": verdict,
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
