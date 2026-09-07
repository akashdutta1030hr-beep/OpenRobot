#!/usr/bin/env python3
"""
merge.py — build a linear combination of pi0.5 checkpoints in weight space.

    W_out = sum_i c_i * W_i

Coefficients are arbitrary reals and are NOT renormalised, which is the point:
c summing to 1 interpolates (a soup), and coefficients outside [0,1] extrapolate
along the line between parents (task arithmetic). Any tensor that is bitwise
identical across parents survives untouched as long as the coefficients sum to 1,
so the frozen embedding table and the shared half of the vision tower are
preserved exactly rather than being nudged by rounding.

Tensors are combined one at a time so peak memory stays near
(n_parents x largest tensor), not n_parents x 7.2 GB.

Output layout is deliberately minimal — model.safetensors, config.json,
round_info.json, assets/ — because the backend's structure scan rejects stray
dotfiles (a previous submission of ours died on a hidden .gitattributes, and
0xjulius's own repo history shows the same lesson being learned).

Examples:
  # even soup of king and challenger
  python3 soup/merge.py --out soup/builds/soup50 \
      --parent soup/models/king:0.5 --parent soup/models/julius3-v6:0.5

  # extrapolate 60% past the challenger, away from the king
  python3 soup/merge.py --out soup/builds/extrap160 \
      --parent soup/models/king:-0.6 --parent soup/models/julius3-v6:1.6
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

KEEP_FILES = ("config.json", "round_info.json")
KEEP_DIRS = ("assets",)


def parse_parent(spec: str) -> tuple[pathlib.Path, float]:
    if ":" not in spec:
        raise SystemExit(f"--parent needs DIR:COEFF, got {spec!r}")
    path, coeff = spec.rsplit(":", 1)
    return pathlib.Path(path), float(coeff)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", action="append", required=True, metavar="DIR:COEFF")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="", help="Recorded in merge_info.json for provenance")
    ap.add_argument("--allow-unnormalised", action="store_true",
                    help="Permit coefficients that do not sum to 1 (rarely what you want)")
    args = ap.parse_args()

    parents = [parse_parent(p) for p in args.parent]
    total = sum(c for _, c in parents)
    if abs(total - 1.0) > 1e-6 and not args.allow_unnormalised:
        raise SystemExit(
            f"coefficients sum to {total:.6f}, not 1.0 — that rescales every weight "
            f"including frozen ones. Pass --allow-unnormalised if you really mean it."
        )

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    handles = []
    for path, coeff in parents:
        f = path / "model.safetensors"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        handles.append((safe_open(str(f), framework="pt", device="cpu"), coeff, path))

    keysets = [set(h.keys()) for h, _, _ in handles]
    shared = set.intersection(*keysets)
    if any(len(k) != len(shared) for k in keysets):
        extra = sorted(set.union(*keysets) - shared)
        raise SystemExit(f"parents disagree on {len(extra)} tensor names, e.g. {extra[:5]}")

    print(f"merging {len(parents)} parents over {len(shared)} tensors")
    for path, coeff in parents:
        print(f"  {coeff:+.4f}  {path}")

    merged: dict[str, torch.Tensor] = {}
    t0 = time.time()
    n_preserved = 0
    for i, name in enumerate(sorted(shared)):
        tensors = [h.get_tensor(name) for h, _, _ in handles]
        dtype = tensors[0].dtype
        # Frozen-everywhere tensors: copy through so bf16 rounding cannot touch them.
        if all(torch.equal(tensors[0], t) for t in tensors[1:]):
            merged[name] = tensors[0].clone()
            n_preserved += 1
            continue
        acc = torch.zeros(tensors[0].shape, dtype=torch.float32)
        for t, (_, coeff, _) in zip(tensors, handles):
            acc.add_(t.to(torch.float32), alpha=coeff)
        merged[name] = acc.to(dtype)
        del acc
        del tensors
        if (i + 1) % 200 == 0:
            print(f"  ... {i + 1}/{len(shared)} tensors ({time.time() - t0:.0f}s)", flush=True)

    print(f"combined {len(merged)} tensors, {n_preserved} identical-across-parents preserved")
    save_file(merged, str(out / "model.safetensors"), metadata={"format": "pt"})
    del merged

    src = parents[0][0]
    for fn in KEEP_FILES:
        if (src / fn).exists():
            shutil.copy2(src / fn, out / fn)
    for dn in KEEP_DIRS:
        if (src / dn).is_dir():
            if (out / dn).exists():
                shutil.rmtree(out / dn)
            shutil.copytree(src / dn, out / dn)

    # round_info.json travels with the submission, so keep it to the shape the
    # backend expects and record provenance in a separate local-only file.
    ri_path = out / "round_info.json"
    if ri_path.exists():
        ri = json.loads(ri_path.read_text())
        ri.pop("merge", None)
        ri.pop("soup", None)
        ri_path.write_text(json.dumps(ri, indent=2))

    (out / "merge_info.json").write_text(json.dumps({
        "label": args.label or out.name,
        "parents": [{"dir": str(p), "coeff": c} for p, c in parents],
        "coeff_sum": total,
        "tensors": len(shared),
        "preserved_identical": n_preserved,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - t0, 1),
    }, indent=2))

    size = (out / "model.safetensors").stat().st_size
    print(f"wrote {out}/model.safetensors  {size / 1e9:.2f} GB  in {(time.time() - t0) / 60:.1f} min")
    print("NOTE merge_info.json is local provenance — delete it before uploading.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
