#!/usr/bin/env python3
"""
prepare_submission.py — stage a build as a clean, submittable HF tree.

Two failure modes this exists to prevent, both of which have already cost real
money on this subnet:

  1. Stray files. Our hotkey `kkk` had commit e90ac500 rejected outright for a
     hidden .gitattributes, and 0xjulius's repo history is littered with
     "remove dotfile per structure rules" / "clean tree" commits learning the
     same lesson. The burn fee is not refunded on a rejected submission, so the
     upload tree is built here from an explicit allowlist rather than by copying
     a working directory and hoping.

  2. Fingerprint collision. The backend scanner hashes every LFS shard with
     sha256 and logs duplicates. Uploading a byte-identical copy of another
     miner's checkpoint is both flagged and, per the challenge rules, pointless:
     a tie loses. This script prints the sha256 and refuses to stage anything
     that matches a checkpoint under soup/models/.

Usage:
  python3 soup/prepare_submission.py --build soup/builds/extrap050 --round 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import time

ALLOWED_FILES = ("model.safetensors", "config.json", "round_info.json")
ALLOWED_TREE = ("assets",)
MODELS = pathlib.Path("/root/OpenRobot/soup/models")


def sha256(path: pathlib.Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def known_fingerprints() -> dict[str, str]:
    out = {}
    cache = MODELS / ".fingerprints.json"
    if cache.exists():
        out = json.loads(cache.read_text())
    changed = False
    for d in sorted(MODELS.iterdir()) if MODELS.is_dir() else []:
        f = d / "model.safetensors"
        if not f.is_dir() and f.exists() and d.name not in out:
            out[d.name] = sha256(f)
            changed = True
    if changed:
        cache.write_text(json.dumps(out, indent=2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", default="", help="defaults to soup/upload/<build name>")
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()

    build = pathlib.Path(args.build)
    out = pathlib.Path(args.out) if args.out else pathlib.Path("/root/OpenRobot/soup/upload") / build.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    weights = build / "model.safetensors"
    if not weights.exists():
        raise SystemExit(f"missing {weights}")

    print(f"staging {build} -> {out}")
    for fn in ALLOWED_FILES:
        src = build / fn
        if src.exists():
            shutil.copy2(src, out / fn)
            print(f"  + {fn}")
        elif fn == "model.safetensors":
            raise SystemExit("model.safetensors is mandatory")
    for dn in ALLOWED_TREE:
        src = build / dn
        if src.is_dir():
            shutil.copytree(src, out / dn)
            print(f"  + {dn}/")

    norm = out / "assets" / "physical-intelligence" / "libero" / "norm_stats.json"
    if not norm.exists():
        raise SystemExit(f"missing required norm stats at {norm.relative_to(out)}")

    # round_info.json travels with the submission; keep it to the exact shape the
    # reference miner writes and strip any local provenance we added.
    ri = out / "round_info.json"
    payload = json.loads(ri.read_text()) if ri.exists() else {}
    payload = {
        "model": "pi05",
        "config": "pi05_libero",
        "round_num": args.round,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S.000000+00:00", time.gmtime()),
    }
    ri.write_text(json.dumps(payload, indent=2))
    print("  ~ round_info.json rewritten")

    strays = [p for p in out.rglob("*") if p.name.startswith(".")]
    if strays:
        raise SystemExit(f"refusing to ship dotfiles: {[str(p) for p in strays]}")

    digest = sha256(out / "model.safetensors")
    known = known_fingerprints()
    collision = [tag for tag, h in known.items() if h == digest]

    print()
    print(f"files    : {sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file())}")
    print(f"size     : {(out / 'model.safetensors').stat().st_size / 1e9:.2f} GB")
    print(f"sha256   : {digest}")
    if collision:
        raise SystemExit(
            f"REFUSING: these weights are byte-identical to {', '.join(collision)}. "
            "A copy is flagged by the fingerprint scanner and a tie loses the challenge."
        )
    print("sha256 is distinct from every checkpoint under soup/models/ — ok")
    print()
    print("next: verify with the harness before paying the burn fee")
    print(f"  cd openroboto-evaluation && uv run libero_eval/check_model.py --model {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
