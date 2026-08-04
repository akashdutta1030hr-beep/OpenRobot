#!/usr/bin/env python3
"""Verify live miners' HF repo names match hotkey last-12 protocol (not git commits)."""

from __future__ import annotations

import json
import sys
import urllib.request

URLS = [
    "https://api.openroboto.ai/api/v1/leaderboard",
    "https://api.openroboto.ai/leaderboard",
]


def fetch():
    last_err = None
    for url in URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OpenRobot-NamingCheck/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            last_err = e
    raise SystemExit(f"Failed to fetch leaderboard: {last_err}")


def main():
    data = fetch()
    miners = data.get("rows") or data.get("miners") or data.get("submissions") or []
    if isinstance(data.get("champion"), dict) and not miners:
        miners = [data["champion"]] + (data.get("challengers") or [])

    print("=" * 96)
    print(f"{'HOTKEY TAIL':12}  {'REPO SUFFIX':16}  MATCH  HF REPO / REVISION")
    print("=" * 96)
    ok = bad = 0
    rows = []
    for m in miners:
        hotkey = (
            m.get("hotkey")
            or m.get("miner_hotkey")
            or (m.get("miner") or {}).get("hotkey")
            or ""
        )
        model = m.get("model") or {}
        hf = (
            m.get("hf_repo")
            or m.get("hf_repo_id")
            or model.get("hf_repo")
            or ""
        )
        revision = m.get("revision") or model.get("revision") or ""
        if not hotkey and not hf:
            continue
        tail = hotkey[-12:] if len(hotkey) >= 12 else hotkey
        suffix = hf.split("/")[-1] if hf else ""
        expected = f"pi05-{tail}" if tail else ""
        match = bool(suffix and expected and suffix == expected)
        if match:
            ok += 1
        else:
            bad += 1
        rows.append((tail, suffix, match, hf, revision[:12] if revision else "-"))

    for tail, suffix, match, hf, rev in rows[:50]:
        flag = "YES" if match else "NO "
        print(f"{tail:12}  {suffix:16}  {flag}    {hf}  rev={rev}…")

    print("=" * 96)
    print(f"checked={len(rows)}  protocol_match={ok}  mismatch={bad}")
    print()
    print("Conclusion: green MODEL/HF suffix = pi05-{hotkey[-12:]}, NOT a git commit.")
    print("The separate 40-char revision SHA is the HF commit pinned on-chain as field 'c'.")
    print()
    print("Your wrong name: akashdutta1030/pi05-akash-challenger")
    print("Correct form:    akashdutta1030/pi05-<YOUR_HOTKEY_LAST_12>")
    print()
    print("Push with:")
    print("  python3 push_protocol_model.py --hotkey-ss58 <FULL_HOTKEY_SS58>")


if __name__ == "__main__":
    main()
