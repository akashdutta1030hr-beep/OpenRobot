#!/usr/bin/env python3
"""
SN80 competitor monitor — who submitted what, how it scored, and where it came from.

Polls the public OpenRoboto API (no key needed) and Hugging Face, and keeps:

    <out>/state.json       everything seen so far (resume-safe)
    <out>/events.jsonl     one line per event: new competition, new submission,
                           score posted, champion change, task-set rotation
    <out>/LEADERBOARD.md   per competition: champion, the bar to beat, every
                           submission with score + provenance, and a per-task
                           table (baseline vs best seen) for sim competitions

Provenance compares each submission's weight shards (HF LFS sha256) against the
public reference checkpoints (Fisher-Wang / axisrobotics / openroboto-ai) and
against every earlier submission, so verbatim copies and near-copies (e.g. a
`noise_meta.json` next to the weights) are labelled as such.

Usage:
    python3 tools/sn80-monitor/monitor.py --once
    pm2 start tools/sn80-monitor/monitor.py --name sn80-monitor --interpreter python3 -- --interval 300

Set SN80_WEBHOOK_URL to a Discord-compatible webhook to get events pushed.
Stdlib only, so it runs on any python3 without the venv.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

API = "https://api.openroboto.ai/api/v1"
HF_API = "https://huggingface.co/api"
HF_RESOLVE = "https://huggingface.co"
REF_AUTHORS = ("Fisher-Wang", "axisrobotics", "openroboto-ai")
CHAMPION_MARGIN = 0.01  # SUBNET_OVERVIEW §7: challenger must score > champion + margin
REF_REFRESH_S = 6 * 3600
REPO_ROOT = Path(__file__).resolve().parents[2]


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "sn80-monitor/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ── Hugging Face fingerprints ─────────────────────────────


def fingerprint(repo: str, rev: str) -> dict:
    """Weight-shard sha256 set + the non-weight files a repo ships."""
    tree = get_json(f"{HF_API}/models/{repo}/tree/{rev}?recursive=true")
    files = [t for t in tree if t.get("type") == "file"]
    shards = sorted(
        t["lfs"]["oid"]
        for t in files
        if t.get("lfs") and (t["path"].startswith(("params/", "checkpoint/params/")) or t["path"].endswith(".safetensors"))
    )
    extras = sorted(t["path"] for t in files if "params/" not in t["path"] and not t["path"].endswith(".safetensors"))
    size = sum(t.get("size", 0) for t in files)
    return {"shards": shards, "extras": extras, "size_gb": round(size / 1e9, 2)}


def refresh_refs(state: dict) -> None:
    """Fingerprint public checkpoints a copycat would start from."""
    refs = state.setdefault("refs", {})
    for author in REF_AUTHORS:
        try:
            models = get_json(f"{HF_API}/models?author={author}&limit=200")
        except (urllib.error.URLError, TimeoutError) as e:
            log(f"ref listing failed for {author}: {e}")
            continue
        for m in models:
            mid = m["id"]
            if "axis" not in mid.lower() and "pi05" not in mid.lower() and "pi0.5" not in mid.lower():
                continue
            try:
                info = get_json(f"{HF_API}/models/{mid}")
                key = f"{mid}@{info['sha'][:8]}"
                if key not in refs:
                    refs[key] = fingerprint(mid, info["sha"])["shards"]
            except (urllib.error.URLError, TimeoutError, KeyError) as e:
                log(f"ref fingerprint failed for {mid}: {e}")
    state["refs_refreshed_at"] = time.time()


def provenance(repo: str, rev: str, fp: dict, state: dict, self_key: str) -> str:
    shards = set(fp["shards"])
    if not shards:
        return "no weight shards found"
    candidates = dict(state.get("refs", {}))
    for key, sub in state.get("fingerprints", {}).items():
        if key != self_key:
            candidates[f"{key} (earlier submission)"] = sub["shards"]
    best = None
    for name, other in candidates.items():
        overlap = len(shards & set(other))
        if overlap and (best is None or overlap > best[1]):
            best = (name, overlap, len(set(other)))
    if best and best[1] == len(shards) == best[2]:
        label = f"EXACT COPY of {best[0]}"
    elif best:
        label = f"shares {best[1]}/{len(shards)} shards with {best[0]}"
    else:
        label = "unique weights"
    if "noise_meta.json" in fp["extras"]:
        try:
            nm = get_json(f"{HF_RESOLVE}/{repo}/resolve/{rev}/noise_meta.json")
            label += f"; NOISED copy of {Path(str(nm.get('source', '?'))).name} (percent={nm.get('percent')})"
        except (urllib.error.URLError, TimeoutError, ValueError):
            label += "; ships noise_meta.json"
    return label


# ── Events ────────────────────────────────────────────────


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def emit(out: Path, kind: str, msg: str, **data) -> None:
    log(f"{kind:<18} {msg}")
    with open(out / "events.jsonl", "a") as f:
        f.write(json.dumps({"ts": now(), "kind": kind, "msg": msg, **data}) + "\n")
    hook = os.environ.get("SN80_WEBHOOK_URL")
    if hook:
        body = json.dumps({"content": f"**{kind}** {msg}"[:1900]}).encode()
        req = urllib.request.Request(hook, data=body, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=15)
        except (urllib.error.URLError, TimeoutError) as e:
            log(f"webhook failed: {e}")


# ── Polling ───────────────────────────────────────────────


def fetch_history(cid: int) -> list:
    rows, offset = [], 0
    while True:
        d = get_json(f"{API}/submissions/history?competition={cid}&limit=50&offset={offset}")
        rows += d["data"]
        page = d.get("meta", {}).get("page", {})
        if not page.get("has_more"):
            return rows
        offset += page.get("limit", 50)


def poll(state: dict, out: Path, only: set[int] | None) -> None:
    comps = {c["id"]: c for c in get_json(f"{API}/competitions")["data"]}
    known = state.setdefault("competitions", {})

    for cid, c in comps.items():
        k = str(cid)
        prev = known.get(k)
        if prev is None:
            emit(out, "COMPETITION_NEW", f"c{cid} {c['label']} ({c['track']}, {c['status']}, bench={c.get('benchmark')})", cid=cid)
        else:
            if prev.get("status") != c["status"]:
                emit(out, "COMPETITION_STATUS", f"c{cid} {prev.get('status')} -> {c['status']}", cid=cid)
            if prev.get("manifest_sha256") != c.get("manifest_sha256") or prev.get("benchmark") != c.get("benchmark"):
                emit(out, "TASKSET_CHANGED", f"c{cid} benchmark {prev.get('benchmark')} -> {c.get('benchmark')}, "
                     f"manifest {str(prev.get('manifest_sha256'))[:12]} -> {str(c.get('manifest_sha256'))[:12]}", cid=cid)
        known[k] = {kk: c.get(kk) for kk in ("label", "track", "status", "benchmark", "manifest_sha256",
                                              "submit_closes_at", "base_repo")} | {"champion": (prev or {}).get("champion")}
    for k in list(known):
        if int(k) not in comps and known[k].get("status") != "gone":
            emit(out, "COMPETITION_GONE", f"c{k} no longer listed as active", cid=int(k))
            known[k]["status"] = "gone"

    subs = state.setdefault("submissions", {})
    fps = state.setdefault("fingerprints", {})
    for cid in comps:
        if only and cid not in only:
            continue
        detail = get_json(f"{API}/competitions/{cid}")["data"]
        champ = detail.get("champion")
        prev_champ = known[str(cid)].get("champion")
        if champ and (not prev_champ or prev_champ.get("miner_hotkey") != champ.get("miner_hotkey")
                      or prev_champ.get("score") != champ.get("score")):
            emit(out, "CHAMPION", f"c{cid} {champ.get('miner_name')} {champ.get('model_name')} score={champ.get('score')} "
                 f"(bar now > {round((champ.get('score') or 0) + CHAMPION_MARGIN, 6)})", cid=cid, champion=champ)
        known[str(cid)]["champion"] = champ

        for row in fetch_history(cid):
            tid = row["task_id"] if row.get("task_id") else f"c{cid}-{row.get('id')}"
            res = row.get("result") or {}
            rec = {
                "cid": cid, "uid": row.get("uid"), "hotkey": row.get("hotkey"),
                "repo": row.get("hf_repo_id"), "commit": row.get("hf_commit"),
                "submitted_at": row.get("submitted_at"), "status": row.get("eval_status"),
                "stage": row.get("stage"), "score": res.get("total_score", row.get("avg_score")),
                "per_task": {t["task_id"]: t["success_rate"] for t in res.get("per_task_scores", [])},
                "reason": row.get("reason") or row.get("reject_reason") or res.get("error") or None,
            }
            old = subs.get(tid)
            fkey = f"{rec['repo']}@{(rec['commit'] or '')[:8]}"
            if old is None:
                prov = "?"
                if rec["repo"] and rec["commit"] and fkey not in fps:
                    try:
                        fp = fingerprint(rec["repo"], rec["commit"])
                        fps[fkey] = fp
                        prov = provenance(rec["repo"], rec["commit"], fp, state, fkey)
                    except (urllib.error.URLError, TimeoutError) as e:
                        prov = f"fingerprint failed: {e}"
                    fps.setdefault(fkey, {"shards": [], "extras": []})["provenance"] = prov
                rec["provenance"] = fps.get(fkey, {}).get("provenance", prov)
                emit(out, "SUBMISSION_NEW", f"c{cid} uid={rec['uid']} {fkey} status={rec['status']} | {rec['provenance']}",
                     cid=cid, task_id=tid)
            else:
                rec["provenance"] = old.get("provenance")
                if old.get("status") != rec["status"]:
                    emit(out, "SUBMISSION_STATUS", f"c{cid} uid={rec['uid']} {fkey} {old.get('status')} -> {rec['status']}"
                         + (f" reason={rec['reason']}" if rec["reason"] else ""), cid=cid, task_id=tid)
            if rec["score"] is not None and (old is None or old.get("score") != rec["score"]):
                bar = (champ or {}).get("score")
                verdict = ""
                if bar is not None:
                    verdict = " DETHRONES" if rec["score"] > bar + CHAMPION_MARGIN else f" (below bar {bar + CHAMPION_MARGIN:.4f})"
                emit(out, "SCORED", f"c{cid} uid={rec['uid']} {fkey} score={rec['score']}{verdict}", cid=cid, task_id=tid,
                     score=rec["score"])
            subs[tid] = rec

    if time.time() - state.get("refs_refreshed_at", 0) > REF_REFRESH_S:
        refresh_refs(state)


# ── Report ────────────────────────────────────────────────


def write_report(state: dict, out: Path) -> None:
    lines = [f"# SN80 competitor board — {now()}", ""]
    for k, c in sorted(state.get("competitions", {}).items(), key=lambda kv: int(kv[0])):
        if c.get("status") == "gone":
            continue
        champ = c.get("champion") or {}
        bar = (champ.get("score") or 0) + CHAMPION_MARGIN if champ else None
        lines += [f"## c{k} — {c['label']} ({c['track']}, {c['status']})", "",
                  f"- benchmark `{c.get('benchmark')}` · submit closes {c.get('submit_closes_at')}",
                  f"- champion: {champ.get('miner_name')} `{champ.get('model_name')}` score **{champ.get('score')}**"
                  + (f" → need **> {bar:.4f}**" if bar is not None else ""), ""]
        rows = [s for s in state.get("submissions", {}).values() if str(s["cid"]) == k]
        rows.sort(key=lambda s: (s["score"] is None, -(s["score"] or 0)))
        if not rows:
            lines += ["_no submissions_", ""]
            continue
        lines += ["| uid | repo | submitted | status | score | vs bar | provenance |", "|---|---|---|---|---|---|---|"]
        for s in rows:
            vs = "" if s["score"] is None or bar is None else f"{s['score'] - bar:+.4f}"
            lines.append(f"| {s['uid']} | `{s['repo']}` | {str(s['submitted_at'])[:16]} | {s['status']}"
                         f"{'/' + s['stage'] if s['status'] == 'evaluating' and s.get('stage') else ''} | "
                         f"{'' if s['score'] is None else s['score']} | {vs} | {s.get('provenance') or ''} |")
        lines.append("")
        scored = [s for s in rows if s["per_task"]]
        if scored:
            base = next((s for s in scored if s["uid"] is None), None)
            tasks = sorted({t for s in scored for t in s["per_task"]}, key=lambda t: int(t) if t.isdigit() else t)
            best_total = 0.0
            lines += ["| task | baseline | best seen | by | mean |", "|---|---|---|---|---|"]
            for t in tasks:
                vals = [(s["per_task"].get(t), s) for s in scored if t in s["per_task"]]
                bv, bs = max(vals, key=lambda v: v[0])
                best_total += bv
                mean = sum(v for v, _ in vals) / len(vals)
                lines.append(f"| {t} | {'' if not base else base['per_task'].get(t)} | {bv} | uid {bs['uid']} | {mean:.2f} |")
            lines += ["", f"Best-of-each-task ceiling across everything scored: **{best_total / len(tasks):.4f}**", ""]
    tmp = out / "LEADERBOARD.md.tmp"
    tmp.write_text("\n".join(lines))
    tmp.replace(out / "LEADERBOARD.md")


def save(state: dict, out: Path) -> None:
    tmp = out / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(out / "state.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--interval", type=int, default=300, help="seconds between polls")
    ap.add_argument("--once", action="store_true", help="poll once, write the report, exit")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "cache" / "sn80-monitor")
    ap.add_argument("--competition", type=int, action="append", help="only track these ids (default: all active)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    only = set(args.competition) if args.competition else None
    if not state.get("refs"):
        log("fingerprinting public reference checkpoints…")
        refresh_refs(state)

    while True:
        try:
            poll(state, args.out, only)
            save(state, args.out)
            write_report(state, args.out)
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
            log(f"poll failed: {e!r}")
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
