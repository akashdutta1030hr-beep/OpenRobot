#!/usr/bin/env python3
"""
recommendation.py — Per-eval submit / hold verdict for OpenRoboto king-of-hill.

Mirrors production rules:
  - Real worker profile: libero_pro_custom_1 (16 Pro suites, swap suites double-weighted
    via 6-env collapse, typically 50 trials).
  - Champion margin: challenger must beat king_score + 0.02.
  - Mimic / heuristic local scores must NEVER recommend on-chain submit.
"""

from __future__ import annotations

from typing import Any


CHAMPION_MARGIN = 0.02
SWAP_ENVS = ("libero_object_swap", "libero_spatial_swap")


def _pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.2f}%"


def _suite_weaknesses(suite_scores: dict[str, Any] | None) -> list[str]:
    if not suite_scores:
        return []
    notes: list[str] = []
    for name, row in suite_scores.items():
        if not isinstance(row, dict):
            continue
        sr = row.get("success_rate")
        if sr is None:
            continue
        sr = float(sr)
        label = name
        if name in SWAP_ENVS or "swap" in name.lower():
            if sr < 0.35:
                notes.append(f"{label} is weak ({_pct(sr)}) — swap suites often decide the king race")
            elif sr < 0.50:
                notes.append(f"{label} is soft ({_pct(sr)}); production double-weights swap suites")
        elif sr < 0.40:
            notes.append(f"{label} underperforms ({_pct(sr)})")
    return notes[:4]


def build_recommendation(run: dict[str, Any], king: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a structured verdict for UI + API consumers."""
    king = king or {}
    status = run.get("status") or "unknown"
    eval_mode = (run.get("eval_mode") or "unknown").lower()
    score = run.get("avg_score")
    if score is None:
        score = run.get("total_score")
    king_score = run.get("king_score")
    if king_score is None:
        king_score = king.get("official_score")
    margin = float(run.get("king_margin") or king.get("champion_margin") or CHAMPION_MARGIN)
    required = run.get("required_to_dethrone")
    if required is None and king_score is not None:
        required = float(king_score) + margin
    delta = run.get("delta_vs_king")
    if delta is None and score is not None and king_score is not None:
        delta = float(score) - float(king_score)
    gap_to_bar = None
    if score is not None and required is not None:
        gap_to_bar = float(score) - float(required)

    weaknesses = _suite_weaknesses(run.get("suite_scores") or {})

    base = {
        "eval_mode": eval_mode,
        "status": status,
        "score": score,
        "king_score": king_score,
        "required_to_dethrone": required,
        "champion_margin": margin,
        "delta_vs_king": delta,
        "gap_to_bar": gap_to_bar,
        "weaknesses": weaknesses,
        "can_submit": False,
        "verdict": "pending",
        "headline": "Evaluation in progress",
        "summary": "Wait for the run to finish before deciding.",
        "actions": [],
        "confidence": "low",
    }

    if status in ("pending", "running"):
        base.update({
            "verdict": "pending",
            "headline": "Evaluation running…",
            "summary": (
                "Real MuJoCo scoring is in progress."
                if eval_mode == "real"
                else "Local mimic scoring is in progress — this will not unlock a submit recommendation."
            ),
            "actions": ["Watch the console until status becomes completed.", "Click Stop to free the GPU."],
        })
        return base

    if status == "stopped":
        base.update({
            "verdict": "failed",
            "headline": "Evaluation stopped",
            "summary": run.get("failure_reason") or "You stopped this run before it finished. No score was recorded.",
            "actions": [
                "Pick a source (My model / King / Other miner).",
                "Click Run real eval when the GPU is free.",
            ],
            "confidence": "high",
        })
        return base

    if status == "failed":
        reason = run.get("failure_reason") or ""
        if not reason:
            for line in reversed(run.get("logs") or []):
                if "FAILURE_REASON:" in str(line):
                    reason = str(line).split("FAILURE_REASON:", 1)[-1].strip()
                    break
                if "libGL.so.1" in str(line):
                    reason = "Missing system OpenGL library libGL.so.1 (needed by OpenCV/MuJoCo)."
                    break
        summary = "The run did not produce a trustworthy score. Fix the error in the console and re-run."
        if reason:
            summary = f"Root cause: {reason}. Fix this before any chain announce."
        actions = [
            "Open the execution console and fix the failing step.",
            "Confirm the checkpoint passes structural check_model.",
            "Re-run with the real harness before any chain announce.",
        ]
        if "libGL" in reason:
            actions.insert(0, "Install: apt-get install -y libgl1 libglib2.0-0 libosmesa6")
        base.update({
            "verdict": "failed",
            "headline": "Do not submit — evaluation failed",
            "summary": summary,
            "actions": actions,
            "failure_reason": reason,
            "confidence": "high",
        })
        return base

    if status != "completed" or score is None:
        base.update({
            "verdict": "incomplete",
            "headline": "Hold — incomplete score",
            "summary": "No total score is available yet.",
            "actions": ["Re-run evaluation."],
        })
        return base

    # Mimic must never green-light a burn+announce.
    if eval_mode != "real":
        base.update({
            "verdict": "hold_mimic",
            "headline": "Do not submit — mimic score only",
            "summary": (
                f"This run used the local mimic harness (score {_pct(score)}). "
                "Mimic success rates are NOT comparable to the official king score "
                f"({_pct(king_score)}). Install/finish openroboto-evaluation and re-run "
                "with the real MuJoCo profile libero_pro_custom_1 before submitting."
            ),
            "actions": [
                "Finish: bash openroboto-evaluation/setup.sh",
                "Re-run with USE_REAL_EVAL=1 (or auto when harness ready).",
                "Only trust a real-mode verdict that clears the king bar.",
            ],
            "can_submit": False,
            "confidence": "high",
        })
        return base

    # Real harness path
    if king_score is None or required is None:
        base.update({
            "verdict": "hold_no_king",
            "headline": "Hold — live king bar unavailable",
            "summary": (
                f"Real score is {_pct(score)}, but the live king official score could not be loaded. "
                "Refresh the king metadata before deciding."
            ),
            "actions": ["Click Refresh King, then re-open this run."],
            "confidence": "medium",
        })
        return base

    clears = float(score) >= float(required)
    beats_king = float(score) > float(king_score)
    near = (not clears) and gap_to_bar is not None and gap_to_bar > -0.03

    weakness_text = ""
    if weaknesses:
        weakness_text = " Weak spots: " + "; ".join(weaknesses) + "."

    if clears:
        base.update({
            "verdict": "submit",
            "headline": "SUBMIT RECOMMENDED — clears the king challenge bar",
            "summary": (
                f"Real validator-style score {_pct(score)} ≥ required {_pct(required)} "
                f"(king {_pct(king_score)} + margin {margin:.2f}). "
                f"Delta vs king: {_pct(delta) if delta is not None else '—'}."
                f"{weakness_text} "
                "You can proceed to protocol HF push + burn/announce with confidence that this "
                "checkpoint beats the live champion under the same scoring profile."
            ),
            "actions": [
                "Push with protocol name: python3 push_protocol_model.py --hotkey-ss58 <SS58>",
                "Pin the returned 40-char HF commit as commitment field c.",
                "Burn + announce via rt.py / miner flow.",
            ],
            "can_submit": True,
            "confidence": "high" if float(score) >= float(required) + 0.01 else "medium",
        })
        return base

    if beats_king and near:
        base.update({
            "verdict": "hold_margin",
            "headline": "Hold — beats king but misses champion margin",
            "summary": (
                f"Real score {_pct(score)} is above the king ({_pct(king_score)}) but below the "
                f"challenge bar {_pct(required)} (need +{margin:.2f}). Gap: {_pct(gap_to_bar)}. "
                f"Submitting now will not dethrone under current rules."
                f"{weakness_text}"
            ),
            "actions": [
                "Keep fine-tuning, especially swap / object-layout robustness.",
                "Re-run real eval at 50 trials to match production worker profile.",
                "Submit only after score ≥ required bar.",
            ],
            "can_submit": False,
            "confidence": "high",
        })
        return base

    if beats_king:
        base.update({
            "verdict": "hold_margin",
            "headline": "Hold — above king, still short of margin",
            "summary": (
                f"Real score {_pct(score)} > king {_pct(king_score)}, but required is {_pct(required)}. "
                f"Need {_pct(abs(gap_to_bar)) if gap_to_bar is not None else 'more'} more absolute score."
                f"{weakness_text}"
            ),
            "actions": [
                "Target swap suites and harder Pro perturbations.",
                "Re-eval with REAL_EVAL_TRIALS=50 before submitting.",
            ],
            "can_submit": False,
            "confidence": "high",
        })
        return base

    base.update({
        "verdict": "hold_below",
        "headline": "Do not submit — below current king",
        "summary": (
            f"Real score {_pct(score)} is below the live king {_pct(king_score)} "
            f"(need {_pct(required)} to claim the crown). Gap to bar: {_pct(gap_to_bar)}."
            f"{weakness_text} "
            "Submitting would burn stake without a realistic chance to become champion."
        ),
        "actions": [
            "Continue fine-tuning / data augmentation focused on failing suites.",
            "Re-run real MuJoCo eval after the next training checkpoint.",
            "Do not burn+announce on this revision.",
        ],
        "can_submit": False,
        "confidence": "high",
    })
    return base
