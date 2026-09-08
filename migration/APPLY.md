# Migration overlays — how to reconstruct the working setup on any machine

Two upstream repos carry local modifications that are NOT in this repo's tree
(they live in nested git checkouts on the original machine). Everything needed
to reproduce them is here.

## 1. openroboto-evaluation (LingBot-capable local eval harness)

```bash
git clone https://github.com/openroboto-ai/openroboto-evaluation.git
cd openroboto-evaluation
git checkout fd1a52a98546ff0fa52da4955e38f21deac4b2eb   # pinned base
git apply /path/to/OpenRobot/migration/patches/openroboto-evaluation.patch
# new file not covered by the patch:
cp -r /path/to/OpenRobot/migration/openroboto-evaluation-overlay/libero_eval/serve_lingbot.py libero_eval/
```

What the changes do: `serve_lingbot.py` (new) serves a LingBot-VLA-2.0
checkpoint over the websocket policy API; `run_eval.py` / `check_model.py` /
`paths.py` / `eval_task.py` gain the `lingbotvla` model family (auto-detect,
server launch, `--policy-preprocess none`).

Alternative to the patch: copy every file in
`migration/openroboto-evaluation-overlay/` over the checkout (they are the
complete post-modification files).

## 2. lingbot-vla-v2 (eager-attention fallback for machines without flash-attn)

```bash
git clone https://github.com/Robbyant/lingbot-vla-v2.git
cd lingbot-vla-v2
git checkout 951475ae1b1d87553e7dc47c97b53a3d695c0d13   # king's pinned commit (pins.json)
git apply /path/to/OpenRobot/migration/patches/lingbot-vla-v2.patch
```

(or copy the files from `migration/lingbot-vla-v2-overlay/`).

These changes only matter for **local inference/eval without flash-attn**
(set `LINGBOT_FORCE_EAGER=1`). Cloud training machines with flash-attn
installed can skip them.

Note: the local checkout on the original machine was at `4144e9c3...`, slightly
ahead of the king's pin `951475ae...`; the patch applies cleanly to either.
