"""Serve a LingBot-VLA 2.0 LIBERO checkpoint over the validator websocket API.

Translates openroboto-evaluation observation schema into LingBot's feature
transform keys and packs 7-DoF action chunks for LIBERO env.step().
"""

from __future__ import annotations

import argparse
import asyncio
import http
import logging
import os
import pathlib
import sys
import time
import traceback

import numpy as np
import websockets
import websockets.asyncio.server
import websockets.frames

# Prefer openpi_client msgpack when available (validator env); else lingbot deploy.
try:
    from openpi_client import msgpack_numpy
except ImportError:  # pragma: no cover
    LINGBOT_ROOT = pathlib.Path(os.environ.get("LINGBOT_VLA_ROOT", "")).expanduser()
    if LINGBOT_ROOT.is_dir():
        sys.path.insert(0, str(LINGBOT_ROOT))
    from deploy import msgpack_numpy  # type: ignore


def _ensure_lingbot_on_path() -> pathlib.Path:
    root = pathlib.Path(os.environ.get("LINGBOT_VLA_ROOT", "")).expanduser()
    if not root.is_dir():
        # Default: OpenRobot third_party checkout
        root = pathlib.Path("/root/OpenRobot/third_party/lingbot-vla-v2")
    if not root.is_dir():
        raise FileNotFoundError(
            "LINGBOT_VLA_ROOT not set and default lingbot-vla-v2 checkout missing"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _pack_actions(action_dict: dict) -> np.ndarray:
    """Concatenate LingBot unnormalized action keys into (T, 7) LIBERO actions."""
    if action_dict is None:
        raise ValueError("policy returned empty action dict")
    # Common layouts:
    # 1) {'action.end.position': (T,6), 'action.effector.position': (T,1)}
    # 2) {'action': (T,7)} from org_features mapping back to a single key
    # 3) already {'actions': (T,7)}
    if "actions" in action_dict and isinstance(action_dict["actions"], (np.ndarray, list)):
        actions = np.asarray(action_dict["actions"], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, ...]
        return actions[..., :7]

    if "action.end.position" in action_dict:
        end = np.asarray(action_dict["action.end.position"], dtype=np.float32)
        grip = np.asarray(action_dict["action.effector.position"], dtype=np.float32)
        if end.ndim == 1:
            end = end[None, ...]
        if grip.ndim == 1:
            grip = grip[None, ...]
        if grip.shape[-1] > 1:
            grip = grip[..., :1]
        return np.concatenate([end, grip], axis=-1)

    if "action" in action_dict:
        actions = np.asarray(action_dict["action"], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, ...]
        # Prefer first 7 dims (end6 + grip1); ignore padded joint dims.
        return actions[..., :7]

    raise KeyError(
        f"cannot pack LingBot actions; keys={sorted(action_dict.keys())}"
    )


def _load_policy(checkpoint: pathlib.Path, *, use_length: int, use_compile: bool, use_bf16: bool):
    _ensure_lingbot_on_path()
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server

    eval_ws = pathlib.Path(
        os.environ.get("LINGBOT_EVAL_WS", "/root/OpenRobot/cache/lingbot_eval_ws")
    ).expanduser()
    # Loader resolves lingbotvla_cli.yaml via Path(ckpt).parent.parent.parent
    # Prefer workspace symlink layout when checkpoint is the flat HF king dir.
    ckpt = checkpoint
    linked = eval_ws / "checkpoints" / "king" / "hf_ckpt"
    if linked.is_symlink() or linked.is_dir():
        if checkpoint.resolve() == linked.resolve() or str(checkpoint.resolve()) == str(
            pathlib.Path("/root/OpenRobot/cache/lingbot_king_current").resolve()
        ):
            ckpt = linked

    os.chdir(eval_ws)
    logging.info("loading LingBot-VLA 2.0 from %s (cwd=%s)", ckpt, eval_ws)
    server = LingbotVLAv2Server(
        str(ckpt),
        use_length=use_length,
        chunk_ret=True,
        use_bf16=use_bf16,
        use_fp32=not use_bf16,
        use_compile=use_compile,
        robot_norm_path=str(
            pathlib.Path("/root/OpenRobot/cache/lingbot_king_current/training/norm_stats.json")
        ),
    )
    # Warm FeatureTransform for LIBERO (same as remote reset(robo_name=...))
    server.reset(robo_name="libero")

    def infer(observation: dict) -> dict:
        if observation.get("reset"):
            server.reset(robo_name=str(observation.get("robo_name") or "libero"))
            return {"actions": None}

        obs = {
            "observation.images.image": np.asarray(observation["observation/image"]),
            "observation.images.image2": np.asarray(observation["observation/wrist_image"]),
            "observation.state": np.asarray(observation["observation/state"], dtype=np.float32),
            "task": str(observation["prompt"]),
        }
        result = server.infer(obs)
        actions = _pack_actions(result)
        return {"actions": actions}

    return infer


async def _health_check(connection, request):
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


async def _serve(infer, host: str, port: int, action_horizon: int) -> None:
    async def handler(websocket):
        packer = msgpack_numpy.Packer()
        await websocket.send(
            packer.pack({"model_family": "lingbotvla", "action_horizon": action_horizon})
        )
        while True:
            try:
                observation = msgpack_numpy.unpackb(await websocket.recv())
                started = time.monotonic()
                result = infer(observation)
                result["server_timing"] = {
                    "infer_ms": (time.monotonic() - started) * 1000.0,
                    "batch_size": 1,
                }
                await websocket.send(packer.pack(result))
            except websockets.ConnectionClosed:
                return
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="LingBot inference error; traceback sent in previous frame",
                )
                logging.exception("inference request failed")
                return

    async with websockets.asyncio.server.serve(
        handler,
        host,
        port,
        compression=None,
        max_size=None,
        process_request=_health_check,
    ) as server:
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--use-length", type=int, default=int(os.environ.get("LINGBOT_USE_LENGTH", "50")))
    parser.add_argument(
        "--use-compile",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("LINGBOT_USE_COMPILE", "0") not in ("0", "false", "no"),
    )
    parser.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # run_eval readiness probe opens/closes a raw TCP socket; bind early.
    infer = _load_policy(
        args.checkpoint.resolve(),
        use_length=args.use_length,
        use_compile=args.use_compile,
        use_bf16=args.bf16,
    )
    logging.info("LingBot policy ready on %s:%s", args.host, args.port)
    asyncio.run(_serve(infer, args.host, args.port, action_horizon=args.use_length))


if __name__ == "__main__":
    main()
