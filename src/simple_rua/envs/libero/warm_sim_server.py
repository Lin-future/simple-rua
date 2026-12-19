#!/usr/bin/env python3
"""Persistent warm simulator server (`protocol = "simple_rua.warm_sim/v1"`).

    python -m simple_rua.envs.libero.warm_sim_server serve --socket PATH [--gpu ""] [--egl-env FILE]

Keeps `--sim-socket` episodes identical to in-process `LiberoAdapter(sim_socket=None)` episodes:
  - Instantiates a real `LiberoAdapter(sim_socket=None)` in the server process and reuses its
    loaded MuJoCo `LiberoSim` across episodes (~0.1s warm reset).
  - Forwards every `LiberoAdapter` method (`reset`, `observe_cameras`, `get_proprio`,
    `get_hand_points_tool_m`, `dry_run_ik`, `move_ee_guarded`, `move_ee_arc_guarded`,
    `push_arc_guarded`, `set_gripper`, `home`, `judge_for_reward_only`, `snapshot_judge_trace`)
    with ALL keyword arguments intact — preserving collision guards, slow zones, close-at-m,
    slip checks, link FK, gripper collision points, and runtime Ground-Truth poison guards.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pickle
import signal
import socket
import struct
import sys
import time
import traceback
from pathlib import Path
from typing import Any

SOCKET_PROTOCOL = "simple_rua.warm_sim/v1"

ALLOWED_METHODS = frozenset({
    "reset",
    "observe_cameras",
    "verify_camera_frame_mapping",
    "get_proprio",
    "get_hand_points_tool_m",
    "dry_run_ik",
    "move_ee_guarded",
    "move_ee_arc_guarded",
    "push_arc_guarded",
    "set_gripper",
    "home",
    "judge_for_reward_only",
    "snapshot_judge_trace",
    "gt_guard_stats",
    # read-only joint state, IK dry runs, joint-space move, wait
    "joints",
    "reach_check",
    "path_check",
    "move_joints_guarded",
    "hold_still",
})


def send_frame(sock: socket.socket, obj: dict[str, Any]) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def recv_frame(sock: socket.socket) -> dict[str, Any] | None:
    hdr = _recv_exact(sock, 8)
    if not hdr:
        return None
    # Detect accidental legacy JSON line client (first byte '{' = 0x7b -> huge uint64)
    if hdr[0:1] == b"{":
        raise ValueError("Received JSON text frame instead of simple_rua.warm_sim/v1 binary frame")
    (n_bytes,) = struct.unpack("!Q", hdr)
    if n_bytes > (512 << 20):
        raise ValueError(f"warm sim RPC frame too large: {n_bytes} bytes")
    body = _recv_exact(sock, n_bytes)
    if body is None or len(body) != n_bytes:
        raise EOFError("Truncated warm sim RPC frame")
    msg = pickle.loads(body)
    if not isinstance(msg, dict):
        raise ValueError(f"Expected dict RPC payload, got {type(msg).__name__}")
    return msg


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            return None if not buf else bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def _apply_env_files(gpu: str, egl_env: str | None) -> str:
    """Rendering setup before MuJoCo is imported: CPU rendering when ``gpu`` names no GPU (OSMesa, the released
    evaluation's setting, or Mesa's EGL with SIMPLE_RUA_RENDER=mesa-egl), else GPU EGL (``egl_env``: optional JSON of environment variables for the EGL libraries)."""
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(k, None)
    if str(gpu).strip().lower() in ("", "none", "cpu", "mesa", "osmesa"):
        from simple_rua import config

        # LiberoAdapter.configure_sim_env switches to OSMesa, or to Mesa's EGL with SIMPLE_RUA_RENDER=mesa-egl
        return "mesa-egl" if config.render_mode() == "mesa-egl" else "mesa"
    render_backend = "auto"
    egl_p = Path(egl_env) if egl_env else None
    if egl_p is not None and egl_p.is_file():
        from simple_rua.envs.libero import adapter as _adapter

        _adapter.EGL_ENV_JSON = egl_p
        cfg = json.loads(egl_p.read_text(encoding="utf-8"))
        for key, val in cfg.items():
            old = os.environ.get(key)
            os.environ[key] = f"{val}:{old}" if key == "LD_LIBRARY_PATH" and old else str(val)
        if "mesa" in str(cfg).lower() or cfg.get("LIBGL_ALWAYS_SOFTWARE") == "1":
            render_backend = "mesa"
    if render_backend != "mesa":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["EGL_PLATFORM"] = "device"
    return render_backend


def serve(
    *,
    socket_path: Path,
    gpu: str = "0",
    egl_env: str | None = None,
    max_episodes: int = 200,
    idle_s: float = 7200.0,
    log_path: Path | None = None,
) -> int:
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        lf = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = lf
        sys.stderr = lf

    render_backend = _apply_env_files(gpu=str(gpu), egl_env=egl_env)
    from simple_rua.envs.libero.adapter import LiberoAdapter

    adapter = LiberoAdapter(gpu=gpu, render_backend=render_backend, sim_socket=None)
    socket_path = socket_path.resolve()
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_sock = socket_path.with_name(f".{socket_path.name}.{os.getpid()}.tmp")
    with contextlib.suppress(FileNotFoundError):
        tmp_sock.unlink()
    with contextlib.suppress(FileNotFoundError):
        socket_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(tmp_sock))
    srv.listen(8)
    os.replace(tmp_sock, socket_path)
    srv.settimeout(idle_s if idle_s > 0 else None)

    stop = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    episodes_served = 0
    print(
        f"{time.strftime('%F %T')} warm_sim_server pid={os.getpid()} gpu={gpu} "
        f"backend={render_backend} ready on {socket_path}",
        flush=True,
    )

    try:
        while not stop and (max_episodes <= 0 or episodes_served < max_episodes):
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                print(f"{time.strftime('%F %T')} warm_sim_server idle timeout ({idle_s:.0f}s)", flush=True)
                break
            except OSError:
                break

            conn.settimeout(600.0)
            # Ensure GT guard depth is reset cleanly at the start of every client session
            adapter._gt_forbidden_depth = 0
            last_env_key = adapter._env_key
            try:
                while True:
                    req = recv_frame(conn)
                    if req is None:
                        break
                    op = str(req.get("op") or "")
                    if op == "hello":
                        ep_dir = req.get("episode_dir")
                        adapter.set_episode_dir(ep_dir)
                        send_frame(
                            conn,
                            {
                                "ok": True,
                                "protocol": SOCKET_PROTOCOL,
                                "pid": os.getpid(),
                                "episodes_served": episodes_served,
                            },
                        )
                    elif op == "gt_enter":
                        adapter._gt_guarded_calls += 1
                        adapter._gt_forbidden_depth += 1
                        send_frame(conn, {"ok": True, "depth": adapter._gt_forbidden_depth})
                    elif op == "gt_exit":
                        adapter._gt_forbidden_depth = max(0, adapter._gt_forbidden_depth - 1)
                        send_frame(conn, {"ok": True, "depth": adapter._gt_forbidden_depth})
                    elif op == "call":
                        method = str(req.get("method") or "")
                        if method not in ALLOWED_METHODS:
                            send_frame(conn, {"ok": False, "error": f"Forbidden method {method!r}"})
                            continue
                        c_args = list(req.get("args") or [])
                        c_kwargs = dict(req.get("kwargs") or {})
                        prev_key = adapter._env_key
                        res = getattr(adapter, method)(*c_args, **c_kwargs)
                        env_reused = False
                        if method == "reset":
                            episodes_served += 1
                            env_reused = prev_key is not None and prev_key == adapter._env_key
                        send_frame(
                            conn,
                            {
                                "ok": True,
                                "result": res,
                                "steps_used": adapter.steps_used,
                                "step_budget": adapter.step_budget,
                                "env_reused": env_reused,
                                "gt_stats": adapter.gt_guard_stats(),
                            },
                        )
                    elif op == "close":
                        adapter._gt_forbidden_depth = 0
                        send_frame(conn, {"ok": True})
                        break
                    else:
                        send_frame(conn, {"ok": False, "error": f"Unknown op {op!r}"})
            except Exception as exc:  # noqa: BLE001
                tb = traceback.format_exc()
                print(f"{time.strftime('%F %T')} warm_sim_server error: {exc}\n{tb}", flush=True)
                with contextlib.suppress(Exception):
                    send_frame(
                        conn,
                        {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "gt_stats": adapter.gt_guard_stats(),
                        },
                    )
            finally:
                adapter._gt_forbidden_depth = 0
                with contextlib.suppress(Exception):
                    conn.close()
                del last_env_key
    finally:
        with contextlib.suppress(Exception):
            srv.close()
        with contextlib.suppress(FileNotFoundError):
            socket_path.unlink()
        with contextlib.suppress(Exception):
            adapter.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Warm LiberoAdapter Unix-socket server (same results as in-process)")
    ap.add_argument("cmd", nargs="?", default="launch", choices=("launch", "serve"))
    ap.add_argument("--socket", type=Path, required=True)
    ap.add_argument("--gpu", default="", help='GPU index for EGL rendering; "" (default) renders on the CPU')
    ap.add_argument("--egl-env", default=None)
    ap.add_argument("--max-episodes", type=int, default=200)
    ap.add_argument("--idle-s", type=float, default=7200.0)
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args(argv)
    return serve(
        socket_path=args.socket,
        gpu=str(args.gpu),
        egl_env=args.egl_env,
        max_episodes=int(args.max_episodes),
        idle_s=float(args.idle_s),
        log_path=args.log,
    )


if __name__ == "__main__":
    raise SystemExit(main())
