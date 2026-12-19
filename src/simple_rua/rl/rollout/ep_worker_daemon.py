"""HTTP episode worker: runs rollout episodes on a node other than the orchestrator's.

Usage: ``python -m simple_rua.rl.rollout.ep_worker_daemon --port 18980 --sim-sock-dir <dir> --work-root <dir>``

Runs next to a local warm simulator pool (``python -m simple_rua.envs.libero.warm_sim_pool``) so that the
simulator RAM and the episode processes' CPU load are spread over several nodes. The orchestrator sends
``POST /run_episode {"ep_id", "cmd", "timeout_s"}``; ``cmd`` is the full episode command line
(``[<python>, "-m", "simple_rua.harness.episode", ...]``). The daemon rewrites ``--out`` to a local work
directory and ``--sim-socket`` to a locally leased warm simulator socket (exclusive lease; when none is
free the episode runs its own in-process simulator), runs the episode, and returns the compact episode
output directory (``result.json``, ``strict_audit.json``, ``verb_trace.jsonl``, ``judge_trace.jsonl``,
``events.jsonl`` ...) as a base64 gzipped tar in the JSON response (``files_tar_gz_b64``), then deletes the
local copy. Other endpoints: ``GET /health``, ``POST /kill_episode {"ep_id", "reason"}``, ``POST /kill_all``.

All LLM traffic still goes through the TITO proxy on the rollout master (so ``.tito.jsonl`` traces and
image files are written there), and SAM3 traffic goes to the SAM3 servers named in the command.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import os
import queue
import shutil
import signal
import subprocess
import tarfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

#: CPU rendering through OSMesa with one thread per numeric library (the released rollout setting).
OSMESA_ENV = {
    "MUJOCO_GL": "osmesa",
    "PYOPENGL_PLATFORM": "osmesa",
    "LIBGL_ALWAYS_SOFTWARE": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "LP_NUM_THREADS": "1",
}


def _build_osmesa_env(
    *,
    libero_config_path: str = "",
    libero_pro_asset_path: str = "",
    mesa_env_path: Path | None = None,
    lp_num_threads: int = 1,
) -> dict[str, str]:
    env = dict(os.environ)
    for pk in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(pk, None)
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(OSMESA_ENV)
    env["LP_NUM_THREADS"] = str(max(1, int(lp_num_threads)))
    env["PYTHONUNBUFFERED"] = "1"
    if str(libero_config_path or "").strip():
        env["LIBERO_CONFIG_PATH"] = str(libero_config_path).strip()
    if str(libero_pro_asset_path or "").strip():
        env["LIBERO_PRO_ASSET_PATH"] = str(libero_pro_asset_path).strip()
    if mesa_env_path and mesa_env_path.is_file():
        try:
            extra = json.loads(mesa_env_path.read_text(encoding="utf-8"))
            if isinstance(extra, dict):
                for k, v in extra.items():
                    env[str(k)] = str(v)
        except Exception:
            pass
    return env


class RemoteEpWorkerState:
    def __init__(
        self,
        *,
        sim_sock_dir: Path,
        work_root: Path,
        osmesa_env: dict[str, str],
    ) -> None:
        self.sim_sock_dir = sim_sock_dir
        self.work_root = work_root
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.osmesa_env = osmesa_env
        self._lock = threading.Lock()
        self._procs: dict[str, dict[str, Any]] = {}
        self._known_socks: set[str] = set()
        self._sock_q: queue.Queue[str] = queue.Queue()
        self._warm_checkouts: int = 0
        self._cold_overflow: int = 0
        self._completed: int = 0
        self._killed: int = 0
        self._refresh_socks()

    def _list_socks(self) -> list[str]:
        if not self.sim_sock_dir.is_dir():
            return []
        return sorted(str(p) for p in self.sim_sock_dir.glob("sim_w*.sock"))

    def _refresh_socks(self) -> int:
        socks = self._list_socks()
        with self._lock:
            for s in socks:
                if s not in self._known_socks:
                    self._known_socks.add(s)
                    self._sock_q.put(s)
            return len(self._known_socks)

    def _acquire_sock(self) -> str:
        """Exclusive hybrid checkout: lease a live idle warm socket if free, else '' (cold OSMesa)."""
        self._refresh_socks()
        while True:
            try:
                sock = self._sock_q.get_nowait()
            except queue.Empty:
                with self._lock:
                    self._cold_overflow += 1
                return ""
            if sock and Path(sock).exists():
                with self._lock:
                    self._warm_checkouts += 1
                return sock
            # Socket was unlinked (e.g. WarmSimPool worker recycle): discard so _refresh_socks re-registers it!
            if sock:
                with self._lock:
                    self._known_socks.discard(sock)

    def _release_sock(self, sock: str) -> None:
        if not sock:
            return
        if Path(sock).exists():
            self._sock_q.put(sock)
        else:
            with self._lock:
                self._known_socks.discard(sock)

    def _terminate_proc(self, proc: subprocess.Popen[str], grace_s: float = 2.0) -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            with contextlib.suppress(OSError):
                proc.terminate()
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.05)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            with contextlib.suppress(OSError):
                proc.kill()

    def kill_episode(self, ep_id: str, reason: str = "stale_lag") -> bool:
        with self._lock:
            entry = self._procs.get(ep_id)
            if entry is None:
                return False
            entry["killed_reason"] = reason
            proc = entry["proc"]
        self._terminate_proc(proc, grace_s=2.0)
        with self._lock:
            self._killed += 1
        return True

    def kill_all(self, reason: str = "shutdown") -> int:
        with self._lock:
            items = list(self._procs.items())
            for _, entry in items:
                entry["killed_reason"] = reason
        for _, entry in items:
            self._terminate_proc(entry["proc"], grace_s=2.0)
        return len(items)

    def run_episode(self, req: dict[str, Any]) -> dict[str, Any]:
        ep_id = str(req.get("ep_id") or "")
        raw_cmd = list(req.get("cmd") or [])
        timeout_s = float(req.get("timeout_s") or 1800.0)
        if not ep_id or not raw_cmd:
            return {"ok": False, "error": "missing ep_id or cmd"}

        local_out = self.work_root / ep_id
        if local_out.exists():
            shutil.rmtree(local_out, ignore_errors=True)
        local_out.mkdir(parents=True, exist_ok=True)

        # Rewrite `--out` and `--sim-socket` to local paths (exclusive hybrid lease!)
        local_sock = self._acquire_sock()
        cmd: list[str] = []
        i = 0
        replaced_sock = False
        while i < len(raw_cmd):
            tok = str(raw_cmd[i])
            if tok == "--out" and i + 1 < len(raw_cmd):
                cmd.extend(["--out", str(local_out)])
                i += 2
                continue
            if tok == "--sim-socket" and i + 1 < len(raw_cmd):
                if local_sock:
                    cmd.extend(["--sim-socket", local_sock])
                    replaced_sock = True
                i += 2
                continue
            cmd.append(tok)
            i += 1
        if local_sock and not replaced_sock:
            cmd.extend(["--sim-socket", local_sock])

        t0 = time.monotonic()
        stdout_s = ""
        stderr_s = ""
        timed_out = False
        killed_reason: str | None = None
        rc = -1
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=self.osmesa_env,
                start_new_session=True,
            )
            entry: dict[str, Any] = {"proc": proc, "killed_reason": None, "t0": t0}
            with self._lock:
                self._procs[ep_id] = entry
            try:
                try:
                    stdout_s, stderr_s = proc.communicate(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    if entry["killed_reason"] is None:
                        entry["killed_reason"] = "timeout"
                    self._terminate_proc(proc, grace_s=2.0)
                    with contextlib.suppress(Exception):
                        stdout_s, stderr_s = proc.communicate(timeout=2.0)
            finally:
                with self._lock:
                    self._procs.pop(ep_id, None)
                    self._completed += 1
            killed_reason = entry.get("killed_reason")
            rc = proc.returncode if proc.returncode is not None else -1
        finally:
            self._release_sock(local_sock)
        tar_b64 = ""
        if not timed_out and killed_reason is None and local_out.is_dir():
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tf:
                for p in sorted(local_out.rglob("*")):
                    if p.is_file():
                        rel = p.relative_to(local_out)
                        tf.add(str(p), arcname=str(rel))
            tar_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        shutil.rmtree(local_out, ignore_errors=True)
        return {
            "ok": True,
            "ep_id": ep_id,
            "returncode": rc,
            "timed_out": timed_out,
            "killed_reason": killed_reason,
            "wall_s": round(time.monotonic() - t0, 3),
            "stdout": stdout_s[-16384:],
            "stderr": stderr_s[-8192:],
            "files_tar_gz_b64": tar_b64,
        }

    def health(self) -> dict[str, Any]:
        self._refresh_socks()
        with self._lock:
            n_inf = len(self._procs)
            comp = self._completed
            killed = self._killed
            warm_chk = self._warm_checkouts
            cold_ov = self._cold_overflow
        return {
            "ok": True,
            "warm_socks": len(self._list_socks()),
            "warm_socks_idle": self._sock_q.qsize(),
            "inflight": n_inf,
            "completed": comp,
            "killed": killed,
            "warm_checkouts": warm_chk,
            "cold_overflow": cold_ov,
        }


def make_handler(state: RemoteEpWorkerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(HTTPStatus.OK, state.health())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            path = self.path.rstrip("/")
            if path == "/run_episode":
                res = state.run_episode(req)
                self._send_json(HTTPStatus.OK, res)
                return
            if path == "/kill_episode":
                ok = state.kill_episode(str(req.get("ep_id") or ""), str(req.get("reason") or "stale_lag"))
                self._send_json(HTTPStatus.OK, {"ok": True, "killed": ok})
                return
            if path == "/kill_all":
                n = state.kill_all(str(req.get("reason") or "shutdown"))
                self._send_json(HTTPStatus.OK, {"ok": True, "killed_count": n})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HTTP episode worker daemon for multi-node rollout")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18980)
    ap.add_argument("--sim-sock-dir", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument(
        "--libero-config-path",
        default=os.environ.get("LIBERO_CONFIG_PATH", ""),
        help="folder holding LIBERO's config.yaml, exported to episodes as LIBERO_CONFIG_PATH (default: $LIBERO_CONFIG_PATH; unset = not exported)",
    )
    ap.add_argument(
        "--libero-pro-asset-path",
        default=os.environ.get("LIBERO_PRO_ASSET_PATH", ""),
        help="LIBERO-PRO asset folder, exported as LIBERO_PRO_ASSET_PATH (default: $LIBERO_PRO_ASSET_PATH; unset = not exported)",
    )
    ap.add_argument("--mesa-env", type=Path, default=None, help="optional JSON of extra environment variables for episodes")
    ap.add_argument("--lp-num-threads", type=int, default=1)
    args = ap.parse_args(argv)

    osmesa_env = _build_osmesa_env(
        libero_config_path=args.libero_config_path,
        libero_pro_asset_path=args.libero_pro_asset_path,
        mesa_env_path=args.mesa_env,
        lp_num_threads=args.lp_num_threads,
    )
    state = RemoteEpWorkerState(
        sim_sock_dir=args.sim_sock_dir,
        work_root=args.work_root,
        osmesa_env=osmesa_env,
    )
    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"[ep_worker_daemon] listening on http://{args.host}:{args.port} "
        f"(sim_sock_dir={args.sim_sock_dir}, warm_socks={state.health()['warm_socks']})",
        flush=True,
    )

    def _sig(_signum: int, _frame: Any) -> None:
        state.kill_all("shutdown")
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    try:
        srv.serve_forever()
    finally:
        state.kill_all("shutdown")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
