#!/usr/bin/env python3
"""Pool of CPU-rendering warm simulator servers (`WarmSimPool`) and a standalone supervisor CLI.

Launches N persistent `simple_rua.envs.libero.warm_sim_server` processes (`protocol = "simple_rua.warm_sim/v1"`)
with `CUDA_VISIBLE_DEVICES=""` and software rendering (OSMesa, or Mesa's EGL with SIMPLE_RUA_RENDER=mesa-egl),
keeping 0 MB GPU memory and giving ~0.1 s warm
resets across LIBERO / LIBERO-PRO episodes.  Episodes connect with `--sim-socket <path>`; their results do not
depend on whether they ran warm or cold (in-process).

Use either:
  1. As a Python pool:
       with WarmSimPool(num_workers=16, sock_dir="runs/sim_socks") as pool:
           with pool.acquire() as sock_path:
               adapter = LiberoAdapter(sim_socket=sock_path)
               ...
  2. As a supervisor process:
       python -m simple_rua.envs.libero.warm_sim_pool --num-workers 16 --sock-dir runs/sim_socks
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import json
import os
import pickle
import queue
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SOCKET_PROTOCOL = "simple_rua.warm_sim/v1"
SERVER_MODULE = "simple_rua.envs.libero.warm_sim_server"
#: environment of every worker: CPU rendering through OSMesa (as in the released evaluation; Mesa's EGL with
#: SIMPLE_RUA_RENDER=mesa-egl, applied on top by config.apply_cpu_render_env), one thread per library
WORKER_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "MUJOCO_GL": "osmesa",
    "PYOPENGL_PLATFORM": "osmesa",
    "LIBGL_ALWAYS_SOFTWARE": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "LP_NUM_THREADS": "1",
}


def _send_frame(sock: socket.socket, obj: dict[str, Any]) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            return None if not buf else bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def _recv_frame(sock: socket.socket) -> dict[str, Any] | None:
    hdr = _recv_exact(sock, 8)
    if not hdr:
        return None
    (n_bytes,) = struct.unpack("!Q", hdr)
    if n_bytes > (64 << 20):
        raise ValueError(f"Unexpected frame length: {n_bytes}")
    body = _recv_exact(sock, n_bytes)
    if body is None or len(body) != n_bytes:
        raise EOFError("Truncated frame")
    msg = pickle.loads(body)
    if not isinstance(msg, dict):
        raise ValueError(f"Expected dict payload, got {type(msg).__name__}")
    return msg


def probe_sim_socket(socket_path: Path, timeout_s: float = 5.0) -> dict[str, Any] | None:
    """Verify a warm sim socket accepts `simple_rua.warm_sim/v1` `hello` + `close` cleanly.

    Does NOT increment `episodes_served` (only `reset` does). Returns the `hello` reply dict
    on success or `None` if the socket is unavailable / unhealthy.
    """
    if not socket_path.exists():
        return None
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout_s)
        sock.connect(str(socket_path))
        _send_frame(sock, {"op": "hello", "episode_dir": None})
        rep = _recv_frame(sock)
        if not isinstance(rep, dict) or not rep.get("ok") or rep.get("protocol") != SOCKET_PROTOCOL:
            return None
        with contextlib.suppress(Exception):
            _send_frame(sock, {"op": "close"})
            _recv_frame(sock)
        return rep
    except Exception:
        return None
    finally:
        with contextlib.suppress(Exception):
            sock.close()


@dataclass
class WorkerSlot:
    worker_id: int
    socket_path: Path
    log_path: Path
    proc: subprocess.Popen[bytes] | None = None
    pid: int = 0
    started_at: float = 0.0
    ready_ms: float = 0.0
    restarts: int = 0
    acquires: int = 0
    in_use: bool = False
    last_hello: dict[str, Any] = field(default_factory=dict)


class SimWorkerLease:
    """Lease handle returned by `WarmSimPool.acquire()`.

    Works both as a context manager (`with pool.acquire() as sock_path:`) and as a direct
    `os.PathLike` object (`lease = pool.acquire(); ...; pool.release(lease)`).
    """

    def __init__(self, pool: WarmSimPool, slot: WorkerSlot) -> None:
        self._pool = pool
        self._slot = slot
        self._released = False

    @property
    def worker_id(self) -> int:
        return self._slot.worker_id

    @property
    def socket_path(self) -> Path:
        return self._slot.socket_path

    @property
    def pid(self) -> int:
        return self._slot.pid

    def __fspath__(self) -> str:
        return str(self._slot.socket_path)

    def __str__(self) -> str:
        return str(self._slot.socket_path)

    def __repr__(self) -> str:
        return f"SimWorkerLease(worker_id={self.worker_id}, socket={self.socket_path}, pid={self.pid})"

    def __enter__(self) -> Path:
        return self._slot.socket_path

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release(unhealthy=exc_type is not None)

    def release(self, *, unhealthy: bool = False) -> None:
        if not self._released:
            self._released = True
            self._pool.release(self, unhealthy=unhealthy)


class WarmSimPool:
    """Thread-safe pool of CPU (OSMesa) warm simulator server processes."""

    def __init__(
        self,
        *,
        num_workers: int = 16,
        sock_dir: str | Path,
        max_episodes: int = 500,
        idle_s: float = 7200.0,
        python_bin: str = sys.executable,
        lp_num_threads: int | None = None,
        log_dir: str | Path | None = None,
        startup_timeout_s: float = 120.0,
        register_atexit: bool = True,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self.num_workers = int(num_workers)
        self.sock_dir = Path(sock_dir).resolve()
        self.max_episodes = int(max_episodes)
        self.idle_s = float(idle_s)
        self.python_bin = str(python_bin)
        self.lp_num_threads = lp_num_threads
        self.log_dir = Path(log_dir).resolve() if log_dir is not None else (self.sock_dir / "logs")
        self.startup_timeout_s = float(startup_timeout_s)

        self._lock = threading.Lock()
        self._slots: list[WorkerSlot] = []
        self._by_sock: dict[str, WorkerSlot] = {}
        self._idle: queue.Queue[WorkerSlot] = queue.Queue()
        self._started = False
        self._closed = False
        self._startup_report: dict[str, Any] = {}
        self._started_at = 0.0

        if register_atexit:
            atexit.register(self.close)

    def _build_worker_env(self) -> dict[str, str]:
        env = os.environ.copy()
        for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env.pop(k, None)
        env["NO_PROXY"] = "*"
        env["no_proxy"] = "*"

        env.update(WORKER_ENV)
        from simple_rua import config

        config.apply_cpu_render_env(env)  # OSMesa, or Mesa's EGL with SIMPLE_RUA_RENDER=mesa-egl
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if self.lp_num_threads is not None:
            if self.lp_num_threads <= 0:
                env.pop("LP_NUM_THREADS", None)
            else:
                env["LP_NUM_THREADS"] = str(int(self.lp_num_threads))
        return env

    def _terminate_proc(self, proc: subprocess.Popen[bytes] | None, grace_s: float = 3.0) -> None:
        if proc is None:
            return
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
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
        except ProcessLookupError:
            pass
        except OSError:
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=2.0)

    def _spawn_slot(self, slot: WorkerSlot, *, is_restart: bool = False) -> None:
        if slot.proc is not None:
            self._terminate_proc(slot.proc, grace_s=2.0)
            slot.proc = None
        with contextlib.suppress(FileNotFoundError):
            slot.socket_path.unlink()

        cmd = [
            self.python_bin,
            "-u",
            "-m",
            SERVER_MODULE,
            "serve",
            "--socket",
            str(slot.socket_path),
            "--gpu",
            "",
            "--max-episodes",
            str(self.max_episodes),
            "--idle-s",
            str(self.idle_s),
            "--log",
            str(slot.log_path),
        ]
        env = self._build_worker_env()
        slot.started_at = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        slot.proc = proc
        slot.pid = proc.pid
        if is_restart:
            slot.restarts += 1

    def _wait_slot_ready(self, slot: WorkerSlot, timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if slot.proc is None or slot.proc.poll() is not None:
                rc = None if slot.proc is None else slot.proc.returncode
                tail = ""
                if slot.log_path.is_file():
                    with contextlib.suppress(OSError):
                        tail = slot.log_path.read_text(encoding="utf-8", errors="replace")[-600:]
                raise RuntimeError(
                    f"Warm sim worker w{slot.worker_id:02d} exited prematurely (rc={rc}) "
                    f"before socket {slot.socket_path} became ready. Log tail:\n{tail}"
                )
            rep = probe_sim_socket(slot.socket_path, timeout_s=2.0)
            if rep is not None:
                slot.ready_ms = (time.perf_counter() - slot.started_at) * 1000.0
                slot.last_hello = rep
                return rep
            time.sleep(0.05)
        raise TimeoutError(
            f"Timed out after {timeout_s:.1f}s waiting for warm sim worker w{slot.worker_id:02d} "
            f"at {slot.socket_path}"
        )

    def start(self) -> dict[str, Any]:
        """Spawn all N workers and wait until every UNIX socket passes `hello`/`close` readiness."""
        with self._lock:
            if self._started and not self._closed:
                return dict(self._startup_report)
            self.sock_dir.mkdir(parents=True, exist_ok=True)
            self.log_dir.mkdir(parents=True, exist_ok=True)

            t0 = time.perf_counter()
            self._started_at = time.time()
            self._closed = False
            self._slots = []
            self._by_sock = {}
            while not self._idle.empty():
                with contextlib.suppress(queue.Empty):
                    self._idle.get_nowait()

            for i in range(self.num_workers):
                sock_path = self.sock_dir / f"sim_w{i:02d}.sock"
                log_path = self.log_dir / f"sim_w{i:02d}.log"
                slot = WorkerSlot(worker_id=i, socket_path=sock_path, log_path=log_path)
                self._slots.append(slot)
                self._by_sock[str(sock_path)] = slot
                self._spawn_slot(slot, is_restart=False)

        # Wait for all workers in parallel polling loop (single deadline across all N)
        deadline = time.monotonic() + self.startup_timeout_s
        pending = list(self._slots)
        try:
            while pending:
                still_pending: list[WorkerSlot] = []
                for slot in pending:
                    if slot.proc is None or slot.proc.poll() is not None:
                        rc = None if slot.proc is None else slot.proc.returncode
                        tail = ""
                        if slot.log_path.is_file():
                            with contextlib.suppress(OSError):
                                tail = slot.log_path.read_text(encoding="utf-8", errors="replace")[-600:]
                        raise RuntimeError(
                            f"Worker w{slot.worker_id:02d} died during startup (rc={rc}). Log tail:\n{tail}"
                        )
                    rep = probe_sim_socket(slot.socket_path, timeout_s=1.0)
                    if rep is not None:
                        slot.ready_ms = (time.perf_counter() - slot.started_at) * 1000.0
                        slot.last_hello = rep
                    else:
                        still_pending.append(slot)
                pending = still_pending
                if pending:
                    if time.monotonic() >= deadline:
                        names = [f"w{s.worker_id:02d}" for s in pending]
                        raise TimeoutError(
                            f"Timed out after {self.startup_timeout_s:.1f}s waiting for workers: {names}"
                        )
                    time.sleep(0.05)
        except Exception:
            self.close()
            raise

        total_ms = (time.perf_counter() - t0) * 1000.0
        ready_ms_list = sorted(s.ready_ms for s in self._slots)
        with self._lock:
            for slot in self._slots:
                self._idle.put(slot)
            self._started = True
            self._startup_report = {
                "num_workers": self.num_workers,
                "sock_dir": str(self.sock_dir),
                "max_episodes": self.max_episodes,
                "total_startup_ms": round(total_ms, 1),
                "worker_ready_min_ms": round(ready_ms_list[0], 1),
                "worker_ready_p50_ms": round(ready_ms_list[len(ready_ms_list) // 2], 1),
                "worker_ready_max_ms": round(ready_ms_list[-1], 1),
                "sockets": [str(s.socket_path) for s in self._slots],
                "pids": [s.pid for s in self._slots],
            }
            return dict(self._startup_report)

    @property
    def sockets(self) -> list[Path]:
        return [s.socket_path for s in self._slots]

    def _ensure_slot_healthy(self, slot: WorkerSlot, *, force_restart: bool = False) -> None:
        alive = (
            not force_restart
            and slot.proc is not None
            and slot.proc.poll() is None
            and slot.socket_path.exists()
        )
        if alive:
            rep = probe_sim_socket(slot.socket_path, timeout_s=3.0)
            if rep is not None:
                slot.last_hello = rep
                return
        # Dead, retired (hit max_episodes), or unresponsive -> transparent restart
        self._spawn_slot(slot, is_restart=True)
        self._wait_slot_ready(slot, timeout_s=min(60.0, self.startup_timeout_s))

    def acquire(self, timeout_s: float | None = 300.0) -> SimWorkerLease:
        """Acquire a healthy warm sim worker lease (thread-safe, auto-restarting if dead/retired)."""
        if not self._started:
            self.start()
        if self._closed:
            raise RuntimeError("WarmSimPool is closed")
        try:
            slot = self._idle.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError(f"Timed out after {timeout_s}s waiting for an idle sim worker") from exc

        try:
            if self._closed:
                self._idle.put(slot)
                raise RuntimeError("WarmSimPool was closed while acquiring worker")
            self._ensure_slot_healthy(slot, force_restart=False)
            with self._lock:
                slot.in_use = True
                slot.acquires += 1
            return SimWorkerLease(self, slot)
        except Exception:
            with self._lock:
                slot.in_use = False
            self._idle.put(slot)
            raise

    def release(self, lease_or_socket: SimWorkerLease | Path | str | int, *, unhealthy: bool = False) -> None:
        """Return a worker to the pool, restarting it transparently if it retired or crashed."""
        slot: WorkerSlot | None = None
        if isinstance(lease_or_socket, SimWorkerLease):
            slot = lease_or_socket._slot
            lease_or_socket._released = True
        elif isinstance(lease_or_socket, int):
            if 0 <= lease_or_socket < len(self._slots):
                slot = self._slots[lease_or_socket]
        else:
            slot = self._by_sock.get(str(Path(lease_or_socket).resolve())) or self._by_sock.get(str(lease_or_socket))
        if slot is None:
            raise KeyError(f"Unknown warm sim worker handle: {lease_or_socket!r}")

        with self._lock:
            if not slot.in_use:
                return  # idempotent release
            slot.in_use = False
            closed = self._closed

        if closed:
            return

        # If worker retired after max_episodes, died, or caller flagged error, restart cleanly
        need_restart = unhealthy or slot.proc is None or slot.proc.poll() is not None or not slot.socket_path.exists()
        if need_restart:
            try:
                self._ensure_slot_healthy(slot, force_restart=unhealthy)
            except Exception as exc:
                sys.stderr.write(
                    f"[WarmSimPool] warning: restart on release failed for w{slot.worker_id:02d}: {exc}\n"
                )
                sys.stderr.flush()
        self._idle.put(slot)

    def supervise_once(self) -> int:
        """Check worker PIDs and socket files without opening client sockets (safe for external-client daemon mode).

        Auto-restarts any worker whose process exited (e.g. after `max_episodes` retirement or crash)
        or whose UNIX socket file disappeared (e.g. unlinked by an external process).
        Returns the number of workers restarted.
        """
        restarted = 0
        for slot in list(self._slots):
            if self._closed:
                break
            if slot.proc is None or slot.proc.poll() is not None or not slot.socket_path.exists():
                self._spawn_slot(slot, is_restart=True)
                self._wait_slot_ready(slot, timeout_s=min(60.0, self.startup_timeout_s))
                restarted += 1
        return restarted

    def status(self) -> dict[str, Any]:
        with self._lock:
            workers = []
            for s in self._slots:
                sock_ok = s.socket_path.exists()
                alive = s.proc is not None and s.proc.poll() is None and sock_ok
                workers.append(
                    {
                        "worker_id": s.worker_id,
                        "socket": str(s.socket_path),
                        "socket_exists": sock_ok,
                        "pid": s.pid,
                        "alive": alive,
                        "in_use": s.in_use,
                        "restarts": s.restarts,
                        "acquires": s.acquires,
                        "ready_ms": round(s.ready_ms, 1),
                    }
                )
            return {
                "num_workers": self.num_workers,
                "started": self._started,
                "closed": self._closed,
                "sock_dir": str(self.sock_dir),
                "max_episodes": self.max_episodes,
                "uptime_s": round(time.time() - self._started_at, 1) if self._started_at else 0.0,
                "alive_workers": sum(1 for w in workers if w["alive"]),
                "in_use_workers": sum(1 for w in workers if w["in_use"]),
                "total_restarts": sum(w["restarts"] for w in workers),
                "workers": workers,
            }

    def close(self) -> None:
        """Terminate all spawned workers cleanly and unlink UNIX sockets."""
        with self._lock:
            if self._closed and not self._slots:
                return
            self._closed = True
            slots = list(self._slots)

        # Send SIGTERM in parallel to all worker process groups first for fast teardown
        for slot in slots:
            if slot.proc is not None and slot.proc.poll() is None:
                with contextlib.suppress(OSError):
                    os.killpg(slot.proc.pid, signal.SIGTERM)

        deadline = time.monotonic() + 5.0
        for slot in slots:
            if slot.proc is None:
                continue
            rem = max(0.0, deadline - time.monotonic())
            if rem > 0 and slot.proc.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    slot.proc.wait(timeout=rem)
            if slot.proc.poll() is None:
                with contextlib.suppress(OSError):
                    os.killpg(slot.proc.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    slot.proc.wait(timeout=2.0)
            slot.proc = None
            with contextlib.suppress(FileNotFoundError):
                slot.socket_path.unlink()

        with self._lock:
            self._started = False

    def __enter__(self) -> WarmSimPool:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _write_status_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CPU-rendering warm simulator pool supervisor (OSMesa, or Mesa EGL with SIMPLE_RUA_RENDER=mesa-egl)")
    ap.add_argument("--num-workers", type=int, default=16, help="number of concurrent warm simulator servers")
    ap.add_argument("--sock-dir", type=Path, required=True)
    ap.add_argument("--max-episodes", type=int, default=500, help="recycle worker after N episodes (0 = never)")
    ap.add_argument("--idle-s", type=float, default=7200.0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--lp-num-threads", type=int, default=None, help="override LP_NUM_THREADS (0 unsets)")
    ap.add_argument("--log-dir", type=Path, default=None)
    ap.add_argument("--status-file", type=Path, default=None)
    ap.add_argument("--pid-file", type=Path, default=None)
    ap.add_argument("--health-interval-s", type=float, default=5.0)
    ap.add_argument("--startup-timeout-s", type=float, default=120.0)
    args = ap.parse_args(argv)

    if args.pid_file:
        args.pid_file.parent.mkdir(parents=True, exist_ok=True)
        args.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    pool = WarmSimPool(
        num_workers=args.num_workers,
        sock_dir=args.sock_dir,
        max_episodes=args.max_episodes,
        idle_s=args.idle_s,
        python_bin=args.python,
        lp_num_threads=args.lp_num_threads,
        log_dir=args.log_dir,
        startup_timeout_s=args.startup_timeout_s,
        register_atexit=True,
    )

    stop_ev = threading.Event()

    def _on_sig(signum: int, _frame: Any) -> None:
        print(f"[WarmSimPool] received signal {signum}, shutting down...", flush=True)
        stop_ev.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    status_file = args.status_file or (args.sock_dir.resolve() / "pool_status.json")
    try:
        report = pool.start()
        print(
            f"[WarmSimPool] ready: {report['num_workers']} CPU-rendering workers in {report['total_startup_ms']:.1f} ms "
            f"(min={report['worker_ready_min_ms']:.1f}ms, p50={report['worker_ready_p50_ms']:.1f}ms, "
            f"max={report['worker_ready_max_ms']:.1f}ms) at {report['sock_dir']}",
            flush=True,
        )
        _write_status_atomic(status_file, pool.status())

        while not stop_ev.wait(timeout=max(0.5, float(args.health_interval_s))):
            try:
                restarted = pool.supervise_once()
                if restarted:
                    print(f"[WarmSimPool] auto-restarted {restarted} retired/dead worker(s)", flush=True)
            except Exception as exc:
                print(
                    f"[WarmSimPool] WARNING: supervise_once transient error ({type(exc).__name__}: {exc}); keeping live workers running",
                    flush=True,
                )
            _write_status_atomic(status_file, pool.status())
    finally:
        pool.close()
        with contextlib.suppress(OSError):
            status_file.unlink()
        if args.pid_file:
            with contextlib.suppress(OSError):
                if args.pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    args.pid_file.unlink()
        print("[WarmSimPool] stopped cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
