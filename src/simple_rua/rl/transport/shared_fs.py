"""Shared-filesystem transport: every node mounts the run directory at the same path.

Nothing is copied. The only extra mechanism is trainer liveness across hosts: the trainer's rank 0
rewrites ``<handshake_dir>/actor_heartbeat.json`` every few seconds (see :class:`HeartbeatWriter`), and
the orchestrator declares the trainer dead when the heartbeat counter stops advancing for
``stale_s`` seconds of its own clock (no cross-host clock comparison). When the orchestrator runs
on the trainer's host, the original PID check from ``actor_ready.json`` is used as well.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from .base import ActorDeadError

HEARTBEAT_FILENAME = "actor_heartbeat.json"


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def is_pid_alive(pid: int) -> bool:
    """Return True iff `pid` exists and is NOT a Linux zombie (`Z` / `X`)."""
    pid_i = int(pid)
    if pid_i <= 0:
        return False
    try:
        os.kill(pid_i, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False
    stat_p = Path(f"/proc/{pid_i}/stat")
    if stat_p.is_file():
        try:
            txt = stat_p.read_text(encoding="utf-8", errors="ignore")
            rp = txt.rfind(")")
            if rp != -1:
                fields = txt[rp + 1 :].split()
                if fields and fields[0] in ("Z", "X"):
                    return False
        except OSError:
            return False
    return True


class HeartbeatWriter:
    """Trainer rank 0: rewrite ``actor_heartbeat.json`` with an increasing counter every ``interval_s``."""

    def __init__(self, handshake_dir: str | Path, interval_s: float = 5.0) -> None:
        self.path = Path(handshake_dir) / HEARTBEAT_FILENAME
        self.interval_s = max(0.5, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0

    def _beat(self) -> None:
        self._seq += 1
        try:
            _atomic_write_json(
                self.path,
                {"seq": self._seq, "host": socket.gethostname(), "pid": os.getpid(), "wall_ts": time.time()},
            )
        except OSError:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._beat()
            self._stop.wait(self.interval_s)

    def start(self) -> "HeartbeatWriter":
        if self._thread is None:
            self._beat()
            self._thread = threading.Thread(target=self._run, name="actor-heartbeat", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()


class SharedFSStepChannel:
    def __init__(self, stale_s: float = 180.0) -> None:
        self.stale_s = float(stale_s)

    def read_actor_ready(self, handshake_dir: Path) -> dict[str, Any] | None:
        ready_p = Path(handshake_dir) / "actor_ready.json"
        if ready_p.is_file():
            try:
                data = json.loads(ready_p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return None

    def deliver(self, req_path: Path, eps: Sequence[dict[str, Any]], trace_dir: Path) -> float:
        return 0.0

    def wait_done(
        self,
        done_path: Path,
        *,
        timeout_s: float = 900.0,
        stop_event: threading.Event | None = None,
        actor_pids: Sequence[int] = (),
        liveness_interval_s: float = 2.0,
        dead_grace_s: float = 5.0,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        last_check = t0
        dead_since: float | None = None
        dead_pids: list[int] = []
        watched = [int(p) for p in actor_pids if int(p) > 0]
        hb_path = done_path.parent / HEARTBEAT_FILENAME
        hb_seq: Any = None
        hb_changed_at = t0
        while time.monotonic() - t0 < timeout_s:
            if done_path.is_file():
                try:
                    return json.loads(done_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError(f"Stopped while waiting for actor handshake {done_path}")
            now = time.monotonic()
            if watched and (dead_since is not None or (now - last_check) >= liveness_interval_s):
                last_check = now
                cur_dead = [p for p in watched if not is_pid_alive(p)]
                if cur_dead:
                    dead_pids = cur_dead
                    if dead_since is None:
                        dead_since = now
                    elif (now - dead_since) >= dead_grace_s:
                        raise ActorDeadError(
                            f"Resident actor PID(s) {dead_pids} exited/OOM-killed while waiting for {done_path}"
                        )
                else:
                    dead_since = None
                    dead_pids = []
            if hb_path.is_file():
                try:
                    seq = json.loads(hb_path.read_text(encoding="utf-8")).get("seq")
                except Exception:
                    seq = hb_seq
                if seq != hb_seq:
                    hb_seq = seq
                    hb_changed_at = now
                elif hb_seq is not None and (now - hb_changed_at) >= self.stale_s:
                    raise ActorDeadError(
                        f"Trainer heartbeat {hb_path} has not advanced for {now - hb_changed_at:.0f}s "
                        f"while waiting for {done_path}"
                    )
            time.sleep(0.25)
        raise TimeoutError(f"Timed out waiting for actor handshake {done_path}")


class SharedFSWeightSync:
    """Exported weights are already visible to every rollout host; all hooks are no-ops."""

    def __init__(self, log_fn=None) -> None:
        self.log_fn = log_fn

    def prepare(self) -> None:
        return None

    def submit_shard(self, local_path: Path) -> None:
        return None

    def wait_shards(self) -> float:
        return 0.0

    def finalize(self, local_target_dir: Path, n_shards: int, *, keep_n: int, total_bytes: int) -> tuple[float, float]:
        return 0.0, 0.0

    def push(self, step_dir: Path, *, keep_n: int = 1, total_bytes: int = 0) -> float:
        if not Path(step_dir).is_dir():
            raise FileNotFoundError(f"Exported weight dir {step_dir} is not visible on the shared filesystem")
        return 0.0

    def close(self) -> None:
        return None


class SharedFSTrainerFileSync:
    hosts: list[str] = []

    def push_files(self, parent_dir: Path, names: Sequence[str]) -> None:
        return None
