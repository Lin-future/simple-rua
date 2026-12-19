"""ssh transport: no shared filesystem between trainer and rollout nodes (the setup the release run used).

Moved unchanged from the release trainer and orchestrator, apart from the class wrappers at the end.
Requires password-less ssh from the orchestrator host to trainer rank 0, and from every trainer node
that writes exports to the rollout hosts. ``zstd`` or ``gzip`` on both ends speeds up the step-input
copy; plain ``tar`` is used otherwise.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .base import ActorDeadError


def atomic_write_json(path: Path, obj: Any, *, indent: int | None = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def safe_ep_filename(ep_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(ep_id).strip())
    return cleaned.strip("._") or "episode"


# ---------------------------------------------------------------------------
# Trainer -> rollout hosts: exported weights
# ---------------------------------------------------------------------------


def _push_sync_dir_to_remote_hosts(
    sync_root_p: Path,
    target_dir: Path,
    remote_hosts: Sequence[str],
    *,
    keep_n: int,
    total_bytes: int,
    log_fn: Callable[[str], None] | None = None,
    parallel_streams_per_host: int = 4,
) -> float:
    """Push `target_dir` to `remote_hosts` atomically over SSH (parallel multi-stream for large full-param exports)."""
    if not remote_hosts:
        return 0.0
    import shlex
    import subprocess

    t_rp0 = time.monotonic()
    remote_tmp = sync_root_p / f".tmp_{target_dir.name}.{os.getpid()}"
    q_root = shlex.quote(str(sync_root_p))
    q_tmp = shlex.quote(str(remote_tmp))
    q_dst = shlex.quote(str(target_dir))

    all_entries = sorted(p.name for p in target_dir.iterdir())
    use_multi_stream = (
        total_bytes >= 4 * (1024**3)
        and parallel_streams_per_host > 1
        and len(all_entries) >= 2
    )

    def _run_ssh_cmd(host: str, cmd: str, timeout_s: float = 60.0) -> None:
        proc = subprocess.run(
            [
                "ssh",
                "-o", "StrictHostKeyChecking=no",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=15",
                host,
                cmd,
            ],
            capture_output=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"SSH cmd failed host={host} rc={proc.returncode} err={proc.stderr.decode(errors='replace')[:250]}"
            )

    def _stream_files(host: str, rel_files: list[str], dest_dir_quoted: str, timeout_s: float = 300.0) -> None:
        last_err = ""
        for attempt in range(2):
            p_tar = subprocess.Popen(
                ["tar", "--warning=no-file-changed", "-cf", "-", "-C", str(target_dir), *rel_files],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert p_tar.stdout is not None
            p_ssh = subprocess.Popen(
                [
                    "ssh",
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "BatchMode=yes",
                    "-o", "ConnectTimeout=15",
                    "-c", "aes128-gcm@openssh.com",
                    host,
                    f"set -euo pipefail; tar -xf - -C {dest_dir_quoted}",
                ],
                stdin=p_tar.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            p_tar.stdout.close()
            _, err_b = p_ssh.communicate(timeout=timeout_s)
            _, tar_err = p_tar.communicate(timeout=30)
            if p_tar.returncode == 0 and p_ssh.returncode == 0:
                return
            last_err = (
                f"host={host} attempt={attempt+1} tar_rc={p_tar.returncode} ssh_rc={p_ssh.returncode} "
                f"tar_err={tar_err.decode(errors='replace')[:200]} ssh_err={err_b.decode(errors='replace')[:200]}"
            )
            time.sleep(0.5)
        raise RuntimeError(f"Remote weight-sync stream failed: {last_err}")

    def _push_one(host: str) -> None:
        if not use_multi_stream:
            remote_cmd = (
                f"set -euo pipefail; mkdir -p {q_root}; rm -rf {q_tmp}; mkdir -p {q_tmp}; "
                f"tar -xf - -C {q_tmp}; rm -rf {q_dst}; mv {q_tmp} {q_dst}; "
                f"ls -1d {q_root}/step_* 2>/dev/null | sort | head -n -{keep_n} | xargs -r rm -rf || true"
            )
            last_err = ""
            for attempt in range(2):
                p_tar = subprocess.Popen(
                    ["tar", "--warning=no-file-changed", "-cf", "-", "-C", str(target_dir), "."],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                assert p_tar.stdout is not None
                p_ssh = subprocess.Popen(
                    [
                        "ssh",
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "BatchMode=yes",
                        "-o", "ConnectTimeout=15",
                        "-c", "aes128-gcm@openssh.com",
                        host,
                        remote_cmd,
                    ],
                    stdin=p_tar.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                p_tar.stdout.close()
                _, err_b = p_ssh.communicate(timeout=300)
                _, tar_err = p_tar.communicate(timeout=30)
                if p_tar.returncode == 0 and p_ssh.returncode == 0:
                    return
                last_err = (
                    f"host={host} attempt={attempt+1} tar_rc={p_tar.returncode} ssh_rc={p_ssh.returncode} "
                    f"tar_err={tar_err.decode(errors='replace')[:200]} ssh_err={err_b.decode(errors='replace')[:200]}"
                )
                time.sleep(0.5)
            raise RuntimeError(f"Remote weight-sync push failed: {last_err}")

        # Multi-stream parallel push: prepare remote_tmp -> parallel shard streams -> atomic mv + prune
        _run_ssh_cmd(host, f"set -euo pipefail; mkdir -p {q_root}; rm -rf {q_tmp}; mkdir -p {q_tmp}")
        n_st = min(int(parallel_streams_per_host), len(all_entries))
        buckets: list[list[str]] = [[] for _ in range(n_st)]
        # Balance buckets by file size (symlinks / tiny json files have size ~0)
        sized = sorted(
            all_entries,
            key=lambda fn: -(target_dir / fn).stat().st_size if (target_dir / fn).exists() and not (target_dir / fn).is_symlink() else 0,
        )
        b_bytes = [0] * n_st
        for fn in sized:
            p_f = target_dir / fn
            sz = p_f.stat().st_size if (p_f.exists() and not p_f.is_symlink()) else 0
            j = min(range(n_st), key=lambda idx: b_bytes[idx])
            buckets[j].append(fn)
            b_bytes[j] += sz
        buckets = [b for b in buckets if b]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(buckets)) as st_ex:
            futs = [st_ex.submit(_stream_files, host, b, q_tmp, 300.0) for b in buckets]
            for fut in futs:
                fut.result()
        _run_ssh_cmd(
            host,
            f"set -euo pipefail; rm -rf {q_dst}; mv {q_tmp} {q_dst}; "
            f"ls -1d {q_root}/step_* 2>/dev/null | sort | head -n -{keep_n} | xargs -r rm -rf || true",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(remote_hosts))) as rex:
        list(rex.map(_push_one, remote_hosts))
    remote_push_s = time.monotonic() - t_rp0
    if log_fn is not None:
        gb = total_bytes / (1024**3)
        bw = gb / max(1e-3, remote_push_s) * len(remote_hosts)
        log_fn(
            f"Pushed {target_dir} ({gb:.2f} GiB) to {len(remote_hosts)} remote host(s) {list(remote_hosts)} "
            f"in {remote_push_s:.2f}s (agg={bw:.2f} GiB/s, streams/host={parallel_streams_per_host if use_multi_stream else 1})"
        )
    return remote_push_s


class _StreamingRemoteShardPusher:
    """Overlap shard-by-shard 4-stream SSH push with FSDP2 AllGather + safetensors writes.

    Lifecycle (strictly race-free):
      1. `prepare()`: creates `<sync_root>/.tmp_<step>.<pid>` on each remote host.
      2. `submit_shard(p_out)`: called right after `save_file(..., p_out)` finishes; pipes raw bytes
         via `ssh -c aes128-gcm` directly to `<remote_tmp>/<p_out.name>` in a 4-stream worker pool.
      3. `wait_shards()`: joins all in-flight shard uploads BEFORE local files are renamed.
      4. `finalize(target_dir, n_shards, keep_n, total_bytes)`: streams tiny config symlinks, renames
         remote shards to `model-0000k-of-NNNNN.safetensors`, atomically `mv`s into `target_dir`,
         and prunes old `step_*` dirs.
    """

    def __init__(
        self,
        sync_root_p: Path,
        target_dir: Path,
        remote_hosts: Sequence[str],
        *,
        parallel_streams_per_host: int = 4,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.sync_root_p = sync_root_p
        self.target_dir = target_dir
        self.remote_hosts = [h.strip() for h in remote_hosts if h.strip()]
        self.parallel_streams_per_host = max(1, int(parallel_streams_per_host))
        self.log_fn = log_fn
        self.remote_tmp = sync_root_p / f".tmp_{target_dir.name}.{os.getpid()}"
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._futs: list[concurrent.futures.Future[None]] = []
        self._futs_lock = threading.Lock()
        self._t_first_submit: float | None = None
        self._prepared = False

    def _run_ssh(self, host: str, cmd: str, timeout_s: float = 60.0) -> None:
        import subprocess

        proc = subprocess.run(
            [
                "ssh",
                "-o", "StrictHostKeyChecking=no",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=15",
                host,
                cmd,
            ],
            capture_output=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"SSH cmd failed host={host} rc={proc.returncode} err={proc.stderr.decode(errors='replace')[:250]}"
            )

    def prepare(self) -> None:
        import shlex

        if not self.remote_hosts:
            return
        q_root = shlex.quote(str(self.sync_root_p))
        q_tmp = shlex.quote(str(self.remote_tmp))
        cmd = f"set -euo pipefail; mkdir -p {q_root}; rm -rf {q_tmp}; mkdir -p {q_tmp}"
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(self.remote_hosts))) as ex:
            list(ex.map(lambda h: self._run_ssh(h, cmd, 60.0), self.remote_hosts))
        max_w = min(16, max(1, len(self.remote_hosts) * self.parallel_streams_per_host))
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_w)
        self._prepared = True

    def _push_one_shard(self, host: str, local_path: Path) -> None:
        import shlex
        import subprocess

        q_dst = shlex.quote(str(self.remote_tmp / local_path.name))
        last_err = ""
        for attempt in range(2):
            with open(local_path, "rb") as fh:
                proc = subprocess.run(
                    [
                        "ssh",
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "BatchMode=yes",
                        "-o", "ConnectTimeout=15",
                        "-c", "aes128-gcm@openssh.com",
                        host,
                        f"set -euo pipefail; cat > {q_dst}",
                    ],
                    stdin=fh,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=300.0,
                )
            if proc.returncode == 0:
                return
            last_err = (
                f"host={host} shard={local_path.name} attempt={attempt+1} rc={proc.returncode} "
                f"err={proc.stderr.decode(errors='replace')[:200]}"
            )
            time.sleep(0.5)
        raise RuntimeError(f"Streaming shard push failed: {last_err}")

    def submit_shard(self, local_path: Path) -> None:
        if not self._prepared or self._pool is None:
            return
        with self._futs_lock:
            if self._t_first_submit is None:
                self._t_first_submit = time.monotonic()
            for host in self.remote_hosts:
                self._futs.append(self._pool.submit(self._push_one_shard, host, local_path))

    def wait_shards(self) -> float:
        t0 = time.monotonic()
        with self._futs_lock:
            futs = list(self._futs)
            self._futs.clear()
        for fut in futs:
            fut.result()
        return time.monotonic() - t0

    def finalize(self, local_target_dir: Path, n_shards: int, *, keep_n: int, total_bytes: int) -> tuple[float, float]:
        import shlex
        import subprocess

        if not self._prepared:
            return 0.0, 0.0
        t_fin0 = time.monotonic()
        q_root = shlex.quote(str(self.sync_root_p))
        q_tmp = shlex.quote(str(self.remote_tmp))
        q_dst = shlex.quote(str(self.target_dir))
        non_sf = sorted(
            p.name
            for p in local_target_dir.iterdir()
            if not p.name.endswith(".safetensors")
        )
        # Rename model-00001.safetensors .. model-NNNNN.safetensors -> model-00001-of-NNNNN.safetensors
        rename_cmds = " && ".join(
            f"mv -f {shlex.quote(str(self.remote_tmp / f'model-{i:05d}.safetensors'))} "
            f"{shlex.quote(str(self.remote_tmp / f'model-{i:05d}-of-{n_shards:05d}.safetensors'))}"
            for i in range(1, n_shards + 1)
        ) or "true"
        extract_prefix = f"tar -xf - -C {q_tmp}; " if non_sf else ""
        fin_cmd = (
            f"set -euo pipefail; {extract_prefix}{rename_cmds}; "
            f"rm -rf {q_dst}; mv {q_tmp} {q_dst}; "
            f"ls -1d {q_root}/step_* 2>/dev/null | sort | head -n -{keep_n} | xargs -r rm -rf || true"
        )

        def _fin_one(host: str) -> None:
            if not non_sf:
                self._run_ssh(host, fin_cmd, 60.0)
                return
            p_tar = subprocess.Popen(
                ["tar", "--warning=no-file-changed", "-cf", "-", "-C", str(local_target_dir), *non_sf],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert p_tar.stdout is not None
            p_ssh = subprocess.Popen(
                [
                    "ssh",
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "BatchMode=yes",
                    "-o", "ConnectTimeout=15",
                    "-c", "aes128-gcm@openssh.com",
                    host,
                    fin_cmd,
                ],
                stdin=p_tar.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            p_tar.stdout.close()
            _, err_b = p_ssh.communicate(timeout=60.0)
            _, tar_err = p_tar.communicate(timeout=30.0)
            if p_tar.returncode != 0 or p_ssh.returncode != 0:
                raise RuntimeError(
                    f"Remote finalize failed host={host} tar_rc={p_tar.returncode} ssh_rc={p_ssh.returncode} "
                    f"err={err_b.decode(errors='replace')[:200]} {tar_err.decode(errors='replace')[:200]}"
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(self.remote_hosts))) as ex:
            list(ex.map(_fin_one, self.remote_hosts))
        fin_s = time.monotonic() - t_fin0
        span_s = (time.monotonic() - self._t_first_submit) if self._t_first_submit is not None else fin_s
        if self.log_fn is not None:
            gb = total_bytes / (1024**3)
            bw = gb / max(1e-3, span_s) * len(self.remote_hosts)
            self.log_fn(
                f"Stream-pushed {self.target_dir} ({gb:.2f} GiB) to {len(self.remote_hosts)} remote host(s) "
                f"{self.remote_hosts} (span={span_s:.2f}s fin={fin_s:.2f}s agg={bw:.2f} GiB/s, "
                f"streams/host={self.parallel_streams_per_host})"
            )
        return fin_s, span_s

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None



# ---------------------------------------------------------------------------
# Orchestrator <-> trainer rank 0: step handshake
# ---------------------------------------------------------------------------


def read_actor_ready(
    handshake_dir: Path,
    *,
    remote_actor_host: str = "",
    timeout_s: float = 15.0,
) -> dict[str, Any] | None:
    """Read `actor_ready.json` from remote actor host (when configured) or local `handshake_dir`."""
    ready_p = handshake_dir / "actor_ready.json"
    if remote_actor_host:
        ready_q = shlex.quote(str(ready_p))
        ssh_opts = [
            "-o", "StrictHostKeyChecking=no",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=8",
        ]
        try:
            proc = subprocess.run(
                ["ssh", *ssh_opts, remote_actor_host, f"if [ -f {ready_q} ]; then cat {ready_q}; fi"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                if isinstance(data, dict):
                    with contextlib.suppress(OSError):
                        atomic_write_json(ready_p, data)
                    return data
        except Exception:
            pass
    if ready_p.is_file():
        try:
            data = json.loads(ready_p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return None


_IMG_SHA_LIST_RE = re.compile(r'"image_sha256s"\s*:\s*\[([^\]]*)\]')
_HEX_SHA_RE = re.compile(r'"([0-9a-fA-F]{16,128})"')
_REMOTE_SYNCED_IMAGES_LOCK = threading.Lock()
_REMOTE_SYNCED_IMAGES: dict[tuple[str, str], dict[str, float]] = {}
_REMOTE_SYNCED_IMAGE_TTL_S = 1200.0  # 20 min TTL (< Train 90m prune & Guard 25m emerg) so recurring t=0 PNGs refresh cleanly
_REMOTE_COMPRESSOR_LOCK = threading.Lock()
_REMOTE_COMPRESSOR_CACHE: dict[str, str] = {}


def _detect_remote_stream_compressor(remote_host: str) -> str:
    """Detect fastest stream compressor available on BOTH local and remote host: 'zstd' > 'gzip' > 'none'."""
    with _REMOTE_COMPRESSOR_LOCK:
        cached = _REMOTE_COMPRESSOR_CACHE.get(remote_host)
    if cached is not None:
        return cached
    has_local_zstd = shutil.which("zstd") is not None
    has_local_gzip = shutil.which("gzip") is not None
    if not has_local_zstd and not has_local_gzip:
        with _REMOTE_COMPRESSOR_LOCK:
            _REMOTE_COMPRESSOR_CACHE[remote_host] = "none"
        return "none"
    probe_cmd = (
        'echo "z=$(command -v zstd >/dev/null 2>&1 && echo 1 || echo 0) '
        'g=$(command -v gzip >/dev/null 2>&1 && echo 1 || echo 0)"'
    )
    try:
        proc = subprocess.run(
            [
                "ssh",
                "-o", "StrictHostKeyChecking=no",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=8",
                remote_host,
                probe_cmd,
            ],
            capture_output=True,
            text=True,
            timeout=12.0,
            check=False,
        )
        if proc.returncode == 0:
            out = (proc.stdout or "").strip()
            has_remote_zstd = "z=1" in out
            has_remote_gzip = "g=1" in out
            if has_local_zstd and has_remote_zstd:
                chosen = "zstd"
            elif has_local_gzip and has_remote_gzip:
                chosen = "gzip"
            else:
                chosen = "none"
            with _REMOTE_COMPRESSOR_LOCK:
                _REMOTE_COMPRESSOR_CACHE[remote_host] = chosen
            return chosen
    except Exception:
        pass
    return "none"


def _extract_tito_image_shas_fast(tito_path: str) -> set[str]:
    """Fast scan of unique `image_sha256s` from a `.tito.jsonl` trace without parsing massive top_logprobs JSON."""
    shas: set[str] = set()
    try:
        with open(tito_path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"image_sha256s"' not in line:
                    continue
                matched_any = False
                for m in _IMG_SHA_LIST_RE.finditer(line):
                    matched_any = True
                    for sm in _HEX_SHA_RE.finditer(m.group(1)):
                        shas.add(sm.group(1))
                if not matched_any:
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    for sha in row.get("image_sha256s") or ():
                        if sha:
                            shas.add(str(sha))
    except OSError:
        pass
    return shas


def _collect_remote_sync_paths_split(
    eps: Sequence[dict[str, Any]],
    trace_dir: Path,
    *,
    skip_images: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Collect (all_rel_paths, new_image_rel_paths) relative to `/` required by a remote Actor for `eps`.

    Uses parallel regex scanning (avoiding single-thread json.loads on 10MB+ logprob rows) and skips
    content-addressed PNG images already present in `skip_images`.
    """
    non_img_paths: set[str] = set()
    tito_paths: list[str] = []
    images_dir = trace_dir / "images"
    for ep in eps:
        ep_dir_s = str(ep.get("ep_dir") or "").strip()
        if ep_dir_s and os.path.isdir(ep_dir_s):
            ep_p = Path(ep_dir_s)
            for fn in ("result.json", "strict_audit.json", "verb_trace.jsonl", "judge_trace.jsonl", "table_frame_audit.json"):
                fp = ep_p / fn
                if fp.is_file():
                    non_img_paths.add(str(fp).lstrip("/"))
        tito_s = str(ep.get("tito_path") or "").strip()
        if not tito_s and ep.get("ep_id"):
            tito_s = str(trace_dir / f"{safe_ep_filename(str(ep['ep_id']))}.tito.jsonl")
        if tito_s and os.path.isfile(tito_s):
            non_img_paths.add(tito_s.lstrip("/"))
            tito_paths.append(tito_s)

    all_shas: set[str] = set()
    if len(tito_paths) >= 8:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(tito_paths))) as ex:
            for sha_set in ex.map(_extract_tito_image_shas_fast, tito_paths):
                all_shas.update(sha_set)
    else:
        for tp in tito_paths:
            all_shas.update(_extract_tito_image_shas_fast(tp))

    new_img_paths: set[str] = set()
    skip_set = skip_images or set()
    for sha in all_shas:
        img_p = images_dir / f"{sha}.png"
        rel = str(img_p).lstrip("/")
        if rel in skip_set:
            continue
        if img_p.is_file():
            new_img_paths.add(rel)

    all_rel = sorted(non_img_paths | new_img_paths)
    return all_rel, sorted(new_img_paths)


def _collect_remote_sync_paths(
    eps: Sequence[dict[str, Any]],
    trace_dir: Path,
) -> list[str]:
    """Collect absolute file/dir paths (relative to `/`) required by a remote Actor for `eps`."""
    all_rel, _ = _collect_remote_sync_paths_split(eps, trace_dir)
    return all_rel


def _sync_batch_to_remote_actor(
    *,
    remote_host: str,
    req_path: Path,
    eps: Sequence[dict[str, Any]],
    trace_dir: Path,
) -> float:
    """Fast compressed `tar | zstd/gzip | ssh -c aes128-gcm` transfer of batch traces, incremental CAS images, and atomic batch JSON."""
    t0 = time.monotonic()
    cache_key = (str(remote_host), str(trace_dir))
    now_m = time.monotonic()
    with _REMOTE_SYNCED_IMAGES_LOCK:
        raw_cache = _REMOTE_SYNCED_IMAGES.get(cache_key)
        if isinstance(raw_cache, dict):
            fresh_map = {k: ts for k, ts in raw_cache.items() if (now_m - ts) < _REMOTE_SYNCED_IMAGE_TTL_S}
            _REMOTE_SYNCED_IMAGES[cache_key] = fresh_map
            known_imgs = set(fresh_map.keys())
        elif isinstance(raw_cache, set):
            # Backwards compatibility if tests inject a set directly
            known_imgs = set(raw_cache)
        else:
            known_imgs = set()

    rel_paths, new_img_paths = _collect_remote_sync_paths_split(eps, trace_dir, skip_images=known_imgs)
    hs_dir = str(req_path.parent)
    # Hidden temp sibling prevents Actor's `step_*_batch.json` glob from reading before tar extraction finishes!
    req_tmp_local = req_path.with_name(f".{req_path.name}.tmp.{os.getpid()}")
    shutil.copy2(str(req_path), str(req_tmp_local))
    req_tmp_rel = str(req_tmp_local).lstrip("/")

    all_with_req = [*rel_paths, req_tmp_rel]
    common = os.path.commonpath(["/" + p for p in all_with_req]) if all_with_req else "/"
    if common != "/" and not os.path.isdir(common):
        common = os.path.dirname(common)
    if common != "/":
        src_root = common
        trimmed = [os.path.relpath("/" + p, common) for p in all_with_req]
    else:
        src_root = "/"
        trimmed = all_with_req

    flist = req_path.with_suffix(f".tar_files.{os.getpid()}.txt")
    flist.write_text("\n".join(trimmed) + "\n", encoding="utf-8")
    q_root = shlex.quote(src_root)
    q_hs = shlex.quote(hs_dir)
    q_tmp = shlex.quote(str(req_tmp_local))
    q_dst = shlex.quote(str(req_path))
    primary_comp = _detect_remote_stream_compressor(remote_host)

    try:
        last_err = ""
        for attempt in range(2):
            comp_mode = primary_comp if attempt == 0 else "none"
            if comp_mode == "zstd":
                comp_argv: list[str] | None = ["zstd", "-T4", "-1", "-q", "-c"]
                unpack_pipe = f"zstd -dc | tar -xmf - -C {q_root}"
            elif comp_mode == "gzip":
                comp_argv = ["gzip", "-1", "-c"]
                unpack_pipe = f"gzip -dc | tar -xmf - -C {q_root}"
            else:
                comp_argv = None
                unpack_pipe = f"tar -xmf - -C {q_root}"
            remote_cmd = f"set -euo pipefail; mkdir -p {q_root} {q_hs}; {unpack_pipe}; mv -f {q_tmp} {q_dst}"

            p_tar = subprocess.Popen(
                ["tar", "--warning=no-file-changed", "-cf", "-", "-C", src_root, "-T", str(flist)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert p_tar.stdout is not None
            p_comp: subprocess.Popen[bytes] | None = None
            if comp_argv is not None:
                p_comp = subprocess.Popen(
                    comp_argv,
                    stdin=p_tar.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                p_tar.stdout.close()
                assert p_comp.stdout is not None
                ssh_stdin = p_comp.stdout
            else:
                ssh_stdin = p_tar.stdout
            p_ssh = subprocess.Popen(
                [
                    "ssh",
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "BatchMode=yes",
                    "-o", "ConnectTimeout=15",
                    "-c", "aes128-gcm@openssh.com",
                    remote_host,
                    remote_cmd,
                ],
                stdin=ssh_stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            ssh_stdin.close()
            _, err_b = p_ssh.communicate(timeout=180.0)
            comp_rc = 0
            comp_err = b""
            if p_comp is not None:
                _, comp_err = p_comp.communicate(timeout=30.0)
                comp_rc = int(p_comp.returncode or 0)
            _, tar_err = p_tar.communicate(timeout=30.0)
            if p_tar.returncode == 0 and comp_rc == 0 and p_ssh.returncode == 0:
                if new_img_paths:
                    ts_ok = time.monotonic()
                    with _REMOTE_SYNCED_IMAGES_LOCK:
                        entry = _REMOTE_SYNCED_IMAGES.get(cache_key)
                        if not isinstance(entry, dict):
                            entry = {}
                            _REMOTE_SYNCED_IMAGES[cache_key] = entry
                        for np in new_img_paths:
                            entry[np] = ts_ok
                return round(time.monotonic() - t0, 3)
            last_err = (
                f"host={remote_host} attempt={attempt+1} comp={comp_mode} "
                f"tar_rc={p_tar.returncode} comp_rc={comp_rc} ssh_rc={p_ssh.returncode} "
                f"tar_err={tar_err.decode(errors='replace')[:200]} "
                f"comp_err={comp_err.decode(errors='replace')[:120]} "
                f"ssh_err={err_b.decode(errors='replace')[:200]}"
            )
            if attempt == 0 and comp_mode != "none":
                with _REMOTE_COMPRESSOR_LOCK:
                    _REMOTE_COMPRESSOR_CACHE.pop(remote_host, None)
            time.sleep(0.5)
        raise RuntimeError(f"Remote batch tar|ssh sync failed: {last_err}")
    finally:
        with contextlib.suppress(OSError):
            flist.unlink()
        with contextlib.suppress(OSError):
            req_tmp_local.unlink()


def _build_remote_liveness_cmd(ready_p: Path) -> str:
    """Build a POSIX-safe remote Python command that checks ONLY Node-0 `local_pids` (fallback `pids`/`pid`)."""
    py_script = (
        "import json,os,sys\n"
        "p=sys.argv[1]\n"
        "d=json.load(open(p)) if os.path.isfile(p) else {}\n"
        "raw=d.get('local_pids') or d.get('pids') or ([d.get('pid')] if d.get('pid') else [])\n"
        "pids=[int(x) for x in raw if x is not None and int(x)>0]\n"
        "def alive(x):\n"
        "  try:\n"
        "    return 'State:\\tZ' not in open(f'/proc/{x}/status').read()\n"
        "  except OSError:\n"
        "    return False\n"
        "dead=[x for x in pids if not alive(x)]\n"
        "print('ALIVE' if not dead else f'DEAD:{dead}')\n"
    )
    return f"python3 -c {shlex.quote(py_script)} {shlex.quote(str(ready_p))}"


def wait_for_remote_done(
    remote_host: str,
    done_path: Path,
    *,
    timeout_s: float = 900.0,
    stop_event: threading.Event | None = None,
    poll_interval_s: float = 0.5,
    liveness_interval_s: float = 12.0,
    dead_grace_s: float = 15.0,
) -> dict[str, Any]:
    """Poll a remote Actor host for `done_path`, mirror it locally, and check remote Actor liveness."""
    t0 = time.monotonic()
    last_live_check = t0
    dead_since: float | None = None
    ssh_opts = [
        "-o", "StrictHostKeyChecking=no",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=8",
    ]
    ready_p = done_path.parent / "actor_ready.json"
    done_q = shlex.quote(str(done_path))
    live_cmd = _build_remote_liveness_cmd(ready_p)

    while time.monotonic() - t0 < timeout_s:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError(f"Stopped while waiting for remote actor handshake {done_path}")
        proc = subprocess.run(
            ["ssh", *ssh_opts, remote_host, f"if [ -f {done_q} ]; then cat {done_q}; fi"],
            capture_output=True,
            text=True,
            timeout=25.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, dict):
                    atomic_write_json(done_path, parsed)
                    return parsed
            except Exception:
                pass
        now = time.monotonic()
        if dead_since is not None or (now - last_live_check) >= liveness_interval_s:
            last_live_check = now
            lproc = subprocess.run(
                ["ssh", *ssh_opts, remote_host, live_cmd],
                capture_output=True,
                text=True,
                timeout=20.0,
                check=False,
            )
            out_s = (lproc.stdout or "").strip()
            if lproc.returncode == 0 and out_s.startswith("DEAD:"):
                if dead_since is None:
                    dead_since = now
                elif (now - dead_since) >= dead_grace_s:
                    raise ActorDeadError(
                        f"Remote actor on {remote_host} ({out_s}) exited/OOM-killed while waiting for {done_path}"
                    )
            else:
                dead_since = None
        time.sleep(poll_interval_s)
    raise TimeoutError(f"Timed out waiting for remote actor handshake {remote_host}:{done_path}")



# ---------------------------------------------------------------------------
# Trainer rank 0 -> other trainer nodes: trace images
# ---------------------------------------------------------------------------


def push_files_to_hosts(parent_dir: Path, names: Sequence[str], hosts: Sequence[str]) -> None:
    """``tar | ssh`` the files ``names`` (relative to ``parent_dir``) to the same directory on every host."""
    uniq_names = sorted(set(names))
    if not uniq_names or not hosts:
        return
    q_dir = shlex.quote(str(parent_dir))
    flist_p = parent_dir / f".sync_imgs_{os.getpid()}_{int(time.time() * 1000)}.txt"
    flist_p.write_text("\n".join(uniq_names) + "\n", encoding="utf-8")

    def _push_imgs(host: str) -> None:
        p_tar = subprocess.Popen(
            ["tar", "-cf", "-", "-C", str(parent_dir), "-T", str(flist_p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert p_tar.stdout is not None
        p_ssh = subprocess.Popen(
            [
                "ssh",
                "-o", "StrictHostKeyChecking=no",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=15",
                "-c", "aes128-gcm@openssh.com",
                host,
                f"set -euo pipefail; mkdir -p {q_dir}; tar -xmf - -C {q_dir}",
            ],
            stdin=p_tar.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        p_tar.stdout.close()
        _, err_b = p_ssh.communicate(timeout=120)
        _, tar_err = p_tar.communicate(timeout=30)
        if p_tar.returncode != 0 or p_ssh.returncode != 0:
            raise RuntimeError(
                f"Failed syncing {len(uniq_names)} CAS images to train worker {host}: "
                f"tar_rc={p_tar.returncode} ssh_rc={p_ssh.returncode} "
                f"err={err_b.decode(errors='replace')[:200]} {tar_err.decode(errors='replace')[:200]}"
            )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(hosts))) as ex:
            list(ex.map(_push_imgs, hosts))
    finally:
        with contextlib.suppress(OSError):
            flist_p.unlink()


# ---------------------------------------------------------------------------
# Interface wrappers (see transport.base)
# ---------------------------------------------------------------------------


class SSHStepChannel:
    def __init__(self, remote_actor_host: str) -> None:
        self.remote_actor_host = str(remote_actor_host)

    def read_actor_ready(self, handshake_dir: Path) -> dict[str, Any] | None:
        return read_actor_ready(Path(handshake_dir), remote_actor_host=self.remote_actor_host)

    def deliver(self, req_path: Path, eps: Sequence[dict[str, Any]], trace_dir: Path) -> float:
        return _sync_batch_to_remote_actor(
            remote_host=self.remote_actor_host, req_path=req_path, eps=eps, trace_dir=trace_dir
        )

    def wait_done(
        self,
        done_path: Path,
        *,
        timeout_s: float = 900.0,
        stop_event: threading.Event | None = None,
        actor_pids: Sequence[int] = (),
        dead_grace_s: float = 15.0,
    ) -> dict[str, Any]:
        # PIDs live on the remote host; liveness is checked there (``_build_remote_liveness_cmd``).
        # The release orchestrator used the function default grace (15 s) on this path.
        return wait_for_remote_done(
            self.remote_actor_host,
            done_path,
            timeout_s=timeout_s,
            stop_event=stop_event,
        )


class SSHWeightSync(_StreamingRemoteShardPusher):
    """Streams each exported shard to ``remote_hosts`` while the trainer keeps gathering tensors."""

    def __init__(
        self,
        remote_hosts: Sequence[str],
        *,
        sync_root: str | Path | None = None,
        target_dir: str | Path | None = None,
        streams_per_host: int = 4,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self._hosts_init = [h.strip() for h in remote_hosts if h.strip()]
        self._streams_init = max(1, int(streams_per_host))
        self._log_init = log_fn
        if sync_root is not None and target_dir is not None:
            self.bind(sync_root, target_dir)

    def bind(self, sync_root: str | Path, target_dir: str | Path) -> "SSHWeightSync":
        super().__init__(
            Path(sync_root),
            Path(target_dir),
            self._hosts_init,
            parallel_streams_per_host=self._streams_init,
            log_fn=self._log_init,
        )
        return self

    def push(self, step_dir: Path, *, keep_n: int = 1, total_bytes: int = 0) -> float:
        """One-call push of a complete ``step_dir`` (non-streaming path)."""
        step_dir = Path(step_dir)
        if total_bytes <= 0:
            total_bytes = sum(p.stat().st_size for p in step_dir.iterdir() if p.is_file())
        return _push_sync_dir_to_remote_hosts(
            step_dir.parent,
            step_dir,
            self._hosts_init,
            keep_n=keep_n,
            total_bytes=total_bytes,
            log_fn=self._log_init,
            parallel_streams_per_host=self._streams_init,
        )


class SSHTrainerFileSync:
    def __init__(self, hosts: Sequence[str]) -> None:
        self.hosts = [h.strip() for h in hosts if h.strip()]

    def push_files(self, parent_dir: Path, names: Sequence[str]) -> None:
        push_files_to_hosts(Path(parent_dir), names, self.hosts)
