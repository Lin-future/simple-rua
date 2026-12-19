#!/usr/bin/env python3
"""RUPO orchestrator: asynchronous rollout + training-step dispatch for Simple-RUA.

Decoupled producer-consumer loop: rollout workers keep running episodes against the SGLang
servers (through the TITO proxy) while the resident FSDP2 trainer trains on completed groups.

Key mechanisms:
  1. 4-tier rolling-window (W=24) pair-level GRESO (``PairYieldTracker``) over
     ``(task, init_state)`` pairs:
       - Tier 1, saturated (``p >= 0.90`` and ``n >= 16``): pure probe ``G_sat = 3`` plus a 10%
         periodic ``G = 8`` health recheck; a probe never enters training, any probe failure
         re-queues a full same-version ``G = 8`` group.
       - Tier 2, learnable (``0.25 < p < 0.90`` or ``n < 4``): full ``G_mid`` upfront.
       - Tier 3, low win rate (``0 < p <= 0.25``): ``G_low`` groups, capped per batch by
         ``--max-low-groups-per-batch``.
       - Tier 4, dead (``p == 0`` with ``n >= 16``): shared icebreaker budget
         (``--greso-zero-budget-frac``), exponential backoff after repeated all-fail rounds.
  2. ``CarryBuffer`` + ``supply_budget`` throttling: groups completed under older policies are kept
     up to ``--max-policy-lag`` versions; sampling is throttled so buffered + in-flight supply stays at
     about ``--supply-batches`` training batches.
  3. Stale kill and process registry: every episode subprocess runs in its own session; episodes
     that would exceed the policy lag are terminated and their SGLang slots released.
  4. CPU (OSMesa) simulators: warm simulator sockets from the warm sim pool with CPU overflow
     (``hybrid``), 1:1 warm sockets (``exclusive``) or no pool (``cold``).
  5. Telemetry: ``telemetry.jsonl`` heartbeat and ``async_rl_summary.json``.

The step handshake with the trainer and the copy of step inputs go through
``simple_rua.rl.transport`` (shared filesystem by default, ssh optional).
"""
from __future__ import annotations

import argparse
import atexit
import collections
import concurrent.futures
import contextlib
import json
import math
import os
import queue
import random
import re
import resource
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore

from . import dataset as tito_dataset  # noqa: E402
from . import transport as _transport  # noqa: E402
from . import ckpt as _ckpt  # noqa: E402
from .algo import carry_over  # noqa: E402
from .reward import progress as progress_stage_c  # noqa: E402
from .reward import progress_stage_ab  # noqa: E402
from .transport.base import ActorDeadError  # noqa: E402

DEFAULT_EPISODE_MODULE = "simple_rua.harness.episode"
OFFICIAL_LIMITS: dict[str, int] = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_goal_swap": 300,
    "libero_10": 520,
    "libero_90": 400,
}

_VERSION_INT_RE = re.compile(r"(\d+)\s*$")

# Phase B/C alignment (v4): overbudget masking applies ONLY to context/budget exhaustion
# (and hard max_seq_len VRAM guard), NEVER wall-clock `timeout` unless `mask_timeout_losers=True`.
OVERBUDGET_END_REASONS = frozenset({
    "budget_exhausted",
    "context_budget",
})

TIMEOUT_END_REASONS = frozenset({
    "timeout",
    "episode_timeout",
    "wall_timeout",
})


# ---------------------------------------------------------------------------
# Pure Helpers
# ---------------------------------------------------------------------------


def step_limit_for(task: str, mult: int = 10) -> int:
    for prefix, base in sorted(OFFICIAL_LIMITS.items(), key=lambda kv: -len(kv[0])):
        if task.startswith(prefix):
            return base * mult
    return 300 * mult


def safe_ep_filename(ep_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(ep_id).strip())
    return cleaned.strip("._") or "episode"


def parse_gpu_ids(spec: str) -> list[int]:
    out: list[int] = []
    for tok in str(spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.extend(range(int(a.strip()), int(b.strip()) + 1))
        else:
            out.append(int(tok))
    return sorted(set(out))


_BASE_VERSION_ALIASES = frozenset({"default", "base", "init", "initial"})


def parse_weight_version_int(val: Any) -> int | None:
    """Parse integer policy/weight version from int, str (`step_3`, `default`->0), or SGLang dict (`{"version": "step_3", ...}`)."""
    if isinstance(val, dict):
        for k in ("version", "weight_version", "policy_version"):
            if k in val and val[k] is not None:
                return parse_weight_version_int(val[k])
        return None
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return int(val)
    s = str(val).strip()
    if not s:
        return None
    if s.lower() in _BASE_VERSION_ALIASES:
        return 0
    m = _VERSION_INT_RE.search(s)
    return int(m.group(1)) if m else None


def should_advance_policy_version(res: dict[str, Any] | None) -> bool:
    """Guard: advance policy_version & trigger stale-kill ONLY on committed, finite, synced steps."""
    if not isinstance(res, dict):
        return False
    if not bool(res.get("ok")):
        return False
    if not bool(res.get("grad_finite", True)):
        return False
    if bool(res.get("skipped")):
        return False
    sync_obj = res.get("sync")
    if isinstance(sync_obj, dict) and not bool(sync_obj.get("ok", True)):
        return False
    return True


def is_committed_sync_failure(res: dict[str, Any] | None) -> bool:
    """Guard: True iff a committed finite non-skipped actor step failed SGLang sync
    (`sync.ok == False`) — covers total failure (`n_backends_ok == 0`), partial backend updates
    (`0 < n_backends_ok < n_backends`), and proxy-only PV bump failure.

    Because the resident FSDP2 Actor executes `optimizer.step()` and increments `global_step`
    (`k -> k+1`) BEFORE calling `sync_weights_to_sglang()`, ANY `sync.ok == False` on a committed
    step leaves Actor (`k+1`), SGLang backends, and Orchestrator (`k`) permanently desynchronized
    (split-brain) unless recovered by bounded retry or halted fail-fast.
    """
    if not isinstance(res, dict):
        return False
    if bool(res.get("skipped")) or not bool(res.get("grad_finite", True)):
        return False
    sync_obj = res.get("sync")
    if not isinstance(sync_obj, dict):
        return False
    return not bool(sync_obj.get("ok", True))


def is_partial_sync_split_brain(res: dict[str, Any] | None) -> bool:
    """Backwards-compatible alias for `is_committed_sync_failure`: returns True for ANY committed
    finite non-skipped step with `sync.ok == False` (both `n_backends_ok == 0` Actor/SGLang desync
    and `0 < n_backends_ok < n_backends` backend split-brain)."""
    return is_committed_sync_failure(res)


def atomic_write_json(path: Path, obj: Any, *, indent: int | None = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# Reliability safeguards: RLIMIT_NOFILE, disk GC of finished episodes
# ---------------------------------------------------------------------------


def ensure_nofile_limit(target_soft: int = 65536) -> dict[str, Any]:
    """Check & raise RLIMIT_NOFILE soft limit up to min(target_soft, hard_limit) at startup."""
    try:
        cur_soft, cur_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    if cur_hard == resource.RLIM_INFINITY:
        desired = int(target_soft)
    else:
        desired = min(int(target_soft), int(cur_hard))

    err: str | None = None
    if desired > cur_soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, cur_hard))
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"

    try:
        after_soft, after_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except Exception:
        after_soft, after_hard = cur_soft, cur_hard

    return {
        "ok": err is None,
        "before_soft": int(cur_soft),
        "after_soft": int(after_soft),
        "hard": int(after_hard),
        "target_soft": int(target_soft),
        "raised": bool(after_soft > cur_soft),
        "low_warning": bool(after_soft < 4096),
        "error": err,
    }


class DiskGarbageCollector:
    """Post-step & post-drop disk GC for raw `.tito.jsonl`, heavy episode files, and low-space PNG CAS.

    When `preserve_behavioral_traces=True` (default), deletes heavy files
    (`*.tito.jsonl` ~7.4 MB/ep, `token_ids.jsonl.gz`, the full chat log, `sensor_frames.jsonl`,
    images/videos) while preserving the 5 tiny behavioral JSON/JSONL files (~263 KB/ep =
    <1.5 GB for 5,000 eps) so per-step dashboards retain 100% behavioral & zero-var coverage.
    """

    BEHAVIORAL_KEEP_FILENAMES = frozenset({
        "result.json",
        "strict_audit.json",
        "verb_trace.jsonl",
        "judge_trace.jsonl",
        "events.jsonl",
        "table_frame_audit.json",
    })

    def __init__(
        self,
        *,
        run_dir: Path,
        trace_dir: Path,
        enabled: bool = True,
        keep_recent_steps: int = 2,
        png_free_gb_thresh: float = 150.0,
        png_min_age_s: float = 1800.0,
        preserve_behavioral_traces: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.trace_dir = Path(trace_dir)
        self.enabled = bool(enabled)
        self.keep_recent_steps = max(0, int(keep_recent_steps))
        self.png_free_gb_thresh = float(png_free_gb_thresh)
        self.png_min_age_s = max(0.0, float(png_min_age_s))
        self.preserve_behavioral_traces = bool(preserve_behavioral_traces)
        self._lock = threading.Lock()
        # ep_id -> earliest step_tag when episode became eligible for GC
        self._candidates: dict[str, int] = {}
        self.traces_pruned: int = 0
        self.ep_dirs_pruned: int = 0
        self.ep_files_pruned: int = 0
        self.pngs_pruned: int = 0
        self.bytes_freed: int = 0
        self.prune_runs: int = 0

    def record_episodes(self, step_tag: int, ep_ids: Iterable[str]) -> int:
        if not self.enabled:
            return 0
        tag = int(step_tag)
        added = 0
        with self._lock:
            for eid in ep_ids:
                s = str(eid or "").strip()
                if not s:
                    continue
                if s not in self._candidates:
                    self._candidates[s] = tag
                    added += 1
                else:
                    self._candidates[s] = min(self._candidates[s], tag)
        return added

    @staticmethod
    def _dir_size_bytes(path: Path) -> int:
        total = 0
        for p in path.rglob("*"):
            with contextlib.suppress(OSError):
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
        return total

    def _sweep_unreferenced_pngs(self) -> tuple[int, int]:
        images_dir = self.trace_dir / "images"
        if not images_dir.is_dir():
            return 0, 0
        referenced: set[str] = set()
        if self.trace_dir.is_dir():
            for tf in self.trace_dir.glob("*.tito.jsonl"):
                try:
                    with tf.open("r", encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                obj = json.loads(s)
                            except Exception:
                                continue
                            if isinstance(obj, dict):
                                for sha in obj.get("image_sha256s") or ():
                                    if isinstance(sha, str) and sha:
                                        referenced.add(sha)
                except OSError:
                    continue
        now_t = time.time()
        n_pruned = 0
        freed = 0
        for png in images_dir.glob("*.png"):
            if png.stem in referenced:
                continue
            try:
                st = png.stat()
                if self.png_min_age_s > 0.0 and (now_t - st.st_mtime) < self.png_min_age_s:
                    continue
                sz = st.st_size
                png.unlink()
                n_pruned += 1
                freed += sz
            except OSError:
                continue
        return n_pruned, freed

    def _prune_episode_dir(self, d_path: Path) -> tuple[int, int]:
        """Prune heavy files inside `d_path`, returning `(files_removed, bytes_freed)`."""
        if not self.preserve_behavioral_traces:
            freed_all = self._dir_size_bytes(d_path)
            shutil.rmtree(d_path, ignore_errors=True)
            return 1, freed_all

        files_rm = 0
        freed_bytes = 0
        for root_s, _dirs, filenames in os.walk(d_path, topdown=False):
            root_p = Path(root_s)
            for fn in filenames:
                if fn in self.BEHAVIORAL_KEEP_FILENAMES:
                    continue
                fp = root_p / fn
                try:
                    if not fp.is_symlink():
                        freed_bytes += fp.stat().st_size
                    fp.unlink()
                    files_rm += 1
                except OSError:
                    pass
            # Remove now-empty subdirectories (e.g. frames/, images/) and empty d_path
            with contextlib.suppress(OSError):
                root_p.rmdir()
        return files_rm, freed_bytes

    def prune(
        self,
        current_step: int,
        *,
        protected_ep_ids: set[str] | frozenset[str] = frozenset(),
        free_gb_override: float | None = None,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {
                "traces_pruned": 0,
                "ep_dirs_pruned": 0,
                "ep_files_pruned": 0,
                "pngs_pruned": 0,
                "bytes_freed": 0,
            }
        cutoff = int(current_step) - self.keep_recent_steps
        due: list[str] = []
        with self._lock:
            for eid, tag in list(self._candidates.items()):
                if tag <= cutoff and eid not in protected_ep_ids:
                    due.append(eid)
                    self._candidates.pop(eid, None)

        traces_rm = 0
        ep_dirs_rm = 0
        ep_files_rm = 0
        freed = 0
        ep_root = (self.run_dir / "episodes").resolve()
        trace_root = self.trace_dir.resolve()

        for eid in due:
            # 1. Remove raw <trace_dir>/<safe_ep_filename(eid)>.tito.jsonl
            t_path = (self.trace_dir / f"{safe_ep_filename(eid)}.tito.jsonl").resolve()
            if t_path.parent == trace_root and t_path.is_file():
                try:
                    sz = t_path.stat().st_size
                    t_path.unlink()
                    traces_rm += 1
                    freed += sz
                except OSError:
                    pass
            # 2. Prune heavy files in <run_dir>/episodes/<eid>/ while preserving behavioral traces
            d_path = (self.run_dir / "episodes" / eid).resolve()
            if d_path.parent == ep_root and d_path.is_dir():
                try:
                    f_cnt, f_bytes = self._prune_episode_dir(d_path)
                    ep_files_rm += f_cnt
                    freed += f_bytes
                    ep_dirs_rm += 1
                except OSError:
                    pass

        # 3. Optional PNG CAS sweep when free disk space drops below threshold (default 150 GB)
        pngs_rm = 0
        free_gb: float | None = None
        if self.png_free_gb_thresh > 0.0:
            if free_gb_override is not None:
                free_gb = float(free_gb_override)
            elif self.trace_dir.exists():
                with contextlib.suppress(OSError):
                    free_gb = shutil.disk_usage(self.trace_dir).free / (1024.0**3)
            if free_gb is not None and free_gb < self.png_free_gb_thresh:
                p_cnt, p_bytes = self._sweep_unreferenced_pngs()
                pngs_rm += p_cnt
                freed += p_bytes

        with self._lock:
            self.traces_pruned += traces_rm
            self.ep_dirs_pruned += ep_dirs_rm
            self.ep_files_pruned += ep_files_rm
            self.pngs_pruned += pngs_rm
            self.bytes_freed += freed
            self.prune_runs += 1
            pending_cnt = len(self._candidates)

        return {
            "traces_pruned": traces_rm,
            "ep_dirs_pruned": ep_dirs_rm,
            "ep_files_pruned": ep_files_rm,
            "pngs_pruned": pngs_rm,
            "bytes_freed": freed,
            "free_gb": round(free_gb, 2) if free_gb is not None else None,
            "pending_candidates": pending_cnt,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "keep_recent_steps": self.keep_recent_steps,
                "preserve_behavioral_traces": self.preserve_behavioral_traces,
                "png_free_gb_thresh": self.png_free_gb_thresh,
                "prune_runs": self.prune_runs,
                "traces_pruned": self.traces_pruned,
                "ep_dirs_pruned": self.ep_dirs_pruned,
                "ep_files_pruned": self.ep_files_pruned,
                "pngs_pruned": self.pngs_pruned,
                "bytes_freed": self.bytes_freed,
                "pending_candidates": len(self._candidates),
            }


def load_train_pool(pool_path: Path, seed: int = 42) -> list[dict[str, Any]]:
    raw = json.loads(Path(pool_path).read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("episodes") or raw.get("tasks") or []
    seen: set[tuple[str, int]] = set()
    clean: list[dict[str, Any]] = []
    for it in items:
        if it.get("in_fixed_probe"):
            continue
        task = str(it["task"])
        init_state = int(it.get("init_state", it.get("seed", 0)))
        key = (task, init_state)
        if key in seen:
            continue
        seen.add(key)
        suite = str(it.get("suite") or carry_over.suite_of(task))
        clean.append(
            {
                "task": task,
                "init_state": init_state,
                "seed": init_state,
                "suite": suite,
                "base_suite": carry_over.base_suite_of(task),
                "hist_strict_rate": it.get("hist_strict_rate"),
            }
        )
    rng = random.Random(seed)
    rng.shuffle(clean)
    return clean


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def resolve_strict_outcome(
    stdout_parsed: dict[str, Any],
    ep_dir: Path | None,
) -> tuple[bool, str, bool]:
    """Match ``tito_dataset.extract_episode_outcome`` priority for strict_settled_success."""
    result_json = _read_json_safe(ep_dir / "result.json") if ep_dir else {}
    strict_audit = _read_json_safe(ep_dir / "strict_audit.json") if ep_dir else {}
    pv = strict_audit.get("frozen_verdict_preview")
    candidates = [
        strict_audit.get("strict_settled_success"),
        pv.get("strict_success") if isinstance(pv, dict) else None,
        strict_audit.get("strict_success"),
        result_json.get("strict_settled_success"),
        result_json.get("strict_success"),
        result_json.get("native_success"),
        result_json.get("success"),
        stdout_parsed.get("strict_settled_success"),
        stdout_parsed.get("strict_success"),
        stdout_parsed.get("success"),
    ]
    strict_ok = False
    for val in candidates:
        if isinstance(val, bool):
            strict_ok = val
            break
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            strict_ok = bool(val > 0.5)
            break

    native_ok = bool(
        result_json.get("native_success")
        or result_json.get("success")
        or stdout_parsed.get("native_success")
        or strict_ok
    )
    end_reason = str(
        result_json.get("end")
        or result_json.get("end_reason")
        or (result_json.get("harness_details") or {}).get("end_reason")
        or stdout_parsed.get("end")
        or "unknown"
    ).strip().lower()
    return strict_ok, end_reason, native_ok


def _turn_logprobs_valid(row: dict[str, Any]) -> bool:
    """Fail-closed check: True iff turn logprobs are present and all finite floats."""
    if row.get("logprobs_valid") is False:
        return False
    c_ids = row.get("completion_token_ids")
    c_lps = row.get("completion_logprobs")
    if isinstance(c_ids, list) and len(c_ids) > 0:
        if not isinstance(c_lps, list) or len(c_lps) != len(c_ids):
            return False
        for lp in c_lps:
            if lp is None or isinstance(lp, bool):
                return False
            try:
                if not math.isfinite(float(lp)):
                    return False
            except (TypeError, ValueError):
                return False
    return True


def inspect_tito_trace_versions(
    tito_path: Path,
    fallback_policy_version: int,
    *,
    strict_success: bool = False,
    end_reason: str = "",
    max_seq_len: int = 131072,
    mask_timeout_losers: bool = False,
    loss_mask_truncated_turns: bool = True,
) -> dict[str, Any]:
    """Scan ALL turns of ``<ep_id>.tito.jsonl`` for `[min_pv, max_pv]` and effective trainable tokens.

    Unwraps real SGLang `weight_versions` dict-list entries (`[{"version": "step_0", "start": 0, "end": 120}, ...]`)
    alongside `policy_version`, `policy_version_before`, `policy_version_after`, and `weight_version`.
    Computes `n_asst_tokens` excluding `finish_reason == "length"` turns, `logprobs_valid == False` turns,
    and `overbudget_masked` episodes (NOTE: `strict_success=True` is NEVER masked by `end=="timeout"`!).
    """
    pvs: list[int] = []
    n_turns = 0
    n_truncated_turns = 0
    n_invalid_lp_turns = 0
    comp_tokens = 0
    trainable_asst_tokens = 0
    max_seq_len_seen = 0
    if tito_path.is_file():
        try:
            with tito_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except Exception:
                        continue
                    if not isinstance(row, dict):
                        continue
                    n_turns += 1
                    c_len = int(
                        row.get("completion_tokens")
                        or len(row.get("completion_token_ids") or [])
                    )
                    p_len = int(
                        row.get("prompt_tokens")
                        or len(row.get("prompt_token_ids") or [])
                    )
                    comp_tokens += c_len
                    max_seq_len_seen = max(max_seq_len_seen, p_len + c_len)

                    fr = str(row.get("finish_reason") or "").strip().lower()
                    turn_trunc = fr == "length"
                    if turn_trunc:
                        n_truncated_turns += 1
                    lp_ok = _turn_logprobs_valid(row)
                    if not lp_ok:
                        n_invalid_lp_turns += 1
                    if ((not loss_mask_truncated_turns) or (not turn_trunc)) and lp_ok and c_len > 0:
                        trainable_asst_tokens += c_len

                    # Prefer authoritative SGLang weight_versions when present and cleanly parsed;
                    # fall back to proxy policy_version* fields when empty or partially unparseable.
                    wv_pvs: list[int] = []
                    wv_unparsed = False
                    wvs = row.get("weight_versions")
                    if isinstance(wvs, list) and len(wvs) > 0:
                        for w in wvs:
                            wpv = parse_weight_version_int(w)
                            if wpv is not None:
                                wv_pvs.append(wpv)
                            else:
                                wv_unparsed = True
                    elif wvs is not None and not isinstance(wvs, list):
                        wpv = parse_weight_version_int(wvs)
                        if wpv is not None:
                            wv_pvs.append(wpv)
                        else:
                            wv_unparsed = True
                    elif row.get("weight_version") is not None:
                        wpv = parse_weight_version_int(row.get("weight_version"))
                        if wpv is not None:
                            wv_pvs.append(wpv)
                        else:
                            wv_unparsed = True

                    if wv_pvs and not wv_unparsed:
                        pvs.extend(wv_pvs)
                    else:
                        pvs.extend(wv_pvs)
                        for pv_key in ("policy_version", "policy_version_before", "policy_version_after"):
                            pv = parse_weight_version_int(row.get(pv_key))
                            if pv is not None:
                                pvs.append(pv)
        except OSError:
            pass
    has_trace_versions = bool(pvs)
    if not pvs:
        pvs = [int(fallback_policy_version)]

    end_norm = str(end_reason or "").strip().lower()
    over_max_len = bool(max_seq_len > 0 and max_seq_len_seen > max_seq_len)
    is_overbudget_end = end_norm in OVERBUDGET_END_REASONS
    is_timeout_end = end_norm in TIMEOUT_END_REASONS
    # Phase B/C v4 rule (matches tito_dataset.py):
    # - strict_success=True is NEVER masked by budget/timeout end_reason.
    # - Wall-clock `timeout` losers are UNMASKED by default (mask_timeout_losers=False)
    #   so clean completed turns keep negative GRPO gradient; ONLY context_budget /
    #   budget_exhausted / over_max_len (or length-truncated single turns) are masked.
    overbudget_masked = bool(
        (not strict_success and (is_overbudget_end or (mask_timeout_losers and is_timeout_end)))
        or over_max_len
    )
    n_asst_tokens = 0 if overbudget_masked else trainable_asst_tokens
    all_turns_truncated = bool(n_turns > 0 and n_truncated_turns == n_turns)
    return {
        "min_policy_version": min(pvs),
        "max_policy_version": max(pvs),
        "has_trace_versions": has_trace_versions,
        "trace_turns": n_turns,
        "completion_tokens": comp_tokens,
        "n_asst_tokens": n_asst_tokens,
        "overbudget_masked": overbudget_masked,
        "all_turns_truncated": all_turns_truncated,
        "n_invalid_logprob_turns": n_invalid_lp_turns,
        "max_seq_len_seen": max_seq_len_seen,
    }


def compute_episode_trainable_asst_tokens(
    ep_rec: dict[str, Any],
    *,
    max_seq_len: int = 131072,
    mask_timeout_losers: bool = False,
    loss_mask_truncated_turns: bool = True,
) -> tuple[int, bool]:
    """Return `(effective_trainable_asst_tokens, overbudget_masked)` for an episode record.

    Matches Phase B/C v4 masking rules (aligned with `tito_dataset.py`):
      - `strict_success=True` is NEVER masked by budget/timeout end_reason.
      - `strict_success=False` with `end in OVERBUDGET_END_REASONS` (`context_budget`,
        `budget_exhausted`) -> `overbudget_masked=True, n_asst_tokens=0`.
      - `strict_success=False` with `end in TIMEOUT_END_REASONS` (`timeout`, etc.) is
        UNMASKED by default (`mask_timeout_losers=False`); masked only when `mask_timeout_losers=True`.
      - Sequences exceeding `max_seq_len` -> `overbudget_masked=True, n_asst_tokens=0`.
      - All-turns `finish_reason == "length"` or invalid logprobs -> `n_asst_tokens=0`.
    """
    strict_ok = bool(ep_rec.get("strict_success", ep_rec.get("success", False)))
    end_norm = str(ep_rec.get("end") or "").strip().lower()
    over_max_len = bool(max_seq_len > 0 and int(ep_rec.get("max_seq_len_seen") or 0) > max_seq_len)
    is_overbudget_end = end_norm in OVERBUDGET_END_REASONS
    is_timeout_end = end_norm in TIMEOUT_END_REASONS
    explicit_ob = bool(ep_rec.get("overbudget_masked") is True and not strict_ok)
    overbudget_masked = bool(
        (not strict_ok and (is_overbudget_end or (mask_timeout_losers and is_timeout_end)))
        or over_max_len
        or explicit_ob
    )
    if overbudget_masked:
        return 0, True

    if ep_rec.get("n_asst_tokens") is not None:
        return max(0, int(ep_rec["n_asst_tokens"])), False

    if (loss_mask_truncated_turns and ep_rec.get("all_turns_truncated") is True) or ep_rec.get("logprobs_valid") is False:
        return 0, False

    tito_path_s = str(ep_rec.get("tito_path") or "").strip()
    if tito_path_s and Path(tito_path_s).is_file():
        info = inspect_tito_trace_versions(
            Path(tito_path_s),
            fallback_policy_version=int(ep_rec.get("launch_policy_version") or 0),
            strict_success=strict_ok,
            end_reason=end_norm,
            max_seq_len=max_seq_len,
            mask_timeout_losers=mask_timeout_losers,
            loss_mask_truncated_turns=loss_mask_truncated_turns,
        )
        return int(info["n_asst_tokens"]), bool(info["overbudget_masked"])

    # Synthetic / unit-test episode without a trace file on disk
    comp_toks = ep_rec.get("completion_tokens")
    if comp_toks is not None:
        return max(0, int(comp_toks)), False
    return 1, False


def find_episode_dir(parent_dir: Path) -> Path | None:
    if not parent_dir.is_dir():
        return None
    for p in sorted(parent_dir.iterdir()):
        if p.is_dir() and (p / "result.json").is_file():
            return p
    return None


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


def resolve_actor_pids(
    handshake_dir: Path,
    actor_pid_file: Path | None = None,
) -> list[int]:
    """Read resident actor PID(s) from `--actor-pid-file` and/or `handshake_dir/actor_ready.json`."""
    pids: list[int] = []
    if actor_pid_file is not None and actor_pid_file.is_file():
        try:
            for tok in actor_pid_file.read_text(encoding="utf-8", errors="ignore").split():
                try:
                    v = int(tok)
                    if v > 0 and v not in pids:
                        pids.append(v)
                except ValueError:
                    pass
        except OSError:
            pass
    ready_p = handshake_dir / "actor_ready.json"
    if ready_p.is_file():
        try:
            data = json.loads(ready_p.read_text(encoding="utf-8"))
            # PIDs are only meaningful on the trainer's own host (shared-filesystem setups may run the
            # orchestrator elsewhere; liveness then comes from the trainer heartbeat file).
            if isinstance(data, dict) and data.get("host") and str(data.get("host")) != socket.gethostname():
                data = None
            if isinstance(data, dict):
                for key in ("pid", "rank0_pid"):
                    val = data.get(key)
                    if val is not None:
                        try:
                            v = int(val)
                            if v > 0 and v not in pids:
                                pids.append(v)
                        except (TypeError, ValueError):
                            pass
                raw_pids = data.get("local_pids") or data.get("pids")
                if isinstance(raw_pids, list):
                    for val in raw_pids:
                        try:
                            v = int(val)
                            if v > 0 and v not in pids:
                                pids.append(v)
                        except (TypeError, ValueError):
                            pass
        except Exception:
            pass
    return pids


def read_actor_ready(
    handshake_dir: Path,
    *,
    channel: Any = None,
) -> dict[str, Any] | None:
    """Read ``actor_ready.json`` through the step channel (local file when ``channel`` is None)."""
    ch = channel if channel is not None else _transport.make_step_channel("shared_fs")
    data = ch.read_actor_ready(Path(handshake_dir))
    if isinstance(data, dict):
        ready_p = Path(handshake_dir) / "actor_ready.json"
        if not ready_p.is_file():
            with contextlib.suppress(OSError):
                atomic_write_json(ready_p, data)
    return data


def wait_for_done(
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
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for actor handshake {done_path}")


# ---------------------------------------------------------------------------
# 1. 4-Tier Rolling-Window (W=24) Pair-Level GRESO Tracker & Scheduler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairGRESOConfig:
    """Configuration for 4-Tier Rolling-Window (W=24) Pair-Level GRESO.

    Mathematically verified binomial tier rules:
      - Rolling window `W = 24` per `(task, init_state)` pair (fallback to task
        rolling window `W = 24` for Knapsack priority when pair `n < 4`; NEVER
        stale lifetime EMA!).
      - Tier 1 (True Saturated): `pair_p >= 0.90` AND `pair_n >= 16` AND no recent
        regression -> PURE PROBE `G_sat = 3` (configurable to `2`) + 10% periodic
        mandatory `G = 8` health recheck. All-win stops immediately without
        polluting `KeptRate`; ANY probe failure DISCARDS the probe episodes (still
        recording outcomes in rolling window) and immediately enqueues a brand-new
        same-version `G_mid = 8` into `priority_expand_queue`. CRITICAL INVARIANT:
        a `G = 2/3` pure probe NEVER enters training!
      - Tier 2 (Mid / Learnable): `0.25 < p < 0.90` OR unseen/under-sampled
        `pair_n < 4` -> full `G_mid = 8` upfront, NO early stopping!
      - Tier 3 (Low Win-Rate Goldmine): `0.0 < p <= 0.25` (already broken zero) ->
        full `G_low = 12` (configurable up to `16`), NEVER shrunk to `G=4`!
      - Tier 4 (True 0% Dead): `pair_p == 0.0` AND `pair_n >= 16` -> global shared
        icebreaker cap `10%-15%` (default `0.12`), round-robin hitting 1-2 dead
        pairs with concentrated `G_zero = 8`. Exponential backoff ONLY after 2
        consecutive all-fail rounds, auto-reset every `15-20` training steps!
    """

    enabled: bool = True
    window_eps: int = 24
    pair_min_samples: int = 4

    # Tier 1: True Saturated
    sat_min_rate: float = 0.90
    sat_min_samples: int = 16
    sat_group_size: int = 3
    sat_reprobe_frac: float = 0.10
    sat_health_recheck_frac: float = 0.10

    # Tier 2: Mid / Learnable
    mid_group_size: int = 8

    # Tier 3: Low Win-Rate Goldmine
    low_max_rate: float = 0.25
    low_group_size: int = 12

    # Tier 4: True 0% Dead (>= 16 samples = 2 full G=8 all-fail rounds -> cuts p=10% false-kill 43% -> 18.5%)
    zero_min_samples: int = 16
    zero_group_size: int = 8
    zero_budget_frac: float = 0.12
    zero_backoff_after_fails: int = 2
    zero_backoff_base_waves: int = 2
    zero_backoff_max_waves: int = 32
    backoff_reset_steps: int = 15

    # Knapsack & fairness guards
    knapsack_floor_weight: float = 0.05
    max_libero_10_frac: float = 0.35
    suite_priority_mult: tuple[tuple[str, float], ...] = ()

    def validate(self) -> "PairGRESOConfig":
        if int(self.window_eps) < 8:
            raise ValueError(f"window_eps must be >= 8, got {self.window_eps}")
        if int(self.pair_min_samples) < 1:
            raise ValueError(f"pair_min_samples must be >= 1, got {self.pair_min_samples}")
        if not (0.0 < float(self.low_max_rate) < float(self.sat_min_rate) <= 1.0):
            raise ValueError(
                f"Require 0 < low_max_rate ({self.low_max_rate}) < sat_min_rate ({self.sat_min_rate}) <= 1"
            )
        if int(self.sat_group_size) < 2 or int(self.sat_group_size) >= int(self.mid_group_size):
            raise ValueError(
                f"Require 2 <= sat_group_size ({self.sat_group_size}) < mid_group_size ({self.mid_group_size})"
            )
        if int(self.low_group_size) < int(self.mid_group_size):
            raise ValueError(
                f"low_group_size ({self.low_group_size}) must be >= mid_group_size ({self.mid_group_size})"
            )
        if int(self.zero_group_size) < 2:
            raise ValueError(f"zero_group_size must be >= 2, got {self.zero_group_size}")
        if not (0.0 <= float(self.zero_budget_frac) <= 0.5):
            raise ValueError(f"zero_budget_frac must be in [0, 0.5], got {self.zero_budget_frac}")
        if not (0.0 <= float(self.sat_reprobe_frac) <= 1.0):
            raise ValueError(f"sat_reprobe_frac must be in [0, 1], got {self.sat_reprobe_frac}")
        if not (0.0 <= float(self.sat_health_recheck_frac) <= 1.0):
            raise ValueError(
                f"sat_health_recheck_frac must be in [0, 1], got {self.sat_health_recheck_frac}"
            )
        if int(self.zero_backoff_after_fails) < 1:
            raise ValueError("zero_backoff_after_fails must be >= 1")
        if int(self.backoff_reset_steps) < 0:
            raise ValueError("backoff_reset_steps must be >= 0")
        return self


@dataclass
class _RollingStats:
    recent: collections.deque[int]
    total_n: int = 0
    total_pass: int = 0
    dead_fail_streak: int = 0
    backoff_until_wave: int = 0
    last_dispatched_seq: int = -1

    @property
    def n_recent(self) -> int:
        return len(self.recent)

    @property
    def pass_recent(self) -> int:
        return sum(self.recent)

    @property
    def rate_recent(self) -> float | None:
        n = len(self.recent)
        return (sum(self.recent) / n) if n > 0 else None


@dataclass
class PlannedGroup:
    task: str
    init_state: int
    suite: str
    tier: str  # "saturated" | "mid" | "low" | "zero"
    group_size: int
    is_health_recheck: bool = False
    is_priority_expand: bool = False
    effective_rate: float = 0.5
    pair_n: int = 0


@dataclass(frozen=True)
class EpisodeBudget:
    budget_tier: str  # "default" | "std" | "deep"
    max_comp_tokens: int | None  # None when tiered_budget=False (use proxy global default)
    max_turns: int
    timeout_s: int


class PairYieldTracker:
    """4-Tier Rolling-Window (`W=24`) Pair-Level GRESO tracker & Knapsack scheduler.

    Separates bimodal `init_state`s within the SAME task (e.g. `object_t1` `i0=always-pass`
    vs `i35=always-fail` vs `i12=50/50`) by tracking rolling-window win rates per
    `(task, init_state)` pair rather than only per task.
    """

    def __init__(
        self,
        cfg: PairGRESOConfig | None = None,
        *,
        wave_groups: int = 8,
        seed: int = 42,
    ) -> None:
        self.cfg = (cfg or PairGRESOConfig()).validate()
        self.wave_groups = max(1, int(wave_groups))
        self.rng = random.Random(seed)
        self._pairs: dict[tuple[str, int], _RollingStats] = {}
        self._tasks: dict[str, _RollingStats] = {}
        self.expanded_pairs: set[tuple[str, int]] = set()
        self.priority_expand_queue: collections.deque[tuple[str, int]] = collections.deque()

        # Rate-limit credits & round-robin cursors for streaming + wave scheduling
        self._dispatch_seq: int = 0
        self._wave_clock: int = 0
        self._zero_rr_cursor: int = 0
        self._sat_rr_cursor: int = 0
        self._zero_ep_credit: float = 0.0
        self._sat_group_credit: float = 0.0
        self._total_dispatched_eps: int = 0
        self._zero_dispatched_eps: int = 0
        self._recent_l10_window: collections.deque[int] = collections.deque(maxlen=24)

        self.stats: dict[str, int] = {
            "sat_probes_dispatched": 0,
            "sat_health_rechecks_dispatched": 0,
            "sat_probe_all_win_early_stops": 0,
            "sat_probe_failures_expanded": 0,
            "sat_health_recheck_regressions": 0,
            "sat_health_recheck_all_win": 0,
            "pairs_recompressed": 0,
            "priority_expansions_dispatched": 0,
            "mid_groups_dispatched": 0,
            "low_groups_dispatched": 0,
            "zero_groups_dispatched": 0,
            "zero_backoffs_applied": 0,
            "zero_breakthroughs": 0,
            "backoff_resets": 0,
            "episodes_saved_by_sat_probe": 0,
        }

    def _get_pair(self, pair_key: tuple[str, int]) -> _RollingStats:
        st = self._pairs.get(pair_key)
        if st is None:
            st = _RollingStats(recent=collections.deque(maxlen=self.cfg.window_eps))
            self._pairs[pair_key] = st
        return st

    def _get_task(self, task: str) -> _RollingStats:
        st = self._tasks.get(task)
        if st is None:
            st = _RollingStats(recent=collections.deque(maxlen=self.cfg.window_eps))
            self._tasks[task] = st
        return st

    # ---- Observation API ----

    def record_episode_outcome(
        self,
        task: str,
        init_state: int,
        strict_success: bool,
    ) -> None:
        """Append one valid episode outcome to both pair & task rolling windows (`W = 24`)."""
        t = str(task)
        key = (t, int(init_state))
        win = 1 if bool(strict_success) else 0
        ps = self._get_pair(key)
        ps.recent.append(win)
        ps.total_n += 1
        ps.total_pass += win
        ts = self._get_task(t)
        ts.recent.append(win)
        ts.total_n += 1
        ts.total_pass += win

    def pair_window_stats(self, task: str, init_state: int) -> tuple[int, float | None]:
        ps = self._pairs.get((str(task), int(init_state)))
        if ps is None or ps.n_recent == 0:
            return 0, None
        return ps.n_recent, ps.rate_recent

    def task_window_stats(self, task: str) -> tuple[int, float | None]:
        ts = self._tasks.get(str(task))
        if ts is None or ts.n_recent == 0:
            return 0, None
        return ts.n_recent, ts.rate_recent

    def effective_rate(self, task: str, init_state: int) -> float:
        """Rolling-window win rate: pair window when `pair_n >= 4`, else fallback to task window `W=24`."""
        p_n, p_r = self.pair_window_stats(task, init_state)
        if p_n >= self.cfg.pair_min_samples and p_r is not None:
            return float(p_r)
        t_n, t_r = self.task_window_stats(task)
        if t_n >= self.cfg.pair_min_samples and t_r is not None:
            return float(t_r)
        if t_n > 0 and t_r is not None:
            # Gentle blend with neutral 0.5 until task has >= 4 samples
            return float((t_n * t_r + 0.5) / (t_n + 1.0))
        return 0.5

    def classify_pair(self, task: str, init_state: int) -> str:
        """Classify `(task, init_state)` into `"saturated" | "mid" | "low" | "zero"`."""
        if not self.cfg.enabled:
            return "mid"
        t = str(task)
        key = (t, int(init_state))
        p_n, p_r = self.pair_window_stats(t, init_state)

        # Tier 2: unseen / under-sampled pair (pair_n < 4) -> full G_mid = 8 upfront!
        if p_n < self.cfg.pair_min_samples or p_r is None:
            return "mid"

        # Tier 4: True 0% Dead (p == 0.0 in rolling window with n >= zero_min_samples, default 16)
        if p_r <= 0.0 and p_n >= self.cfg.zero_min_samples:
            self.expanded_pairs.discard(key)
            return "zero"

        # Tier 3: Low Win-Rate Goldmine (0.0 < p <= 0.25, already broken zero!)
        if 0.0 < p_r <= self.cfg.low_max_rate:
            return "low"

        # Tier 1: True Saturated (p >= 0.90 AND n >= 16 in rolling window, no recent regression)
        if (
            p_r >= self.cfg.sat_min_rate
            and p_n >= self.cfg.sat_min_samples
            and key not in self.expanded_pairs
        ):
            return "saturated"

        # Tier 2: Mid / Learnable (0.25 < p < 0.90, or confirming 4..15 samples, or recently regressed)
        return "mid"

    def group_size_for_tier(self, tier: str, *, is_health_recheck: bool = False) -> int:
        if not self.cfg.enabled:
            return int(self.cfg.mid_group_size)
        if tier == "saturated":
            return int(self.cfg.mid_group_size) if is_health_recheck else int(self.cfg.sat_group_size)
        if tier == "low":
            return int(self.cfg.low_group_size)
        if tier == "zero":
            return int(self.cfg.zero_group_size)
        return int(self.cfg.mid_group_size)

    def learnability_density(self, task: str, init_state: int, tier: str) -> float:
        """Knapsack value-per-episode-cost = max(p*(1-p), floor) * suite_mult / (G / G_mid)."""
        p = max(0.0, min(1.0, self.effective_rate(task, init_state)))
        val = max(p * (1.0 - p), float(self.cfg.knapsack_floor_weight))
        if self.cfg.suite_priority_mult:
            s_mult = dict(self.cfg.suite_priority_mult).get(carry_over.base_suite_of(str(task)), 1.0)
            val *= max(0.05, float(s_mult))
        g = float(self.group_size_for_tier(tier))
        rel_cost = g / float(self.cfg.mid_group_size)
        return val / max(rel_cost, 1e-6)

    def is_dead_backed_off(self, task: str, init_state: int) -> bool:
        ps = self._pairs.get((str(task), int(init_state)))
        if ps is None:
            return False
        return self._wave_clock < ps.backoff_until_wave

    def dead_backoff_info(self, task: str, init_state: int) -> dict[str, int]:
        ps = self._pairs.get((str(task), int(init_state)))
        if ps is None:
            return {"dead_fail_streak": 0, "backoff_until_wave": 0, "wave_clock": self._wave_clock}
        return {
            "dead_fail_streak": ps.dead_fail_streak,
            "backoff_until_wave": ps.backoff_until_wave,
            "wave_clock": self._wave_clock,
        }

    # ---- Group Outcome Transitions ----

    def on_sat_probe_failure(
        self,
        task: str,
        init_state: int,
        *,
        enqueue_priority_fresh: bool = True,
    ) -> None:
        key = (str(task), int(init_state))
        self.expanded_pairs.add(key)
        self.stats["sat_probe_failures_expanded"] += 1
        if enqueue_priority_fresh and key not in self.priority_expand_queue:
            self.priority_expand_queue.append(key)

    def on_sat_probe_all_win(self, task: str, init_state: int, n_valid: int) -> None:
        self.stats["sat_probe_all_win_early_stops"] += 1
        self.stats["episodes_saved_by_sat_probe"] += max(
            0, int(self.cfg.mid_group_size) - int(n_valid)
        )

    def on_group_finalized(
        self,
        *,
        task: str,
        init_state: int,
        tier: str,
        n_valid: int,
        n_pass: int,
        is_health_recheck: bool = False,
    ) -> dict[str, Any]:
        """Update regression/recompression/dead-backoff state upon final group completion."""
        t = str(task)
        key = (t, int(init_state))
        ps = self._get_pair(key)
        p_n, p_r = self.pair_window_stats(t, init_state)
        info: dict[str, Any] = {
            "task": t,
            "init_state": int(init_state),
            "tier": tier,
            "recompressed": False,
            "backoff_waves": 0,
            "breakthrough": False,
        }

        if n_valid <= 0:
            return info

        # Saturated health recheck regression detection
        if tier == "saturated" and is_health_recheck:
            if n_pass < n_valid:
                self.expanded_pairs.add(key)
                self.stats["sat_health_recheck_regressions"] += 1
            else:
                self.stats["sat_health_recheck_all_win"] += 1

        # Recompression of previously expanded saturated pair after full G >= mid all-win
        if (
            key in self.expanded_pairs
            and n_valid >= self.cfg.mid_group_size
            and n_pass == n_valid
            and p_n >= self.cfg.sat_min_samples
            and p_r is not None
            and p_r >= self.cfg.sat_min_rate
        ):
            self.expanded_pairs.discard(key)
            self.stats["pairs_recompressed"] += 1
            info["recompressed"] = True

        # Tier 4 dead-pair 2-consecutive-fail exponential backoff / breakthrough
        if tier == "zero":
            if n_pass == 0:
                ps.dead_fail_streak += 1
                if ps.dead_fail_streak >= self.cfg.zero_backoff_after_fails:
                    exp = ps.dead_fail_streak - self.cfg.zero_backoff_after_fails
                    skip_waves = min(
                        self.cfg.zero_backoff_max_waves,
                        self.cfg.zero_backoff_base_waves * (2**exp),
                    )
                    ps.backoff_until_wave = self._wave_clock + skip_waves
                    self.stats["zero_backoffs_applied"] += 1
                    info["backoff_waves"] = skip_waves
            else:
                ps.dead_fail_streak = 0
                ps.backoff_until_wave = 0
                self.stats["zero_breakthroughs"] += 1
                info["breakthrough"] = True
        elif n_pass > 0:
            ps.dead_fail_streak = 0
            ps.backoff_until_wave = 0

        return info

    def on_train_step_complete(self, step: int) -> bool:
        """Auto-reset all Tier-4 dead-pair backoffs every `backoff_reset_steps` (default 15)."""
        every = int(self.cfg.backoff_reset_steps)
        if every > 0 and step > 0 and (step % every == 0):
            for ps in self._pairs.values():
                ps.dead_fail_streak = 0
                ps.backoff_until_wave = 0
            self._zero_ep_credit = max(self._zero_ep_credit, 0.0)
            self.stats["backoff_resets"] += 1
            return True
        return False

    def advance_wave(self, n: int = 1) -> int:
        self._wave_clock += max(1, int(n))
        return self._wave_clock

    # ---- Group Planning (Streaming & Wave) ----

    def _record_dispatch(self, planned: PlannedGroup) -> None:
        self._dispatch_seq += 1
        if self._dispatch_seq % self.wave_groups == 0:
            self._wave_clock += 1
        key = (planned.task, planned.init_state)
        ps = self._get_pair(key)
        ps.last_dispatched_seq = self._dispatch_seq
        g = planned.group_size
        self._total_dispatched_eps += g
        self._recent_l10_window.append(1 if planned.task.startswith("libero_10") else 0)

        # Update Tier-4 episode credit: steady-state Z / T == zero_budget_frac
        # Subtract G_zero before capping at 1 * G_zero so backed-off windows never stockpile bursts.
        if self.cfg.zero_budget_frac > 0.0:
            self._zero_ep_credit += float(self.cfg.zero_budget_frac) * float(g)
            if planned.tier == "zero":
                self._zero_ep_credit -= float(g)
                self._zero_dispatched_eps += g
            self._zero_ep_credit = min(float(self.cfg.zero_group_size), self._zero_ep_credit)

        # Update Tier-1 saturated reprobe credit (cap at 1.0 to avoid bursts)
        if planned.tier == "saturated":
            self._sat_group_credit = max(0.0, self._sat_group_credit - 1.0)
            if planned.is_health_recheck:
                self.stats["sat_health_rechecks_dispatched"] += 1
            else:
                self.stats["sat_probes_dispatched"] += 1
        else:
            if self.cfg.sat_reprobe_frac > 0.0:
                self._sat_group_credit = min(
                    1.0,
                    self._sat_group_credit + float(self.cfg.sat_reprobe_frac),
                )
            if planned.is_priority_expand:
                self.stats["priority_expansions_dispatched"] += 1
            if planned.tier == "mid":
                self.stats["mid_groups_dispatched"] += 1
            elif planned.tier == "low":
                self.stats["low_groups_dispatched"] += 1
            elif planned.tier == "zero":
                self.stats["zero_groups_dispatched"] += 1

    def plan_next_group(
        self,
        pool: Sequence[dict[str, Any]],
        *,
        exclude_pairs: set[tuple[str, int]] | frozenset[tuple[str, int]] = frozenset(),
        soft_exclude_pairs: set[tuple[str, int]] | frozenset[tuple[str, int]] = frozenset(),
        allow_low: bool = True,
    ) -> PlannedGroup | None:
        """Select the single highest-value next group for streaming async dispatch."""
        if not pool:
            return None

        by_pair: dict[tuple[str, int], dict[str, Any]] = {}
        avail: list[dict[str, Any]] = []
        for it in pool:
            pk = (str(it["task"]), int(it.get("init_state", it.get("seed", 0))))
            if pk in exclude_pairs:
                continue
            by_pair[pk] = it
            avail.append(it)
        if not avail:
            # All pairs are currently in flight; allow overlap only if caller passed nothing else
            return None

        # Prefer pairs not already waiting in CarryBuffer unless that leaves too few
        preferred = [
            it
            for it in avail
            if (str(it["task"]), int(it.get("init_state", it.get("seed", 0))))
            not in soft_exclude_pairs
        ]
        cands = preferred if preferred else avail
        cand_by_pair = {
            (str(it["task"]), int(it.get("init_state", it.get("seed", 0)))): it for it in cands
        }

        if not self.cfg.enabled:
            rec = self.rng.choice(cands)
            t = str(rec["task"])
            i_s = int(rec.get("init_state", rec.get("seed", 0)))
            planned = PlannedGroup(
                task=t,
                init_state=i_s,
                suite=str(rec.get("suite") or carry_over.suite_of(t)),
                tier="mid",
                group_size=int(self.cfg.mid_group_size),
                effective_rate=self.effective_rate(t, i_s),
                pair_n=self.pair_window_stats(t, i_s)[0],
            )
            self._record_dispatch(planned)
            return planned

        # 1. Priority expansion queue (e.g. a failed saturated probe that expired stale before Stage 2 finished)
        remaining_q: collections.deque[tuple[str, int]] = collections.deque()
        chosen_prio: PlannedGroup | None = None
        while self.priority_expand_queue:
            pk = self.priority_expand_queue.popleft()
            if chosen_prio is None and pk in by_pair:
                rec = by_pair[pk]
                t, i_s = pk
                chosen_prio = PlannedGroup(
                    task=t,
                    init_state=i_s,
                    suite=str(rec.get("suite") or carry_over.suite_of(t)),
                    tier="mid",
                    group_size=int(self.cfg.mid_group_size),
                    is_priority_expand=True,
                    effective_rate=self.effective_rate(t, i_s),
                    pair_n=self.pair_window_stats(t, i_s)[0],
                )
            else:
                remaining_q.append(pk)
        self.priority_expand_queue = remaining_q
        if chosen_prio is not None:
            self._record_dispatch(chosen_prio)
            return chosen_prio

        # Classify candidates by pair
        sat_cands: list[dict[str, Any]] = []
        zero_cands: list[dict[str, Any]] = []
        learnable_cands: list[tuple[dict[str, Any], str]] = []
        for it in cands:
            t = str(it["task"])
            i_s = int(it.get("init_state", it.get("seed", 0)))
            tier = self.classify_pair(t, i_s)
            if tier == "saturated":
                sat_cands.append(it)
            elif tier == "zero":
                zero_cands.append(it)
            else:
                learnable_cands.append((it, tier))

        # 2. Tier 4 — Shared Icebreaker Budget (10%-15%, round-robin 1-2 dead pairs with concentrated G_zero=8)
        eligible_zeros = sorted(
            [
                it
                for it in zero_cands
                if not self.is_dead_backed_off(
                    str(it["task"]), int(it.get("init_state", it.get("seed", 0)))
                )
            ],
            key=lambda it: (
                self._get_pair(
                    (str(it["task"]), int(it.get("init_state", it.get("seed", 0))))
                ).last_dispatched_seq,
                str(it["task"]),
                int(it.get("init_state", it.get("seed", 0))),
            ),
        )
        if (
            eligible_zeros
            and self.cfg.zero_budget_frac > 0.0
            and self._zero_ep_credit >= float(self.cfg.zero_group_size) - 1e-9
        ):
            rec = eligible_zeros[0]
            self._zero_rr_cursor += 1
            t = str(rec["task"])
            i_s = int(rec.get("init_state", rec.get("seed", 0)))
            planned = PlannedGroup(
                task=t,
                init_state=i_s,
                suite=str(rec.get("suite") or carry_over.suite_of(t)),
                tier="zero",
                group_size=int(self.cfg.zero_group_size),
                effective_rate=self.effective_rate(t, i_s),
                pair_n=self.pair_window_stats(t, i_s)[0],
            )
            self._record_dispatch(planned)
            return planned

        # 3. Tier 1 — Saturated light probe (G_sat=3/2) + 10% periodic mandatory G=8 health recheck
        if sat_cands and self.cfg.sat_reprobe_frac > 0.0 and self._sat_group_credit >= 1.0 - 1e-9:
            sat_sorted = sorted(
                sat_cands,
                key=lambda it: (
                    self._get_pair(
                        (str(it["task"]), int(it.get("init_state", it.get("seed", 0))))
                    ).last_dispatched_seq,
                    str(it["task"]),
                    int(it.get("init_state", it.get("seed", 0))),
                ),
            )
            rec = sat_sorted[0]
            t = str(rec["task"])
            i_s = int(rec.get("init_state", rec.get("seed", 0)))
            do_recheck = self.rng.random() < float(self.cfg.sat_health_recheck_frac)
            planned = PlannedGroup(
                task=t,
                init_state=i_s,
                suite=str(rec.get("suite") or carry_over.suite_of(t)),
                tier="saturated",
                group_size=self.group_size_for_tier("saturated", is_health_recheck=do_recheck),
                is_health_recheck=do_recheck,
                effective_rate=self.effective_rate(t, i_s),
                pair_n=self.pair_window_stats(t, i_s)[0],
            )
            self._record_dispatch(planned)
            return planned

        # 4. Tier 2 (Mid G=8) & Tier 3 (Low Goldmine G=12) — Knapsack weighted priority
        base_learnable = learnable_cands
        if not allow_low:
            non_low_learnable = [(it, tier) for it, tier in learnable_cands if tier != "low"]
            if not non_low_learnable and len(cands) < len(avail):
                # soft_exclude_pairs may have hidden idle mid pairs while unbuffered low pairs remained;
                # search full avail for non-low learnable pairs before ever falling back to low!
                non_low_learnable = [
                    (it, t_cls)
                    for it in avail
                    if (
                        t_cls := self.classify_pair(
                            str(it["task"]), int(it.get("init_state", it.get("seed", 0)))
                        )
                    )
                    not in ("saturated", "zero", "low")
                ]
            if non_low_learnable:
                base_learnable = non_low_learnable
        if base_learnable:
            l10_frac = (
                sum(self._recent_l10_window) / len(self._recent_l10_window)
                if len(self._recent_l10_window) >= 4
                else 0.0
            )
            non_l10 = [
                (it, tier)
                for it, tier in base_learnable
                if not str(it["task"]).startswith("libero_10")
            ]
            pool_l = (
                non_l10
                if (
                    non_l10
                    and self.cfg.max_libero_10_frac > 0.0
                    and l10_frac >= self.cfg.max_libero_10_frac
                )
                else base_learnable
            )
            best_score = -1.0
            best_pick: tuple[dict[str, Any], str] = pool_l[0]
            for it, tier in pool_l:
                t = str(it["task"])
                i_s = int(it.get("init_state", it.get("seed", 0)))
                w_pair = self.learnability_density(t, i_s, tier)
                u = max(1e-9, self.rng.random())
                key_score = u ** (1.0 / max(w_pair, 1e-6))
                if key_score > best_score:
                    best_score = key_score
                    best_pick = (it, tier)
            rec, tier = best_pick
            t = str(rec["task"])
            i_s = int(rec.get("init_state", rec.get("seed", 0)))
            planned = PlannedGroup(
                task=t,
                init_state=i_s,
                suite=str(rec.get("suite") or carry_over.suite_of(t)),
                tier=tier,
                group_size=self.group_size_for_tier(tier),
                effective_rate=self.effective_rate(t, i_s),
                pair_n=self.pair_window_stats(t, i_s)[0],
            )
            self._record_dispatch(planned)
            return planned

        # 5. Fallback if pool consists ONLY of saturated / dead pairs
        if sat_cands:
            rec = self.rng.choice(sat_cands)
            t = str(rec["task"])
            i_s = int(rec.get("init_state", rec.get("seed", 0)))
            do_recheck = self.rng.random() < float(self.cfg.sat_health_recheck_frac)
            planned = PlannedGroup(
                task=t,
                init_state=i_s,
                suite=str(rec.get("suite") or carry_over.suite_of(t)),
                tier="saturated",
                group_size=self.group_size_for_tier("saturated", is_health_recheck=do_recheck),
                is_health_recheck=do_recheck,
                effective_rate=self.effective_rate(t, i_s),
                pair_n=self.pair_window_stats(t, i_s)[0],
            )
            self._record_dispatch(planned)
            return planned

        fallback_zeros = eligible_zeros or zero_cands
        if fallback_zeros:
            rec = fallback_zeros[self._zero_rr_cursor % len(fallback_zeros)]
            self._zero_rr_cursor = (self._zero_rr_cursor + 1) % len(fallback_zeros)
            t = str(rec["task"])
            i_s = int(rec.get("init_state", rec.get("seed", 0)))
            planned = PlannedGroup(
                task=t,
                init_state=i_s,
                suite=str(rec.get("suite") or carry_over.suite_of(t)),
                tier="zero",
                group_size=int(self.cfg.zero_group_size),
                effective_rate=self.effective_rate(t, i_s),
                pair_n=self.pair_window_stats(t, i_s)[0],
            )
            self._record_dispatch(planned)
            return planned
        return None

    def tier_counts(self, pool: Sequence[dict[str, Any]]) -> dict[str, int]:
        cnt: collections.Counter[str] = collections.Counter()
        for it in pool:
            t = str(it["task"])
            i_s = int(it.get("init_state", it.get("seed", 0)))
            cnt[self.classify_pair(t, i_s)] += 1
        return {k: int(cnt.get(k, 0)) for k in ("saturated", "mid", "low", "zero")}

    def snapshot(self) -> dict[str, Any]:
        return {
            "wave_clock": self._wave_clock,
            "dispatch_seq": self._dispatch_seq,
            "total_dispatched_eps": self._total_dispatched_eps,
            "zero_dispatched_eps": self._zero_dispatched_eps,
            "zero_ep_frac": round(
                self._zero_dispatched_eps / max(1, self._total_dispatched_eps), 4
            ),
            "expanded_pairs": sorted([t, i] for t, i in self.expanded_pairs),
            "priority_expand_queue": [[t, i] for t, i in self.priority_expand_queue],
            "stats": dict(self.stats),
        }


# ---------------------------------------------------------------------------
# 2. Active Group Collector + Safe AsyncCarryBuffer
# ---------------------------------------------------------------------------


@dataclass
class EpisodeJob:
    ep_id: str
    group_id: str
    task: str
    init_state: int
    suite: str
    replicate: int
    tier: str
    stage: int  # 1 = initial / probe, 2 = expanded
    submit_policy_version: int
    is_health_recheck: bool = False
    pair_n: int = 0
    budget_tier: str = "default"
    ep_max_comp_tokens: int | None = None
    ep_max_turns: int | None = None
    ep_timeout_s: int | None = None


@dataclass
class ActiveGroup:
    group_id: str
    task: str
    init_state: int
    suite: str
    tier: str
    stage: int
    target_episodes: int
    dispatched_replicates: int
    submit_seq: int
    submit_t: float
    submit_policy_version: int
    is_health_recheck: bool = False
    is_priority_expand: bool = False
    pair_n: int = 0
    state: str = "running"  # "probing" | "running" | "finalized" | "aborted_stale"
    episodes: list[dict[str, Any]] = field(default_factory=list)
    min_policy_version: int | None = None
    max_policy_version: int | None = None

    @property
    def is_sat_light_probe(self) -> bool:
        return self.tier == "saturated" and not self.is_health_recheck

    @property
    def remaining_episodes(self) -> int:
        return max(0, int(self.target_episodes) - len(self.episodes))

    @property
    def fractional_work(self) -> float:
        return float(self.remaining_episodes) / float(max(1, self.target_episodes))

    def effective_min_pv(self) -> int:
        if self.min_policy_version is not None:
            return int(self.min_policy_version)
        return int(self.submit_policy_version)


class AsyncCarryBuffer:
    """Thread-safe wrapper around ``carry_over.CarryBuffer`` with unexpanded-probe guard & 0-win cap."""

    def __init__(
        self,
        *,
        max_policy_lag: int = 2,
        mid_group_size: int = 8,
        max_zero_win_groups: int | None = None,
        max_buffered_zero_win: int = 6,
    ) -> None:
        self.max_policy_lag = int(max_policy_lag)
        self.mid_group_size = int(mid_group_size)
        self.max_zero_win_groups: int | None = (
            None if max_zero_win_groups is None else max(0, int(max_zero_win_groups))
        )
        self.max_buffered_zero_win: int = max(1, int(max_buffered_zero_win))
        self._buf = carry_over.CarryBuffer(max_lag=self.max_policy_lag)
        self._group_meta: dict[str, dict[str, Any]] = {}
        self.stale_dropped_count: int = 0
        self.stale_dropped_episodes: int = 0
        self.zero_win_evicted_count: int = 0
        self.total_admitted: int = 0
        self.total_selected: int = 0

    def __len__(self) -> int:
        return len(self._buf)

    def _is_zero_win(self, group: carry_over.CompletedGroup) -> bool:
        if int(group.n_pass) <= 0:
            return True
        meta = self._group_meta.get(group.gid)
        if meta is not None and meta.get("n_trainable_wins") is not None:
            return int(meta["n_trainable_wins"]) <= 0
        return False

    def _group_reward_span(self, group: carry_over.CompletedGroup) -> float:
        meta = self._group_meta.get(group.gid)
        if meta is not None and meta.get("reward_span") is not None:
            return float(meta["reward_span"])
        rs = [
            float(e["reward"])
            for e in (group.episodes or ())
            if isinstance(e, dict)
            and isinstance(e.get("reward"), (int, float))
            and not isinstance(e.get("reward"), bool)
        ]
        return (max(rs) - min(rs)) if len(rs) >= 2 else 0.0

    def add(
        self,
        group: carry_over.CompletedGroup,
        *,
        stage: int = 1,
        is_health_recheck: bool = False,
        target_episodes: int | None = None,
        reward_span: float | None = None,
        n_trainable_wins: int | None = None,
    ) -> bool:
        """Admit a non-zero-variance group, enforcing the CRITICAL pure-probe invariant and 0-win eviction cap."""
        if not group.kept:
            raise ValueError(f"AsyncCarryBuffer only accepts kept (non-zero-var) groups: {group.gid}")
        # CRITICAL INVARIANT: Tier-1 saturated light probe (G_sat=2/3) is a PURE PROBE
        # and MUST NEVER enter CarryBuffer or training! Only a full G_mid=8 health recheck
        # (or a brand-new same-version G=8 group from priority_expand_queue with tier="mid") may enter.
        if group.tier == "saturated" and not is_health_recheck:
            raise ValueError(
                f"CRITICAL INVARIANT VIOLATION: refusing saturated pure probe "
                f"{group.gid} (stage={stage}, n={group.n_episodes}) into CarryBuffer"
            )
        is_zw = int(group.n_pass) <= 0 or (n_trainable_wins is not None and int(n_trainable_wins) <= 0)
        if is_zw and self.max_zero_win_groups is not None and self.max_zero_win_groups <= 0:
            self.zero_win_evicted_count += 1
            return False
        added = self._buf.add(group)
        if added:
            self._group_meta[group.gid] = {
                "stage": int(stage),
                "is_health_recheck": bool(is_health_recheck),
                "target_episodes": int(target_episodes or group.n_episodes),
                "reward_span": None if reward_span is None else float(reward_span),
                "n_trainable_wins": None if n_trainable_wins is None else int(n_trainable_wins),
            }
            self.total_admitted += 1
            # Evict surplus 0-win (n_pass==0) groups beyond max_buffered_zero_win (default 6) by lowest reward span!
            if self.max_zero_win_groups is not None and is_zw:
                zw_grps = [g for g in self._buf.groups.values() if self._is_zero_win(g)]
                if len(zw_grps) > self.max_buffered_zero_win:
                    zw_grps.sort(key=lambda g: (self._group_reward_span(g), g.completed_t, g.gid))
                    n_evict = len(zw_grps) - self.max_buffered_zero_win
                    for g_ev in zw_grps[:n_evict]:
                        self._buf.groups.pop(g_ev.gid, None)
                        self._group_meta.pop(g_ev.gid, None)
                        self.zero_win_evicted_count += 1
        return added

    def drop_stale(self, current_policy_version: int) -> list[carry_over.CompletedGroup]:
        dropped = self._buf.drop_stale(int(current_policy_version))
        for g in dropped:
            self._group_meta.pop(g.gid, None)
            self.stale_dropped_count += 1
            self.stale_dropped_episodes += int(g.n_episodes)
        return dropped

    def ready(self, current_policy_version: int) -> list[carry_over.CompletedGroup]:
        return self._buf.ready(int(current_policy_version))

    def _cap_groups(
        self,
        groups: list[carry_over.CompletedGroup],
        pv: int,
        *,
        max_low_groups: int | None = None,
        max_zero_win_groups: int | None = None,
    ) -> list[carry_over.CompletedGroup]:
        zw_cap = self.max_zero_win_groups if max_zero_win_groups is None else max(0, int(max_zero_win_groups))
        cur = list(groups)
        if zw_cap is not None:
            win_grps = [g for g in cur if not self._is_zero_win(g)]
            zw_grps = [g for g in cur if self._is_zero_win(g)]
            zw_ordered = sorted(
                zw_grps,
                key=lambda g: (-self._group_reward_span(g), g.submit_key()),
            )
            cur = win_grps + zw_ordered[:zw_cap]
        if max_low_groups is not None:
            low_cap = max(0, int(max_low_groups))
            non_low = [g for g in cur if g.tier != "low"]
            low_only = [g for g in cur if g.tier == "low"]
            # Prioritize at-risk low groups (lag >= max_policy_lag) first, then oldest submission first
            low_ordered = sorted(
                low_only,
                key=lambda g: (
                    0 if (g.lag_at(pv) or 0) >= self.max_policy_lag else 1,
                    g.submit_key(),
                ),
            )
            cur = non_low + low_ordered[:low_cap]
        cur.sort(key=carry_over.CompletedGroup.submit_key)
        return cur

    def n_ready(
        self,
        current_policy_version: int,
        *,
        max_low_groups: int | None = None,
        max_zero_win_groups: int | None = None,
    ) -> int:
        pv = int(current_policy_version)
        rs = self._buf.ready(pv)
        eff_zw = self.max_zero_win_groups if max_zero_win_groups is None else max_zero_win_groups
        if max_low_groups is None and eff_zw is None:
            return len(rs)
        return len(self._cap_groups(rs, pv, max_low_groups=max_low_groups, max_zero_win_groups=eff_zw))

    def n_live_kept(
        self,
        current_policy_version: int,
        *,
        max_low_groups: int | None = None,
        max_zero_win_groups: int | None = None,
    ) -> int:
        pv = int(current_policy_version)
        eff_zw = self.max_zero_win_groups if max_zero_win_groups is None else max_zero_win_groups
        if max_low_groups is None and eff_zw is None:
            return self._buf.n_live_kept(pv)
        live = [
            g
            for g in self._buf.groups.values()
            if g.kept and not g.stale_at(pv, self.max_policy_lag)
        ]
        return len(self._cap_groups(live, pv, max_low_groups=max_low_groups, max_zero_win_groups=eff_zw))

    def n_buffered_tier(self, current_policy_version: int, tier: str) -> int:
        pv = int(current_policy_version)
        return sum(
            1
            for g in self._buf.groups.values()
            if g.kept and g.tier == tier and not g.stale_at(pv, self.max_policy_lag)
        )

    def pairs(self) -> set[tuple[str, int]]:
        return self._buf.pairs()

    def _cap_ready_low_groups(
        self,
        rs: list[carry_over.CompletedGroup],
        pv: int,
        max_low_groups: int | None,
        max_zero_win_groups: int | None = None,
    ) -> list[carry_over.CompletedGroup]:
        return self._cap_groups(
            rs, pv, max_low_groups=max_low_groups, max_zero_win_groups=max_zero_win_groups
        )

    def select(
        self,
        current_policy_version: int,
        *,
        target: int,
        max_groups: int,
        suite_weights: dict[str, float] | None = None,
        max_low_groups: int | None = None,
        max_zero_win_groups: int | None = None,
    ) -> list[carry_over.CompletedGroup] | None:
        pv = int(current_policy_version)
        eff_zw = self.max_zero_win_groups if max_zero_win_groups is None else max_zero_win_groups
        if max_low_groups is None and eff_zw is None:
            sel = self._buf.select(
                pv,
                target=int(target),
                max_groups=int(max_groups),
                suite_weights=suite_weights,
            )
            if sel:
                for g in sel:
                    self._group_meta.pop(g.gid, None)
                self.total_selected += len(sel)
            return sel

        rs = self._buf.ready(pv)
        capped_rs = self._cap_groups(rs, pv, max_low_groups=max_low_groups, max_zero_win_groups=eff_zw)
        need = max(1, int(target))
        if len(capped_rs) < need:
            return None
        cap = max(need, int(max_groups))
        sel = self._buf.choose(capped_rs, pv, cap, suite_weights=suite_weights)
        if len(sel) < need:
            return None
        for g in sel:
            self._buf.groups.pop(g.gid, None)
            self._group_meta.pop(g.gid, None)
        self.total_selected += len(sel)
        return sel

    def take_all_ready(
        self,
        current_policy_version: int,
        *,
        max_groups: int,
        suite_weights: dict[str, float] | None = None,
        max_low_groups: int | None = None,
        max_zero_win_groups: int | None = None,
    ) -> list[carry_over.CompletedGroup]:
        pv = int(current_policy_version)
        eff_zw = self.max_zero_win_groups if max_zero_win_groups is None else max_zero_win_groups
        if max_low_groups is None and eff_zw is None:
            sel = self._buf.take_all_ready(
                pv,
                max_groups=int(max_groups),
                suite_weights=suite_weights,
            )
            for g in sel:
                self._group_meta.pop(g.gid, None)
            self.total_selected += len(sel)
            return sel

        rs = self._cap_groups(
            self._buf.ready(pv), pv, max_low_groups=max_low_groups, max_zero_win_groups=eff_zw
        )
        sel = self._buf.choose(rs, pv, max(1, int(max_groups)), suite_weights=suite_weights)
        for g in sel:
            self._buf.groups.pop(g.gid, None)
            self._group_meta.pop(g.gid, None)
        self.total_selected += len(sel)
        return sel


class AsyncGroupCollector:
    """Collects completed episodes into groups, drives Stage-1 -> Stage-2 expansion,
    enforces staleness & zero-variance filtering, and feeds ``AsyncCarryBuffer``.
    """

    def __init__(
        self,
        *,
        run_id: str,
        yield_tracker: PairYieldTracker,
        carry_buffer: AsyncCarryBuffer,
        max_policy_lag: int = 2,
        min_valid_per_group: int = 2,
        max_seq_len: int = 131072,
        mask_timeout_losers: bool = False,
        loss_mask_truncated_turns: bool = True,
        graded_reward: bool = False,
        partial_native_reward: float = 0.60,
        partial_subgoal_scale: float = 0.35,
        partial_held_reward: float = 0.10,
        finish_fp_penalty: float = -0.10,
        graded_min_var_span: float = 0.05,
        no_held_reward_on_turn_limit: bool = False,
        progress_reward: bool = False,
        progress_alpha_p: float = 0.45,
        progress_zero_win_min_p_span: float = 0.25,
        budget_resolver: Callable[..., EpisodeBudget] | None = None,
    ) -> None:
        self.run_id = str(run_id)
        self.yield_tracker = yield_tracker
        self.carry_buffer = carry_buffer
        self.max_policy_lag = int(max_policy_lag)
        self.min_valid_per_group = max(2, int(min_valid_per_group))
        self.max_seq_len = int(max_seq_len)
        self.mask_timeout_losers = bool(mask_timeout_losers)
        self.loss_mask_truncated_turns = bool(loss_mask_truncated_turns)
        self.graded_reward = bool(graded_reward)
        self.partial_native_reward = float(partial_native_reward)
        self.partial_subgoal_scale = float(partial_subgoal_scale)
        self.partial_held_reward = float(partial_held_reward)
        self.finish_fp_penalty = float(finish_fp_penalty)
        self.graded_min_var_span = float(graded_min_var_span)
        self.no_held_reward_on_turn_limit = bool(no_held_reward_on_turn_limit)
        self.progress_reward = bool(progress_reward)
        self.progress_alpha_p = float(progress_alpha_p)
        self.progress_zero_win_min_p_span = float(progress_zero_win_min_p_span)
        self.budget_resolver = budget_resolver

        self.active_groups: dict[str, ActiveGroup] = {}
        self._group_seq: int = 0
        self.kept_rate = carry_over.KeptRate(prior=0.65, prior_n=12.0, window=200)
        self.suite_counters = carry_over.SuiteCounters()

        # Accounting counters
        self.groups_started: int = 0
        self.groups_completed: int = 0
        self.groups_kept: int = 0
        self.groups_zero_var_dropped: int = 0
        self.groups_masked_zero_var_dropped: int = 0
        self.groups_zero_var_early_stop: int = 0
        self.groups_sat_probe_discarded: int = 0
        self.groups_stale_dropped: int = 0
        self.groups_insufficient: int = 0

        self.episodes_kept: int = 0
        self.episodes_zero_var_dropped: int = 0
        self.episodes_zero_var_early_stop: int = 0
        self.episodes_sat_probe_discarded: int = 0
        self.episodes_stale_dropped: int = 0
        self.episodes_insufficient: int = 0
        self.episodes_stale_killed: int = 0
        self.episodes_infra_errors: int = 0
        self.episodes_valid_total: int = 0
        self.episodes_wins_total: int = 0

        self.tier_episodes_total: collections.Counter[str] = collections.Counter()
        self.tier_episodes_kept: collections.Counter[str] = collections.Counter()
        self.budget_tier_episodes_total: collections.Counter[str] = collections.Counter()
        self.budget_tier_episodes_kept: collections.Counter[str] = collections.Counter()

    def n_active_groups(self) -> int:
        return sum(1 for g in self.active_groups.values() if not g.state.startswith("aborted"))

    def n_active_tier(self, tier: str) -> int:
        return sum(
            1
            for g in self.active_groups.values()
            if not g.state.startswith("aborted") and g.tier == tier
        )

    def in_flight_work_groups(self) -> float:
        return sum(
            g.fractional_work
            for g in self.active_groups.values()
            if not g.state.startswith("aborted")
        )

    def n_active_episodes(self) -> int:
        """Total remaining (running + pending) episodes across all active non-aborted groups."""
        return sum(
            g.remaining_episodes
            for g in self.active_groups.values()
            if not g.state.startswith("aborted") and g.state != "finalized"
        )

    def active_pairs(self) -> set[tuple[str, int]]:
        return {
            (g.task, g.init_state)
            for g in self.active_groups.values()
            if not g.state.startswith("aborted")
        }

    def open_group(
        self,
        planned: PlannedGroup,
        *,
        current_policy_version: int,
    ) -> tuple[ActiveGroup, list[EpisodeJob]]:
        seq = self._group_seq
        self._group_seq += 1
        gid = f"grp_{seq:05d}_{planned.task}_i{planned.init_state}"
        is_probe = planned.tier == "saturated" and not planned.is_health_recheck
        stage = 1 if is_probe else (2 if planned.tier == "saturated" else 1)
        state = "probing" if is_probe else "running"

        grp = ActiveGroup(
            group_id=gid,
            task=planned.task,
            init_state=planned.init_state,
            suite=planned.suite,
            tier=planned.tier,
            stage=stage,
            target_episodes=int(planned.group_size),
            dispatched_replicates=int(planned.group_size),
            submit_seq=seq,
            submit_t=time.time(),
            submit_policy_version=int(current_policy_version),
            is_health_recheck=bool(planned.is_health_recheck),
            is_priority_expand=bool(planned.is_priority_expand),
            pair_n=int(planned.pair_n),
            state=state,
        )
        self.active_groups[gid] = grp
        self.groups_started += 1
        self.suite_counters.add("submitted", planned.suite)

        jobs: list[EpisodeJob] = []
        for r in range(int(planned.group_size)):
            if self.budget_resolver is not None:
                try:
                    bud = self.budget_resolver(planned.tier, int(planned.pair_n), r, suite=planned.suite)
                except TypeError:
                    bud = self.budget_resolver(planned.tier, int(planned.pair_n), r)
            else:
                bud = None
            jobs.append(
                EpisodeJob(
                    ep_id=f"{self.run_id}__{gid}__r{r}",
                    group_id=gid,
                    task=planned.task,
                    init_state=planned.init_state,
                    suite=planned.suite,
                    replicate=r,
                    tier=planned.tier,
                    stage=stage,
                    submit_policy_version=int(current_policy_version),
                    is_health_recheck=bool(planned.is_health_recheck),
                    pair_n=int(planned.pair_n),
                    budget_tier=bud.budget_tier if bud is not None else "default",
                    ep_max_comp_tokens=bud.max_comp_tokens if bud is not None else None,
                    ep_max_turns=bud.max_turns if bud is not None else None,
                    ep_timeout_s=bud.timeout_s if bud is not None else None,
                )
            )
        return grp, jobs

    def abort_stale_groups(self, current_policy_version: int) -> list[str]:
        """Mark active groups whose policy version is already past `max_policy_lag` as doomed."""
        doomed: list[str] = []
        aborted_ep_ids: list[str] = []
        for gid, grp in list(self.active_groups.items()):
            if int(current_policy_version) - grp.effective_min_pv() > self.max_policy_lag:
                grp.state = "aborted_stale"
                self.active_groups.pop(gid, None)
                doomed.append(gid)
                for e in grp.episodes:
                    if e.get("ep_id"):
                        aborted_ep_ids.append(str(e["ep_id"]))
                self.groups_stale_dropped += 1
                self.episodes_stale_dropped += len(grp.episodes)
                self.suite_counters.add("stale_dropped", grp.suite)
                # If a priority-expanded group expired stale, ensure it's queued for fresh G=8!
                if grp.is_priority_expand or (grp.tier == "saturated" and grp.stage >= 2):
                    key = (grp.task, grp.init_state)
                    self.yield_tracker.expanded_pairs.add(key)
                    if key not in self.yield_tracker.priority_expand_queue:
                        self.yield_tracker.priority_expand_queue.append(key)
        self._last_aborted_ep_ids: list[str] = aborted_ep_ids
        return doomed

    def on_episode_complete(
        self,
        ep_rec: dict[str, Any],
        *,
        current_policy_version: int,
    ) -> dict[str, Any]:
        """Ingest one completed episode; may return Stage-2 expansion jobs or finalize group."""
        gid = str(ep_rec.get("group_id") or "")
        ep_id_str = str(ep_rec.get("ep_id") or "")
        killed_reason = ep_rec.get("killed_reason")
        if killed_reason == "stale_lag":
            self.episodes_stale_killed += 1
            return {
                "action": "stale_killed",
                "group_id": gid,
                "dropped_ep_ids": [ep_id_str] if ep_id_str else [],
            }

        ok = bool(ep_rec.get("ok"))
        if ok:
            self.episodes_valid_total += 1
            strict_ok = bool(ep_rec.get("strict_success", ep_rec.get("success", False)))
            if strict_ok:
                self.episodes_wins_total += 1
            self.yield_tracker.record_episode_outcome(
                str(ep_rec["task"]), int(ep_rec["seed"]), strict_ok
            )
        else:
            self.episodes_infra_errors += 1

        grp = self.active_groups.get(gid)
        if grp is None or grp.state == "aborted_stale":
            if ok:
                self.episodes_stale_dropped += 1
            return {
                "action": "ignored_aborted",
                "group_id": gid,
                "dropped_ep_ids": [ep_id_str] if ep_id_str else [],
            }

        self.tier_episodes_total[grp.tier] += 1
        self.budget_tier_episodes_total[str(ep_rec.get("budget_tier") or "default")] += 1
        grp.episodes.append(ep_rec)

        if ok:
            # Lazily inspect TITO trace on disk if caller didn't pre-populate versions/trainable tokens
            tito_path_s = str(ep_rec.get("tito_path") or "").strip()
            if tito_path_s and Path(tito_path_s).is_file() and (
                ep_rec.get("min_policy_version") is None or ep_rec.get("n_asst_tokens") is None
            ):
                tinfo = inspect_tito_trace_versions(
                    Path(tito_path_s),
                    fallback_policy_version=int(
                        ep_rec.get("launch_policy_version", grp.submit_policy_version)
                    ),
                    strict_success=bool(ep_rec.get("strict_success", ep_rec.get("success", False))),
                    end_reason=str(ep_rec.get("end") or ""),
                    max_seq_len=self.max_seq_len,
                    mask_timeout_losers=self.mask_timeout_losers,
                    loss_mask_truncated_turns=self.loss_mask_truncated_turns,
                )
                if ep_rec.get("min_policy_version") is None:
                    ep_rec["min_policy_version"] = tinfo["min_policy_version"]
                if ep_rec.get("max_policy_version") is None:
                    ep_rec["max_policy_version"] = tinfo["max_policy_version"]
                if ep_rec.get("n_asst_tokens") is None:
                    ep_rec["n_asst_tokens"] = tinfo["n_asst_tokens"]
                    ep_rec["overbudget_masked"] = tinfo["overbudget_masked"]
                    ep_rec["all_turns_truncated"] = tinfo["all_turns_truncated"]
                    ep_rec["n_invalid_logprob_turns"] = tinfo["n_invalid_logprob_turns"]
                    ep_rec["max_seq_len_seen"] = tinfo["max_seq_len_seen"]

            ep_min_pv = int(
                ep_rec.get("min_policy_version")
                if ep_rec.get("min_policy_version") is not None
                else ep_rec.get("launch_policy_version", grp.submit_policy_version)
            )
            ep_max_pv = int(
                ep_rec.get("max_policy_version")
                if ep_rec.get("max_policy_version") is not None
                else ep_min_pv
            )
            grp.min_policy_version = (
                ep_min_pv if grp.min_policy_version is None else min(grp.min_policy_version, ep_min_pv)
            )
            grp.max_policy_version = (
                ep_max_pv if grp.max_policy_version is None else max(grp.max_policy_version, ep_max_pv)
            )

        # Wait until all target episodes for current stage have finished
        if len(grp.episodes) < grp.target_episodes:
            return {"action": "wait", "group_id": gid, "remaining": grp.remaining_episodes}

        valid_eps = [e for e in grp.episodes if e.get("ok")]
        all_grp_ep_ids = [str(e.get("ep_id")) for e in grp.episodes if e.get("ep_id")]
        n_valid = len(valid_eps)
        n_pass = sum(1 for e in valid_eps if bool(e.get("strict_success", e.get("success", False))))

        # --- Tier-1 Saturated PURE PROBE (G_sat = 3 or 2; NEVER enters training!) ---
        if grp.is_sat_light_probe:
            grp.state = "finalized"
            self.active_groups.pop(gid, None)
            self.groups_completed += 1
            self.suite_counters.add("completed", grp.suite)

            if n_valid > 0 and n_pass == n_valid:
                # All-win pure probe -> STOP IMMEDIATELY! Do NOT call kept_rate.add(False)!
                self.groups_zero_var_early_stop += 1
                self.episodes_zero_var_early_stop += len(grp.episodes)
                self.suite_counters.add("zero_var", grp.suite)
                self.yield_tracker.on_sat_probe_all_win(grp.task, grp.init_state, n_valid)
                return {
                    "action": "early_stop_saturated",
                    "group_id": gid,
                    "n_valid": n_valid,
                    "saved_episodes": max(0, self.yield_tracker.cfg.mid_group_size - n_valid),
                    "dropped_ep_ids": all_grp_ep_ids,
                }

            if n_valid > 0 and n_pass < n_valid:
                # PURE PROBE: DISCARD probe episodes (outcomes already recorded in PairYieldTracker
                # rolling window!) and immediately enqueue a brand-new same-version G=8 group into
                # priority_expand_queue! Eliminates conditional selection bias, cross-version mixing,
                # and the lag == max_policy_lag off-by-one bug.
                self.groups_sat_probe_discarded += 1
                self.episodes_sat_probe_discarded += len(grp.episodes)
                self.yield_tracker.on_sat_probe_failure(
                    grp.task, grp.init_state, enqueue_priority_fresh=True
                )
                return {
                    "action": "probe_failed_requeued_full",
                    "group_id": gid,
                    "n_valid": n_valid,
                    "n_pass": n_pass,
                    "discarded_probe_episodes": len(grp.episodes),
                    "queued_pair": (grp.task, grp.init_state),
                    "dropped_ep_ids": all_grp_ep_ids,
                }

            # All pure-probe episodes errored out (n_valid == 0) -> insufficient
            self.groups_insufficient += 1
            self.episodes_insufficient += len(grp.episodes)
            self.suite_counters.add("insufficient", grp.suite)
            return {"action": "insufficient", "group_id": gid, "dropped_ep_ids": all_grp_ep_ids}

        # --- Final group completion (Tier 2 G=8, Tier 3 G=12, Tier 4 G=8, Health Recheck G=8, Priority Fresh G=8) ---
        grp.state = "finalized"
        self.active_groups.pop(gid, None)
        self.groups_completed += 1
        self.suite_counters.add("completed", grp.suite)

        self.yield_tracker.on_group_finalized(
            task=grp.task,
            init_state=grp.init_state,
            tier=grp.tier,
            n_valid=n_valid,
            n_pass=n_pass,
            is_health_recheck=grp.is_health_recheck,
        )

        # Insufficient valid episodes
        if n_valid < self.min_valid_per_group:
            self.groups_insufficient += 1
            self.episodes_insufficient += len(grp.episodes)
            self.suite_counters.add("insufficient", grp.suite)
            return {"action": "insufficient", "group_id": gid, "dropped_ep_ids": all_grp_ep_ids}

        # Staleness guard (uses min_pv across ALL turns of ALL valid episodes!)
        min_pv = grp.effective_min_pv()
        max_pv = int(grp.max_policy_version if grp.max_policy_version is not None else min_pv)
        if int(current_policy_version) - min_pv > self.max_policy_lag:
            self.groups_stale_dropped += 1
            self.episodes_stale_dropped += len(grp.episodes)
            self.suite_counters.add("stale_dropped", grp.suite)
            return {
                "action": "stale_dropped",
                "group_id": gid,
                "min_pv": min_pv,
                "dropped_ep_ids": all_grp_ep_ids,
            }

        # Zero-variance filter: exclude masked n_asst_tokens==0 episodes.
        # Binary mode requires >=1 strict winner and >=1 loser; graded_reward mode admits any
        # group whose trainable graded rewards have span >= graded_min_var_span (e.g. native_only
        # 0.60 vs 0.0, subgoal_partial vs 0.0, ever_held 0.10 vs 0.0, or 0.0 vs finish_fp -0.10).
        n_trainable_wins = 0
        n_trainable_losses = 0
        n_masked_eps = 0
        trainable_rewards: list[float] = []
        for e in valid_eps:
            eff_toks, _ob_masked = compute_episode_trainable_asst_tokens(
                e,
                max_seq_len=self.max_seq_len,
                mask_timeout_losers=self.mask_timeout_losers,
                loss_mask_truncated_turns=self.loss_mask_truncated_turns,
            )
            if eff_toks > 0:
                s_ok = bool(e.get("strict_success", e.get("success", False)))
                if s_ok:
                    n_trainable_wins += 1
                else:
                    n_trainable_losses += 1
                if self.progress_reward:
                    r_val = e.get("reward")
                    if not isinstance(r_val, (int, float)) or isinstance(r_val, bool):
                        r_val = 1.0 if s_ok else 0.0
                    trainable_rewards.append(float(r_val))
                elif self.graded_reward:
                    r_val = e.get("reward")
                    if not isinstance(r_val, (int, float)) or isinstance(r_val, bool):
                        r_val, _ = tito_dataset.compute_graded_reward(
                            strict_ok=s_ok,
                            native_ok=bool(e.get("native_success", s_ok)),
                            end_reason=str(e.get("end") or "unknown"),
                            ever_held=bool(e.get("ever_held", False)),
                            final_subgoal_frac=float(e.get("final_subgoal_frac") or 0.0),
                            partial_native_reward=self.partial_native_reward,
                            partial_subgoal_scale=self.partial_subgoal_scale,
                            partial_held_reward=self.partial_held_reward,
                            finish_fp_penalty=self.finish_fp_penalty,
                            no_held_reward_on_turn_limit=self.no_held_reward_on_turn_limit,
                        )
                    trainable_rewards.append(float(r_val))
            else:
                n_masked_eps += 1

        group_reward_span = (
            (max(trainable_rewards) - min(trainable_rewards)) if len(trainable_rewards) >= 2 else 0.0
        )
        if self.progress_reward:
            # Mirror the stage-C admission: mixed strict win/loss OR 0-win with reward span >= 0.25 * alpha_p
            zero_win_min_r_span = float(self.progress_zero_win_min_p_span) * float(self.progress_alpha_p)
            has_variance = (
                (n_trainable_wins >= 1 and n_trainable_losses >= 1)
                or (
                    n_trainable_wins == 0
                    and len(trainable_rewards) >= 2
                    and group_reward_span >= zero_win_min_r_span
                )
            )
        elif self.graded_reward:
            has_variance = (
                len(trainable_rewards) >= 2
                and group_reward_span >= self.graded_min_var_span
            )
        else:
            has_variance = (n_trainable_wins >= 1) and (n_trainable_losses >= 1)
        if not has_variance:
            self.groups_zero_var_dropped += 1
            self.episodes_zero_var_dropped += len(grp.episodes)
            self.suite_counters.add("zero_var", grp.suite)
            self.kept_rate.add(False)
            if 0 < n_pass < n_valid:
                self.groups_masked_zero_var_dropped += 1
                cat = "masked_zero_var"
            else:
                cat = "all_pass" if n_pass == n_valid else "all_fail"
            return {
                "action": "zero_var_dropped",
                "group_id": gid,
                "category": cat,
                "n_trainable_wins": n_trainable_wins,
                "n_trainable_losses": n_trainable_losses,
                "n_masked_eps": n_masked_eps,
                "dropped_ep_ids": all_grp_ep_ids,
            }

        # Non-zero trainable variance -> build CompletedGroup and admit to AsyncCarryBuffer!
        cg = carry_over.CompletedGroup(
            gid=gid,
            unit_id=gid,
            task=grp.task,
            init_state=grp.init_state,
            suite=grp.suite,
            node_id="local",
            category="kept",
            versions=[f"step_{min_pv}"] if min_pv == max_pv else [f"step_{min_pv}", f"step_{max_pv}"],
            min_idx=min_pv,
            max_idx=max_pv,
            completed_utc=carry_over.now_utc(),
            completed_t=time.time(),
            harvested_step=int(current_policy_version),
            submit_step=grp.submit_policy_version,
            submit_seq=grp.submit_seq,
            submit_t=grp.submit_t,
            n_episodes=n_valid,
            n_pass=n_pass,
            episodes=list(valid_eps),
            tier=grp.tier,
        )
        self.carry_buffer.add(
            cg,
            stage=grp.stage,
            is_health_recheck=grp.is_health_recheck,
            target_episodes=grp.target_episodes,
            reward_span=group_reward_span if (self.progress_reward or self.graded_reward) else None,
            n_trainable_wins=n_trainable_wins,
        )
        self.groups_kept += 1
        self.episodes_kept += n_valid
        self.tier_episodes_kept[grp.tier] += n_valid
        for e in valid_eps:
            self.budget_tier_episodes_kept[str(e.get("budget_tier") or "default")] += 1
        self.suite_counters.add("kept", grp.suite)
        self.kept_rate.add(True)
        return {
            "action": "kept",
            "group_id": gid,
            "n_valid": n_valid,
            "n_pass": n_pass,
            "n_trainable_wins": n_trainable_wins,
            "n_trainable_losses": n_trainable_losses,
            "n_masked_eps": n_masked_eps,
            "tier": grp.tier,
            "min_pv": min_pv,
            "max_pv": max_pv,
        }

    def yield_summary(self) -> dict[str, Any]:
        # Note: carry_buffer.stale_dropped_count/episodes are subsets of
        # groups_kept/episodes_kept (admitted first, then expired stale later), so they
        # MUST NOT be added a second time into total_final_groups / total_decided_eps!
        buf_stale_groups = self.carry_buffer.stale_dropped_count
        buf_stale_eps = self.carry_buffer.stale_dropped_episodes
        net_groups_kept = max(0, self.groups_kept - buf_stale_groups)
        net_episodes_kept = max(0, self.episodes_kept - buf_stale_eps)

        total_final_groups = (
            self.groups_kept
            + self.groups_zero_var_dropped
            + self.groups_zero_var_early_stop
            + self.groups_sat_probe_discarded
            + self.groups_stale_dropped
        )
        total_decided_eps = (
            self.episodes_kept
            + self.episodes_zero_var_dropped
            + self.episodes_zero_var_early_stop
            + self.episodes_sat_probe_discarded
            + self.episodes_stale_dropped
            + self.episodes_stale_killed
        )
        wasted_eps = (
            self.episodes_zero_var_dropped
            + self.episodes_zero_var_early_stop
            + self.episodes_sat_probe_discarded
            + self.episodes_stale_dropped
            + buf_stale_eps
            + self.episodes_stale_killed
        )
        return {
            "groups_started": self.groups_started,
            "groups_completed": self.groups_completed,
            "groups_kept": self.groups_kept,
            "groups_net_kept": net_groups_kept,
            "groups_zero_var_dropped": self.groups_zero_var_dropped,
            "groups_masked_zero_var_dropped": self.groups_masked_zero_var_dropped,
            "groups_zero_var_early_stop": self.groups_zero_var_early_stop,
            "groups_sat_probe_discarded": self.groups_sat_probe_discarded,
            "groups_stale_dropped": self.groups_stale_dropped + buf_stale_groups,
            "groups_insufficient": self.groups_insufficient,
            "active_group_yield_pct": round(
                100.0 * net_groups_kept / max(1, total_final_groups), 2
            ),
            "completed_group_kept_pct": round(
                100.0 * self.groups_kept / max(1, total_final_groups), 2
            ),
            "episodes_kept": self.episodes_kept,
            "episodes_net_kept": net_episodes_kept,
            "episodes_zero_var_dropped": self.episodes_zero_var_dropped,
            "episodes_zero_var_early_stop": self.episodes_zero_var_early_stop,
            "episodes_sat_probe_discarded": self.episodes_sat_probe_discarded,
            "episodes_stale_dropped": self.episodes_stale_dropped + buf_stale_eps,
            "episodes_stale_killed": self.episodes_stale_killed,
            "episodes_insufficient": self.episodes_insufficient,
            "episodes_infra_errors": self.episodes_infra_errors,
            "episodes_valid_total": self.episodes_valid_total,
            "episodes_wins_total": self.episodes_wins_total,
            "kept_episode_yield_pct": round(
                100.0 * net_episodes_kept / max(1, total_decided_eps), 2
            ),
            "wasted_episode_pct": round(100.0 * wasted_eps / max(1, total_decided_eps), 2),
            "episodes_saved_by_sat_probe": int(
                self.yield_tracker.stats.get("episodes_saved_by_sat_probe", 0)
            ),
            "tier_episodes_total": dict(self.tier_episodes_total),
            "tier_episodes_kept": dict(self.tier_episodes_kept),
            "budget_tier_episodes_total": dict(self.budget_tier_episodes_total),
            "budget_tier_episodes_kept": dict(self.budget_tier_episodes_kept),
            "kept_rate_ema": round(self.kept_rate.rate(), 4),
        }


# ---------------------------------------------------------------------------
# 3. Active Stale Kill & Zero-Orphan Subprocess Registry
# ---------------------------------------------------------------------------

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 30.0,
) -> tuple[int, Any]:
    """Thread-safe, proxy-bypassing JSON HTTP helper for remote episode worker RPC."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=str(method).upper())
    try:
        with _NO_PROXY_OPENER.open(req, timeout=float(timeout_s)) as resp:
            status = int(getattr(resp, "status", 200))
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else str(exc)
    try:
        return status, json.loads(body) if body.strip() else {}
    except Exception:
        return status, body


@dataclass
class LiveProcess:
    ep_id: str
    group_id: str
    task: str
    init_state: int
    proc: subprocess.Popen[Any] | None
    pgid: int
    launch_policy_version: int
    sim_sock: str
    started_t: float = field(default_factory=time.monotonic)
    killed_reason: str | None = None
    remote_worker_url: str = ""


class ProcessRegistry:
    """Thread-safe registry of live child episode processes for active stale-kill & zero-orphan exit."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: dict[str, LiveProcess] = {}
        self.total_stale_kills: int = 0
        self.total_shutdown_kills: int = 0

    def register(self, lp: LiveProcess) -> None:
        with self._lock:
            self._procs[lp.ep_id] = lp

    def unregister(self, ep_id: str) -> LiveProcess | None:
        with self._lock:
            return self._procs.pop(ep_id, None)

    def get(self, ep_id: str) -> LiveProcess | None:
        with self._lock:
            return self._procs.get(ep_id)

    def live_count(self) -> int:
        with self._lock:
            return sum(1 for lp in self._procs.values() if lp.proc is None or lp.proc.poll() is None)

    def snapshot_live(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "ep_id": lp.ep_id,
                    "group_id": lp.group_id,
                    "pid": lp.proc.pid if lp.proc is not None else 0,
                    "pgid": lp.pgid,
                    "launch_policy_version": lp.launch_policy_version,
                    "alive": (lp.proc is None or lp.proc.poll() is None),
                    "killed_reason": lp.killed_reason,
                    "remote_worker_url": lp.remote_worker_url or None,
                }
                for lp in self._procs.values()
            ]

    @staticmethod
    def _terminate_batch(targets: list[LiveProcess], grace_s: float = 2.0) -> int:
        if not targets:
            return 0
        local_targets = [lp for lp in targets if lp.proc is not None]
        remote_targets = [lp for lp in targets if lp.proc is None and lp.remote_worker_url]

        # 0. Notify remote HTTP episode workers immediately
        if remote_targets:
            def _kill_remote(lp: LiveProcess) -> None:
                with contextlib.suppress(Exception):
                    _http_json(
                        "POST",
                        f"{lp.remote_worker_url.rstrip('/')}/kill_episode",
                        payload={"ep_id": lp.ep_id, "reason": lp.killed_reason or "stale_lag"},
                        timeout_s=5.0,
                    )

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(remote_targets))) as ex:
                list(ex.map(_kill_remote, remote_targets))

        # 1. Parallel SIGTERM to every local target's process group
        for lp in local_targets:
            assert lp.proc is not None
            if lp.proc.poll() is not None:
                continue
            try:
                os.killpg(lp.pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                with contextlib.suppress(OSError):
                    lp.proc.terminate()

        # 2. Bounded grace wait
        if local_targets:
            deadline = time.monotonic() + max(0.05, float(grace_s))
            while time.monotonic() < deadline:
                if all(lp.proc is not None and lp.proc.poll() is not None for lp in local_targets):
                    break
                time.sleep(0.05)

        # 3. SIGKILL survivors & reap
        killed = len(remote_targets)
        for lp in local_targets:
            assert lp.proc is not None
            if lp.proc.poll() is None:
                try:
                    os.killpg(lp.pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    with contextlib.suppress(OSError):
                        lp.proc.kill()
                with contextlib.suppress(Exception):
                    lp.proc.wait(timeout=2.0)
            killed += 1
        return killed

    def kill_stale(
        self,
        current_policy_version: int,
        max_policy_lag: int,
        *,
        doomed_group_ids: Iterable[str] = (),
        on_kill_ep: Callable[[str], None] | None = None,
        grace_s: float = 1.5,
    ) -> list[str]:
        """Immediately terminate running episodes whose policy version is doomed past `max_policy_lag`."""
        doomed_gset = set(doomed_group_ids)
        targets: list[LiveProcess] = []
        with self._lock:
            for lp in self._procs.values():
                if lp.killed_reason is not None:
                    continue
                lag = int(current_policy_version) - int(lp.launch_policy_version)
                if lag > int(max_policy_lag) or lp.group_id in doomed_gset:
                    lp.killed_reason = "stale_lag"
                    targets.append(lp)

        if not targets:
            return []

        self._terminate_batch(targets, grace_s=grace_s)
        killed_ids = [lp.ep_id for lp in targets]
        with self._lock:
            self.total_stale_kills += len(killed_ids)
        if on_kill_ep is not None:
            for ep_id in killed_ids:
                with contextlib.suppress(Exception):
                    on_kill_ep(ep_id)
        return killed_ids

    def kill_all(
        self,
        *,
        reason: str = "shutdown",
        on_kill_ep: Callable[[str], None] | None = None,
        grace_s: float = 3.0,
    ) -> int:
        """Terminate EVERY tracked live process group on exit/timeout -> zero orphans."""
        with self._lock:
            targets = list(self._procs.values())
            for lp in targets:
                if lp.killed_reason is None:
                    lp.killed_reason = reason
        if not targets:
            return 0
        n = self._terminate_batch(targets, grace_s=grace_s)
        with self._lock:
            self.total_shutdown_kills += n
        if on_kill_ep is not None:
            for lp in targets:
                with contextlib.suppress(Exception):
                    on_kill_ep(lp.ep_id)
        return n


# ---------------------------------------------------------------------------
# 4. High-Concurrency OSMesa Socket Manager (exclusive | hybrid | cold)
# ---------------------------------------------------------------------------


def build_osmesa_episode_env(
    *,
    sim_sock_dir: Path | None = None,
    libero_config_path: Path | None = None,
    libero_pro_asset_path: Path | None = None,
    lp_num_threads: int = 1,
) -> dict[str, str]:
    """Pure-CPU OSMesa environment for episode subprocesses (thread caps, no GPU, no HTTP proxy).

    ``LIBERO_CONFIG_PATH`` / ``LIBERO_PRO_ASSET_PATH`` are set only when given (or already set in the
    orchestrator's environment); the episode module itself comes from the installed package.
    """
    env = os.environ.copy()
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MUJOCO_GL"] = "osmesa"
    env["PYOPENGL_PLATFORM"] = "osmesa"
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["LP_NUM_THREADS"] = str(max(1, int(lp_num_threads)))
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if libero_config_path:
        env["LIBERO_CONFIG_PATH"] = str(libero_config_path)
    if libero_pro_asset_path:
        env["LIBERO_PRO_ASSET_PATH"] = str(libero_pro_asset_path)
    return env


class SimSocketManager:
    """Manages warm OSMesa UNIX sockets across high concurrency (`conc = 32..96`).

    Modes:
      - ``exclusive``: 1:1 checkout from existing `sim_w*.sock` (clamps concurrency to socket count if present).
      - ``hybrid``: 1:1 checkout from existing warm sockets when idle, seamless pure-CPU OSMesa
        overflow (`sim_sock=""`) when `concurrency > len(sim_socks)` (never blocks on `accept()`!).
      - ``cold``: pure-CPU in-process OSMesa for every worker (no sockets).
    """

    def __init__(
        self,
        *,
        sim_sock_dir: Path,
        concurrency: int,
        mode: str = "hybrid",
    ) -> None:
        if mode not in ("exclusive", "hybrid", "cold"):
            raise ValueError(f"Unsupported sim_share_mode: {mode!r}")
        self.sim_sock_dir = Path(sim_sock_dir)
        self.concurrency = max(1, int(concurrency))
        self.mode = mode

        self._warm_pool: Any = None
        self._sock_q: queue.Queue[str] = queue.Queue()
        self._discovered_socks: list[str] = []
        self.effective_concurrency: int = self.concurrency
        self._lock = threading.Lock()
        self.warm_checkouts: int = 0
        self.cold_overflow_checkouts: int = 0

    def start(self) -> dict[str, Any]:
        if self.mode == "cold":
            self.effective_concurrency = self.concurrency
            return {
                "mode": self.mode,
                "warm_sockets": 0,
                "effective_concurrency": self.effective_concurrency,
            }

        # Discover existing warm sockets
        if self.sim_sock_dir.is_dir():
            self._discovered_socks = sorted(str(p) for p in self.sim_sock_dir.glob("sim_w*.sock"))
        for s in self._discovered_socks:
            self._sock_q.put(s)

        if self.mode == "exclusive":
            if self._discovered_socks:
                self.effective_concurrency = min(self.concurrency, len(self._discovered_socks))
            else:
                self.effective_concurrency = self.concurrency
        else:
            # hybrid: full concurrency even when concurrency > len(sim_socks)
            self.effective_concurrency = self.concurrency

        return {
            "mode": self.mode,
            "warm_sockets": len(self._discovered_socks),
            "effective_concurrency": self.effective_concurrency,
        }

    def acquire(self, timeout_s: float = 1.0) -> tuple[str, Any]:
        """Return `(sim_socket_path_or_empty, lease_handle)`."""
        if self.mode == "cold":
            with self._lock:
                self.cold_overflow_checkouts += 1
            return "", None

        if self._warm_pool is not None:
            lease = self._warm_pool.acquire(timeout_s=max(30.0, timeout_s))
            with self._lock:
                self.warm_checkouts += 1
            return str(lease.socket_path), lease

        if self.mode == "exclusive":
            if not self._discovered_socks:
                with self._lock:
                    self.cold_overflow_checkouts += 1
                return "", None
            sock = self._sock_q.get(timeout=max(30.0, timeout_s))
            with self._lock:
                self.warm_checkouts += 1
            return sock, sock

        # hybrid: grab a warm socket if immediately idle, otherwise run cold pure-CPU OSMesa!
        try:
            sock = self._sock_q.get_nowait()
            with self._lock:
                self.warm_checkouts += 1
            return sock, sock
        except queue.Empty:
            with self._lock:
                self.cold_overflow_checkouts += 1
            return "", None

    def release(self, handle: Any, *, unhealthy: bool = False) -> None:
        if handle is None:
            return
        if self._warm_pool is not None:
            with contextlib.suppress(Exception):
                self._warm_pool.release(handle, unhealthy=unhealthy)
            return
        if isinstance(handle, str) and handle:
            self._sock_q.put(handle)

    def close(self) -> None:
        if self._warm_pool is not None:
            with contextlib.suppress(Exception):
                self._warm_pool.close()
            self._warm_pool = None


# ---------------------------------------------------------------------------
# 5. Topology-Agnostic Power-Centric Telemetry & 15s Heartbeat
# ---------------------------------------------------------------------------


def _read_cpu_stat() -> tuple[int, int]:
    try:
        parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
        vals = [int(x) for x in parts]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return sum(vals), idle
    except Exception:
        return 0, 0


def _read_mem_gb() -> tuple[float, float]:
    try:
        info: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            info[k] = int(v.strip().split()[0])
        tot = info.get("MemTotal", 0) / (1024 * 1024)
        avail = info.get("MemAvailable", 0) / (1024 * 1024)
        return round(tot - avail, 2), round(tot, 2)
    except Exception:
        return 0.0, 0.0


def _query_nvidia_smi() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5.0,
            stderr=subprocess.DEVNULL,
        )
        rows = []
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 7:
                pw = float(p[5]) if p[5] != "[N/A]" else 0.0
                plim = float(p[6]) if p[6] != "[N/A]" else 500.0
                rows.append(
                    {
                        "gpu": int(p[0]),
                        "util": float(p[1]),
                        "mem_mb": float(p[2]),
                        "mem_tot_mb": float(p[3]),
                        "temp_c": float(p[4]),
                        "power_w": round(pw, 1),
                        "power_limit_w": round(plim, 1),
                        "power_pct": round(100.0 * pw / max(1.0, plim), 1),
                    }
                )
        return rows
    except Exception:
        return []


def _p95(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    sxs = sorted(xs)
    return float(sxs[max(0, min(len(sxs) - 1, int(0.95 * len(sxs)) - 1))])


class PowerTelemetrySampler(threading.Thread):
    """Topology-agnostic 5s hardware sampler + 15s power & RL-yield heartbeat."""

    def __init__(
        self,
        *,
        out_jsonl: Path,
        proxy_url: str,
        sam3_urls: Sequence[str],
        train_gpus: Sequence[int],
        rollout_gpus: Sequence[int],
        state_provider: Callable[[], dict[str, Any]],
        interval_s: float = 5.0,
        heartbeat_interval_s: float = 15.0,
        gpu_tdp_w: float = 500.0,
        node_tdp_w: float = 4000.0,
        sam3_alert_threshold: int = 3,
    ) -> None:
        super().__init__(daemon=True, name="power-telemetry")
        self.out_jsonl = Path(out_jsonl)
        self.proxy_urls = [u.strip().rstrip("/") for u in str(proxy_url or "").split(",") if u.strip()]
        self.proxy_url = self.proxy_urls[0] if self.proxy_urls else ""
        self.sam3_urls = [u.rstrip("/") for u in sam3_urls if u.strip()]
        self.train_gpus = sorted(set(int(g) for g in train_gpus))
        self.rollout_gpus = sorted(set(int(g) for g in rollout_gpus))
        self.state_provider = state_provider
        self.interval_s = max(0.5, float(interval_s))
        self.heartbeat_interval_s = max(self.interval_s, float(heartbeat_interval_s))
        self.gpu_tdp_w = float(gpu_tdp_w)
        self.node_tdp_w = float(node_tdp_w)
        self.sam3_alert_threshold = max(1, int(sam3_alert_threshold))
        self.stop_ev = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self._sam3_fail_streak: dict[str, int] = {u: 0 for u in self.sam3_urls}
        self.sam3_alerts: list[dict[str, Any]] = []
        self._http = httpx.Client(timeout=3.0, trust_env=False) if httpx is not None else None

    def _get_json(self, url: str) -> dict[str, Any]:
        if self._http is None:
            return {}
        try:
            r = self._http.get(url)
            if r.status_code == 200:
                obj = r.json()
                return obj if isinstance(obj, dict) else {}
        except Exception:
            pass
        return {}

    def check_sam3_health(self) -> list[dict[str, Any]]:
        """Poll each SAM3 `/health` endpoint and log an explicit alert on consecutive failures."""
        healthy_stats: list[dict[str, Any]] = []
        for su in self.sam3_urls:
            resp = self._get_json(f"{su}/health")
            is_healthy = bool(resp) and (resp.get("ok") is not False) and (
                str(resp.get("status", "ok")).lower() not in ("error", "unhealthy", "failed")
            )
            if is_healthy:
                prev_streak = self._sam3_fail_streak.get(su, 0)
                if prev_streak >= self.sam3_alert_threshold:
                    print(
                        f"[SAM3 RECOVERED] {su}/health healthy again after {prev_streak} consecutive failures",
                        flush=True,
                    )
                self._sam3_fail_streak[su] = 0
                healthy_stats.append(resp)
            else:
                streak = self._sam3_fail_streak.get(su, 0) + 1
                self._sam3_fail_streak[su] = streak
                if streak >= self.sam3_alert_threshold and (
                    streak == self.sam3_alert_threshold or streak % self.sam3_alert_threshold == 0
                ):
                    alert = {
                        "ts": round(time.time(), 2),
                        "url": su,
                        "consecutive_failures": streak,
                    }
                    self.sam3_alerts.append(alert)
                    print(
                        f"[ALERT][SAM3 UNHEALTHY] {su}/health failed {streak} consecutive checks!",
                        flush=True,
                    )
        return healthy_stats

    def format_heartbeat(self, row: dict[str, Any]) -> str:
        node_w = float(row.get("node_power_w") or 0.0)
        node_tdp = max(1.0, self.node_tdp_w)
        node_pct = 100.0 * node_w / node_tdp
        tr_w = float(row.get("train_power_w") or 0.0)
        tr_per = tr_w / max(1, len(self.train_gpus))
        ro_w = float(row.get("rollout_power_w") or 0.0)
        ro_per = ro_w / max(1, len(self.rollout_gpus))
        st = row.get("orch") or {}
        proxy = row.get("proxy") or {}
        hit_pct = 100.0 * float(proxy.get("prefix_cache_hit_rate") or 0.0)
        return (
            f"[HEARTBEAT] node={node_w:.0f}/{node_tdp:.0f}W ({node_pct:.1f}%TDP) | "
            f"train_W={tr_w:.0f}W ({tr_per:.0f}W/gpu) | "
            f"rollout_W={ro_w:.0f}W ({ro_per:.0f}W/gpu) | "
            f"cpu={row.get('cpu_pct', 0.0):.0f}% ram={row.get('ram_used_gb', 0.0):.0f}GB | "
            f"rollout_tok/s={row.get('inst_comp_tok_s', 0.0):.0f} hit={hit_pct:.1f}% | "
            f"carry_ready={st.get('carry_ready_groups', 0)}/{st.get('target_groups', 0)} "
            f"inflight_grps={st.get('in_flight_groups', 0)} | "
            f"active_group_yield={st.get('active_group_yield_pct', 0.0):.1f}% "
            f"(kept={st.get('groups_kept', 0)} zvar_drop={st.get('groups_zero_var_total', 0)} "
            f"stale_drop={st.get('groups_stale_dropped', 0)} stale_kill={st.get('episodes_stale_killed', 0)}) | "
            f"pv={st.get('policy_version', 0)} steps={st.get('steps_done', 0)}"
        )

    def run(self) -> None:
        prev_tot, prev_idle = _read_cpu_stat()
        prev_t = time.monotonic()
        last_hb_t = prev_t
        prev_comp = 0
        self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with self.out_jsonl.open("a", encoding="utf-8") as fh:
            while not self.stop_ev.wait(self.interval_s):
                now = time.monotonic()
                dt = max(1e-3, now - prev_t)
                tot, idle = _read_cpu_stat()
                cpu_pct = 0.0
                if tot > prev_tot:
                    cpu_pct = round(100.0 * (1.0 - (idle - prev_idle) / (tot - prev_tot)), 1)
                prev_tot, prev_idle, prev_t = tot, idle, now

                mem_used, mem_tot = _read_mem_gb()
                gpus = _query_nvidia_smi()
                by_gid = {g["gpu"]: g for g in gpus}
                train_w = round(sum(by_gid[i]["power_w"] for i in self.train_gpus if i in by_gid), 1)
                rollout_w = round(sum(by_gid[i]["power_w"] for i in self.rollout_gpus if i in by_gid), 1)
                node_w = round(sum(g["power_w"] for g in gpus), 1)

                proxy_stats: dict[str, Any] = {}
                if len(self.proxy_urls) == 1:
                    proxy_stats = self._get_json(f"{self.proxy_urls[0]}/_tito/stats")
                elif len(self.proxy_urls) > 1:
                    agg_active: dict[str, Any] = {}
                    agg_inflight: dict[str, Any] = {}
                    tot_pt = tot_ct = tot_cached = tot_exact = tot_fb = 0
                    pvs: list[int] = []
                    for pu in self.proxy_urls:
                        st_j = self._get_json(f"{pu}/_tito/stats")
                        if not st_j:
                            continue
                        if st_j.get("policy_version") is not None:
                            pvs.append(int(st_j["policy_version"]))
                        tot_exact += int(st_j.get("tito_exact_count") or 0)
                        tot_fb += int(st_j.get("tito_fallback_count") or 0)
                        tot_pt += int(st_j.get("total_prompt_tokens") or 0)
                        tot_ct += int(st_j.get("total_completion_tokens") or 0)
                        tot_cached += int(st_j.get("total_cached_tokens") or 0)
                        if isinstance(st_j.get("active_episodes"), dict):
                            agg_active.update(st_j["active_episodes"])
                        if isinstance(st_j.get("inflight_requests"), dict):
                            agg_inflight.update(st_j["inflight_requests"])
                    proxy_stats = {
                        "policy_version": min(pvs) if pvs else None,
                        "tito_exact_count": tot_exact,
                        "tito_fallback_count": tot_fb,
                        "total_prompt_tokens": tot_pt,
                        "total_completion_tokens": tot_ct,
                        "total_cached_tokens": tot_cached,
                        "prefix_cache_hit_rate": round(tot_cached / tot_pt, 6) if tot_pt > 0 else 0.0,
                        "active_episodes": agg_active,
                        "inflight_requests": agg_inflight,
                    }
                cur_comp = int(proxy_stats.get("total_completion_tokens") or 0)
                inst_tok_s = round((cur_comp - prev_comp) / dt, 1) if cur_comp >= prev_comp else 0.0
                prev_comp = cur_comp

                sam3_stats = self.check_sam3_health()
                orch_state = self.state_provider()

                row = {
                    "ts": round(time.time(), 2),
                    "cpu_pct": cpu_pct,
                    "ram_used_gb": mem_used,
                    "ram_tot_gb": mem_tot,
                    "inst_comp_tok_s": inst_tok_s,
                    "node_power_w": node_w,
                    "node_tdp_pct": round(100.0 * node_w / max(1.0, self.node_tdp_w), 1),
                    "train_power_w": train_w,
                    "rollout_power_w": rollout_w,
                    "proxy": {
                        "policy_version": proxy_stats.get("policy_version"),
                        "tito_exact_count": proxy_stats.get("tito_exact_count"),
                        "tito_fallback_count": proxy_stats.get("tito_fallback_count"),
                        "total_prompt_tokens": proxy_stats.get("total_prompt_tokens"),
                        "total_completion_tokens": cur_comp,
                        "total_cached_tokens": proxy_stats.get("total_cached_tokens"),
                        "prefix_cache_hit_rate": proxy_stats.get("prefix_cache_hit_rate"),
                        "active_episodes": proxy_stats.get("active_episodes"),
                        "inflight_requests": proxy_stats.get("inflight_requests"),
                    },
                    "sam3": sam3_stats,
                    "orch": orch_state,
                    "gpus": gpus,
                }
                self.samples.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()

                if now - last_hb_t >= self.heartbeat_interval_s - 0.1:
                    last_hb_t = now
                    print(self.format_heartbeat(row), flush=True)
        if self._http is not None:
            self._http.close()

    def stop(self) -> None:
        self.stop_ev.set()

    def summarize_power(self) -> dict[str, Any]:
        all_gids = sorted(set(self.train_gpus) | set(self.rollout_gpus))
        gpu_pwr: dict[int, list[float]] = {i: [] for i in all_gids}
        gpu_util: dict[int, list[float]] = {i: [] for i in all_gids}
        gpu_mem: dict[int, list[float]] = {i: [] for i in all_gids}
        gpu_lim: dict[int, float] = {i: self.gpu_tdp_w for i in all_gids}
        for s in self.samples:
            for g in s.get("gpus") or []:
                gid = int(g["gpu"])
                gpu_pwr.setdefault(gid, []).append(float(g["power_w"]))
                gpu_util.setdefault(gid, []).append(float(g["util"]))
                gpu_mem.setdefault(gid, []).append(float(g["mem_mb"]))
                gpu_lim[gid] = float(g.get("power_limit_w") or self.gpu_tdp_w)

        def _grp_stats(gids: Sequence[int]) -> dict[str, Any]:
            valid_g = [g for g in gids if gpu_pwr.get(g)]
            if not valid_g:
                return {
                    "gpus": list(gids),
                    "total_mean_w": 0.0,
                    "per_gpu_mean_w": 0.0,
                    "per_gpu_p95_w": 0.0,
                    "per_gpu_max_w": 0.0,
                    "mean_tdp_pct": 0.0,
                }
            n_s = min(len(gpu_pwr[g]) for g in valid_g)
            per_gpu_series = [statistics.mean(gpu_pwr[g][k] for g in valid_g) for k in range(n_s)]
            tot_series = [sum(gpu_pwr[g][k] for g in valid_g) for k in range(n_s)]
            mean_pg = statistics.mean(per_gpu_series)
            return {
                "gpus": list(gids),
                "total_mean_w": round(statistics.mean(tot_series), 1),
                "per_gpu_mean_w": round(mean_pg, 1),
                "per_gpu_p95_w": round(_p95(per_gpu_series), 1),
                "per_gpu_max_w": round(max(per_gpu_series), 1),
                "mean_tdp_pct": round(100.0 * mean_pg / max(1.0, self.gpu_tdp_w), 1),
            }

        node_pwrs = [float(s.get("node_power_w") or 0.0) for s in self.samples]
        return {
            "gpu_tdp_limit_w": self.gpu_tdp_w,
            "node_tdp_limit_w": self.node_tdp_w,
            "node_mean_w": round(statistics.mean(node_pwrs), 1) if node_pwrs else 0.0,
            "node_p95_w": round(_p95(node_pwrs), 1) if node_pwrs else 0.0,
            "node_max_w": round(max(node_pwrs), 1) if node_pwrs else 0.0,
            "node_mean_tdp_pct": round(
                100.0 * statistics.mean(node_pwrs) / max(1.0, self.node_tdp_w), 1
            )
            if node_pwrs
            else 0.0,
            "train_gpus": _grp_stats(self.train_gpus),
            "rollout_gpus": _grp_stats(self.rollout_gpus),
            "per_gpu": {
                str(gid): {
                    "power_mean_w": round(statistics.mean(gpu_pwr[gid]), 1) if gpu_pwr.get(gid) else 0.0,
                    "power_p95_w": round(_p95(gpu_pwr[gid]), 1) if gpu_pwr.get(gid) else 0.0,
                    "power_max_w": round(max(gpu_pwr[gid]), 1) if gpu_pwr.get(gid) else 0.0,
                    "power_mean_tdp_pct": round(
                        100.0 * statistics.mean(gpu_pwr[gid]) / max(1.0, gpu_lim.get(gid, self.gpu_tdp_w)), 1
                    )
                    if gpu_pwr.get(gid)
                    else 0.0,
                    "util_mean": round(statistics.mean(gpu_util[gid]), 1) if gpu_util.get(gid) else 0.0,
                    "mem_max_mb": round(max(gpu_mem[gid]), 0) if gpu_mem.get(gid) else 0.0,
                }
                for gid in sorted(gpu_pwr)
            },
        }


# ---------------------------------------------------------------------------
# 6. Decoupled Producer-Consumer Async RL Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class OrchestratorConfig:
    run_id: str = "rupo"
    run_dir: Path = Path("runs/rupo")
    trace_dir: Path = Path("runs/rupo/traces")
    handshake_dir: Path = Path("runs/rupo/handshake")
    proxy_url: str = "http://127.0.0.1:18970"
    sglang_backends: list[str] = field(default_factory=list)
    sam3_urls: list[str] = field(default_factory=list)
    train_gpus: list[int] = field(default_factory=lambda: [0, 1])
    rollout_gpus: list[int] = field(default_factory=lambda: [2, 3, 4, 5, 6, 7])
    sim_sock_dir: Path = Path("runs/rupo/sim_socks")
    sim_share_mode: str = "hybrid"

    concurrency: int = 32
    target_groups: int = 8
    max_groups_per_step: int = 0
    max_low_groups_per_batch: int | None = None
    soak_min_groups: int = 0
    max_policy_lag: int = 2
    supply_batches: float = 1.5
    supply_cap: int = 0
    supply_cap_mode: str = "groups"
    min_worker_fill: float = 0.85
    initial_policy_version: int = 0
    live_config_poll_s: float = 5.0
    duration_s: float = 600.0
    max_steps: int = 0
    parity_episodes: int = 0
    skip_actor: bool = False
    flush_final_batch: bool = False

    # Episode runner args
    sim_python: str = field(default_factory=lambda: sys.executable)
    episode_module: str = DEFAULT_EPISODE_MODULE
    libero_config_path: Path | None = None
    libero_pro_asset_path: Path | None = None
    max_turns: int = 45
    max_tokens: int = 16384
    max_images: int = 64
    context_budget: int = 131072
    context_reserve: int = 0
    max_seq_len: int = 0
    episode_timeout_s: int = 1800
    train_step_timeout_s: float = 3600.0
    actor_pid_file: Path | None = None
    actor_dead_grace_s: float = 5.0
    admin_api_key: str = field(default_factory=lambda: os.environ.get("SIMPLE_RUA_SGLANG_ADMIN_KEY", ""))
    sync_retry_max_attempts: int = 2
    sync_retry_backoff_s: float = 2.0
    agg: str = "group_balanced_token_sum"
    icepop_high: float = 2.0
    mask_timeout_losers: bool = False
    loss_mask_truncated_turns: bool = True
    effort: str = "xhigh"
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int = 42

    # Telemetry & overnight reliability safeguards
    telemetry_interval_s: float = 5.0
    heartbeat_interval_s: float = 15.0
    gpu_tdp_w: float = 500.0
    node_tdp_w: float = 4000.0
    enable_telemetry: bool = True
    sam3_alert_threshold: int = 3
    nofile_target: int = 65536
    gc_enabled: bool = True
    gc_keep_recent_steps: int = 2
    gc_png_free_gb_thresh: float = 150.0
    gc_png_min_age_s: float = 1800.0
    step_records: bool = True

    # GRESO Tiered 64K / 128K Exploration Budgets (opt-in via --tiered-budget)
    tiered_budget: bool = False
    budget_std_comp_tokens: int = 57344
    budget_std_max_turns: int = 50
    budget_std_timeout_s: int = 1800
    budget_deep_comp_tokens: int = 114688
    budget_deep_max_turns: int = 80
    budget_deep_timeout_s: int = 2700
    budget_unseen_deep_slots: int = 2
    budget_deep_suites: tuple[str, ...] = ()

    # Graded anti-reward-hacking partial reward (opt-in via --graded-reward)
    graded_reward: bool = False
    partial_native_reward: float = 0.60
    partial_subgoal_scale: float = 0.35
    partial_held_reward: float = 0.10
    finish_fp_penalty: float = -0.10
    graded_min_var_span: float = 0.05
    no_held_reward_on_turn_limit: bool = False

    # Recipe variant of the reward / group-admission rules ("stage_ab" = release stages A/B, "stage_c" = stage C)
    rupo_variant: str = "stage_c"

    # Verifiable physical progress + action-token weighting (all opt-in)
    progress_reward: bool = False
    progress_alpha_p: float = 0.45
    progress_alpha_e: float = 0.05
    progress_turn_budget: int = 45
    progress_turn_lambda: float = 0.30
    progress_turn_clip: float = 2.0
    action_token_weight: float = 1.0
    think_token_weight: float = 1.0
    extra_episode_args: tuple[str, ...] = ()
    sensor_mode: str = "R"
    no_wrist_d405: bool = False

    # Step handshake transport: "shared_fs" (default) or "ssh" (trainer rank 0 on remote_actor_host)
    transport: str = "shared_fs"
    remote_actor_host: str = ""
    # Extra rollout capacity: remote HTTP episode worker daemon URLs (ep_worker_daemon on other nodes)
    remote_ep_workers: list[str] = field(default_factory=list)

    # GRESO config
    greso: PairGRESOConfig = field(default_factory=PairGRESOConfig)


def resolve_episode_budget(
    *,
    tier: str,
    pair_n: int,
    replicate: int,
    cfg: OrchestratorConfig,
    suite: str = "",
) -> EpisodeBudget:
    """Resolve per-episode exploration budget under GRESO Tiered 64K / 128K Exploration.

    When `cfg.tiered_budget` is False (default): returns `"default"` using legacy flat
    `cfg.max_turns` / `cfg.episode_timeout_s` and `max_comp_tokens=None` (proxy global cap).

    When `cfg.tiered_budget` is True:
      - `saturated` (Tier 1) or `mid` with `pair_n >= pair_min_samples` (`4`, Tier 2):
        `std` (`budget_std_comp_tokens=57344`, `budget_std_max_turns=50`, `budget_std_timeout_s=1800`).
      - Unless `suite` is in `cfg.budget_deep_suites` (e.g. `libero_10`, non-saturated), which gets `deep` directly!
      - Unseen (`mid` with `pair_n < pair_min_samples`): heterogeneous group —
        `replicate < budget_unseen_deep_slots` (`2/8`) gets `deep`, remaining `6/8` get `std`.
      - `low` (Tier 3) or `zero` (Tier 4):
        `deep` (`budget_deep_comp_tokens=114688`, `budget_deep_max_turns=80`, `budget_deep_timeout_s=2700`).
    """
    if not cfg.tiered_budget:
        return EpisodeBudget(
            budget_tier="default",
            max_comp_tokens=None,
            max_turns=int(cfg.max_turns),
            timeout_s=int(cfg.episode_timeout_s),
        )

    t_norm = str(tier or "").strip().lower()
    s_norm = str(suite or "").strip().lower()
    deep_suites = {str(x).strip().lower() for x in (getattr(cfg, "budget_deep_suites", ()) or ()) if str(x).strip()}
    pair_min_n = int(cfg.greso.pair_min_samples)
    if t_norm in ("low", "zero"):
        is_deep = True
    elif t_norm in ("saturated", "sat"):
        is_deep = False
    elif s_norm and s_norm in deep_suites:
        is_deep = True
    else:
        is_deep = int(pair_n) < pair_min_n and int(replicate) < int(cfg.budget_unseen_deep_slots)

    if is_deep:
        return EpisodeBudget(
            budget_tier="deep",
            max_comp_tokens=int(cfg.budget_deep_comp_tokens),
            max_turns=int(cfg.budget_deep_max_turns),
            timeout_s=int(cfg.budget_deep_timeout_s),
        )
    return EpisodeBudget(
        budget_tier="std",
        max_comp_tokens=int(cfg.budget_std_comp_tokens),
        max_turns=int(cfg.budget_std_max_turns),
        timeout_s=int(cfg.budget_std_timeout_s),
    )


class AsyncRLOrchestrator:
    """Decoupled multi-threaded producer-consumer RL orchestrator.

    Supports dependency injection of ``episode_runner`` and ``train_step_fn`` so the
    entire producer-consumer loop, 4-tier GRESO probing/expansion, supply throttling,
    staleness dropping, and active stale-kill can be verified deterministically on CPU.
    """

    def __init__(
        self,
        cfg: OrchestratorConfig,
        pool: Sequence[dict[str, Any]],
        *,
        episode_runner: Callable[[EpisodeJob, str, str, int], dict[str, Any]] | None = None,
        train_step_fn: Callable[[int, dict[str, Any]], dict[str, Any]] | None = None,
        parity_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        on_ep_done: Callable[[str], None] | None = None,
        sync_retry_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        on_set_episode_budget: Callable[[str, int, str], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.pool = list(pool)
        self.episode_runner = episode_runner
        self.train_step_fn = train_step_fn
        self.parity_fn = parity_fn
        self._custom_ep_done = on_ep_done
        self.sync_retry_fn = sync_retry_fn
        self._custom_set_episode_budget = on_set_episode_budget

        self.yield_tracker = PairYieldTracker(
            cfg.greso,
            wave_groups=max(1, int(cfg.target_groups)),
            seed=cfg.seed,
        )
        is_stage_ab = str(cfg.rupo_variant or "stage_c").strip().lower() == "stage_ab"
        if is_stage_ab:
            # stage_ab (release stages A/B): continuous progress rewards are admitted like graded rewards
            # (reward span >= graded_min_var_span) and 0-win groups are not capped.
            max_zw = None
        else:
            max_zw = 3 if cfg.progress_reward else (None if cfg.graded_reward else 0)
        self.max_zero_win_groups_per_batch: int | None = max_zw
        self.carry_buffer = AsyncCarryBuffer(
            max_policy_lag=cfg.max_policy_lag,
            mid_group_size=cfg.greso.mid_group_size,
            max_zero_win_groups=max_zw,
            max_buffered_zero_win=6,
        )
        self.collector = AsyncGroupCollector(
            run_id=cfg.run_id,
            yield_tracker=self.yield_tracker,
            carry_buffer=self.carry_buffer,
            max_policy_lag=cfg.max_policy_lag,
            max_seq_len=int(cfg.max_seq_len) if int(cfg.max_seq_len or 0) > 0 else cfg.context_budget,
            mask_timeout_losers=cfg.mask_timeout_losers,
            loss_mask_truncated_turns=cfg.loss_mask_truncated_turns,
            graded_reward=bool(cfg.graded_reward or (is_stage_ab and cfg.progress_reward)),
            partial_native_reward=cfg.partial_native_reward,
            partial_subgoal_scale=cfg.partial_subgoal_scale,
            partial_held_reward=cfg.partial_held_reward,
            finish_fp_penalty=cfg.finish_fp_penalty,
            graded_min_var_span=cfg.graded_min_var_span,
            no_held_reward_on_turn_limit=cfg.no_held_reward_on_turn_limit,
            progress_reward=bool(cfg.progress_reward) and not is_stage_ab,
            progress_alpha_p=float(cfg.progress_alpha_p),
            budget_resolver=self._resolve_budget_for_slot,
        )
        self.proc_registry = ProcessRegistry()
        self._proxy_urls: list[str] = [
            u.strip().rstrip("/") for u in str(cfg.proxy_url or "").split(",") if u.strip()
        ]
        self._primary_proxy_url: str = self._proxy_urls[0] if self._proxy_urls else ""
        self._ep_proxy_url: dict[str, str] = {}
        self._ep_dispatch_seq: int = 0
        self.disk_gc = DiskGarbageCollector(
            run_dir=cfg.run_dir,
            trace_dir=cfg.trace_dir,
            enabled=cfg.gc_enabled,
            keep_recent_steps=cfg.gc_keep_recent_steps,
            png_free_gb_thresh=cfg.gc_png_free_gb_thresh,
            png_min_age_s=cfg.gc_png_min_age_s,
        )
        self._in_flight_train_ep_ids: set[str] = set()
        self.startup_checks: dict[str, Any] = {}
        self.fatal_error: str | None = None

        # Supply throttle parameters
        self.target_groups = max(1, int(cfg.target_groups))
        self.max_groups_per_step = (
            int(cfg.max_groups_per_step)
            if int(cfg.max_groups_per_step) > 0
            else self.target_groups
        )
        if cfg.max_low_groups_per_batch is None:
            self.max_low_groups_per_batch: int | None = max(2, self.target_groups // 3)
        elif int(cfg.max_low_groups_per_batch) < 0:
            self.max_low_groups_per_batch = None
        else:
            self.max_low_groups_per_batch = int(cfg.max_low_groups_per_batch)
        self.supply_target_groups = max(
            self.target_groups + 1,
            int(math.ceil(self.target_groups * max(1.0, float(cfg.supply_batches)))),
        )
        self._explicit_supply_cap = int(cfg.supply_cap) if int(cfg.supply_cap) > 0 else 0

        # Suite weights proportional to pool composition (optionally tilted by greso.suite_priority_mult)
        suite_counts = collections.Counter(
            carry_over.base_suite_of(str(it["task"])) for it in self.pool
        )
        _sp_mult = dict(cfg.greso.suite_priority_mult) if cfg.greso.suite_priority_mult else {}
        self.suite_weights: dict[str, float] = {
            k: float(v) * max(0.05, float(_sp_mult.get(k, 1.0))) for k, v in suite_counts.items()
        }

        # Concurrency primitives
        self._lock = threading.RLock()
        self._supply_cv = threading.Condition(self._lock)
        self._train_cv = threading.Condition(self._lock)
        self.stop_event = threading.Event()

        self._expand_jobs: collections.deque[EpisodeJob] = collections.deque()
        self._pending_jobs: collections.deque[EpisodeJob] = collections.deque()

        self.current_policy_version: int = max(0, int(cfg.initial_policy_version))
        self._step_channel = _transport.make_step_channel(
            cfg.transport, remote_actor_host=str(cfg.remote_actor_host or "")
        )
        self.step_records_written: int = 0
        self.steps_done: int = 0
        self.steps_attempted: int = 0
        self.steps_skipped: int = 0
        self.train_steps: list[dict[str, Any]] = []
        self._live_config_mtime: float = 0.0
        self._live_actor_overrides: dict[str, Any] = {}
        self.parity_result: dict[str, Any] | None = None
        self._parity_candidates: list[dict[str, Any]] = []
        self._parity_done: bool = cfg.skip_actor or cfg.parity_episodes <= 0

        self.train_busy_s: float = 0.0
        self.train_wait_s: float = 0.0
        self._http = (
            httpx.Client(
                timeout=10.0,
                trust_env=False,
                limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
            )
            if httpx is not None
            else None
        )
        self._sim_mgr: SimSocketManager | None = None
        self._osmesa_env: dict[str, str] | None = None
        self._remote_ep_health: dict[str, tuple[float, bool]] = {}
        self._remote_ep_health_lock = threading.Lock()
        self._maybe_autoseed_from_actor_ready()

    def _maybe_autoseed_from_actor_ready(self) -> int:
        """Read `actor_ready.json` through the step channel and auto-seed `pv` when `--initial-policy-version 0`."""
        if self.cfg.skip_actor:
            return self.current_policy_version
        need_pv = (int(self.cfg.initial_policy_version) == 0 and self.current_policy_version == 0)
        if not need_pv:
            return self.current_policy_version
        channel = self._step_channel if self.train_step_fn is None else None
        ready = read_actor_ready(self.cfg.handshake_dir, channel=channel)
        if not isinstance(ready, dict):
            return self.current_policy_version
        if need_pv:
            try:
                resumed_step = int(ready.get("resumed_global_step") or 0)
            except (TypeError, ValueError):
                resumed_step = 0
            if resumed_step > 0:
                with self._lock:
                    if self.current_policy_version == 0:
                        self.current_policy_version = resumed_step
                        print(
                            f"[ASYNC-RL] Auto-seeded current_policy_version={resumed_step} from actor_ready.json",
                            flush=True,
                        )
        return self.current_policy_version

    # ---- Supply Budget Throttling ----

    def effective_supply_cap(self) -> int:
        if self._explicit_supply_cap > 0:
            return self._explicit_supply_cap
        kr = max(0.30, self.collector.kept_rate.rate())
        return max(
            self.supply_target_groups + 2,
            int(math.ceil(self.supply_target_groups / kr)) + 1,
        )

    def allowed_new_groups_locked(self) -> int:
        """Compute how many new groups may be opened without overflowing `supply_cap` / `supply_budget`."""
        carry_ready = self.carry_buffer.n_live_kept(
            self.current_policy_version,
            max_low_groups=self.max_low_groups_per_batch,
        )
        in_flight_groups = self.collector.n_active_groups()
        in_flight_work = self.collector.in_flight_work_groups()
        kept_rate = self.collector.kept_rate.rate()

        by_budget = carry_over.supply_budget(
            live_kept=carry_ready,
            outstanding_groups=in_flight_groups,
            kept_rate=kept_rate,
            supply_target_groups=self.supply_target_groups,
            in_flight=in_flight_work,
        )
        cap = self.effective_supply_cap()
        cap_mode = str(getattr(self.cfg, "supply_cap_mode", "groups") or "groups").strip().lower()
        if cap_mode == "work":
            # Fractional work-based cap: a group with 1/8 straggler left only counts as 0.125 work-groups
            # instead of blocking an entire slot and starving rollout GPUs before step dispatch.
            # Bounded by a generous hard integer group cap (2x cap) to keep active group memory bounded.
            hard_group_cap = max(cap * 2, cap + 16)
            by_work_cap = max(0, cap - (int(math.floor(in_flight_work)) + carry_ready))
            by_hard_cap = max(0, hard_group_cap - (in_flight_groups + carry_ready))
            by_cap = min(by_work_cap, by_hard_cap)
        else:
            by_cap = max(0, cap - (in_flight_groups + carry_ready))
        allowed = min(by_budget, by_cap)
        if allowed > 0:
            return allowed

        # v4/v6 worker-fill floor: prevent supply_budget or straggler tails from starving rollout GPUs
        # while Train still needs groups (carry_ready < supply_target_groups) and headroom remains.
        fill = max(0.0, min(1.0, float(self.cfg.min_worker_fill)))
        if by_cap > 0 and fill > 0.0 and carry_ready < self.supply_target_groups:
            eff_conc = max(
                1,
                int(
                    self._sim_mgr.effective_concurrency
                    if self._sim_mgr is not None
                    else self.cfg.concurrency
                ),
            )
            target_active = int(math.ceil(eff_conc * fill))
            if self.collector.n_active_episodes() < target_active:
                return 1
        return 0

    def maybe_reload_live_config(self) -> dict[str, Any]:
        """Hot-reload safe runtime knobs from `<handshake_dir>/live_config.json` without restarting.

        Returns a dict of `{key: new_value}` for fields updated on this call (empty dict if unchanged).
        """
        cfg_path = self.cfg.handshake_dir / "live_config.json"
        try:
            st = cfg_path.stat()
        except OSError:
            return {}
        if st.st_mtime <= self._live_config_mtime:
            return {}
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[LIVE CONFIG WARN] Failed parsing {cfg_path}: {exc}", flush=True)
            return {}
        if not isinstance(raw, dict):
            return {}

        applied: dict[str, Any] = {}
        with self._lock:
            self._live_config_mtime = st.st_mtime
            if "supply_cap" in raw and raw["supply_cap"] is not None:
                v = max(0, int(raw["supply_cap"]))
                if v != self._explicit_supply_cap:
                    self._explicit_supply_cap = v
                    self.cfg.supply_cap = v
                    applied["supply_cap"] = v
            if "supply_cap_mode" in raw and str(raw["supply_cap_mode"]).strip().lower() in ("groups", "work"):
                v_s = str(raw["supply_cap_mode"]).strip().lower()
                if v_s != self.cfg.supply_cap_mode:
                    self.cfg.supply_cap_mode = v_s
                    applied["supply_cap_mode"] = v_s
            if "min_worker_fill" in raw and raw["min_worker_fill"] is not None:
                v_f = max(0.0, min(1.0, float(raw["min_worker_fill"])))
                if abs(v_f - float(self.cfg.min_worker_fill)) > 1e-6:
                    self.cfg.min_worker_fill = v_f
                    applied["min_worker_fill"] = v_f
            if "max_policy_lag" in raw and raw["max_policy_lag"] is not None:
                v = max(1, int(raw["max_policy_lag"]))
                if v != int(self.cfg.max_policy_lag):
                    self.cfg.max_policy_lag = v
                    self.carry_buffer.max_policy_lag = v
                    self.collector.max_policy_lag = v
                    applied["max_policy_lag"] = v
            if "supply_batches" in raw and raw["supply_batches"] is not None:
                v_f = max(1.0, float(raw["supply_batches"]))
                if abs(v_f - float(self.cfg.supply_batches)) > 1e-6:
                    self.cfg.supply_batches = v_f
                    self.supply_target_groups = max(
                        self.target_groups + 1,
                        int(math.ceil(self.target_groups * v_f)),
                    )
                    applied["supply_batches"] = v_f
            if "target_groups" in raw and raw["target_groups"] is not None:
                v = max(1, int(raw["target_groups"]))
                if v != self.target_groups:
                    was_eq = self.max_groups_per_step == self.target_groups
                    self.target_groups = v
                    self.cfg.target_groups = v
                    if was_eq:
                        self.max_groups_per_step = v
                    self.supply_target_groups = max(
                        self.target_groups + 1,
                        int(math.ceil(self.target_groups * max(1.0, float(self.cfg.supply_batches)))),
                    )
                    applied["target_groups"] = v
            if "budget_unseen_deep_slots" in raw and raw["budget_unseen_deep_slots"] is not None:
                v = max(0, int(raw["budget_unseen_deep_slots"]))
                if v != int(self.cfg.budget_unseen_deep_slots):
                    self.cfg.budget_unseen_deep_slots = v
                    applied["budget_unseen_deep_slots"] = v
            if "episode_timeout_s" in raw and raw["episode_timeout_s"] is not None:
                v = max(60, int(raw["episode_timeout_s"]))
                if v != int(self.cfg.episode_timeout_s):
                    self.cfg.episode_timeout_s = v
                    applied["episode_timeout_s"] = v
            if "icepop_high" in raw and raw["icepop_high"] is not None:
                v_f = max(1.0, float(raw["icepop_high"]))
                if abs(v_f - float(self.cfg.icepop_high)) > 1e-6:
                    self.cfg.icepop_high = v_f
                    applied["icepop_high"] = v_f
            # Optional per-step actor pass-through overrides (e.g. eff_penalty_coef, lr_scale, kl_ref_coef)
            for ak, lo_bound in (
                ("eff_penalty_coef", 0.0),
                ("lr_scale", 1e-4),
                ("kl_ref_coef", 0.0),
                ("concise_win_bonus", 0.0),
                ("failure_len_weight_cap_ratio", 0.0),
                ("explore_dv_protect_frac", 0.0),
                ("repeat_turn_penalty", 0.0),
                ("action_token_weight", 0.1),
                ("think_token_weight", 0.1),
            ):
                if ak in raw:
                    if raw[ak] is None:
                        if ak in self._live_actor_overrides:
                            self._live_actor_overrides.pop(ak, None)
                            applied[ak] = None
                    else:
                        v_f = max(lo_bound, float(raw[ak]))
                        if self._live_actor_overrides.get(ak) != v_f:
                            self._live_actor_overrides[ak] = v_f
                            applied[ak] = v_f
            if applied:
                self._supply_cv.notify_all()
                self._train_cv.notify_all()
        if applied:
            print(f"[LIVE CONFIG] Hot-reloaded from {cfg_path}: {json.dumps(applied)}", flush=True)
        return applied

    # ---- Job Acquisition (Producer Side) ----

    def acquire_next_job(self, timeout_s: float = 0.5) -> EpisodeJob | None:
        deadline = time.monotonic() + timeout_s
        with self._supply_cv:
            while not self.stop_event.is_set():
                # Priority 0: Follow-up expansion jobs (if any) bypass new-group throttle,
                # but the lag guard rejects spawning follow-up work when lag >= max_policy_lag!
                while self._expand_jobs:
                    job = self._expand_jobs.popleft()
                    grp = self.collector.active_groups.get(job.group_id)
                    if (
                        grp is not None
                        and grp.state != "aborted_stale"
                        and (self.current_policy_version - grp.effective_min_pv()) < self.cfg.max_policy_lag
                    ):
                        return job

                # Priority 1: Remaining replicates of already-opened active groups
                while self._pending_jobs:
                    job = self._pending_jobs.popleft()
                    grp = self.collector.active_groups.get(job.group_id)
                    if grp is not None and grp.state != "aborted_stale":
                        return job

                # Priority 2: Open a new group if `supply_budget` & `supply_cap` allow
                if self.allowed_new_groups_locked() > 0:
                    allow_low = True
                    if self.max_low_groups_per_batch is not None:
                        low_limit = (
                            0
                            if self.max_low_groups_per_batch <= 0
                            else max(
                                self.max_low_groups_per_batch,
                                int(math.ceil(self.max_low_groups_per_batch * max(1.0, float(self.cfg.supply_batches)))),
                            )
                        )
                        cur_low = (
                            self.carry_buffer.n_buffered_tier(self.current_policy_version, "low")
                            + self.collector.n_active_tier("low")
                        )
                        allow_low = cur_low < low_limit
                    planned = self.yield_tracker.plan_next_group(
                        self.pool,
                        exclude_pairs=self.collector.active_pairs(),
                        soft_exclude_pairs=self.carry_buffer.pairs(),
                        allow_low=allow_low,
                    )
                    if planned is not None:
                        _, jobs = self.collector.open_group(
                            planned,
                            current_policy_version=self.current_policy_version,
                        )
                        if jobs:
                            first = jobs[0]
                            self._pending_jobs.extend(jobs[1:])
                            self._supply_cv.notify_all()
                            return first

                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._supply_cv.wait(timeout=min(0.25, rem))
        return None

    def _resolve_budget_for_slot(self, tier: str, pair_n: int, replicate: int, suite: str = "") -> EpisodeBudget:
        return resolve_episode_budget(
            tier=tier,
            pair_n=pair_n,
            replicate=replicate,
            cfg=self.cfg,
            suite=suite,
        )

    def _resolve_job_budget(self, job: EpisodeJob) -> EpisodeBudget:
        if job.ep_max_turns is not None and job.ep_timeout_s is not None:
            return EpisodeBudget(
                budget_tier=str(job.budget_tier or "default"),
                max_comp_tokens=job.ep_max_comp_tokens,
                max_turns=int(job.ep_max_turns),
                timeout_s=int(job.ep_timeout_s),
            )
        return self._resolve_budget_for_slot(job.tier, int(job.pair_n), int(job.replicate))

    def _register_episode_budget(
        self, ep_id: str, budget: EpisodeBudget, *, proxy_url: str = ""
    ) -> None:
        """Register per-episode completion budget with TITO proxy right before spawning."""
        if budget.max_comp_tokens is None:
            return
        if self._custom_set_episode_budget is not None:
            with contextlib.suppress(Exception):
                self._custom_set_episode_budget(
                    ep_id, int(budget.max_comp_tokens), str(budget.budget_tier)
                )
            return
        target_proxy = (proxy_url or self._primary_proxy_url).rstrip("/")
        if self._http is not None and target_proxy:
            try:
                resp = self._http.post(
                    f"{target_proxy}/_tito/set_episode_budget",
                    json={
                        "ep_id": ep_id,
                        "max_comp_tokens": int(budget.max_comp_tokens),
                        "budget_tier": str(budget.budget_tier),
                    },
                )
                if resp.status_code != 200:
                    print(
                        f"[BUDGET WARNING] set_episode_budget ep={ep_id} tier={budget.budget_tier} "
                        f"HTTP {resp.status_code}: {resp.text[:200]}",
                        flush=True,
                    )
            except Exception as exc:
                print(
                    f"[BUDGET WARNING] set_episode_budget ep={ep_id} tier={budget.budget_tier} "
                    f"failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )

    def _notify_ep_done(self, ep_id: str) -> None:
        with self._lock:
            ep_proxy = self._ep_proxy_url.pop(ep_id, "")
        if self._custom_ep_done is not None:
            with contextlib.suppress(Exception):
                self._custom_ep_done(ep_id)
            return
        target_proxy = (ep_proxy or self._primary_proxy_url).rstrip("/")
        if self._http is not None and target_proxy:
            with contextlib.suppress(Exception):
                self._http.post(
                    f"{target_proxy}/_tito/ep_done",
                    json={"ep_id": ep_id},
                )

    def _build_episode_cmd(
        self,
        job: EpisodeJob,
        ep_parent: Path,
        sim_sock: str,
        sam3_url: str,
        *,
        budget: EpisodeBudget | None = None,
        proxy_url: str = "",
    ) -> list[str]:
        eff_budget = budget if budget is not None else self._resolve_job_budget(job)
        target_proxy = (proxy_url or self._primary_proxy_url).rstrip("/")
        vllm_url = f"{target_proxy}/run/{self.cfg.run_id}/mode/train/ep/{job.ep_id}/v1"
        ep_module = str(self.cfg.episode_module).strip() or DEFAULT_EPISODE_MODULE
        cmd = [
            self.cfg.sim_python,
            "-u",
            "-m",
            ep_module,
            "--task",
            job.task,
            "--seed",
            str(job.init_state),
            "--replicate",
            str(job.replicate),
            "--out",
            str(ep_parent),
            "--gpu",
            "cpu",
            "--sam3-url",
            sam3_url,
            "--api",
            "chat",
            "--vllm-url",
            vllm_url,
            "--model",
            "qwen4-35b-a3b",
            "--chat-reasoning-effort",
            self.cfg.effort,
            "--temperature",
            str(self.cfg.temperature),
            "--top-p",
            str(self.cfg.top_p),
            "--top-k",
            str(self.cfg.top_k),
            "--max-turns",
            str(eff_budget.max_turns),
            "--max-tokens",
            str(self.cfg.max_tokens),
            "--max-images",
            str(self.cfg.max_images),
            "--context-budget",
            str(self.cfg.context_budget),
            "--context-reserve",
            str(int(self.cfg.context_reserve) if int(self.cfg.context_reserve or 0) > 0 else self.cfg.max_tokens),
            "--step-budget",
            str(step_limit_for(job.task, 10)),
            "--request-timeout-s",
            "300",
            "--budget-s",
            str(max(120, eff_budget.timeout_s - 30)),
            "--sensor-mode",
            str(self.cfg.sensor_mode),
            *([] if (self.cfg.no_wrist_d405 or str(self.cfg.sensor_mode) != "R") else ["--wrist-d405"]),
            "--render-backend",
            "mesa",
            "--strict-mode",
            "--logprobs",
            "1",
            "--save-pictures",
            "0",
        ]
        if sim_sock:
            cmd.extend(["--sim-socket", sim_sock])
        if self.cfg.extra_episode_args:
            cmd.extend(list(self.cfg.extra_episode_args))
        return cmd

    def _run_episode_subprocess(
        self,
        job: EpisodeJob,
        sim_sock: str,
        sam3_url: str,
        launch_pv: int,
        *,
        remote_url: str = "",
        proxy_url: str = "",
    ) -> dict[str, Any]:
        ep_id = job.ep_id
        ep_parent = self.cfg.run_dir / "episodes" / ep_id
        ep_parent.mkdir(parents=True, exist_ok=True)
        eff_budget = self._resolve_job_budget(job)
        target_proxy = (proxy_url or self._primary_proxy_url).rstrip("/")
        with self._lock:
            self._ep_proxy_url[ep_id] = target_proxy
        self._register_episode_budget(ep_id, eff_budget, proxy_url=target_proxy)
        cmd = self._build_episode_cmd(
            job, ep_parent, sim_sock, sam3_url, budget=eff_budget, proxy_url=target_proxy
        )

        if self._osmesa_env is None:
            with self._lock:
                if self._osmesa_env is None:
                    self._osmesa_env = build_osmesa_episode_env(
                        sim_sock_dir=self.cfg.sim_sock_dir,
                        libero_config_path=self.cfg.libero_config_path,
                        libero_pro_asset_path=self.cfg.libero_pro_asset_path,
                        lp_num_threads=1,
                    )

        t0 = time.monotonic()
        remote_url = str(remote_url or "").strip()

        stdout_s = ""
        stderr_s = ""
        timed_out = False
        rc = -1
        if remote_url:
            lp = LiveProcess(
                ep_id=ep_id,
                group_id=job.group_id,
                task=job.task,
                init_state=job.init_state,
                proc=None,
                pgid=0,
                launch_policy_version=launch_pv,
                sim_sock="",
                remote_worker_url=remote_url,
            )
            self.proc_registry.register(lp)
            try:
                status_c, resp = _http_json(
                    "POST",
                    f"{remote_url.rstrip('/')}/run_episode",
                    payload={
                        "ep_id": ep_id,
                        "cmd": cmd,
                        "timeout_s": float(eff_budget.timeout_s),
                    },
                    timeout_s=float(eff_budget.timeout_s) + 60.0,
                )
                if status_c == 200 and isinstance(resp, dict) and resp.get("ok"):
                    rc = int(resp.get("returncode", -1))
                    timed_out = bool(resp.get("timed_out", False))
                    if resp.get("killed_reason") and lp.killed_reason is None:
                        lp.killed_reason = str(resp["killed_reason"])
                    stdout_s = str(resp.get("stdout") or "")
                    stderr_s = str(resp.get("stderr") or "")
                    tar_b64 = str(resp.get("files_tar_gz_b64") or "")
                    if tar_b64:
                        import base64 as _b64
                        import io as _io
                        import tarfile as _tf

                        raw_tar = _b64.b64decode(tar_b64.encode("ascii"))
                        with _tf.open(fileobj=_io.BytesIO(raw_tar), mode="r:gz") as tf:
                            if sys.version_info >= (3, 12):
                                tf.extractall(path=str(ep_parent), filter="data")
                            else:
                                tf.extractall(path=str(ep_parent))
                else:
                    stderr_s = f"remote_ep_worker_http_{status_c}: {str(resp)[:250]}"
            except Exception as exc:
                self._mark_remote_ep_unhealthy(remote_url)
                stderr_s = f"remote_ep_worker_exc: {type(exc).__name__}: {exc}"
            finally:
                self.proc_registry.unregister(ep_id)
        else:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=self._osmesa_env,
                start_new_session=True,
            )
            lp = LiveProcess(
                ep_id=ep_id,
                group_id=job.group_id,
                task=job.task,
                init_state=job.init_state,
                proc=proc,
                pgid=proc.pid,
                launch_policy_version=launch_pv,
                sim_sock=sim_sock,
            )
            self.proc_registry.register(lp)
            try:
                try:
                    stdout_s, stderr_s = proc.communicate(timeout=eff_budget.timeout_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    if lp.killed_reason is None:
                        lp.killed_reason = "timeout"
                    self.proc_registry._terminate_batch([lp], grace_s=2.0)
                    with contextlib.suppress(Exception):
                        stdout_s, stderr_s = proc.communicate(timeout=2.0)
                rc = proc.returncode if proc.returncode is not None else -1
            finally:
                self.proc_registry.unregister(ep_id)

        dt = time.monotonic() - t0
        if lp.killed_reason == "stale_lag":
            return {
                "ep_id": ep_id,
                "group_id": job.group_id,
                "task": job.task,
                "seed": job.init_state,
                "replicate": job.replicate,
                "budget_tier": eff_budget.budget_tier,
                "ep_max_comp_tokens": eff_budget.max_comp_tokens,
                "ep_max_turns": eff_budget.max_turns,
                "ep_timeout_s": eff_budget.timeout_s,
                "ok": False,
                "strict_success": False,
                "success": False,
                "end": "stale_killed",
                "killed_reason": "stale_lag",
                "launch_policy_version": launch_pv,
                "wall_s": round(dt, 2),
            }

        if timed_out or lp.killed_reason == "shutdown":
            return {
                "ep_id": ep_id,
                "group_id": job.group_id,
                "task": job.task,
                "seed": job.init_state,
                "replicate": job.replicate,
                "budget_tier": eff_budget.budget_tier,
                "ep_max_comp_tokens": eff_budget.max_comp_tokens,
                "ep_max_turns": eff_budget.max_turns,
                "ep_timeout_s": eff_budget.timeout_s,
                "ok": False,
                "strict_success": False,
                "success": False,
                "end": lp.killed_reason or "timeout",
                "killed_reason": lp.killed_reason,
                "launch_policy_version": launch_pv,
                "wall_s": round(dt, 2),
            }

        ep_dir = find_episode_dir(ep_parent)
        tito_path = self.cfg.trace_dir / f"{safe_ep_filename(ep_id)}.tito.jsonl"
        parsed: dict[str, Any] = {}
        for line in reversed((stdout_s or "").splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    break
                except Exception:
                    pass

        ok = rc == 0 and ep_dir is not None and tito_path.is_file()
        strict_ok, end_reason, native_ok = resolve_strict_outcome(parsed, ep_dir)
        ever_held = False
        final_subgoal_frac = 0.0
        ep_reward = 1.0 if strict_ok else 0.0
        reward_tier = "strict_win" if strict_ok else "fail"
        if self.cfg.progress_reward:
            progress_mod = progress_stage_ab if str(self.cfg.rupo_variant).strip().lower() == "stage_ab" else progress_stage_c
            nres = progress_mod.compute_progress_trace(
                ep_dir,
                strict_ok=bool(strict_ok),
                native_ok=bool(native_ok),
                end_reason=end_reason,
                alpha_p=float(self.cfg.progress_alpha_p),
                alpha_e=float(self.cfg.progress_alpha_e),
                turn_budget=int(self.cfg.progress_turn_budget),
                finish_fp_penalty=float(self.cfg.finish_fp_penalty),
            )
            ep_reward = float(nres.reward)
            reward_tier = str(nres.reward_tier)
            ever_held, final_subgoal_frac = tito_dataset.extract_judge_progress(ep_dir)
        elif self.cfg.graded_reward:
            ever_held, final_subgoal_frac = tito_dataset.extract_judge_progress(ep_dir)
            ep_reward, reward_tier = tito_dataset.compute_graded_reward(
                strict_ok=bool(strict_ok),
                native_ok=bool(native_ok),
                end_reason=end_reason,
                ever_held=ever_held,
                final_subgoal_frac=final_subgoal_frac,
                partial_native_reward=float(self.cfg.partial_native_reward),
                partial_subgoal_scale=float(self.cfg.partial_subgoal_scale),
                partial_held_reward=float(self.cfg.partial_held_reward),
                finish_fp_penalty=float(self.cfg.finish_fp_penalty),
                no_held_reward_on_turn_limit=bool(self.cfg.no_held_reward_on_turn_limit),
            )
        trace_info = inspect_tito_trace_versions(
            tito_path,
            fallback_policy_version=launch_pv,
            strict_success=bool(strict_ok),
            end_reason=end_reason,
            max_seq_len=int(self.cfg.max_seq_len) if int(self.cfg.max_seq_len or 0) > 0 else self.cfg.context_budget,
            mask_timeout_losers=self.cfg.mask_timeout_losers,
            loss_mask_truncated_turns=self.cfg.loss_mask_truncated_turns,
        )
        if trace_info["has_trace_versions"]:
            min_pv = int(trace_info["min_policy_version"])
            max_pv = int(trace_info["max_policy_version"])
        else:
            min_pv = int(launch_pv)
            max_pv = int(launch_pv)

        return {
            "ep_id": ep_id,
            "group_id": job.group_id,
            "task": job.task,
            "seed": job.init_state,
            "replicate": job.replicate,
            "suite": job.suite,
            "budget_tier": eff_budget.budget_tier,
            "ep_max_comp_tokens": eff_budget.max_comp_tokens,
            "ep_max_turns": eff_budget.max_turns,
            "ep_timeout_s": eff_budget.timeout_s,
            "ep_dir": str(ep_dir) if ep_dir else "",
            "tito_path": str(tito_path) if tito_path.is_file() else "",
            "ok": ok,
            "strict_success": bool(strict_ok),
            "success": bool(strict_ok),
            "native_success": bool(native_ok),
            "ever_held": bool(ever_held),
            "final_subgoal_frac": float(final_subgoal_frac),
            "reward": float(ep_reward),
            "reward_tier": reward_tier,
            "end": end_reason,
            "turns": int(parsed.get("turns") or trace_info["trace_turns"]),
            "step": int(parsed.get("step") or 0),
            "completion_tokens": trace_info["completion_tokens"],
            "n_asst_tokens": trace_info["n_asst_tokens"],
            "overbudget_masked": trace_info["overbudget_masked"],
            "all_turns_truncated": trace_info["all_turns_truncated"],
            "n_invalid_logprob_turns": trace_info["n_invalid_logprob_turns"],
            "max_seq_len_seen": trace_info["max_seq_len_seen"],
            "launch_policy_version": launch_pv,
            "min_policy_version": min_pv,
            "max_policy_version": max_pv,
            "wall_s": round(dt, 2),
            "sam3_url": sam3_url,
            "sim_sock": sim_sock,
            "rc": rc,
            "stderr_tail": (stderr_s or "")[-300:] if not ok else "",
        }

    def on_episode_finished(self, ep_rec: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if ep_rec.get("ok") and not self._parity_done:
                self._parity_candidates.append(ep_rec)
                if len(self._parity_candidates) >= self.cfg.parity_episodes:
                    self._train_cv.notify_all()

            res = self.collector.on_episode_complete(
                ep_rec,
                current_policy_version=self.current_policy_version,
            )
            dropped_ep_ids = res.get("dropped_ep_ids") or []
            if dropped_ep_ids:
                self.disk_gc.record_episodes(self.steps_done, dropped_ep_ids)
            act = res.get("action")
            if act == "expand":
                for ej in res.get("expand_jobs") or []:
                    self._expand_jobs.append(ej)
                self._supply_cv.notify_all()
            elif act == "kept":
                self._train_cv.notify_all()
                self._supply_cv.notify_all()
            else:
                self._supply_cv.notify_all()
            return res

    def _mark_remote_ep_unhealthy(self, url: str) -> None:
        u = str(url or "").strip().rstrip("/")
        if not u:
            return
        with self._remote_ep_health_lock:
            self._remote_ep_health[u] = (time.monotonic(), False)

    def _is_remote_ep_healthy(self, url: str, ttl_s: float = 10.0) -> bool:
        u = str(url or "").strip().rstrip("/")
        if not u:
            return True
        now = time.monotonic()
        with self._remote_ep_health_lock:
            cached = self._remote_ep_health.get(u)
            if cached is not None and (now - cached[0]) < ttl_s:
                return cached[1]
        ok = False
        try:
            st, resp = _http_json("GET", f"{u}/health", timeout_s=1.5)
            ok = st == 200 and isinstance(resp, dict) and bool(resp.get("ok", True))
        except Exception:
            ok = False
        with self._remote_ep_health_lock:
            self._remote_ep_health[u] = (time.monotonic(), ok)
        return ok

    def _resolve_worker_remote_url(self, remote_slots: list[str], worker_idx: int) -> str:
        """Pick preferred remote_ep_worker slot; if any remote node is temporarily down
        (e.g. Train node hot-restart), evenly redistribute across all remaining live nodes
        (exact 1/M split) and auto-recover once healthy."""
        n = len(remote_slots)
        if n <= 1:
            return ""
        pref = str(remote_slots[worker_idx % n] or "").strip()
        if not pref or self._is_remote_ep_healthy(pref):
            return pref
        live = [str(s or "").strip() for s in remote_slots if not s or self._is_remote_ep_healthy(str(s))]
        return live[worker_idx % len(live)] if live else ""

    def _worker_loop(self, worker_idx: int) -> None:
        sam3_urls = self.cfg.sam3_urls or [""]
        sam3_url = sam3_urls[worker_idx % len(sam3_urls)]
        # Static 50/50 (or 1/(1+K)) node assignment with live health failover so Train hot-restarts never fail eps!
        remote_slots = [""] + list(self.cfg.remote_ep_workers or [])
        assigned_proxy_url = (
            self._proxy_urls[worker_idx % len(self._proxy_urls)]
            if self._proxy_urls
            else ""
        )
        while not self.stop_event.is_set():
            job = self.acquire_next_job(timeout_s=0.5)
            if job is None:
                continue

            assigned_remote_url = self._resolve_worker_remote_url(remote_slots, worker_idx)
            sim_sock = ""
            lease: Any = None
            if self._sim_mgr is not None and not assigned_remote_url:
                try:
                    sim_sock, lease = self._sim_mgr.acquire(timeout_s=1.0)
                except Exception:
                    with self._supply_cv:
                        grp = self.collector.active_groups.get(job.group_id)
                        if grp is not None and grp.state != "aborted_stale":
                            if job.stage >= 2:
                                self._expand_jobs.appendleft(job)
                            else:
                                self._pending_jobs.appendleft(job)
                            self._supply_cv.notify_all()
                    continue

            unhealthy_sim = False
            try:
                with self._lock:
                    grp = self.collector.active_groups.get(job.group_id)
                    if self.stop_event.is_set() or grp is None or grp.state == "aborted_stale":
                        continue
                    launch_pv = self.current_policy_version

                if self.episode_runner is not None:
                    eff_budget = self._resolve_job_budget(job)
                    with self._lock:
                        self._ep_proxy_url[job.ep_id] = assigned_proxy_url
                    self._register_episode_budget(job.ep_id, eff_budget, proxy_url=assigned_proxy_url)
                    ep_rec = self.episode_runner(job, sim_sock, sam3_url, launch_pv)
                    if isinstance(ep_rec, dict):
                        ep_rec.setdefault("budget_tier", eff_budget.budget_tier)
                        ep_rec.setdefault("ep_max_comp_tokens", eff_budget.max_comp_tokens)
                else:
                    ep_rec = self._run_episode_subprocess(
                        job,
                        sim_sock,
                        sam3_url,
                        launch_pv,
                        remote_url=assigned_remote_url,
                        proxy_url=assigned_proxy_url,
                    )
                unhealthy_sim = not bool(ep_rec.get("ok")) and ep_rec.get("killed_reason") != "stale_lag"
                self.on_episode_finished(ep_rec)
            finally:
                self._notify_ep_done(job.ep_id)
                if self._sim_mgr is not None and lease is not None:
                    self._sim_mgr.release(lease, unhealthy=unhealthy_sim)

    # ---- Policy Version Advance + Active Stale Kill ----

    def _protected_ep_ids_locked(self) -> set[str]:
        """Collect all ep_ids currently referenced by active groups, CarryBuffer, parity, or in-flight train step."""
        protected: set[str] = set(self._in_flight_train_ep_ids)
        for grp in self.collector.active_groups.values():
            for e in grp.episodes:
                if e.get("ep_id"):
                    protected.add(str(e["ep_id"]))
        for cg in self.carry_buffer._buf.groups.values():
            for e in cg.episodes or ():
                if e.get("ep_id"):
                    protected.add(str(e["ep_id"]))
        if not self._parity_done:
            for e in self._parity_candidates:
                if e.get("ep_id"):
                    protected.add(str(e["ep_id"]))
        return protected

    def advance_policy_version(self, new_policy_version: int, *, step_completed: int | None = None) -> dict[str, Any]:
        """Advance policy version, prune stale buffered groups, and actively kill doomed running episodes."""
        with self._lock:
            self.current_policy_version = max(self.current_policy_version, int(new_policy_version))
            pv = self.current_policy_version
            buf_dropped = self.carry_buffer.drop_stale(pv)
            stale_ep_ids: list[str] = []
            for g in buf_dropped:
                self.collector.suite_counters.add("stale_dropped", g.suite)
                for e in g.episodes or ():
                    if e.get("ep_id"):
                        stale_ep_ids.append(str(e["ep_id"]))

            doomed_gids = self.collector.abort_stale_groups(pv)
            stale_ep_ids.extend(getattr(self.collector, "_last_aborted_ep_ids", ()))
            doomed_gset = set(doomed_gids)
            if doomed_gset:
                self._expand_jobs = collections.deque(
                    j for j in self._expand_jobs if j.group_id not in doomed_gset
                )
                self._pending_jobs = collections.deque(
                    j for j in self._pending_jobs if j.group_id not in doomed_gset
                )

            backoff_reset = False
            if step_completed is not None:
                backoff_reset = self.yield_tracker.on_train_step_complete(int(step_completed))
            step_tag = self.steps_done

        # Terminate doomed running child processes outside _lock so workers can release cleanly
        killed_eps = self.proc_registry.kill_stale(
            pv,
            self.cfg.max_policy_lag,
            doomed_group_ids=doomed_gids,
            on_kill_ep=self._notify_ep_done,
        )
        stale_ep_ids.extend(killed_eps)
        if stale_ep_ids:
            self.disk_gc.record_episodes(step_tag, stale_ep_ids)
        with self._lock:
            self._supply_cv.notify_all()
            self._train_cv.notify_all()
        return {
            "policy_version": pv,
            "buffer_stale_dropped": len(buf_dropped),
            "active_groups_aborted_stale": len(doomed_gids),
            "running_eps_stale_killed": len(killed_eps),
            "killed_ep_ids": killed_eps,
            "backoff_reset": backoff_reset,
        }

    # ---- Trainer Dispatcher Thread (Consumer Side) ----

    def _resolve_actor_pids(self) -> list[int]:
        if self.train_step_fn is not None or self.cfg.skip_actor or self.cfg.remote_actor_host:
            return []
        return resolve_actor_pids(self.cfg.handshake_dir, self.cfg.actor_pid_file)

    def _trigger_fatal_shutdown(self, tag: str, msg: str) -> None:
        print(f"[FATAL][{tag}] {msg}; triggering graceful orchestrator shutdown!", flush=True)
        with self._lock:
            if not self.fatal_error:
                self.fatal_error = msg
            self.stop_event.set()
            self._supply_cv.notify_all()
            self._train_cv.notify_all()

    def _dispatch_parity_handshake(self, eps: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "cmd": "parity",
            "step": 0,
            "trace_dir": str(self.cfg.trace_dir),
            "episodes": eps,
        }
        if self.parity_fn is not None:
            return self.parity_fn(payload)
        req_p = self.cfg.handshake_dir / "step_000_batch.json"
        done_p = self.cfg.handshake_dir / "step_000_done.json"
        atomic_write_json(req_p, payload)
        dt_sync = self._step_channel.deliver(req_p, eps, self.cfg.trace_dir)
        print(
            f"[PARITY] Dispatched M0 parity gate on {len(eps)} episodes "
            f"(transport={self.cfg.transport}, copy={dt_sync:.2f}s)...",
            flush=True,
        )
        return self._step_channel.wait_done(
            done_p,
            timeout_s=600.0,
            stop_event=self.stop_event,
            actor_pids=self._resolve_actor_pids(),
            dead_grace_s=float(self.cfg.actor_dead_grace_s),
        )

    def _dispatch_train_step_handshake(
        self,
        step_idx: int,
        groups: list[carry_over.CompletedGroup],
    ) -> dict[str, Any]:
        flat_eps: list[dict[str, Any]] = []
        group_meta: list[dict[str, Any]] = []
        for g in groups:
            flat_eps.extend(g.episodes or [])
            group_meta.append(
                {
                    "gid": g.gid,
                    "task": g.task,
                    "init_state": g.init_state,
                    "suite": g.suite,
                    "tier": g.tier,
                    "n_episodes": g.n_episodes,
                    "n_pass": g.n_pass,
                    "min_pv": g.min_idx,
                    "max_pv": g.max_idx,
                    "lag": g.lag_at(self.current_policy_version),
                }
            )
        next_step_num = self.current_policy_version + 1
        payload = {
            "cmd": "step",
            "step": next_step_num,
            "dispatch_idx": step_idx,
            "trace_dir": str(self.cfg.trace_dir),
            "episodes": flat_eps,
            "sglang_backends": list(self.cfg.sglang_backends),
            "proxy_url": self._primary_proxy_url,
            "agg": str(self.cfg.agg),
            "icepop_high": float(self.cfg.icepop_high),
            "mask_timeout_losers": bool(self.cfg.mask_timeout_losers),
            "loss_mask_truncated_turns": bool(self.cfg.loss_mask_truncated_turns),
            "graded_reward": bool(self.cfg.graded_reward),
            "partial_native_reward": float(self.cfg.partial_native_reward),
            "partial_subgoal_scale": float(self.cfg.partial_subgoal_scale),
            "partial_held_reward": float(self.cfg.partial_held_reward),
            "finish_fp_penalty": float(self.cfg.finish_fp_penalty),
            "no_held_reward_on_turn_limit": bool(self.cfg.no_held_reward_on_turn_limit),
            "progress_reward": bool(self.cfg.progress_reward),
            "progress_alpha_p": float(self.cfg.progress_alpha_p),
            "progress_alpha_e": float(self.cfg.progress_alpha_e),
            "progress_turn_budget": int(self.cfg.progress_turn_budget),
            "progress_turn_lambda": float(self.cfg.progress_turn_lambda),
            "progress_turn_clip": float(self.cfg.progress_turn_clip),
            "rupo_variant": str(self.cfg.rupo_variant),
            "action_token_weight": float(self.cfg.action_token_weight),
            "think_token_weight": float(self.cfg.think_token_weight),
            "drop_zero_var_groups": True,
            "async_rl_meta": {
                "n_groups": len(groups),
                "n_episodes": len(flat_eps),
                "train_policy_version": self.current_policy_version,
                "dispatch_idx": step_idx,
                "icepop_high": float(self.cfg.icepop_high),
                "mask_timeout_losers": bool(self.cfg.mask_timeout_losers),
                "loss_mask_truncated_turns": bool(self.cfg.loss_mask_truncated_turns),
                "groups": group_meta,
            },
        }
        with self._lock:
            if self._live_actor_overrides:
                for ok, ov in self._live_actor_overrides.items():
                    payload[ok] = ov
        if self.train_step_fn is not None:
            return self.train_step_fn(step_idx, payload)
        req_p = self.cfg.handshake_dir / f"step_{step_idx:03d}_batch.json"
        done_p = self.cfg.handshake_dir / f"step_{step_idx:03d}_done.json"
        atomic_write_json(req_p, payload)
        dt_sync = self._step_channel.deliver(req_p, flat_eps, self.cfg.trace_dir)
        print(
            f"[TRAIN STEP {next_step_num} (dispatch #{step_idx})] Dispatched {len(groups)} non-zero-var groups "
            f"({len(flat_eps)} eps, pv={self.current_policy_version}, agg={self.cfg.agg}, "
            f"icepop_high={self.cfg.icepop_high:g}, variant={self.cfg.rupo_variant}) to resident FSDP2 Actor "
            f"(transport={self.cfg.transport}, copy={dt_sync:.2f}s)...",
            flush=True,
        )
        return self._step_channel.wait_done(
            done_p,
            timeout_s=float(self.cfg.train_step_timeout_s),
            stop_event=self.stop_event,
            actor_pids=self._resolve_actor_pids(),
            dead_grace_s=float(self.cfg.actor_dead_grace_s),
        )

    def _maybe_retry_committed_sync(
        self,
        *,
        step_idx: int,
        cur_pv: int,
        res: dict[str, Any],
    ) -> dict[str, Any]:
        """Bounded orchestrator-side retry for a committed step whose SGLang/proxy sync failed.

        When the resident Actor has already committed `optimizer.step()` (`grad_finite=True,
        skipped=False`) and exported merged weights on disk, retry ONLY the failed backends
        (and/or proxy PV bump) up to `cfg.sync_retry_max_attempts` times before triggering
        fail-fast fatal shutdown. If weights cannot be re-synced from the orchestrator, return
        `res` immediately so caller fails fast without silent PV desync.
        """
        max_attempts = max(0, int(self.cfg.sync_retry_max_attempts))
        sync_raw = res.get("sync")
        if max_attempts <= 0 or not isinstance(sync_raw, dict):
            return res

        merged_sync: dict[str, Any] = dict(sync_raw)
        raw_backends = sync_raw.get("backends")
        merged_backends: dict[str, Any] = dict(raw_backends) if isinstance(raw_backends, dict) else {}

        # Identify failed backends
        remaining_failed: list[str]
        if isinstance(sync_raw.get("failed_backends"), list):
            remaining_failed = [str(b).strip() for b in sync_raw["failed_backends"] if str(b).strip()]
        elif merged_backends:
            remaining_failed = [
                str(b).strip()
                for b, info in merged_backends.items()
                if isinstance(info, dict) and not bool(info.get("ok"))
            ]
        elif int(sync_raw.get("n_backends_ok") or 0) == 0 and self.cfg.sglang_backends:
            remaining_failed = [str(b).strip() for b in self.cfg.sglang_backends if str(b).strip()]
        else:
            remaining_failed = []

        proxy_info = sync_raw.get("proxy")
        proxy_url = (
            str(proxy_info.get("url")).strip()
            if isinstance(proxy_info, dict) and proxy_info.get("url")
            else (self._primary_proxy_url or None)
        )
        proxy_only_failure = (
            len(remaining_failed) == 0
            and isinstance(proxy_info, dict)
            and not bool(proxy_info.get("ok", True))
            and bool(proxy_url)
        )

        export_info = res.get("export") if isinstance(res.get("export"), dict) else {}
        model_path = str(sync_raw.get("model_path") or export_info.get("export_dir") or "").strip()
        target_pv = parse_weight_version_int(sync_raw.get("policy_version"))
        if target_pv is None:
            target_pv = parse_weight_version_int(res.get("policy_version"))
        if target_pv is None:
            target_pv = cur_pv + 1
        weight_version = str(sync_raw.get("weight_version") or f"step_{target_pv}")
        sync_mode = str(sync_raw.get("sync_mode") or "retract")
        fp8_session = bool(sync_raw.get("fp8_weight_update_session", False))
        flush_cache = bool(sync_raw.get("flush_cache", True))

        # Verify retry is actually executable before attempting
        if self.sync_retry_fn is not None:
            can_retry = bool(remaining_failed) or proxy_only_failure
        elif remaining_failed:
            can_retry = bool(model_path) and Path(model_path).is_dir()
        elif proxy_only_failure:
            can_retry = True
        else:
            can_retry = False

        if not can_retry:
            return res

        orig_n_tot = int(sync_raw.get("n_backends") or len(merged_backends) or len(remaining_failed))
        retry_history: list[dict[str, Any]] = []

        for attempt in range(1, max_attempts + 1):
            if self.stop_event.is_set():
                break
            backoff_s = max(0.0, float(self.cfg.sync_retry_backoff_s)) * attempt
            if backoff_s > 0.0 and self.stop_event.wait(backoff_s):
                break

            print(
                f"[SYNC RETRY] dispatch={step_idx} pv={cur_pv}->{target_pv} "
                f"attempt={attempt}/{max_attempts} failed_backends={remaining_failed} "
                f"proxy_only={proxy_only_failure}",
                flush=True,
            )

            retry_req = {
                "backends": list(remaining_failed),
                "model_path": model_path,
                "weight_version": weight_version,
                "policy_version": target_pv,
                "proxy_url": proxy_url,
                "sync_mode": sync_mode,
                "fp8_weight_update_session": fp8_session,
                "flush_cache": flush_cache,
                "admin_api_key": self.cfg.admin_api_key,
                "proxy_only": proxy_only_failure,
                "attempt": attempt,
            }

            try:
                if self.sync_retry_fn is not None:
                    retry_res = self.sync_retry_fn(retry_req) or {}
                elif remaining_failed:
                    from .rollout import sglang_sync as sync_weights_client

                    retry_res = sync_weights_client.sync_weights_to_sglang(
                        backends=list(remaining_failed),
                        model_path=model_path,
                        weight_version=weight_version,
                        admin_api_key=self.cfg.admin_api_key,
                        proxy_url=proxy_url,
                        policy_version=target_pv,
                        flush_cache=flush_cache,
                        sync_mode=sync_mode,
                        fp8_weight_update_session=fp8_session,
                        timeout_s=180.0,
                        max_retries=1,
                        retry_backoff_s=1.0,
                        raise_on_error=False,
                    )
                else:
                    assert proxy_url is not None
                    from .rollout import sglang_sync as sync_weights_client

                    p_url = f"{proxy_url.rstrip('/')}/_tito/set_policy_version"
                    t_p0 = time.monotonic()
                    status, parsed, text = sync_weights_client._post_json(
                        p_url,
                        {"policy_version": target_pv},
                        {"Content-Type": "application/json"},
                        timeout_s=30.0,
                    )
                    p_dt = round(time.monotonic() - t_p0, 4)
                    p_ok = status == 200 and (parsed is None or parsed.get("ok", True) is not False)
                    retry_res = {
                        "ok": p_ok,
                        "failed_backends": [],
                        "backends": {},
                        "proxy": {
                            "url": proxy_url.rstrip("/"),
                            "skipped": False,
                            "ok": p_ok,
                            "status_code": status,
                            "latency_s": p_dt,
                            "response": parsed if parsed is not None else text[:300],
                            "error": None if p_ok else f"HTTP {status}: {text[:300]}",
                        },
                    }
            except Exception as exc:
                retry_res = {
                    "ok": False,
                    "failed_backends": list(remaining_failed),
                    "error": f"{type(exc).__name__}: {exc}",
                }

            if isinstance(retry_res.get("backends"), dict):
                merged_backends.update(retry_res["backends"])
            if "proxy" in retry_res and isinstance(retry_res["proxy"], dict):
                merged_sync["proxy"] = retry_res["proxy"]

            if isinstance(retry_res.get("failed_backends"), list):
                next_failed = [str(b).strip() for b in retry_res["failed_backends"] if str(b).strip()]
            elif isinstance(retry_res.get("backends"), dict):
                next_failed = [
                    b
                    for b in remaining_failed
                    if not bool((retry_res["backends"].get(b) or {}).get("ok"))
                ]
            else:
                next_failed = [] if bool(retry_res.get("ok")) else list(remaining_failed)

            if orig_n_tot > 0:
                merged_sync["n_backends"] = orig_n_tot
                merged_sync["n_backends_ok"] = max(0, orig_n_tot - len(next_failed))
            elif merged_backends:
                merged_sync["n_backends"] = len(merged_backends)
                merged_sync["n_backends_ok"] = sum(
                    1 for info in merged_backends.values() if isinstance(info, dict) and info.get("ok")
                )
            merged_sync["failed_backends"] = next_failed
            if merged_backends:
                merged_sync["backends"] = merged_backends

            proxy_now = merged_sync.get("proxy")
            proxy_ok_now = True if not isinstance(proxy_now, dict) else bool(proxy_now.get("ok", True))
            recovered = bool(retry_res.get("ok")) and len(next_failed) == 0 and proxy_ok_now
            retry_history.append(
                {
                    "attempt": attempt,
                    "retried_backends": list(remaining_failed),
                    "proxy_only": proxy_only_failure,
                    "ok": recovered,
                    "remaining_failed": list(next_failed),
                    "error": retry_res.get("error"),
                }
            )
            merged_sync["orchestrator_retries"] = retry_history

            if recovered:
                merged_sync["ok"] = True
                if "policy_version" not in merged_sync or merged_sync["policy_version"] is None:
                    merged_sync["policy_version"] = target_pv
                print(
                    f"[SYNC RETRY OK] dispatch={step_idx} recovered committed sync to pv={target_pv} "
                    f"on attempt {attempt}/{max_attempts}!",
                    flush=True,
                )
                return {**res, "ok": True, "sync": merged_sync}

            remaining_failed = next_failed
            proxy_only_failure = len(remaining_failed) == 0 and (not proxy_ok_now) and bool(proxy_url)

        merged_sync["ok"] = False
        merged_sync["orchestrator_retries"] = retry_history
        return {**res, "sync": merged_sync}

    def apply_train_step_result(
        self,
        step_idx: int,
        selected: list[carry_over.CompletedGroup],
        res: dict[str, Any] | None,
        busy_dt: float = 0.0,
    ) -> dict[str, Any] | None:
        """Apply actor step outcome under the commit / sync guards:
        - Advance PV & stale-kill ONLY on committed finite synced steps.
        - On committed finite non-skipped steps with `sync.ok == False` (BOTH `n_backends_ok == 0`
          and partial backend/proxy failure), run bounded orchestrator-side sync retry if exported
          weights are reachable; if STILL not all-green, trigger fail-fast fatal shutdown so
          Actor (`k+1`), SGLang, and Orchestrator (`k`) never silently desync!
        """
        if not should_advance_policy_version(res) and is_committed_sync_failure(res):
            assert isinstance(res, dict)
            with self._lock:
                pv_before_retry = self.current_policy_version
            res = self._maybe_retry_committed_sync(
                step_idx=step_idx,
                cur_pv=pv_before_retry,
                res=res,
            )

        can_advance = should_advance_policy_version(res)
        with self._lock:
            self.steps_attempted += 1
            if can_advance:
                for g in selected:
                    self.collector.suite_counters.add("trained", g.suite)
                self.steps_done += 1
            else:
                self.steps_skipped += 1
            self.train_steps.append(
                {
                    "step": step_idx,
                    "committed": can_advance,
                    "n_groups": len(selected),
                    "n_episodes": sum(g.n_episodes for g in selected),
                    "group_tiers": dict(collections.Counter(g.tier for g in selected)),
                    "max_lag": max((g.lag_at(self.current_policy_version) or 0) for g in selected)
                    if selected
                    else 0,
                    "dispatch_wall_s": round(busy_dt, 3),
                    "result": res,
                }
            )
            cur_pv = self.current_policy_version
            steps_done_now = self.steps_done

        adv_info: dict[str, Any] | None = None
        if can_advance:
            sync_obj = res.get("sync") if isinstance(res, dict) else None
            sync_pv = parse_weight_version_int(
                sync_obj.get("policy_version") if isinstance(sync_obj, dict) else None
            )
            next_pv = sync_pv if sync_pv is not None else (cur_pv + 1)
            adv_info = self.advance_policy_version(next_pv, step_completed=steps_done_now)
            if adv_info["running_eps_stale_killed"] or adv_info["buffer_stale_dropped"]:
                print(
                    f"[STALE GUARD pv={next_pv}] killed_running={adv_info['running_eps_stale_killed']} "
                    f"buf_dropped={adv_info['buffer_stale_dropped']} "
                    f"aborted_grps={adv_info['active_groups_aborted_stale']}",
                    flush=True,
                )

            # Per-step record (non-skipped steps only): step result + GRESO state under <run_dir>/steps/
            if self.cfg.step_records:
                with self._lock:
                    greso_payload = {
                        "step": next_pv,
                        "steps_done": self.steps_done,
                        "policy_version": self.current_policy_version,
                        "tier_counts": self.yield_tracker.tier_counts(self.pool),
                        "greso_snapshot": self.yield_tracker.snapshot(),
                        "rollout_yield": self.collector.yield_summary(),
                        "carry_ready_groups": self.carry_buffer.n_ready(
                            self.current_policy_version,
                            max_low_groups=self.max_low_groups_per_batch,
                        ),
                    }
                    step_done_payload = {
                        "step": next_pv,
                        "dispatch_idx": step_idx,
                        "policy_version": self.current_policy_version,
                        "n_groups": len(selected),
                        "n_episodes": sum(g.n_episodes for g in selected),
                        "dispatch_wall_s": round(busy_dt, 3),
                        "result": res,
                    }
                try:
                    _ckpt.write_step_record(
                        self.cfg.run_dir / "steps",
                        next_pv,
                        step_done_payload=step_done_payload,
                        greso_state_payload=greso_payload,
                    )
                    with self._lock:
                        self.step_records_written += 1
                except Exception as exc:
                    print(
                        f"[STEP RECORD WARNING] Failed to write step record for step {next_pv}: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
        else:
            if is_committed_sync_failure(res):
                sync_obj = res.get("sync") if isinstance(res, dict) else {}
                n_ok = int(sync_obj.get("n_backends_ok") or 0) if isinstance(sync_obj, dict) else 0
                n_tot = int(sync_obj.get("n_backends") or 0) if isinstance(sync_obj, dict) else 0
                failed_b = sync_obj.get("failed_backends") if isinstance(sync_obj, dict) else None
                retries = sync_obj.get("orchestrator_retries") if isinstance(sync_obj, dict) else None
                n_retries = len(retries) if isinstance(retries, list) else 0
                kind = (
                    "total_desync"
                    if n_ok == 0
                    else ("partial_backends" if (n_tot > 0 and n_ok < n_tot) else "proxy_or_unknown")
                )
                msg = (
                    f"sync_split_brain ({kind}) at dispatch={step_idx} pv={cur_pv}: "
                    f"n_backends_ok={n_ok}/{n_tot} failed={failed_b} retries={n_retries}"
                )
                self._trigger_fatal_shutdown("SYNC SPLIT-BRAIN", msg)
            else:
                with self._lock:
                    self._supply_cv.notify_all()
                    self._train_cv.notify_all()

        # Post-step disk GC: register consumed batch episodes & prune artifacts older than keep_recent_steps
        sel_ep_ids = [
            str(e["ep_id"])
            for g in selected
            for e in (g.episodes or ())
            if isinstance(e, dict) and e.get("ep_id")
        ]
        if sel_ep_ids:
            self.disk_gc.record_episodes(steps_done_now, sel_ep_ids)
        with self._lock:
            protected = self._protected_ep_ids_locked()
        self.disk_gc.prune(steps_done_now, protected_ep_ids=protected)
        return adv_info

    def _trainer_loop(self) -> None:
        if self.cfg.skip_actor:
            return

        # 1. Optional M0 parity gate
        while not self._parity_done and not self.stop_event.is_set():
            sample_eps: list[dict[str, Any]] | None = None
            with self._train_cv:
                if len(self._parity_candidates) >= self.cfg.parity_episodes:
                    sample_eps = list(self._parity_candidates[: self.cfg.parity_episodes])
                else:
                    self._train_cv.wait(timeout=0.5)
            if sample_eps is not None:
                try:
                    self.parity_result = self._dispatch_parity_handshake(sample_eps)
                    print(f"[PARITY DONE] {json.dumps(self.parity_result)}", flush=True)
                except InterruptedError:
                    return
                except (ActorDeadError, TimeoutError) as exc:
                    tag = "ACTOR DEAD" if isinstance(exc, ActorDeadError) else "ACTOR TIMEOUT"
                    self._trigger_fatal_shutdown(tag, f"parity failed: {exc}")
                    return
                with self._lock:
                    self._parity_done = True

        # 2. Continuous decoupled training consumer loop
        # Start dispatch numbering at `current_policy_version` so resumed runs emit step_015_batch.json
        # matching step record step_000015/ 1-to-1 (fresh runs start at 0 -> step_001_batch.json).
        step_idx = int(self.current_policy_version)
        min_need = (
            max(1, min(self.target_groups, int(self.cfg.soak_min_groups)))
            if int(self.cfg.soak_min_groups) > 0
            else self.target_groups
        )
        last_idle_liveness_t = time.monotonic()
        while not self.stop_event.is_set():
            if self.cfg.max_steps > 0 and self.steps_done >= self.cfg.max_steps:
                self.stop_event.set()
                break

            t_wait0 = time.monotonic()
            selected: list[carry_over.CompletedGroup] | None = None
            with self._train_cv:
                self.carry_buffer.drop_stale(self.current_policy_version)
                selected = self.carry_buffer.select(
                    self.current_policy_version,
                    target=min_need,
                    max_groups=self.max_groups_per_step,
                    suite_weights=self.suite_weights,
                    max_low_groups=self.max_low_groups_per_batch,
                )
                if selected is None:
                    self._train_cv.wait(timeout=0.5)
                    self.train_wait_s += time.monotonic() - t_wait0
                    now_t = time.monotonic()
                    if (now_t - last_idle_liveness_t) >= 5.0:
                        last_idle_liveness_t = now_t
                        watched = self._resolve_actor_pids()
                        dead = [p for p in watched if not is_pid_alive(p)]
                        if dead:
                            self._trigger_fatal_shutdown(
                                "ACTOR DEAD",
                                f"Resident actor PID(s) {dead} exited/OOM-killed while trainer idle",
                            )
                            return
                    continue
                # Immediately wake rollout workers to replenish while Actor trains!
                self._supply_cv.notify_all()
            self.train_wait_s += time.monotonic() - t_wait0

            step_idx += 1
            batch_ep_ids = [
                str(e["ep_id"])
                for g in selected
                for e in (g.episodes or ())
                if isinstance(e, dict) and e.get("ep_id")
            ]
            with self._lock:
                self._in_flight_train_ep_ids.update(batch_ep_ids)
            t_busy0 = time.monotonic()
            try:
                res = self._dispatch_train_step_handshake(step_idx, selected)
            except InterruptedError:
                break
            except (ActorDeadError, TimeoutError) as exc:
                tag = "ACTOR DEAD" if isinstance(exc, ActorDeadError) else "ACTOR TIMEOUT"
                self._trigger_fatal_shutdown(tag, f"step dispatch #{step_idx}: {exc}")
                break
            finally:
                with self._lock:
                    self._in_flight_train_ep_ids.difference_update(batch_ep_ids)
            busy_dt = time.monotonic() - t_busy0
            self.train_busy_s += busy_dt

            adv_info = self.apply_train_step_result(step_idx, selected, res, busy_dt=busy_dt)

            print(
                f"[TRAIN STEP {step_idx} {'DONE' if adv_info is not None else 'SKIPPED/NO-ADVANCE'}] "
                f"wall={busy_dt:.1f}s groups={len(selected)} "
                f"pv={self.current_policy_version} ok={res.get('ok') if isinstance(res, dict) else False} "
                f"grad_finite={res.get('grad_finite', True) if isinstance(res, dict) else False} "
                f"skipped={bool(res.get('skipped')) if isinstance(res, dict) else True}",
                flush=True,
            )

            if self.cfg.max_steps > 0 and self.steps_done >= self.cfg.max_steps:
                self.stop_event.set()
                break

    # ---- Telemetry Snapshot & Lifecycle ----

    def telemetry_state(self) -> dict[str, Any]:
        with self._lock:
            ys = self.collector.yield_summary()
            return {
                "carry_ready_groups": self.carry_buffer.n_ready(
                    self.current_policy_version,
                    max_low_groups=self.max_low_groups_per_batch,
                ),
                "carry_live_kept": self.carry_buffer.n_live_kept(
                    self.current_policy_version,
                    max_low_groups=self.max_low_groups_per_batch,
                ),
                "target_groups": self.target_groups,
                "in_flight_groups": self.collector.n_active_groups(),
                "in_flight_work_groups": round(self.collector.in_flight_work_groups(), 2),
                "supply_cap": self.effective_supply_cap(),
                "active_group_yield_pct": ys["active_group_yield_pct"],
                "kept_episode_yield_pct": ys["kept_episode_yield_pct"],
                "wasted_episode_pct": ys["wasted_episode_pct"],
                "groups_kept": ys["groups_kept"],
                "groups_zero_var_total": ys["groups_zero_var_dropped"]
                + ys["groups_zero_var_early_stop"],
                "groups_stale_dropped": ys["groups_stale_dropped"],
                "episodes_stale_killed": ys["episodes_stale_killed"],
                "live_subprocesses": self.proc_registry.live_count(),
                "policy_version": self.current_policy_version,
                "steps_done": self.steps_done,
                "budget_tier_episodes_total": ys["budget_tier_episodes_total"],
                "budget_tier_episodes_kept": ys["budget_tier_episodes_kept"],
            }

    def run(self) -> dict[str, Any]:
        self.cfg.run_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.trace_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.handshake_dir.mkdir(parents=True, exist_ok=True)
        self._maybe_autoseed_from_actor_ready()

        nofile_info = ensure_nofile_limit(target_soft=self.cfg.nofile_target)
        self.startup_checks["nofile"] = nofile_info
        if nofile_info.get("low_warning"):
            print(
                f"[ALERT][RLIMIT_NOFILE] soft={nofile_info.get('after_soft')} "
                f"hard={nofile_info.get('hard')} (<4096; may hit EMFILE at high concurrency!)",
                flush=True,
            )

        if self.episode_runner is None and self.cfg.sam3_urls and self._http is not None:
            sam3_startup: dict[str, bool] = {}
            for su in self.cfg.sam3_urls:
                su_clean = su.rstrip("/")
                ok_h = False
                try:
                    r = self._http.get(f"{su_clean}/health", timeout=3.0)
                    obj = r.json() if r.status_code == 200 else {}
                    ok_h = isinstance(obj, dict) and bool(obj) and obj.get("ok") is not False
                except Exception:
                    ok_h = False
                sam3_startup[su_clean] = ok_h
                if not ok_h:
                    print(f"[ALERT][SAM3 STARTUP] {su_clean}/health FAILED at startup!", flush=True)
            self.startup_checks["sam3_health"] = sam3_startup

        sim_info: dict[str, Any] = {"mode": "injected", "warm_sockets": 0, "effective_concurrency": self.cfg.concurrency}
        if self.episode_runner is None:
            self._sim_mgr = SimSocketManager(
                sim_sock_dir=self.cfg.sim_sock_dir,
                concurrency=self.cfg.concurrency,
                mode=self.cfg.sim_share_mode,
            )
            sim_info = self._sim_mgr.start()
            eff_conc = int(sim_info["effective_concurrency"])
            # Eagerly initialize the OSMesa env BEFORE spawning 48-96 concurrent worker threads
            self._osmesa_env = build_osmesa_episode_env(
                sim_sock_dir=self.cfg.sim_sock_dir,
                libero_config_path=self.cfg.libero_config_path,
                libero_pro_asset_path=self.cfg.libero_pro_asset_path,
                lp_num_threads=1,
            )
        else:
            eff_conc = max(1, int(self.cfg.concurrency))

        atexit.register(self.proc_registry.kill_all)

        sampler: PowerTelemetrySampler | None = None
        if self.cfg.enable_telemetry:
            sampler = PowerTelemetrySampler(
                out_jsonl=self.cfg.run_dir / "telemetry.jsonl",
                proxy_url=self.cfg.proxy_url,
                sam3_urls=self.cfg.sam3_urls,
                train_gpus=self.cfg.train_gpus,
                rollout_gpus=self.cfg.rollout_gpus,
                state_provider=self.telemetry_state,
                interval_s=self.cfg.telemetry_interval_s,
                heartbeat_interval_s=self.cfg.heartbeat_interval_s,
                gpu_tdp_w=self.cfg.gpu_tdp_w,
                node_tdp_w=self.cfg.node_tdp_w,
                sam3_alert_threshold=self.cfg.sam3_alert_threshold,
            )
            sampler.start()

        print(
            f"[ASYNC-RL] run_id={self.cfg.run_id} duration={self.cfg.duration_s:.0f}s "
            f"eff_conc={eff_conc} sim_mode={sim_info['mode']} warm_socks={sim_info['warm_sockets']} "
            f"target_groups={self.target_groups} max_lag={self.cfg.max_policy_lag} "
            f"min_worker_fill={self.cfg.min_worker_fill:.2f} icepop_high={self.cfg.icepop_high:g} "
            f"mask_timeout_losers={self.cfg.mask_timeout_losers} "
            f"tiered_budget={self.cfg.tiered_budget} "
            f"(std={self.cfg.budget_std_comp_tokens}/{self.cfg.budget_std_max_turns}t/{self.cfg.budget_std_timeout_s}s, "
            f"deep={self.cfg.budget_deep_comp_tokens}/{self.cfg.budget_deep_max_turns}t/{self.cfg.budget_deep_timeout_s}s, "
            f"unseen_deep={self.cfg.budget_unseen_deep_slots}) "
            f"train_gpus={self.cfg.train_gpus} rollout_gpus={self.cfg.rollout_gpus} "
            f"greso={self.cfg.greso.enabled} (W={self.cfg.greso.window_eps}, "
            f"G_sat={self.cfg.greso.sat_group_size}, G_mid={self.cfg.greso.mid_group_size}, "
            f"G_low={self.cfg.greso.low_group_size}, G_zero={self.cfg.greso.zero_group_size}, "
            f"zero_cap={100*self.cfg.greso.zero_budget_frac:.0f}%)",
            flush=True,
        )

        t0 = time.monotonic()
        workers = [
            threading.Thread(
                target=self._worker_loop, args=(i,), daemon=True, name=f"rollout-w{i}"
            )
            for i in range(eff_conc)
        ]
        trainer_th = threading.Thread(
            target=self._trainer_loop, daemon=True, name="trainer-dispatcher"
        )
        for th in workers:
            th.start()
        trainer_th.start()

        killed_on_shutdown = 0
        last_live_cfg_t = 0.0
        live_poll_s = max(1.0, float(getattr(self.cfg, "live_config_poll_s", 5.0)))
        try:
            while not self.stop_event.is_set():
                now_m = time.monotonic()
                if (now_m - last_live_cfg_t) >= live_poll_s:
                    last_live_cfg_t = now_m
                    self.maybe_reload_live_config()
                if self.cfg.duration_s > 0 and (now_m - t0) >= self.cfg.duration_s:
                    break
                if self.cfg.max_steps > 0 and self.steps_done >= self.cfg.max_steps:
                    break
                self.stop_event.wait(timeout=0.5)
        finally:
            self.stop_event.set()
            with self._lock:
                self._supply_cv.notify_all()
                self._train_cv.notify_all()
            killed_on_shutdown = self.proc_registry.kill_all(
                reason="shutdown",
                on_kill_ep=self._notify_ep_done,
                grace_s=3.0,
            )
            for rw_url in self.cfg.remote_ep_workers:
                with contextlib.suppress(Exception):
                    _http_json(
                        "POST",
                        f"{rw_url.rstrip('/')}/kill_all",
                        payload={"reason": "shutdown"},
                        timeout_s=5.0,
                    )
            for th in workers:
                th.join(timeout=5.0)
            trainer_th.join(timeout=5.0)
            if sampler is not None:
                sampler.stop()
                sampler.join(timeout=3.0)
            if self._sim_mgr is not None:
                self._sim_mgr.close()
            if self._http is not None:
                self._http.close()

        total_wall_s = time.monotonic() - t0
        samples = sampler.samples if sampler is not None else []
        cpu_pcts = [float(s["cpu_pct"]) for s in samples]
        ram_gbs = [float(s["ram_used_gb"]) for s in samples]
        final_proxy = samples[-1]["proxy"] if samples else {}
        total_comp_toks = int(final_proxy.get("total_completion_tokens") or 0)
        tot_train_t = self.train_busy_s + self.train_wait_s

        summary = {
            "run_id": self.cfg.run_id,
            "wall_s": round(total_wall_s, 2),
            "steps_done": self.steps_done,
            "steps_attempted": self.steps_attempted,
            "steps_skipped": self.steps_skipped,
            "final_policy_version": self.current_policy_version,
            "episode_timeout_s": self.cfg.episode_timeout_s,
            "min_worker_fill": self.cfg.min_worker_fill,
            "icepop_high": self.cfg.icepop_high,
            "mask_timeout_losers": self.cfg.mask_timeout_losers,
            "tiered_budget": {
                "enabled": self.cfg.tiered_budget,
                "std_comp_tokens": self.cfg.budget_std_comp_tokens,
                "std_max_turns": self.cfg.budget_std_max_turns,
                "std_timeout_s": self.cfg.budget_std_timeout_s,
                "deep_comp_tokens": self.cfg.budget_deep_comp_tokens,
                "deep_max_turns": self.cfg.budget_deep_max_turns,
                "deep_timeout_s": self.cfg.budget_deep_timeout_s,
                "unseen_deep_slots": self.cfg.budget_unseen_deep_slots,
            },
            "max_low_groups_per_batch": self.max_low_groups_per_batch,
            "topology": {
                "train_gpus": self.cfg.train_gpus,
                "rollout_gpus": self.cfg.rollout_gpus,
                "sglang_backends": self.cfg.sglang_backends,
                "sam3_urls": self.cfg.sam3_urls,
                "effective_concurrency": eff_conc,
                "sim_pool": sim_info,
            },
            "rollout_yield": self.collector.yield_summary(),
            "greso": {
                "config": {
                    "enabled": self.cfg.greso.enabled,
                    "window_eps": self.cfg.greso.window_eps,
                    "pair_min_samples": self.cfg.greso.pair_min_samples,
                    "sat_min_rate": self.cfg.greso.sat_min_rate,
                    "sat_min_samples": self.cfg.greso.sat_min_samples,
                    "sat_group_size": self.cfg.greso.sat_group_size,
                    "sat_reprobe_frac": self.cfg.greso.sat_reprobe_frac,
                    "sat_health_recheck_frac": self.cfg.greso.sat_health_recheck_frac,
                    "mid_group_size": self.cfg.greso.mid_group_size,
                    "low_max_rate": self.cfg.greso.low_max_rate,
                    "low_group_size": self.cfg.greso.low_group_size,
                    "zero_min_samples": self.cfg.greso.zero_min_samples,
                    "zero_group_size": self.cfg.greso.zero_group_size,
                    "zero_budget_frac": self.cfg.greso.zero_budget_frac,
                    "zero_backoff_after_fails": self.cfg.greso.zero_backoff_after_fails,
                    "backoff_reset_steps": self.cfg.greso.backoff_reset_steps,
                },
                "final_tier_counts": self.yield_tracker.tier_counts(self.pool),
                "snapshot": self.yield_tracker.snapshot(),
            },
            "carry_buffer": {
                "max_policy_lag": self.cfg.max_policy_lag,
                "remaining_ready_groups": self.carry_buffer.n_ready(self.current_policy_version),
                "total_admitted": self.carry_buffer.total_admitted,
                "total_selected": self.carry_buffer.total_selected,
                "stale_dropped_groups": self.carry_buffer.stale_dropped_count,
                "suite_starvation_report": self.collector.suite_counters.starvation_report(),
            },
            "trainer_duty_cycle": {
                "train_busy_s": round(self.train_busy_s, 2),
                "train_wait_s": round(self.train_wait_s, 2),
                "train_duty_cycle_pct": round(100.0 * self.train_busy_s / max(1e-6, tot_train_t), 2)
                if tot_train_t > 0
                else 0.0,
                "train_steps": self.train_steps,
            },
            "throughput": {
                "episodes_per_hour": round(
                    self.collector.episodes_valid_total * 3600.0 / max(1.0, total_wall_s), 1
                ),
                "aggregate_completion_tokens": total_comp_toks,
                "aggregate_comp_tok_per_s": round(total_comp_toks / max(1.0, total_wall_s), 1),
            },
            "power_summary": sampler.summarize_power() if sampler is not None else {},
            "cpu_pct_mean": round(statistics.mean(cpu_pcts), 1) if cpu_pcts else 0.0,
            "cpu_pct_max": round(max(cpu_pcts), 1) if cpu_pcts else 0.0,
            "ram_used_gb_max": round(max(ram_gbs), 1) if ram_gbs else 0.0,
            "final_proxy_stats": final_proxy,
            "final_sam3_stats": samples[-1]["sam3"] if samples else [],
            "sam3_alerts": list(sampler.sam3_alerts) if sampler is not None else [],
            "startup_checks": dict(self.startup_checks),
            "disk_gc": self.disk_gc.stats(),
            "step_records_written": int(self.step_records_written),
            "fatal_error": self.fatal_error,
            "m0_parity": self.parity_result,
            "orphan_cleanup": {
                "killed_on_shutdown": killed_on_shutdown,
                "total_stale_kills": self.proc_registry.total_stale_kills,
                "remaining_live_procs": self.proc_registry.live_count(),
            },
        }
        atomic_write_json(self.cfg.run_dir / "async_rl_summary.json", summary)
        return summary


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="RUPO asynchronous RL orchestrator (CarryBuffer + 4-tier pair GRESO)"
    )
    ap.add_argument("--run-id", default="rupo")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--trace-dir", type=Path, required=True)
    ap.add_argument("--handshake-dir", type=Path, required=True)
    ap.add_argument(
        "--pool-manifest", type=Path, required=True,
        help="training pool JSON (the release recipe uses configs/train_pool_libero40.json)",
    )
    ap.add_argument("--proxy-url", default="http://127.0.0.1:18970")
    ap.add_argument(
        "--sglang-backends",
        default="http://127.0.0.1:18902,http://127.0.0.1:18903,http://127.0.0.1:18904,http://127.0.0.1:18905,http://127.0.0.1:18906,http://127.0.0.1:18907",
    )
    ap.add_argument("--sam3-urls", default="http://127.0.0.1:19840,http://127.0.0.1:19841")
    ap.add_argument("--train-gpus", default="0,1", help="comma-separated Train GPU IDs (e.g. 0,1 or 0,1,2,3)")
    ap.add_argument(
        "--rollout-gpus",
        default="2,3,4,5,6,7",
        help="comma-separated Rollout GPU IDs (e.g. 2,3,4,5,6,7 or 4,5,6,7)",
    )
    ap.add_argument("--gpu-tdp-w", type=float, default=500.0)
    ap.add_argument("--node-tdp-w", type=float, default=4000.0)

    # High-concurrency OSMesa sim pool
    ap.add_argument("--sim-sock-dir", type=Path, required=True)
    ap.add_argument(
        "--sim-share-mode",
        choices=("exclusive", "hybrid", "cold"),
        default="hybrid",
        help="exclusive=1:1 warm socks; hybrid=warm socks + pure-CPU OSMesa overflow; cold=no warm sockets",
    )
    ap.add_argument("--concurrency", type=int, default=48, help="concurrent episodes in flight (32..96)")

    # Decoupled CarryBuffer & Supply Budget
    ap.add_argument(
        "--target-groups",
        "--train-target-groups",
        dest="target_groups",
        type=int,
        default=8,
        help="non-zero-var groups per train step (the release recipe uses 16)",
    )
    ap.add_argument("--max-groups-per-step", type=int, default=0, help="max groups popped per train step (0=target-groups)")
    ap.add_argument(
        "--max-low-groups-per-batch",
        type=int,
        default=None,
        help="max Tier-3 G_low groups per train step (default: max(2, target_groups // 3); -1 = unlimited)",
    )
    ap.add_argument("--soak-min-groups", type=int, default=0, help="min ready groups to trigger early steps during short soaks")
    ap.add_argument(
        "--max-policy-lag",
        "--carry-max-policy-lag",
        dest="max_policy_lag",
        type=int,
        default=2,
        help="max policy version lag before dropping/killing stale rollouts (default: 2)",
    )
    ap.add_argument("--supply-batches", type=float, default=1.5, help="buffered+inflight target multiple of target-groups")
    ap.add_argument("--supply-cap", type=int, default=0, help="hard cap on in_flight + carry_ready_groups (0=auto)")
    ap.add_argument(
        "--supply-cap-mode",
        choices=["groups", "work"],
        default="groups",
        help="how supply_cap counts active groups: 'groups' (integer count) or 'work' (fractional remaining episodes; prevents straggler-tail rollout starvation)",
    )
    ap.add_argument(
        "--initial-policy-version",
        type=int,
        default=0,
        help="starting policy_version when resuming from an existing checkpoint (default: 0)",
    )
    ap.add_argument(
        "--min-worker-fill",
        type=float,
        default=0.85,
        help="minimum rollout worker fill fraction (0..1) while carry_ready < supply_target and below supply_cap (default: 0.85; 0=off)",
    )

    # 4-Tier Rolling-Window (W=24) Pair-Level GRESO
    ap.add_argument("--group-size", "--greso-mid-g", dest="group_size", type=int, default=8)
    ap.add_argument("--greso-window", type=int, default=24)
    ap.add_argument("--greso-pair-min-n", type=int, default=4)
    ap.add_argument("--greso-sat-min-rate", type=float, default=0.90)
    ap.add_argument("--greso-sat-min-samples", type=int, default=16)
    ap.add_argument("--greso-sat-g", type=int, default=3, help="saturated light probe size (3 default, or 2)")
    ap.add_argument("--greso-sat-reprobe-frac", type=float, default=0.10)
    ap.add_argument("--greso-sat-health-recheck-frac", type=float, default=0.10)
    ap.add_argument("--greso-low-max-rate", type=float, default=0.25)
    ap.add_argument("--greso-low-g", type=int, default=12, help="low win-rate goldmine group size (12..16)")
    ap.add_argument("--greso-zero-min-samples", type=int, default=16)
    ap.add_argument("--greso-zero-g", type=int, default=8, help="dead-pair concentrated icebreaker group size (8..12)")
    ap.add_argument("--greso-zero-budget-frac", type=float, default=0.12, help="shared global icebreaker budget cap (0.10..0.15)")
    ap.add_argument("--greso-zero-backoff-fails", type=int, default=2, help="consecutive all-fail rounds before exponential backoff")
    ap.add_argument("--greso-backoff-reset-steps", type=int, default=15, help="auto-reset dead-pair backoff every N train steps")
    ap.add_argument("--disable-greso", action="store_true", help="disable GRESO for uniform baseline ablation")

    # Episode / Runtime / Telemetry
    ap.add_argument("--duration-s", type=float, default=600.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--parity-episodes", type=int, default=0)
    ap.add_argument("--skip-actor", action="store_true")
    ap.add_argument("--max-turns", type=int, default=45)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--max-images", type=int, default=64, help="max images per episode passed to the episode module")
    ap.add_argument("--context-budget", type=int, default=131072)
    ap.add_argument("--context-reserve", type=int, default=0, help="context reserve tokens passed to episode runner (0=max_tokens)")
    ap.add_argument("--max-seq-len", type=int, default=0, help="actor max_seq_len alignment for overbudget masking (0=context_budget)")
    ap.add_argument("--episode-timeout-s", type=int, default=1800)
    ap.add_argument("--train-step-timeout-s", type=float, default=3600.0, help="timeout waiting for actor step_NNN_done.json")
    ap.add_argument(
        "--actor-pid-file",
        type=Path,
        default=None,
        help="optional PID file for resident FSDP2 actor (also auto-reads pid from handshake_dir/actor_ready.json) for fast crash fail-stop",
    )
    ap.add_argument(
        "--admin-api-key",
        default=os.environ.get("SIMPLE_RUA_SGLANG_ADMIN_KEY", ""),
        help="SGLang admin API key used if orchestrator retries a failed committed weight sync "
        "(default: $SIMPLE_RUA_SGLANG_ADMIN_KEY)",
    )
    ap.add_argument(
        "--sync-retry-max-attempts",
        type=int,
        default=2,
        help="bounded orchestrator-side sync retry attempts on committed sync failure before fail-fast shutdown (default: 2)",
    )
    ap.add_argument(
        "--agg",
        default="group_balanced_token_sum",
        choices=("group_balanced_token_sum", "seq_mean_token_sum", "seq_mean_token_mean", "off"),
        help="loss aggregation mode sent in step_NNN_batch.json (default: group_balanced_token_sum)",
    )
    ap.add_argument(
        "--icepop-high",
        type=float,
        default=2.0,
        help="upper IcePop IS ratio clip threshold forwarded in step_NNN_batch.json and logged (default: 2.0)",
    )
    ap.add_argument(
        "--mask-timeout-losers",
        action="store_true",
        help="legacy v3 behavior: mask wall-clock timeout losers to 0 trainable tokens (default: False, Phase B/C unmasked)",
    )
    ap.add_argument(
        "--no-loss-mask-truncated-turns",
        action="store_true",
        help="keep finish_reason=='length' truncated turns trainable so rambling to max_tokens receives negative GRPO signal (default: False)",
    )
    ap.add_argument(
        "--tiered-budget",
        action="store_true",
        help="enable GRESO Tiered 64K/128K per-episode exploration budgets (default: False)",
    )
    ap.add_argument("--budget-std-comp-tokens", type=int, default=57344, help="std tier per-episode completion budget (default: 57344)")
    ap.add_argument("--budget-std-max-turns", type=int, default=50, help="std tier per-episode max turns (default: 50)")
    ap.add_argument("--budget-std-timeout-s", type=int, default=1800, help="std tier per-episode wall timeout in seconds (default: 1800)")
    ap.add_argument("--budget-deep-comp-tokens", type=int, default=114688, help="deep tier per-episode completion budget (default: 114688)")
    ap.add_argument("--budget-deep-max-turns", type=int, default=80, help="deep tier per-episode max turns (default: 80)")
    ap.add_argument("--budget-deep-timeout-s", type=int, default=2700, help="deep tier per-episode wall timeout in seconds (default: 2700)")
    ap.add_argument("--budget-unseen-deep-slots", type=int, default=2, help="deep-budget replicates per unseen mid group (default: 2)")
    ap.add_argument("--budget-deep-suites", default="", help="comma-separated suites (e.g. 'libero_10') that always receive deep budget unless saturated")
    ap.add_argument("--graded-reward", action="store_true", help="enable anti-reward-hacking graded terminal reward (1.0/0.60/subgoal/0.10/0/-0.10)")
    ap.add_argument("--partial-native-reward", type=float, default=0.60, help="reward for native_success=True & strict=False (default: 0.60)")
    ap.add_argument("--partial-subgoal-scale", type=float, default=0.35, help="scale for multi-subgoal end-state predicate fraction (default: 0.35)")
    ap.add_argument("--partial-held-reward", type=float, default=0.10, help="reward for ever_held=True on non-finish non-native fail (default: 0.10)")
    ap.add_argument("--finish-fp-penalty", type=float, default=-0.10, help="penalty for calling finish when native_success=False (default: -0.10)")
    ap.add_argument("--graded-min-var-span", type=float, default=0.05, help="minimum reward span within a group to keep under graded_reward (default: 0.05)")
    ap.add_argument("--no-held-reward-on-turn-limit", action="store_true", help="block ever_held partial reward when episode ends by turn_limit/timeout")
    ap.add_argument("--progress-reward", action="store_true", help="enable the verifiable physical progress reward + turn-level credit")
    ap.add_argument("--progress-alpha-p", type=float, default=0.45)
    ap.add_argument("--progress-alpha-e", type=float, default=0.05)
    ap.add_argument("--progress-turn-budget", type=int, default=45)
    ap.add_argument("--progress-turn-lambda", type=float, default=0.30)
    ap.add_argument("--progress-turn-clip", type=float, default=2.0)
    ap.add_argument(
        "--rupo-variant",
        choices=("stage_ab", "stage_c"),
        default="stage_c",
        help="reward / group-admission rules: stage_ab = release stages A and B, stage_c = release stage C",
    )
    ap.add_argument("--action-token-weight", type=float, default=1.0)
    ap.add_argument("--think-token-weight", type=float, default=1.0)
    ap.add_argument(
        "--episode-module",
        default=DEFAULT_EPISODE_MODULE,
        help=f"python module run as `python -m <module>` for each episode (default: {DEFAULT_EPISODE_MODULE})",
    )
    ap.add_argument("--extra-episode-args", default="", help="optional space-separated extra CLI args forwarded to the episode module")
    ap.add_argument("--sensor-mode", default="R", choices=("ideal", "R", "stress"), help="adapter depth sensor mode (default: R)")
    ap.add_argument("--no-wrist-d405", action="store_true", help="disable D405 wrist depth noise (automatically off when sensor-mode != R)")
    ap.add_argument(
        "--transport",
        choices=("shared_fs", "ssh"),
        default="shared_fs",
        help="step handshake transport to the trainer (shared_fs: run dirs on a shared filesystem; ssh: copy over ssh)",
    )
    ap.add_argument("--remote-actor-host", default="", help="ssh host of trainer rank 0 (transport=ssh only)")
    ap.add_argument("--remote-ep-workers", default="", help="comma-separated remote HTTP episode worker daemon URLs (e.g. http://<node>:18980) for extra rollout capacity")
    ap.add_argument("--suite-priority-mult", default="", help="optional comma-separated suite multipliers e.g. 'libero_10=2.0,libero_spatial=1.6'")
    ap.add_argument("--greso-max-l10-frac", type=float, default=0.35, help="max rolling fraction of libero_10 dispatches (default: 0.35)")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--telemetry-interval-s", type=float, default=5.0)
    ap.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    ap.add_argument("--sam3-alert-threshold", type=int, default=3, help="consecutive SAM3 /health failures before alert")
    ap.add_argument("--nofile-target", type=int, default=65536, help="target soft RLIMIT_NOFILE at startup")
    ap.add_argument("--disable-gc", action="store_true", help="disable post-step disk GC of old traces & episode dirs")
    ap.add_argument("--gc-keep-recent-steps", type=int, default=2, help="retain raw traces/episodes for last N steps")
    ap.add_argument("--gc-png-free-gb-thresh", type=float, default=150.0, help="sweep unreferenced CAS PNGs when free GB < thresh (0=off)")
    ap.add_argument("--gc-png-min-age-s", type=float, default=1800.0, help="min age (s) before unreferenced CAS PNGs may be swept")
    ap.add_argument("--no-step-records", action="store_true", help="do not write <run-dir>/steps/step_NNNNNN/ records")
    ap.add_argument("--sim-python", default=sys.executable, help="python used to run episodes (default: this interpreter)")
    ap.add_argument("--libero-config-path", type=Path, default=None, help="LIBERO_CONFIG_PATH for episodes (default: inherit)")
    ap.add_argument("--libero-pro-asset-path", type=Path, default=None, help="LIBERO_PRO_ASSET_PATH for episodes (default: inherit)")
    args = ap.parse_args(argv)
    if args.max_low_groups_per_batch is None:
        args.max_low_groups_per_batch = max(2, int(args.target_groups) // 3)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    suite_priority_items: list[tuple[str, float]] = []
    for tok in str(args.suite_priority_mult or "").split(","):
        tok = tok.strip()
        if not tok or "=" not in tok:
            continue
        sk, sv = tok.split("=", 1)
        sk = sk.strip()
        if sk:
            suite_priority_items.append((sk, max(0.05, float(sv.strip()))))

    greso_cfg = PairGRESOConfig(
        enabled=not bool(args.disable_greso),
        window_eps=int(args.greso_window),
        pair_min_samples=int(args.greso_pair_min_n),
        sat_min_rate=float(args.greso_sat_min_rate),
        sat_min_samples=int(args.greso_sat_min_samples),
        sat_group_size=int(args.greso_sat_g),
        sat_reprobe_frac=float(args.greso_sat_reprobe_frac),
        sat_health_recheck_frac=float(args.greso_sat_health_recheck_frac),
        mid_group_size=int(args.group_size),
        low_max_rate=float(args.greso_low_max_rate),
        low_group_size=int(args.greso_low_g),
        zero_min_samples=int(args.greso_zero_min_samples),
        zero_group_size=int(args.greso_zero_g),
        zero_budget_frac=float(args.greso_zero_budget_frac),
        zero_backoff_after_fails=int(args.greso_zero_backoff_fails),
        backoff_reset_steps=int(args.greso_backoff_reset_steps),
        max_libero_10_frac=float(args.greso_max_l10_frac),
        suite_priority_mult=tuple(suite_priority_items),
    ).validate()

    cfg = OrchestratorConfig(
        run_id=str(args.run_id),
        run_dir=args.run_dir,
        trace_dir=args.trace_dir,
        handshake_dir=args.handshake_dir,
        proxy_url=str(args.proxy_url),
        sglang_backends=[b.strip() for b in str(args.sglang_backends).split(",") if b.strip()],
        sam3_urls=[u.strip() for u in str(args.sam3_urls).split(",") if u.strip()],
        train_gpus=parse_gpu_ids(args.train_gpus),
        rollout_gpus=parse_gpu_ids(args.rollout_gpus),
        sim_sock_dir=args.sim_sock_dir,
        sim_share_mode=str(args.sim_share_mode),
        concurrency=int(args.concurrency),
        target_groups=int(args.target_groups),
        max_groups_per_step=int(args.max_groups_per_step),
        max_low_groups_per_batch=int(args.max_low_groups_per_batch),
        soak_min_groups=int(args.soak_min_groups),
        max_policy_lag=int(args.max_policy_lag),
        supply_batches=float(args.supply_batches),
        supply_cap=int(args.supply_cap),
        supply_cap_mode=str(args.supply_cap_mode),
        min_worker_fill=float(args.min_worker_fill),
        initial_policy_version=int(args.initial_policy_version),
        duration_s=float(args.duration_s),
        max_steps=int(args.max_steps),
        parity_episodes=int(args.parity_episodes),
        skip_actor=bool(args.skip_actor),
        sim_python=str(args.sim_python),
        episode_module=str(args.episode_module or DEFAULT_EPISODE_MODULE).strip(),
        libero_config_path=args.libero_config_path,
        libero_pro_asset_path=args.libero_pro_asset_path,
        max_turns=int(args.max_turns),
        max_tokens=int(args.max_tokens),
        max_images=int(args.max_images),
        context_budget=int(args.context_budget),
        context_reserve=int(args.context_reserve),
        max_seq_len=int(args.max_seq_len),
        episode_timeout_s=int(args.episode_timeout_s),
        train_step_timeout_s=float(args.train_step_timeout_s),
        actor_pid_file=args.actor_pid_file,
        admin_api_key=str(args.admin_api_key),
        sync_retry_max_attempts=int(args.sync_retry_max_attempts),
        agg=str(args.agg),
        icepop_high=float(args.icepop_high),
        mask_timeout_losers=bool(args.mask_timeout_losers),
        loss_mask_truncated_turns=not bool(args.no_loss_mask_truncated_turns),
        tiered_budget=bool(args.tiered_budget),
        budget_std_comp_tokens=int(args.budget_std_comp_tokens),
        budget_std_max_turns=int(args.budget_std_max_turns),
        budget_std_timeout_s=int(args.budget_std_timeout_s),
        budget_deep_comp_tokens=int(args.budget_deep_comp_tokens),
        budget_deep_max_turns=int(args.budget_deep_max_turns),
        budget_deep_timeout_s=int(args.budget_deep_timeout_s),
        budget_unseen_deep_slots=int(args.budget_unseen_deep_slots),
        budget_deep_suites=tuple(s.strip() for s in str(args.budget_deep_suites or "").split(",") if s.strip()),
        graded_reward=bool(args.graded_reward),
        partial_native_reward=float(args.partial_native_reward),
        partial_subgoal_scale=float(args.partial_subgoal_scale),
        partial_held_reward=float(args.partial_held_reward),
        finish_fp_penalty=float(args.finish_fp_penalty),
        graded_min_var_span=float(args.graded_min_var_span),
        no_held_reward_on_turn_limit=bool(args.no_held_reward_on_turn_limit),
        progress_reward=bool(args.progress_reward),
        progress_alpha_p=float(args.progress_alpha_p),
        progress_alpha_e=float(args.progress_alpha_e),
        progress_turn_budget=int(args.progress_turn_budget),
        progress_turn_lambda=float(args.progress_turn_lambda),
        progress_turn_clip=float(args.progress_turn_clip),
        rupo_variant=str(args.rupo_variant),
        action_token_weight=float(args.action_token_weight),
        think_token_weight=float(args.think_token_weight),
        extra_episode_args=tuple(shlex.split(str(args.extra_episode_args or ""))),
        sensor_mode=str(args.sensor_mode),
        no_wrist_d405=bool(args.no_wrist_d405),
        transport=str(args.transport),
        remote_actor_host=str(args.remote_actor_host or "").strip(),
        remote_ep_workers=[u.strip() for u in str(args.remote_ep_workers or "").split(",") if u.strip()],
        effort=str(args.effort),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        top_k=int(args.top_k),
        seed=int(args.seed),
        telemetry_interval_s=float(args.telemetry_interval_s),
        heartbeat_interval_s=float(args.heartbeat_interval_s),
        gpu_tdp_w=float(args.gpu_tdp_w),
        node_tdp_w=float(args.node_tdp_w),
        sam3_alert_threshold=int(args.sam3_alert_threshold),
        nofile_target=int(args.nofile_target),
        gc_enabled=not bool(args.disable_gc),
        gc_keep_recent_steps=int(args.gc_keep_recent_steps),
        gc_png_free_gb_thresh=float(args.gc_png_free_gb_thresh),
        gc_png_min_age_s=float(args.gc_png_min_age_s),
        step_records=not bool(args.no_step_records),
        greso=greso_cfg,
    )

    pool = load_train_pool(args.pool_manifest, seed=args.seed)
    orch = AsyncRLOrchestrator(cfg, pool)

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"\n[ASYNC-RL] Caught signal {signum}; shutting down cleanly...", flush=True)
        orch.stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    summary = orch.run()
    print("\n=== ASYNC RL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if orch.fatal_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
