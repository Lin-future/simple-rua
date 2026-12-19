"""Run a manifest of episodes (resumable, N at a time), each as its own process, as the released evaluation did.

    simple-rua eval episodes/libero2000.jsonl --out runs/l2k --workers 32 [--sim-workers 16]

Every episode is ``python -m simple_rua.harness.episode`` with the release flags (``simple_rua.presets``), CPU
rendering (OSMesa, one thread), the model endpoints and SAM3 servers taken round-robin by job index.  With
``--sim-workers N`` a pool of N warm simulator servers is started; a job takes an idle one if there is one and
otherwise runs its simulator in-process (results do not depend on which).

Output: ``<out>/episodes/<ep_id>/<task>_s<seed>-<UTC>/`` (episode files), ``<out>/ledger.jsonl`` (one row per
finished job) and ``<out>/eval_summary.json``.  A rerun with the same ``--out`` keeps every episode that already
has a result without an infrastructure error.  Score with ``simple-rua score``.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from simple_rua import config, presets

EPISODE_MODULE = "simple_rua.harness.episode"


# ----------------------------------------------------------------------------------------------- manifests
def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Episodes of a manifest: JSON Lines (one episode per line) or a JSON list / {"episodes": [...]}."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        eps = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    else:
        obj = json.loads(text)
        eps = obj["episodes"] if isinstance(obj, dict) else obj
    ids = [e["ep_id"] for e in eps]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{p}: duplicate ep_id")
    return eps


# ------------------------------------------------------------------------------------------ episode files
def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def find_episode_dir(parent_dir: Path) -> Path | None:
    if not parent_dir.is_dir():
        return None
    for p in sorted(parent_dir.iterdir()):
        if p.is_dir() and (p / "result.json").is_file():
            return p
    return None


def resolve_strict_outcome(
    stdout_parsed: dict[str, Any],
    ep_dir: Path | None,
) -> tuple[bool, str, bool]:
    """(strict settled success, end reason, native success) of one episode folder (+ its stdout JSON line)."""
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
        strict_audit.get("native_success")
        or result_json.get("native_success")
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


def extract_judge_metrics(ep_dir: Path, native_ok: bool) -> dict[str, Any]:
    """Early-latch native success and wrong-object grasps, from judge_trace.jsonl."""
    early_latch = bool(native_ok)
    ever_held = False
    first_grasp_wrong: bool | None = None
    any_wrong_grasp = False
    jtp = ep_dir / "judge_trace.jsonl"
    if not jtp.is_file():
        return {
            "early_latch_native": early_latch,
            "ever_held": ever_held,
            "any_wrong_grasp": any_wrong_grasp,
            "first_grasp_wrong": first_grasp_wrong,
        }
    goal_objs: set[str] = set()
    try:
        for line in jtp.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            g = row.get("goal") or {}
            if not goal_objs:
                for pr in g.get("predicates") or []:
                    for arg in pr.get("args") or []:
                        if isinstance(arg, str):
                            goal_objs.add(arg)
            if g.get("all_sat"):
                early_latch = True
            hb = row.get("held_body")
            if hb:
                ever_held = True
                if goal_objs:
                    is_wrong = hb not in goal_objs
                    if first_grasp_wrong is None:
                        first_grasp_wrong = is_wrong
                    if is_wrong:
                        any_wrong_grasp = True
    except Exception:
        pass
    return {
        "early_latch_native": early_latch,
        "ever_held": ever_held,
        "any_wrong_grasp": any_wrong_grasp,
        "first_grasp_wrong": first_grasp_wrong,
    }


def _empty_record(job: dict[str, Any], rc: int, dt: float) -> dict[str, Any]:
    return {
        **job,
        "rc": rc,
        "wall_s": dt,
        "strict_success": False,
        "native_success": False,
        "early_latch_native": False,
        "infra_error": True,
        "end_reason": "missing_result",
        "turns": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "prompt_tokens": 0,
        "ever_held": False,
        "any_wrong_grasp": False,
        "first_grasp_wrong": None,
    }


def extract_record_from_dir(job: dict[str, Any], ep_dir: Path, rc: int, dt: float,
                            parsed: dict[str, Any]) -> dict[str, Any]:
    rec = {**_empty_record(job, rc, dt), "infra_error": False}
    try:
        strict_ok, end_reason, native_ok = resolve_strict_outcome(parsed, ep_dir)
        rj = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
        rec["strict_success"] = bool(strict_ok)
        rec["native_success"] = bool(native_ok)
        rec["end_reason"] = str(end_reason)
        rec["turns"] = int(parsed.get("turns") or rj.get("turns") or rj.get("n_turns") or 0)
        toks = rj.get("tokens") or {}
        usage = rj.get("usage") or (rj.get("harness_details") or {}).get("usage") or {}
        rec["completion_tokens"] = int(
            toks.get("completion")
            or rj.get("completion_tokens")
            or usage.get("completion_tokens")
            or 0
        )
        rec["reasoning_tokens"] = int(toks.get("reasoning") or 0)
        rec["prompt_tokens"] = int(toks.get("prompt") or usage.get("prompt_tokens") or 0)
        if dt <= 0.0 and rj.get("wall_s"):
            rec["wall_s"] = round(float(rj["wall_s"]), 1)
        rec.update(extract_judge_metrics(ep_dir, bool(native_ok)))
        # the same rule as eval.scoring: endpoint / simulator failures (infra_cause) are rerun, not scored
        rec["infra_error"] = bool(
            rj.get("infra_error", False)
            or rj.get("infra_cause")
            or rc != 0
            or rec["end_reason"] in ("error", "infra_error", "http_error", "gateway_error", "unknown")
        )
    except Exception as exc:
        rec["infra_error"] = True
        rec["end_reason"] = f"parse_err:{exc}"
    return rec


# ------------------------------------------------------------------------------------------------ summary
def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {"n": 0}
    valid = [r for r in sub if not r.get("infra_error")]
    nv = len(valid) or 1
    strict = sum(1 for r in sub if r.get("strict_success"))
    native = sum(1 for r in sub if r.get("native_success"))
    early = sum(1 for r in sub if r.get("early_latch_native"))
    infra = sum(1 for r in sub if r.get("infra_error"))
    wrong = sum(1 for r in sub if r.get("any_wrong_grasp"))
    fg_total = sum(1 for r in sub if r.get("first_grasp_wrong") is not None)
    fg_right = sum(1 for r in sub if r.get("first_grasp_wrong") is False)
    turns = [float(r.get("turns", 0)) for r in valid]
    comp_tok = [float(r.get("completion_tokens", 0)) for r in valid]
    reas_tok = [float(r.get("reasoning_tokens", 0)) for r in valid]
    win_tok = [float(r.get("completion_tokens", 0)) for r in valid if r.get("strict_success")]
    dur = [float(r.get("wall_s", 0)) for r in valid]
    reasons: dict[str, int] = {}
    for r in sub:
        er = str(r.get("end_reason") or "unknown")
        reasons[er] = reasons.get(er, 0) + 1
    return {
        "n": n,
        "valid": len(valid),
        "infra_errors": infra,
        "strict_wins": strict,
        "strict_sr": round(strict / n, 4),
        "native_wins": native,
        "native_sr": round(native / n, 4),
        "early_latch_wins": early,
        "early_latch_sr": round(early / n, 4),
        "wrong_grasp_rate": round(wrong / nv, 4),
        "first_grasp_acc": round(fg_right / fg_total, 4) if fg_total else None,
        "mean_turns": round(sum(turns) / nv, 2),
        "mean_comp_tokens": round(sum(comp_tok) / nv, 1),
        "mean_reas_tokens": round(sum(reas_tok) / nv, 1),
        "win_mean_comp_tokens": round(sum(win_tok) / len(win_tok), 1) if win_tok else 0.0,
        "mean_wall_s": round(sum(dur) / nv, 1),
        "end_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
    }


def summarize_run(records: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    """Progress summary of a run (strict = settled strict success with the hand opened).  The reported scores
    come from ``simple-rua score``, which reads the episode folders."""

    def groups(key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for val in dict.fromkeys(str(r.get(key)) for r in records if r.get(key) is not None):
            sub = [r for r in records if str(r.get(key)) == val]
            out[val] = _agg(sub)
            clean_sub = [r for r in sub if not (r.get("is_bad_task") or r.get("is_pear_bad_task"))]
            if len(clean_sub) < len(sub):
                out[f"{val}__clean"] = _agg(clean_sub)
        return out

    return {
        "wall_s": round(wall_s, 1),
        "overall": _agg(records),
        "by_split": groups("split"),
        "by_category": groups("category"),
        "by_suite": groups("suite"),
    }


# ------------------------------------------------------------------------------------------------- runner
def episode_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment of every episode process: CPU rendering (OSMesa, or Mesa's EGL with SIMPLE_RUA_RENDER=mesa-egl),
    one thread per library.  SIMPLE_RUA_EGL_ENV's variables are applied here too, so that its LD_LIBRARY_PATH holds
    from the start of the process."""
    env = dict(os.environ if base is None else base)
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    config.apply_cpu_render_env(env)  # SIMPLE_RUA_RENDER: OSMesa or Mesa's EGL
    env["LP_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


class _Sims:
    """Hybrid simulator checkout: an idle warm server if there is one, else "" (the episode simulates in-process)."""

    def __init__(self, sock_dir: Path, workers: int):
        self.pool = None
        if workers > 0:
            from simple_rua.envs.libero.warm_sim_pool import WarmSimPool

            self.pool = WarmSimPool(num_workers=workers, sock_dir=sock_dir, lp_num_threads=1)
            self.pool.start()

    def acquire(self) -> tuple[str, Any]:
        if self.pool is None:
            return "", None
        try:
            lease = self.pool.acquire(timeout_s=0.01)
        except TimeoutError:
            return "", None
        return str(lease.socket_path), lease

    def release(self, lease: Any) -> None:
        if lease is not None:
            lease.release()

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()


def run_manifest(
    episodes: Iterable[dict[str, Any]],
    out_dir: str | Path,
    *,
    llm_urls: list[str],
    sam3_urls: list[str],
    model: str,
    workers: int = 8,
    sim_workers: int = 0,
    max_turns: int | None = None,
    budget_s: float | None = None,
    benchmark: str | None = None,
    resume: bool = True,
    python: str = sys.executable,
    log: Any = print,
) -> dict[str, Any]:
    """Run every episode; returns ``{"summary", "records"}`` (also written to ``<out>/eval_summary.json``)."""
    jobs = list(episodes)
    preset = presets.BENCHMARKS.get(str(benchmark or ""), {})
    max_turns = int(max_turns or preset.get("max_turns") or presets.DEFAULT_MAX_TURNS)
    budget_s = float(budget_s or preset.get("budget_s") or presets.DEFAULT_BUDGET_S)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    llm_urls = [u.strip().rstrip("/") for u in llm_urls if u.strip()]
    sam3_urls = [u.strip().rstrip("/") for u in sam3_urls if u.strip()]
    if not llm_urls or not sam3_urls:
        raise ValueError("need at least one model endpoint and one SAM3 server")
    ledger_path = out_dir / "ledger.jsonl"
    ep_env = episode_env()
    sims = _Sims(out_dir / "sim_socks", int(sim_workers))
    log(f"[simple-rua eval] {len(jobs)} episodes, {workers} at a time, {len(llm_urls)} model endpoint(s), "
        f"{len(sam3_urls)} SAM3 server(s), {sim_workers} warm simulator(s); max_turns={max_turns} budget_s={budget_s:g}")

    lock = threading.Lock()
    counts = {"done": 0, "strict": 0, "native": 0, "reused": 0}
    t_all0 = time.monotonic()

    def finish(rec: dict[str, Any], job: dict[str, Any], dt: float, reused: bool) -> None:
        with lock:
            counts["done"] += 1
            counts["reused"] += int(reused)
            counts["strict"] += int(bool(rec["strict_success"]))
            counts["native"] += int(bool(rec["native_success"]))
            if not reused:
                with ledger_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
            d = counts["done"]
            if d % 10 == 0 or d == len(jobs):
                log(f"[simple-rua eval] {d}/{len(jobs)} done (reused {counts['reused']}, "
                    f"{(time.monotonic() - t_all0) / 60.0:.1f} min) | strict {counts['strict']}/{d} | "
                    f"native {counts['native']}/{d} | last {job['ep_id']} ({dt:.0f} s)")

    def run_one(idx_job: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, job = idx_job
        ep_out = out_dir / "episodes" / job["ep_id"]
        if resume and ep_out.is_dir():
            prev_dir = find_episode_dir(ep_out)
            if prev_dir is not None:
                rec = extract_record_from_dir(job, prev_dir, 0, 0.0, {})
                if not rec["infra_error"]:
                    finish(rec, job, 0.0, True)
                    return rec
        if ep_out.exists():
            shutil.rmtree(ep_out, ignore_errors=True)
        ep_out.mkdir(parents=True, exist_ok=True)

        sim_sock, lease = sims.acquire()
        argv = presets.release_episode_argv(
            task=job["task"], init_state=int(job["init_state"]), replicate=int(job.get("replicate", 0)),
            out=ep_out, vllm_url=llm_urls[idx % len(llm_urls)], model=model, sam3_url=sam3_urls[idx % len(sam3_urls)],
            max_turns=max_turns, budget_s=budget_s, sim_socket=sim_sock or None,
        )
        cmd = [python, "-u", "-m", EPISODE_MODULE, *argv]
        t0 = time.monotonic()
        rc, stdout_s, stderr_s = -1, "", ""
        try:
            proc = subprocess.run(cmd, env=ep_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  timeout=budget_s + 180, check=False)
            rc, stdout_s, stderr_s = proc.returncode, proc.stdout or "", proc.stderr or ""
            (ep_out / "runner.log").write_text(stdout_s[-6000:] + "\n--- STDERR ---\n" + stderr_s[-2000:],
                                               encoding="utf-8")
        except subprocess.TimeoutExpired:
            rc = 124
        finally:
            sims.release(lease)
        dt = round(time.monotonic() - t0, 1)

        parsed: dict[str, Any] = {}
        for line in reversed(stdout_s.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    break
                except Exception:
                    pass
        ep_dir = find_episode_dir(ep_out)
        rec = extract_record_from_dir(job, ep_dir, rc, dt, parsed) if ep_dir is not None else _empty_record(job, rc, dt)
        finish(rec, job, dt, False)
        return rec

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            records = list(ex.map(run_one, list(enumerate(jobs))))
    finally:
        sims.close()

    summary = summarize_run(records, time.monotonic() - t_all0)
    payload = {"summary": summary, "records": records}
    (out_dir / "eval_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"[simple-rua eval] finished in {summary['wall_s'] / 60:.1f} min: strict {counts['strict']}/{len(jobs)}, "
        f"native {counts['native']}/{len(jobs)}; score with: simple-rua score <manifest> {out_dir}")
    return payload
