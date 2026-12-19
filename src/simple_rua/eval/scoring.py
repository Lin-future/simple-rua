"""Score a run folder against its manifest: native, strict (full release / no release), Settled, budget curve.

    simple-rua score episodes/libero2000.jsonl runs/l2k [--out scored.json]

Per episode (``score_episode``, from ``<run>/episodes/<ep_id>/<run_subdir>/{result,strict_audit}.json``):
  valid              no infrastructure error (endpoint / simulator failure, missing result)
  native             the simulator's success flag fired at some step (LIBERO ``check_success``)
  strict_full_release   after the end, 10 zero-action settle steps; then the goal holds, the gripper is open
                     (>= 0.065 m) and no object moves (<= 0.05 m/s, <= 0.5 rad/s)  [eval_strict.strict_verdict]
  strict_no_release  the same without the open-gripper condition
  fss                first success step (strict_audit.json ``first_success_step``)

Budget curve (``summarize``): success counted at budget m x the official limit (220 / 280 / 300 / 520 control steps)
if the first success came within it, m in 1, 2, 3, 5, 10.  **Settled = strict_no_release at 10x** (curve "10x",
``snr_pct``); native at 10x is curve "10x" ``native_pct``.  The runs used 2800 steps for libero_spatial (10 x 280),
so its 10x point (2200) is a cap applied after the fact; ``as_run_*`` count without the cap.
"""

from __future__ import annotations

import concurrent.futures
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from simple_rua.presets import OFFICIAL_STEPS

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
OFF = dict(OFFICIAL_STEPS)
MULTS = (1, 2, 3, 5, 10)
#: libero_spatial episodes ran with 2800 steps; Settled-10 / native-10x count successes within 10 x 220
SPATIAL_CAP = 2200
#: Settled = strict, no release, after this many zero-action steps (eval_strict.FROZEN_STRICT["settle_steps"])
SETTLE_STEPS = 10


def _read_json(p: Path) -> dict[str, Any] | None:
    if not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def run_subdir(ep_root: Path, ep_id: str) -> Path | None:
    """The folder holding result.json of one episode (the newest run if there are several)."""
    ep_dir = ep_root / ep_id
    if not ep_dir.is_dir():
        return None
    if (ep_dir / "result.json").is_file():
        return ep_dir
    cands = sorted(ep_dir.glob("*/result.json"), key=lambda x: x.stat().st_mtime)
    return cands[-1].parent if cands else None


def score_episode(ep: dict[str, Any], ep_root: Path) -> dict[str, Any]:
    ep_id = ep["ep_id"]
    run_dir = run_subdir(ep_root, ep_id)
    if run_dir is None:
        return {
            "ep_id": ep_id, "suite": ep["suite"], "task": ep["task"], "init_state": ep["init_state"],
            "valid": False, "infra_error": True, "end_reason": "missing_result",
            "native_success": False, "strict_full_release": False, "strict_no_release": False,
            "turns": 0, "motor_calls": 0, "comp_tok": 0, "reas_tok": 0, "truncated": False, "wall_s": 0.0,
        }

    rj = _read_json(run_dir / "result.json") or {}
    sa = _read_json(run_dir / "strict_audit.json") or (rj.get("strict_audit") if isinstance(rj.get("strict_audit"), dict) else {}) or {}

    end_reason = str(rj.get("end") or rj.get("end_reason") or (rj.get("harness_details") or {}).get("end_reason") or "unknown")
    infra_err = bool(
        rj.get("infra_cause")
        or rj.get("infra_error")
        or end_reason in ("error", "infra_error", "http_error", "missing_result", "unknown")
    )
    valid = not infra_err

    native_ok = bool(sa.get("native_success") or rj.get("native_success")) and valid
    strict_fr = bool(sa.get("strict_success")) and valid
    if sa.get("settle_steps_run"):
        linv = sa.get("final_max_obj_linvel_mps")
        angv = sa.get("final_max_obj_angvel_rps")
        strict_nr = bool(
            valid
            and sa.get("final_check_success")
            and (linv is not None and float(linv) <= 0.05)
            and (angv is not None and float(angv) <= 0.5)
        )
    else:
        strict_nr = strict_fr

    rcalls = rj.get("robot_calls") or {}
    motor_calls = sum(int(rcalls.get(k) or 0) for k in ("move_to", "move_by", "gripper", "home"))
    toks = rj.get("tokens") or {}
    comp_tok = int(toks.get("completion") or rj.get("completion_tokens") or 0)
    reas_tok = int(toks.get("reasoning") or 0)
    turns = int(rj.get("turns") or 0)

    per_turn = (rj.get("runtime") or {}).get("per_turn") or []
    any_len_trunc = any(str(t.get("finish_reason") or "") == "length" for t in per_turn if isinstance(t, dict))
    truncated = bool(
        end_reason in ("turn_truncated", "context_budget", "length", "max_tokens")
        or any_len_trunc
    )

    return {
        "ep_id": ep_id, "suite": ep["suite"], "task": ep["task"], "init_state": ep["init_state"],
        "valid": valid, "infra_error": infra_err, "end_reason": end_reason,
        "native_success": native_ok, "strict_full_release": strict_fr, "strict_no_release": strict_nr,
        "turns": turns, "motor_calls": motor_calls, "comp_tok": comp_tok, "reas_tok": reas_tok,
        "truncated": truncated, "wall_s": float(rj.get("seconds") or 0.0),
    }


def episode_extras(ep: dict[str, Any], ep_root: Path) -> dict[str, Any] | None:
    """First success step, actor steps and step limit of one episode (strict_audit.json)."""
    run = run_subdir(ep_root, ep["ep_id"])
    if run is None:
        return None
    sa = _read_json(run / "strict_audit.json") or {}
    fss = sa.get("first_success_step")
    return {"fss": None if fss is None else int(fss), "step": sa.get("actor_steps"),
            "step_limit": sa.get("step_limit"), "reached_step_limit": sa.get("reached_step_limit")}


def _agg_slice(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {"n": 0}
    valid = [r for r in recs if r["valid"]]
    nv = len(valid)
    denom_v = max(1, nv)
    nat = sum(1 for r in recs if r["native_success"])
    sfr = sum(1 for r in recs if r["strict_full_release"])
    snr = sum(1 for r in recs if r["strict_no_release"])
    inf = sum(1 for r in recs if r["infra_error"])
    trn = sum(1 for r in valid if r["truncated"])
    reasons = Counter(str(r.get("end_reason") or "unknown") for r in recs)
    return {
        "n": n,
        "valid": nv,
        "infra_err_n": inf,
        "infra_err_pct": round(100.0 * inf / n, 2),
        "native_wins": nat,
        "native_sr_pct": round(100.0 * nat / n, 2),
        "strict_full_release_wins": sfr,
        "strict_full_release_pct": round(100.0 * sfr / n, 2),
        "strict_no_release_wins": snr,
        "strict_no_release_pct": round(100.0 * snr / n, 2),
        "avg_turns": round(sum(r["turns"] for r in valid) / denom_v, 2),
        "avg_motor_calls": round(sum(r["motor_calls"] for r in valid) / denom_v, 2),
        "avg_comp_tok": round(sum(r["comp_tok"] for r in valid) / denom_v, 1),
        "avg_reas_tok": round(sum(r["reas_tok"] for r in valid) / denom_v, 1),
        "trunc_n": trn,
        "trunc_rate_pct": round(100.0 * trn / denom_v, 2),
        "avg_wall_s": round(sum(r["wall_s"] for r in valid) / denom_v, 1),
        "end_reasons": dict(reasons.most_common()),
    }


def end_category(rec: dict[str, Any]) -> str:
    if not rec["valid"]:
        return "infra"
    if rec["native_success"]:
        return "success"
    e = str(rec.get("end_reason") or "")
    return {"timeout": "wall_clock", "turn_limit": "turn_cap", "step_budget": "step_budget",
            "finish": "agent_finish_fail", "turn_truncated": "token_cap", "context_budget": "token_cap"}.get(e, e or "unknown")


def stats(vals) -> dict[str, float | None]:
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return {"mean": None, "median": None}
    return {"mean": round(statistics.fmean(vals), 1), "median": round(statistics.median(vals), 1)}


def summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    out: dict[str, Any] = {"n": n}
    if not n:
        return out
    valid = [r for r in recs if r["valid"]]
    out["valid"] = len(valid)
    out["native_pct"] = round(100.0 * sum(r["native_success"] for r in recs) / n, 2)
    out["strict_no_release_pct"] = round(100.0 * sum(r["strict_no_release"] for r in recs) / n, 2)
    out["strict_full_release_pct"] = round(100.0 * sum(r["strict_full_release"] for r in recs) / n, 2)
    out["as_run_capped_native_pct"] = round(100.0 * sum(r["capped_native"] for r in recs) / n, 2)
    out["as_run_capped_snr_pct"] = round(100.0 * sum(r["capped_snr"] for r in recs) / n, 2)
    curve = {}
    for m in MULTS:
        curve[f"{m}x"] = {
            "native_pct": round(100.0 * sum(bool(r["native_success"] and r["fss"] is not None and r["fss"] <= m * OFF[r["base_suite"]]) for r in recs) / n, 2),
            "snr_pct": round(100.0 * sum(bool(r["strict_no_release"] and r["fss"] is not None and r["fss"] <= m * OFF[r["base_suite"]]) for r in recs) / n, 2),
        }
    out["curve"] = curve
    out["settled_10x_pct"] = curve["10x"]["snr_pct"]
    out["native_10x_pct"] = curve["10x"]["native_pct"]
    cats: dict[str, int] = defaultdict(int)
    for r in recs:
        cats[r["end_cat"]] += 1
    out["end_categories"] = {k: {"n": v, "pct": round(100.0 * v / n, 2)} for k, v in sorted(cats.items(), key=lambda x: -x[1])}
    out["cost_valid_eps"] = {"completion_tokens": stats(r["comp_tok"] for r in valid), "turns": stats(r["turns"] for r in valid),
                             "wall_s": stats(r["wall_s"] for r in valid)}
    out["missing_fss_on_native"] = sum(1 for r in recs if r["native_success"] and r["fss"] is None)
    return out


def base_suite_of(ep: dict[str, Any]) -> str:
    bs = str(ep.get("base_suite") or ep["suite"])
    if bs not in OFF:
        bs = next(k for k in OFF if str(ep["suite"]).startswith(k))
    return bs


def score_run(episodes: list[dict[str, Any]], run_dir: str | Path, *, spatial_cap: int = SPATIAL_CAP,
              label: str = "") -> dict[str, Any]:
    """Score every manifest episode from ``<run_dir>/episodes``."""
    eps = list(episodes)
    if len({e["ep_id"] for e in eps}) != len(eps):
        raise ValueError("manifest has duplicate ep_ids")
    root = Path(run_dir) / "episodes"
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        recs = list(ex.map(lambda e: score_episode(e, root), eps))
        exs = list(ex.map(lambda e: episode_extras(e, root), eps))
    limits: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r, ep, extra in zip(recs, eps, exs):
        extra = extra or {}
        bs = base_suite_of(ep)
        r["base_suite"] = bs
        r["perturbation"] = str(ep.get("perturbation") or "none")
        r["is_bad_task"] = bool(ep.get("is_pear_bad_task", ep.get("is_bad_task", False)))
        r["fss"] = extra.get("fss")
        r["end_cat"] = end_category(r)
        limits[bs][str(extra.get("step_limit"))] += 1
        cap = spatial_cap if bs == "libero_spatial" else 10 * OFF[bs]
        ok = r["fss"] is not None and r["fss"] <= cap
        r["capped_native"] = bool(r["native_success"] and ok)
        r["capped_snr"] = bool(r["strict_no_release"] and ok)

    suite_order = list(dict.fromkeys(e["suite"] for e in eps))
    perts = list(dict.fromkeys(r["perturbation"] for r in recs))
    overall = summarize(recs)
    return {
        "label": label,
        "run_dir": str(run_dir),
        "scored_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_missing_result": sum(1 for r in recs if r.get("end_reason") == "missing_result"),
        "step_limits_seen": {k: dict(v) for k, v in limits.items()},
        "headline": {"n": overall["n"], "valid": overall.get("valid", 0),
                     "settled_10x_pct": overall.get("settled_10x_pct"), "native_10x_pct": overall.get("native_10x_pct"),
                     "settled_1x_pct": (overall.get("curve") or {}).get("1x", {}).get("snr_pct"),
                     "native_1x_pct": (overall.get("curve") or {}).get("1x", {}).get("native_pct"),
                     "settled_5x_pct": (overall.get("curve") or {}).get("5x", {}).get("snr_pct"),
                     "native_5x_pct": (overall.get("curve") or {}).get("5x", {}).get("native_pct")},
        "overall": overall,
        "by_base_suite": {s: summarize([r for r in recs if r["base_suite"] == s]) for s in OFF
                          if any(r["base_suite"] == s for r in recs)},
        "by_perturbation": {p: summarize([r for r in recs if r["perturbation"] == p]) for p in perts},
        "as_run": {
            "overall": _agg_slice(recs),
            "by_suite": {s: _agg_slice([r for r in recs if r["suite"] == s]) for s in suite_order},
            "by_perturbation": {p: _agg_slice([r for r in recs if r["perturbation"] == p]) for p in perts},
            "clean": _agg_slice([r for r in recs if not r["is_bad_task"]]),
        },
        "records": recs,
    }
