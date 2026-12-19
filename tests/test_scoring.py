"""Strict / Settled verdicts and run scoring on synthetic episode folders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from simple_rua.envs.libero.eval_strict import FROZEN_STRICT, strict_verdict
from simple_rua.eval.aggregate import markdown_table
from simple_rua.eval.scoring import score_run
from simple_rua.presets import step_limit_for


def audit(*, check=True, width=0.079, lin=0.0, ang=0.0, settle=10, fss=120, steps=400, limit=2800):
    a = {"schema": "simple_rua.strict_audit/v2", "strict_mode": True, "settle_steps_run": settle,
         "settle_action": [0.0] * 7, "final_check_success": check, "native_success": check or fss is not None,
         "final_gripper_width_m": width, "final_max_obj_linvel_mps": lin, "final_max_obj_angvel_rps": ang,
         "first_success_step": fss, "actor_steps": steps, "step_limit": limit}
    a["strict_success"] = bool(strict_verdict(a)["strict_success"])
    return a


def test_frozen_definition():
    assert FROZEN_STRICT["settle_steps"] == 10
    assert FROZEN_STRICT["gripper_open_min_m"] == 0.065
    assert (FROZEN_STRICT["obj_linvel_max_mps"], FROZEN_STRICT["obj_angvel_max_rps"]) == (0.05, 0.5)


@pytest.mark.parametrize("kw, ok", [
    ({}, True),
    ({"width": 0.03}, False),  # still holding
    ({"lin": 0.2}, False),  # object still moving
    ({"ang": 0.9}, False),
    ({"check": False}, False),  # goal undone during settle
    ({"width": 0.065, "lin": 0.05, "ang": 0.5}, True),  # thresholds are inclusive
])
def test_strict_verdict(kw, ok):
    v = strict_verdict(audit(**kw))
    assert v["auditable"] and v["strict_success"] is ok


def test_unauditable():
    v = strict_verdict(audit(settle=0))
    assert v["strict_success"] is None and not v["auditable"]
    assert strict_verdict(None)["missing"] == ["strict_audit.json"]


def test_step_limits():
    assert [step_limit_for(t) for t in ("libero_spatial_t0", "libero_object_t1", "libero_goal_t2", "libero_10_t3")] \
        == [2800, 2800, 3000, 5200]
    assert step_limit_for("libero_goal_swap_t4") == 3000 and step_limit_for("libero_10_plus_t11") == 5200
    assert step_limit_for("libero_spatial_lan_t0", 1) == 280


def _write_episode(root: Path, ep_id: str, result: dict, sa: dict | None) -> None:
    d = root / "episodes" / ep_id / "task_s0-20260101T000000Z"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps(result))
    if sa is not None:
        (d / "strict_audit.json").write_text(json.dumps(sa))


def _ep(ep_id, suite="libero_goal"):
    return {"ep_id": ep_id, "suite": suite, "base_suite": suite, "task": f"{suite}_t0", "init_state": 0,
            "perturbation": "none"}


def test_score_run(tmp_path):
    res_ok = {"end": "finish", "turns": 10, "tokens": {"completion": 900, "reasoning": 700}, "seconds": 100.0}
    eps = [_ep(f"e{i}") for i in range(6)] + [_ep("s0", "libero_spatial"), _ep("s1", "libero_spatial")]
    _write_episode(tmp_path, "e0", res_ok, audit())  # settled
    _write_episode(tmp_path, "e1", res_ok, audit(width=0.03))  # holds on: no-release only
    _write_episode(tmp_path, "e2", res_ok, audit(lin=0.3))  # native only
    _write_episode(tmp_path, "e3", res_ok, audit(fss=1500))  # settled at 10x, not at 1x..3x (300 x 5 = 1500 at 5x)
    _write_episode(tmp_path, "e4", {"end": "error", "infra_error": True}, None)  # infra
    # e5: no result at all
    _write_episode(tmp_path, "s0", res_ok, audit(fss=2100))  # within 10 x 220
    _write_episode(tmp_path, "s1", res_ok, audit(fss=2500))  # after 2200: counts as run, not at 10x

    res = score_run(eps, tmp_path)
    recs = {r["ep_id"]: r for r in res["records"]}
    assert [recs[k]["strict_full_release"] for k in ("e0", "e1", "e2", "e3")] == [True, False, False, True]
    assert [recs[k]["strict_no_release"] for k in ("e0", "e1", "e2", "e3")] == [True, True, False, True]
    assert recs["e4"]["infra_error"] and recs["e5"]["end_reason"] == "missing_result"
    assert res["n_missing_result"] == 1

    goal = res["by_base_suite"]["libero_goal"]
    assert goal["n"] == 6 and goal["valid"] == 4
    assert goal["curve"]["1x"]["snr_pct"] == round(100 * 2 / 6, 2)  # e0, e1
    assert goal["curve"]["5x"]["snr_pct"] == round(100 * 3 / 6, 2)  # + e3
    assert goal["settled_10x_pct"] == round(100 * 3 / 6, 2)
    assert goal["native_10x_pct"] == round(100 * 4 / 6, 2)

    sp = res["by_base_suite"]["libero_spatial"]
    assert sp["native_pct"] == 100.0 and sp["settled_10x_pct"] == 50.0 and sp["as_run_capped_snr_pct"] == 50.0
    assert res["headline"]["settled_10x_pct"] == round(100 * 4 / 8, 2)

    table = markdown_table(res)
    assert "| **overall** | 6/8 | 50.00 |" in table
