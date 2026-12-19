"""The frozen strict-success verdict and the episode validity rule.

``strict_verdict(audit)`` decides strict success from a parsed ``strict_audit.json`` (written by
``LiberoAdapter.judge_for_reward_only``); ``classify_validity`` separates infrastructure failures from
behavioural ones.  Kept byte-for-byte in logic from the version the released numbers were scored with.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# FROZEN STRICT-SUCCESS DEFINITION (frozen 2026-11-22).
# Every episode is scored by ``strict_verdict()`` from on-disk ``strict_audit.json``
# (schema ``simple_rua.strict_audit/v2``).  The online audits only RECORD raw judge-side
# measurements; they never decide.  Do not edit these numbers.
# ---------------------------------------------------------------------------
FROZEN_STRICT: dict[str, Any] = {
    "version": "settled-v1 (frozen 2026-11-22)",
    "audit_schema": "simple_rua.strict_audit/v2",
    "no_early_latch": True,  # env.check_success() never ends the episode
    "settle_steps": 10,  # zero-action control steps after finish() or the step limit
    "settle_action": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "gripper_open_min_m": 0.065,  # final finger gap >= 0.065 m (full stroke 0.08 m)
    "obj_linvel_max_mps": 0.05,  # max free-object linear speed after settle
    "obj_angvel_max_rps": 0.50,  # max free-object angular speed after settle
}

DEFAULT_GRIPPER_OPEN_M = FROZEN_STRICT["gripper_open_min_m"]
DEFAULT_SETTLE_LINVEL_MPS = FROZEN_STRICT["obj_linvel_max_mps"]
DEFAULT_SETTLE_ANGVEL_RPS = FROZEN_STRICT["obj_angvel_max_rps"]

_V2_REQUIRED_NUMERIC = (
    "final_gripper_width_m",
    "final_max_obj_linvel_mps",
    "final_max_obj_angvel_rps",
)


def _num(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return None


def strict_verdict(
    audit: dict[str, Any] | None,
    *,
    gripper_open_min_m: float = FROZEN_STRICT["gripper_open_min_m"],
    obj_linvel_max_mps: float = FROZEN_STRICT["obj_linvel_max_mps"],
    obj_angvel_max_rps: float = FROZEN_STRICT["obj_angvel_max_rps"],
) -> dict[str, Any]:
    """THE strict-success function (frozen).  Input: a parsed ``strict_audit.json`` (v2).

    strict = final check_success AND gripper >= 0.065 m AND max obj linvel <= 0.05 m/s AND
    max obj angvel <= 0.5 rad/s, measured after exactly 10 zero-action settle steps that start at
    finish() or the step limit, with no early success latch.  Returns
    ``{"strict_success": bool|None, "auditable": bool, "missing": [...], "fail_reasons": [...]}``;
    ``strict_success`` is None (and ``auditable`` False) whenever any required field is absent or
    the settle protocol differs from the frozen one -- such an episode cannot count as a success.
    """
    out: dict[str, Any] = {
        "strict_success": None,
        "auditable": False,
        "missing": [],
        "fail_reasons": [],
        "definition": FROZEN_STRICT["version"],
    }
    if not isinstance(audit, dict):
        out["missing"].append("strict_audit.json")
        return out
    missing: list[str] = []
    if audit.get("schema") != FROZEN_STRICT["audit_schema"]:
        missing.append(f"schema=={FROZEN_STRICT['audit_schema']}")
    if audit.get("strict_mode") is not True:
        missing.append("strict_mode(no_early_latch)")
    if audit.get("settle_steps_run") != FROZEN_STRICT["settle_steps"]:
        missing.append(f"settle_steps_run=={FROZEN_STRICT['settle_steps']}")
    settle_action = audit.get("settle_action")
    if not (
        isinstance(settle_action, list)
        and len(settle_action) == 7
        and all(_num(a) == 0.0 for a in settle_action)
    ):
        missing.append("settle_action==zeros(7)")
    if not isinstance(audit.get("final_check_success"), bool):
        missing.append("final_check_success")
    for key in _V2_REQUIRED_NUMERIC:
        if _num(audit.get(key)) is None:
            missing.append(key)
    out["missing"] = missing
    if missing:
        return out

    check = bool(audit["final_check_success"])
    width = float(audit["final_gripper_width_m"])
    lin = float(audit["final_max_obj_linvel_mps"])
    ang = float(audit["final_max_obj_angvel_rps"])
    reasons: list[str] = []
    if not check:
        reasons.append("final_check_success=False")
    if width < gripper_open_min_m:
        reasons.append(f"gripper {width:.4f}m < {gripper_open_min_m:.3f}m")
    if lin > obj_linvel_max_mps:
        reasons.append(f"obj linvel {lin:.3f} > {obj_linvel_max_mps:.2f} m/s")
    if ang > obj_angvel_max_rps:
        reasons.append(f"obj angvel {ang:.3f} > {obj_angvel_max_rps:.2f} rad/s")
    out.update(auditable=True, strict_success=not reasons, fail_reasons=reasons)
    return out


# ---------------------------------------------------------------------------
# FROZEN INFRA-INVALID RULE.
#   infra-invalid  = endpoint failure/timeout, simulator crash, launch failure.  Listed separately,
#                    rerun with the SAME seed at most twice.
#   metadata-invalid = run_config.json fails the validator (missing effort/endpoint/vLLM version/
#                    sampling/token caps/seed/hostname/code SHA) -> episode invalid.
#   valid          = everything else, including every behavioural failure (step limit, turn limit,
#                    finish(stuck/no_budget), no_tool_call, length truncation).  Never rerun.
# ---------------------------------------------------------------------------
INFRA_END_REASONS = {
    "gateway_error": "endpoint_failure",
    "time_limit": "endpoint_timeout",  # wall-clock budget is set far above any behavioural need
    "error": "runtime_crash",
}


def classify_validity(
    result: dict[str, Any] | None,
    strict_audit: dict[str, Any] | None,
    *,
    config_problems: list[str] | None = None,
    proc_returncode: int | None = None,
    driver_note: str = "",
) -> dict[str, Any]:
    """Return ``{"status": "valid"|"infra_invalid"|"metadata_invalid", "reason": str}``."""
    if driver_note:
        return {"status": "infra_invalid", "reason": driver_note}
    if result is None:
        why = "launch_failure" if proc_returncode not in (0, None) else "launch_failure:no_result_json"
        return {"status": "infra_invalid", "reason": why}
    end = str(result.get("end") or "")
    if end in INFRA_END_REASONS:
        return {"status": "infra_invalid", "reason": f"{INFRA_END_REASONS[end]}:end={end}"}
    verdict = result.get("verdict") if isinstance(result.get("verdict"), dict) else {}
    if verdict.get("failure"):
        return {"status": "infra_invalid", "reason": f"sim_crash:{str(verdict['failure'])[:160]}"}
    errors = [str(e) for e in (result.get("errors") or [])]
    for e in errors:
        low = e.lower()
        if low.startswith(("simulator", "perception unavailable", "strict_audit:", "verdict:")) or any(
            tok in low for tok in ("simulator server", "vla http", "vla rpc", "broken pipe", "connection reset")
        ):
            return {"status": "infra_invalid", "reason": f"sim_or_service_crash:{e[:160]}"}
    v = strict_verdict(strict_audit)
    if not v["auditable"]:
        return {"status": "infra_invalid", "reason": "sim_crash:strict_audit_unusable:" + ",".join(v["missing"])}
    if config_problems:
        return {"status": "metadata_invalid", "reason": "; ".join(config_problems)[:300]}
    return {"status": "valid", "reason": ""}
