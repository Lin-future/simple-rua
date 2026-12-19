#!/usr/bin/env python3
"""Verifiable physical task progress & turn-level credit assignment.

The trajectory reward and the telescoping turn returns follow Eq. 1-4 of Neso-RL.

Pure-Python, zero external dependencies, deterministic, fail-closed.
Reads existing episode traces (`verb_trace.jsonl`, `judge_trace.jsonl`, optional
`table_frame_audit.json`) and computes:
  1. Per-turn continuous, reversible physical progress `p_t in [0.0, 1.0]` across all
     LIBERO suites (`on`, `in`, `open`, `close`, `turnon`).
  2. Trajectory reward `R_i` (Eq. 1) with strict unique ceiling for `strict_ok`
     and false-finish penalty.
  3. Strictly telescoping per-turn step rewards `r_t = alpha_p * (p_t - p_{t-1}) + 1_{t=T-1} * z`
     and undiscounted Monte Carlo returns `G_t = sum_{k=t}^{T-1} r_k` (Eq. 2-4),
     provably immune to approach/retreat or grasp/release reward farming.
"""
from __future__ import annotations

import collections
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

_HAND_XYZ_RE = re.compile(
    r"hand:\s*xyz=\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
)


@dataclass
class ProgressResult:
    """Computed verifiable progress & turn-level credit for one episode."""

    reward: float
    reward_tier: str
    p_start: float
    p_final: float
    p_peak: float
    n_turns: int
    p_by_turn: list[float] = field(default_factory=list)
    turn_step_rewards: list[float] = field(default_factory=list)
    turn_returns: list[float] = field(default_factory=list)  # G_t (Eq. 3-4)
    n_predicates: int = 0
    table_z_source: str = "none"


def _safe_int_opt(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_float_opt(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


_TRUNC_ZERO_END_REASONS = frozenset({
    "turn_truncated",
    "context_budget",
    "budget_exhausted",
})

_SINGLE_TURN_RUNAWAY_MIN_TOKENS = 8192
_EP_COMP_BUDGET_CAP_MIN_TOKENS = 46000


def _is_episode_comp_budget_cap(ep_dir: Path | None) -> bool:
    """Return True iff `end == turn_truncated` came from hitting the 48K/56K episode
    completion-token cap on a normal turn (<8192 tok), NOT a single-turn <think> runaway.

    Fail-closed to False whenever `events.jsonl` is absent, unreadable, or ambiguous so
    genuine 10K+ single-turn loops (and unit tests without events.jsonl) stay hard-zeroed.
    """
    if ep_dir is None:
        return False
    ev_path = ep_dir / "events.jsonl"
    if not ev_path.is_file():
        return False
    try:
        sz = ev_path.stat().st_size
        with ev_path.open("rb") as fh:
            if sz > 32768:
                fh.seek(sz - 32768)
                fh.readline()  # discard partial first line
            tail_lines = fh.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return False

    last_turn_ct: int | None = None
    total_ct: int | None = None
    for raw in reversed(tail_lines):
        s = raw.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except Exception:
            continue
        if not isinstance(ev, dict):
            continue
        kind = str(ev.get("kind") or "").strip().lower()
        if total_ct is None and kind == "end":
            toks = ev.get("tokens")
            if isinstance(toks, dict):
                total_ct = _safe_int_opt(toks.get("completion"))
        if last_turn_ct is None and kind in ("turn", "reply"):
            ct = _safe_int_opt(ev.get("completion_tokens"))
            if ct is None and isinstance(ev.get("usage"), dict):
                ct = _safe_int_opt(ev["usage"].get("completion_tokens"))
            if ct is not None:
                last_turn_ct = ct
        if last_turn_ct is not None and total_ct is not None:
            break

    if last_turn_ct is None or total_ct is None:
        return False
    return (last_turn_ct < _SINGLE_TURN_RUNAWAY_MIN_TOKENS) and (total_ct >= _EP_COMP_BUDGET_CAP_MIN_TOKENS)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        out.append(obj)
                except Exception:
                    continue
    except OSError:
        return []
    return out


def _read_table_z_base_m(ep_dir: Path | None, judge_rows: Sequence[dict[str, Any]]) -> tuple[float, str]:
    """Resolve `table_z_base_m` (`z_arm = z_table + table_z_base_m`) with safe fallback."""
    if ep_dir is not None:
        tf_path = ep_dir / "table_frame_audit.json"
        if tf_path.is_file():
            try:
                d = json.loads(tf_path.read_text(encoding="utf-8", errors="replace"))
                val = d.get("table_z_base_m")
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    return float(val), "audit_json"
                val_cm = d.get("table_z_base_cm")
                if isinstance(val_cm, (int, float)) and not isinstance(val_cm, bool) and math.isfinite(float(val_cm)):
                    return float(val_cm) / 100.0, "audit_json_cm"
            except Exception:
                pass
    # Fallback for historical traces without table_frame_audit.json:
    # lowest tabletop object center in arm frame sits ~2.5-3.5 cm above table plane.
    if judge_rows:
        objs0 = judge_rows[0].get("obj_poses")
        if isinstance(objs0, dict) and objs0:
            zs = [
                float(pos[2])
                for pos in objs0.values()
                if isinstance(pos, (list, tuple)) and len(pos) >= 3 and math.isfinite(float(pos[2]))
            ]
            if zs:
                return min(zs) - 0.03, "fallback_min_obj_z"
    return -0.04, "fallback_const"


def _extract_hand_xyz_table_m(v: dict[str, Any]) -> tuple[float, float, float] | None:
    """Parse realized table-frame EEF xyz (meters) from verb_trace entry."""
    txt = str(v.get("text") or "")
    m = _HAND_XYZ_RE.search(txt)
    if m:
        return float(m.group(1)) / 100.0, float(m.group(2)) / 100.0, float(m.group(3)) / 100.0
    hl = v.get("hand_lines")
    if isinstance(hl, str) and hl:
        m2 = _HAND_XYZ_RE.search(hl)
        if m2:
            return float(m2.group(1)) / 100.0, float(m2.group(2)) / 100.0, float(m2.group(3)) / 100.0
    elif isinstance(hl, list) and hl:
        m2 = _HAND_XYZ_RE.search(" ".join(str(x) for x in hl))
        if m2:
            return float(m2.group(1)) / 100.0, float(m2.group(2)) / 100.0, float(m2.group(3)) / 100.0
    return None


def _dist3(a: Sequence[float], b: Sequence[float], *, z_weight: float = 1.0) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return math.sqrt(dx * dx + dy * dy + z_weight * dz * dz)


def _dist_xy(a: Sequence[float], b: Sequence[float]) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    return math.sqrt(dx * dx + dy * dy)


def _clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return float(x)


def _extract_xyz(val: Any) -> list[float] | None:
    if isinstance(val, dict):
        val = val.get("pos")
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        x, y, z = float(val[0]), float(val[1]), float(val[2])
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            return [x, y, z]
    return None


def _resolve_pos(name: str, obj_poses: dict[str, Any], region_poses: dict[str, Any]) -> list[float] | None:
    if name in obj_poses:
        p = _extract_xyz(obj_poses[name])
        if p is not None:
            return p
    if name in region_poses:
        p = _extract_xyz(region_poses[name])
        if p is not None:
            return p
    # Prefix fallback (e.g. `flat_stove_1` -> `flat_stove_1_cook_region`, `microwave_1` -> `microwave_1_heating_region`)
    pref = f"{name}_"
    for rk, rv in region_poses.items():
        if str(rk).startswith(pref):
            p = _extract_xyz(rv)
            if p is not None:
                return p
    for ok, ov in obj_poses.items():
        if str(ok).startswith(pref):
            p = _extract_xyz(ov)
            if p is not None:
                return p
    return None


def _joint_qpos_values(val: Any) -> list[float]:
    if isinstance(val, dict):
        qpos = val.get("qpos")
        if isinstance(qpos, dict):
            return [
                float(x)
                for _, x in sorted(qpos.items())
                if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
            ]
        if isinstance(qpos, (list, tuple)):
            return [
                float(x)
                for x in qpos
                if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
            ]
        if isinstance(qpos, (int, float)) and not isinstance(qpos, bool) and math.isfinite(float(qpos)):
            return [float(qpos)]
        return []
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return [float(val)]
    if isinstance(val, (list, tuple)) and val:
        return [
            float(x)
            for x in val
            if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
        ]
    return []


def _parse_range_pairs(raw: Any) -> list[tuple[float, float]]:
    if not isinstance(raw, (list, tuple)) or not raw:
        return []
    # Single pair [lo, hi]
    if (
        len(raw) == 2
        and isinstance(raw[0], (int, float))
        and isinstance(raw[1], (int, float))
        and not isinstance(raw[0], bool)
        and not isinstance(raw[1], bool)
    ):
        lo, hi = float(raw[0]), float(raw[1])
        return [(min(lo, hi), max(lo, hi))]
    # List of pairs [[lo1, hi1], [lo2, hi2], ...]
    pairs: list[tuple[float, float]] = []
    for item in raw:
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and isinstance(item[0], (int, float))
            and isinstance(item[1], (int, float))
            and not isinstance(item[0], bool)
            and not isinstance(item[1], bool)
        ):
            lo, hi = float(item[0]), float(item[1])
            pairs.append((min(lo, hi), max(lo, hi)))
    return pairs


def _dist_to_ranges(q: float, pairs: Sequence[tuple[float, float]]) -> float:
    return min(max(lo - q, 0.0, q - hi) for lo, hi in pairs)


def _joint_progress(j_t: Any, j_0: Any, pred_name: str) -> float:
    """Measure continuous reversible joint actuation progress in [0, 1] for open/close/turnon/turnoff."""
    qt = _joint_qpos_values(j_t)
    q0 = _joint_qpos_values(j_0)
    if not qt or not q0 or len(qt) != len(q0):
        return 0.0
    # Signed range-aware progress when judge_trace provides target ranges (e.g. open_ranges / turnon_ranges)
    if isinstance(j_t, dict):
        rk = f"{pred_name}_ranges"
        pairs = _parse_range_pairs(j_t.get(rk))
        if not pairs and isinstance(j_0, dict):
            pairs = _parse_range_pairs(j_0.get(rk))
        if pairs:
            # Handle 1-range broadcast or per-joint ranges
            if len(pairs) == len(qt) and len(qt) > 1:
                d0 = sum(_dist_to_ranges(q0[i], [pairs[i]]) for i in range(len(qt)))
                dt = sum(_dist_to_ranges(qt[i], [pairs[i]]) for i in range(len(qt)))
            else:
                d0 = sum(_dist_to_ranges(q0[i], pairs) for i in range(len(qt)))
                dt = sum(_dist_to_ranges(qt[i], pairs) for i in range(len(qt)))
            if d0 > 1e-4:
                return _clamp01((d0 - dt) / max(0.05, d0))
            return 1.0 if dt <= 1e-4 else 0.0
    # Fallback: unsigned joint displacement (for traces without target range metadata)
    delta = sum(abs(a - b) for a, b in zip(qt, q0))
    return _clamp01(delta / 0.12)


def _bilateral_contact(finger_contacts: Any, obj_name: str) -> bool:
    if not isinstance(finger_contacts, dict):
        return False
    fc = finger_contacts.get(obj_name)
    if not isinstance(fc, dict):
        return False
    return (fc.get("L") is not None) and (fc.get("R") is not None)


def _align_verb_and_judge(
    vt: Sequence[dict[str, Any]],
    jt: Sequence[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Mirror `tito_dataset.extract_physics_error_turns` exact (turn, index, verb) alignment."""
    jt_by_tiv: dict[tuple[int, int, str], list[int]] = collections.defaultdict(list)
    jt_by_ti: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    has_ti = any(("turn" in row and "index" in row) for row in jt)
    if has_ti:
        for idx, row in enumerate(jt):
            t = _safe_int_opt(row.get("turn"))
            ci = _safe_int_opt(row.get("index"))
            vb = str(row.get("verb") or "")
            if t is not None and ci is not None:
                jt_by_tiv[(t, ci, vb)].append(idx)
                jt_by_ti[(t, ci)].append(idx)

    aligned: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    last_jt_idx: int | None = None
    pos_cursor = 0
    for v_i, v in enumerate(vt):
        matched_idx: int | None = None
        if has_ti:
            t = _safe_int_opt(v.get("turn"))
            ci = _safe_int_opt(v.get("index"))
            vb = str(v.get("verb") or "")
            if t is not None and ci is not None:
                cand_list = jt_by_tiv.get((t, ci, vb)) or jt_by_ti.get((t, ci)) or []
                for c_idx in cand_list:
                    if last_jt_idx is None or c_idx > last_jt_idx:
                        matched_idx = c_idx
                        break
            elif v_i == 0 and v.get("auto") and jt and str(jt[0].get("event") or "") == "opening":
                matched_idx = 0
        else:
            if v.get("status") != "malformed" and pos_cursor < len(jt):
                matched_idx = pos_cursor
                pos_cursor += 1
        post_j = jt[matched_idx] if matched_idx is not None else None
        if matched_idx is not None:
            last_jt_idx = matched_idx
        aligned.append((v, post_j))
    return aligned


def _score_state(
    j_row: dict[str, Any],
    j0: dict[str, Any],
    eef_arm_m: tuple[float, float, float] | None,
    eef0_arm_m: tuple[float, float, float] | None,
    *,
    max_z_held_by_obj: dict[str, float],
) -> float:
    """Compute continuous, reversible verifiable physical progress p_s in [0.0, 0.95]."""
    goal = j_row.get("goal")
    preds = goal.get("predicates") if isinstance(goal, dict) else None
    if not isinstance(preds, list) or not preds:
        # Fallback if goal predicates missing: simple held check
        return 0.25 if j_row.get("held_body") is not None else 0.0

    objs_t = j_row.get("obj_poses") if isinstance(j_row.get("obj_poses"), dict) else {}
    regs_t = j_row.get("region_poses") if isinstance(j_row.get("region_poses"), dict) else {}
    jts_t = j_row.get("joint_states") if isinstance(j_row.get("joint_states"), dict) else {}

    objs_0 = j0.get("obj_poses") if isinstance(j0.get("obj_poses"), dict) else {}
    regs_0 = j0.get("region_poses") if isinstance(j0.get("region_poses"), dict) else {}
    jts_0 = j0.get("joint_states") if isinstance(j0.get("joint_states"), dict) else {}

    held_body = j_row.get("held_body")
    fcontacts = j_row.get("finger_contacts")
    gw = _safe_float_opt(j_row.get("gripper_width_m"))

    branch_scores: list[float] = []
    for pr in preds:
        if not isinstance(pr, dict):
            continue
        pname = str(pr.get("pred") or "").strip().lower()
        args = pr.get("args") if isinstance(pr.get("args"), list) else []

        # Case 1: Pick-and-place (`on(obj, dest)` / `in(obj, dest)`)
        # Monotone, dip-free per-branch Markov potential:
        #   - is_held checked BEFORE value==True -> [0.35, 0.65] (eliminates hover cliff!)
        #   - unheld & value==True -> 1.0 (clean release jump +0.35!)
        #   - unheld & (d_init - d_cur) >= 0.04 -> 0.35 + 0.45*raw_prog in [0.35, 0.80]
        #     (NO c_approach EEF tether -> 0 retreat dip; works for push & low-lift!)
        #   - untouched near start -> 0.18*c_approach + 0.07*bilateral_contact in [0.0, 0.25] < 0.35
        if pname in ("on", "in") and len(args) >= 2:
            obj_name = str(args[0])
            dest_name = str(args[1])
            o_t = _resolve_pos(obj_name, objs_t, regs_t)
            o_0 = _resolve_pos(obj_name, objs_0, regs_0)
            d_t = _resolve_pos(dest_name, objs_t, regs_t)
            d_0 = _resolve_pos(dest_name, objs_0, regs_0)
            is_held = (held_body == obj_name) and (gw is None or gw < 0.070)

            # Approach (Z-weighted EEF->obj proximity, used ONLY when untouched near start).
            # 7.5 cm approach saturation deadzone: brings EEF cleanly into the grasp neighborhood
            # without pulling into the hollow interior cavity of wide bowls/containers (radius ~6.5 cm > 8 cm jaw).
            sat_r = 0.075
            if is_held:
                c_approach = 1.0
            elif eef_arm_m is not None and o_t is not None:
                cur_d = _dist3(eef_arm_m, o_t, z_weight=1.5)
                init_d = _dist3(eef0_arm_m, o_0, z_weight=1.5) if (eef0_arm_m is not None and o_0 is not None) else 0.35
                if cur_d <= sat_r:
                    c_approach = 1.0
                elif init_d <= sat_r + 0.05:
                    c_approach = _clamp01(1.0 - (cur_d - sat_r) / 0.15)
                else:
                    denom = max(0.05, init_d - sat_r)
                    c_approach = _clamp01((init_d - cur_d) / denom)
            else:
                c_approach = 0.0

            # Vertical lift credit while held
            c_lift = 0.0
            if o_t is not None and o_0 is not None and is_held:
                dz_lift = float(o_t[2]) - float(o_0[2])
                prev_max = max_z_held_by_obj.get(obj_name, 0.0)
                cur_max = max(prev_max, dz_lift)
                max_z_held_by_obj[obj_name] = cur_max
                c_lift = _clamp01(cur_max / 0.05)

            # 3D destination progress gain over initial layout
            raw_prog = 0.0
            d_init = 0.0
            d_cur = 0.0
            has_od = (o_t is not None and o_0 is not None and d_t is not None and d_0 is not None)
            if has_od:
                d_init = _dist3(o_0, d_0, z_weight=1.0)
                d_cur = _dist3(o_t, d_t, z_weight=1.0)
                if d_init > 0.04:
                    raw_prog = _clamp01((d_init - d_cur) / max(0.06, d_init - 0.03))
                else:
                    raw_prog = _clamp01(1.0 - max(0.0, d_cur - 0.03) / 0.15)

            if is_held:
                b_score = 0.35 + 0.10 * c_lift + 0.20 * raw_prog
            elif bool(pr.get("value")):
                b_score = 1.0
            elif has_od and (d_init - d_cur) >= 0.04:
                b_score = 0.35 + 0.45 * raw_prog
            else:
                b_score = 0.18 * c_approach + 0.07 * (1.0 if _bilateral_contact(fcontacts, obj_name) else 0.0)

            branch_scores.append(b_score)
            continue

        # Case 2: Articulation / appliance (`open`, `close`, `turnon`, `turnoff`)
        target_name = str(args[0]) if args else ""
        held_s = str(held_body) if held_body else ""
        pinching_target = (
            bool(held_body)
            and bool(target_name)
            and (
                held_s == target_name
                or target_name.startswith(f"{held_s}_")
                or held_s.startswith(f"{target_name}_")
            )
            and (gw is None or gw < 0.070)
        )
        if bool(pr.get("value")):
            branch_scores.append(0.80 if pinching_target else 1.0)
            continue

        t_pos_t = _resolve_pos(target_name, objs_t, regs_t) if target_name else None
        t_pos_0 = _resolve_pos(target_name, objs_0, regs_0) if target_name else None
        if eef_arm_m is not None and t_pos_t is not None:
            cur_d = _dist3(eef_arm_m, t_pos_t, z_weight=1.2)
            init_d = _dist3(eef0_arm_m, t_pos_0, z_weight=1.2) if (eef0_arm_m is not None and t_pos_0 is not None) else 0.35
            c_app = _clamp01((init_d - cur_d) / max(0.12, init_d - 0.03))
        else:
            c_app = 0.0

        c_jt = 0.0
        if target_name:
            j_key = target_name if (target_name in jts_t and target_name in jts_0) else ""
            if not j_key:
                # Region-name -> parent fixture lookup (e.g. `wooden_cabinet_1_top_region` -> `wooden_cabinet_1`)
                for jk in jts_t:
                    if jk in jts_0 and (target_name.startswith(f"{jk}_") or str(jk).startswith(f"{target_name}_")):
                        j_key = str(jk)
                        break
            if j_key:
                c_jt = _joint_progress(jts_t[j_key], jts_0[j_key], pname)

        branch_scores.append(min(0.75, 0.25 * c_app + 0.50 * c_jt))

    if not branch_scores:
        return 0.0
    p_raw = sum(branch_scores) / float(len(branch_scores))
    # Cap non-terminal state progress strictly below 1.0 so strict_ok=True is the unique ceiling
    return round(min(0.95, max(0.0, p_raw)), 6)


def compute_progress_trace(
    ep_dir: Path | None,
    *,
    verb_rows: list[dict[str, Any]] | None = None,
    judge_rows: list[dict[str, Any]] | None = None,
    strict_ok: bool = False,
    native_ok: bool = False,
    end_reason: str = "",
    alpha_p: float = 0.45,
    alpha_e: float = 0.05,
    turn_budget: int = 45,
    finish_fp_penalty: float = 0.0,
    partial_native_floor: float = 0.0,
    no_progress_on_finish_fp: bool = False,
    expected_n_turns: int = 0,
) -> ProgressResult:
    """Compute the verifiable progress trace, Dr. GRPO-scaled reward R_i, and turn returns G_t."""
    vt = verb_rows if verb_rows is not None else (_read_jsonl(ep_dir / "verb_trace.jsonl") if ep_dir else [])
    jt = judge_rows if judge_rows is not None else (_read_jsonl(ep_dir / "judge_trace.jsonl") if ep_dir else [])

    end_norm = str(end_reason or "").strip().lower()
    is_finish_fp = (end_norm == "finish") and (not bool(strict_ok))

    if not jt:
        # Fail-closed fallback if judge_trace.jsonl is absent
        if strict_ok:
            rew = 1.0
            tier = "progress_strict_win"
        elif end_norm in _TRUNC_ZERO_END_REASONS:
            rew = 0.0
            tier = f"progress_trunc_zero_{end_norm}"
        elif is_finish_fp:
            rew = float(finish_fp_penalty)
            tier = "progress_finish_fp"
        elif native_ok:
            rew = float(partial_native_floor)
            tier = "progress_native_only"
        else:
            rew = 0.0
            tier = "progress_fail_no_judge"
        return ProgressResult(
            reward=round(rew, 6),
            reward_tier=tier,
            p_start=0.0,
            p_final=1.0 if strict_ok else 0.0,
            p_peak=1.0 if strict_ok else 0.0,
            n_turns=0,
        )

    table_z_base_m, tz_src = _read_table_z_base_m(ep_dir, jt)
    j0 = jt[0]
    goal0 = j0.get("goal")
    n_preds = len(goal0.get("predicates") or []) if isinstance(goal0, dict) else 0

    aligned = _align_verb_and_judge(vt, jt) if vt else []

    # Track EEF in arm frame across calls, grouped by 0-based model turn index (`turn - 1`)
    last_eef_arm: tuple[float, float, float] | None = None
    eef0_arm: tuple[float, float, float] | None = None
    max_z_held_by_obj: dict[str, float] = {}

    # Seed opening state (turn 0 auto perceive)
    for v, j_post in aligned:
        if v.get("auto"):
            h_tab = _extract_hand_xyz_table_m(v)
            if h_tab is not None:
                eef0_arm = (h_tab[0], h_tab[1], h_tab[2] + table_z_base_m)
                last_eef_arm = eef0_arm
            break

    p_start = _score_state(j0, j0, eef0_arm, eef0_arm, max_z_held_by_obj={})

    # For each non-auto call, update EEF and record the end-of-turn judge state per model turn
    turn_last_state: dict[int, tuple[dict[str, Any], tuple[float, float, float] | None]] = {}
    max_t_idx = -1
    for v, j_post in aligned:
        if v.get("auto"):
            continue
        t_num = _safe_int_opt(v.get("turn"))
        if t_num is None or t_num <= 0:
            continue
        t_idx0 = t_num - 1
        if t_idx0 > max_t_idx:
            max_t_idx = t_idx0
        h_tab = _extract_hand_xyz_table_m(v)
        if h_tab is not None:
            cur_eef = (h_tab[0], h_tab[1], h_tab[2] + table_z_base_m)
            if eef0_arm is None:
                eef0_arm = cur_eef
            last_eef_arm = cur_eef
        if j_post is not None:
            turn_last_state[t_idx0] = (j_post, last_eef_arm)

    # Recompute p_start if eef0_arm was discovered on turn 1
    p_start = _score_state(j0, j0, eef0_arm, eef0_arm, max_z_held_by_obj={})

    n_turns = max(max_t_idx + 1 if max_t_idx >= 0 else 0, max(0, int(expected_n_turns)))
    p_by_turn: list[float] = []
    cur_p = p_start
    for t_idx in range(n_turns):
        st = turn_last_state.get(t_idx)
        if st is not None:
            j_row, eef_t = st
            cur_p = _score_state(j_row, j0, eef_t, eef0_arm, max_z_held_by_obj=max_z_held_by_obj)
        p_by_turn.append(cur_p)

    # Set terminal progress = 1.0 upon verified strict success
    if strict_ok and p_by_turn:
        p_by_turn[-1] = 1.0

    p_final = 1.0 if strict_ok else (p_by_turn[-1] if p_by_turn else p_start)
    p_peak = max([p_start, *p_by_turn, p_final])

    # Strictly telescoping turn step rewards (Eq. 2):
    #   r_t = alpha_p * (p_t - p_{t-1}) + 1_{t = T-1} * z
    # For finish_fp with no_progress_on_finish_fp=True, deduct accumulated progress + add finish_fp_penalty
    # specifically on the terminal false-finish turn so G_0 == finish_fp_penalty == R_i and G_{T-1} <= finish_fp_penalty!
    ap = float(alpha_p)
    turn_step_rewards: list[float] = []
    prev_p = p_start
    for t_idx, p_t in enumerate(p_by_turn):
        r_t = ap * (p_t - prev_p)
        if t_idx == n_turns - 1:
            if strict_ok:
                r_t += 1.0
            elif is_finish_fp:
                if no_progress_on_finish_fp:
                    r_t += -ap * (p_final - p_start) + float(finish_fp_penalty)
                else:
                    r_t += float(finish_fp_penalty)
        turn_step_rewards.append(round(r_t, 6))
        prev_p = p_t

    turn_returns: list[float] = [0.0] * n_turns
    running = 0.0
    for t_idx in range(n_turns - 1, -1, -1):
        running += turn_step_rewards[t_idx]
        turn_returns[t_idx] = round(running, 6)

    # Trajectory-level reward R_i normalized onto Dr. GRPO [0, 1] scale with strict unique ceiling:
    #   strict_win          : 1.00 + alpha_e * (1 - min(T/b, 1))  in [1.00, 1.05]
    #   truncated/overbudget: 0.00 (never reinforce truncated eps in 0-win groups!)
    #   finish_fp/non-strict: alpha_p * p_final (+ finish_fp_penalty if non-zero; no 0.55 native floor!)
    ae = float(alpha_e)
    bud = max(1, int(turn_budget))
    if strict_ok:
        eff_bonus = ae * (1.0 - min(float(n_turns) / float(bud), 1.0))
        rew = 1.0 + eff_bonus
        tier = "progress_strict_win"
    elif end_norm in _TRUNC_ZERO_END_REASONS:
        if end_norm == "turn_truncated" and _is_episode_comp_budget_cap(ep_dir):
            # Normal multi-turn episode hitting 48K/56K total completion budget (last turn < 8192 tok):
            # keep discounted progress (strictly < turn_limit and << strict_win) while still hard-zeroing
            # genuine single-turn >=8192-tok <think> runaways and context_budget blowups.
            rew = 0.5 * ap * p_final
            tier = "progress_ep_budget_cap" if p_final > 0.02 else "progress_trunc_zero_ep_budget"
        else:
            rew = 0.0
            tier = f"progress_trunc_zero_{end_norm}"
    elif is_finish_fp:
        if no_progress_on_finish_fp:
            rew = float(finish_fp_penalty)
        else:
            rew = max(float(finish_fp_penalty), ap * p_final + float(finish_fp_penalty))
        tier = "progress_finish_fp"
    elif native_ok:
        rew = max(float(partial_native_floor), ap * p_final)
        tier = "progress_native_only"
    else:
        rew = ap * p_final
        tier = "progress_fail" if p_final > 0.02 else "progress_fail_zero"

    return ProgressResult(
        reward=round(rew, 6),
        reward_tier=tier,
        p_start=round(p_start, 6),
        p_final=round(p_final, 6),
        p_peak=round(p_peak, 6),
        n_turns=n_turns,
        p_by_turn=p_by_turn,
        turn_step_rewards=turn_step_rewards,
        turn_returns=turn_returns,
        n_predicates=n_preds,
        table_z_source=tz_src,
    )
