"""Judge-snapshot helpers used by the RUPO disturbance penalty.

``compute_material_snapshot_disturbance(s_T, s_0)`` scores how much an episode disturbed objects that
are not part of the task: an irrelevant object displaced horizontally by >= 2 cm or tilted > 45 deg,
or a goal container tilted > 45 deg, counts as material; sub-2 cm settling jitter scores exactly 0.
``_first_valid_snap`` / ``_last_valid_snap`` pick the first/last usable judge-trace snapshot.

Trimmed from our earlier RL code's ``turn_credit.py`` to the functions the release recipe calls; the
bodies are unchanged.
"""
from __future__ import annotations

import math
from typing import Any

TRANSPORT_PREDS = frozenset({"on", "in", "ontop", "inside"})
DISTURBANCE_DISP_SCALE_M = 0.05       # 5 cm horizontal displacement -> s_i = 1.0 (capped at 1.0)
DISTURBANCE_MATERIAL_DISP_M = 0.02    # >= 2 cm horizontal displacement (or knocked over) = material disturbance
DISTURBANCE_TILT_COS_MIN = 0.7071     # cos(45 deg): tilted > 45 deg vs opening up-vector => knocked over (s_i = 1.0)
DISTURBANCE_FALL_Z_DROP_M = 0.025     # fallback COM z drop >= 2.5 cm when obj_up absent => knocked over (s_i = 1.0)
DISTURBANCE_OFF_TABLE_Z_M = -0.05     # fell off table => s_i = 1.0


def _clip01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else float(x))


def _dist_xy(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def is_valid_judge_snapshot(row: Any) -> bool:
    """True iff `row` is a valid `judge_trace` snapshot dict (not an error/malformed placeholder)."""
    return (
        isinstance(row, dict)
        and not row.get("_error")
        and "error" not in row
        and isinstance(row.get("goal"), dict)
    )


def _first_valid_snap(jt: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in jt:
        if is_valid_judge_snapshot(row):
            return row
    return None


def _last_valid_snap(jt: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in reversed(jt):
        if is_valid_judge_snapshot(row):
            return row
    return None


def _classify_disturbance_objects(
    preds: list[dict[str, Any]],
    poses0: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Split free objects in `poses0` into `(irrelevant, goal_destinations)` for disturbance scoring:
      - Goal movers (`args[0]` of MOVE_PREDS / ARTIC_PREDS / unary preds) are excluded completely.
      - Goal destination containers (`args[1]` of TRANSPORT_PREDS, including region suffixes like
        `basket_1_contain_region` -> `basket_1`) are placed in `goal_destinations` (unless also a mover):
        displacing them incurs 0.0, but knocking them over (> 45 deg tilt) scores 1.0 in the mean.
      - All remaining free objects are placed in `irrelevant` (displacement + knockover both scored).
    """
    mover_args: set[str] = set()
    dest_args: set[str] = set()
    for p in preds:
        pred = str(p.get("pred") or "").lower()
        args = [str(a or "").strip() for a in (p.get("args") or [])]
        if pred in TRANSPORT_PREDS and len(args) >= 2:
            if args[0]:
                mover_args.add(args[0])
            if args[1]:
                dest_args.add(args[1])
        else:
            for a in args:
                if a:
                    mover_args.add(a)

    irrelevant: list[str] = []
    goal_destinations: list[str] = []
    for name in poses0:
        sname = str(name)
        is_mover = sname in mover_args or any(a.startswith(sname + "_") for a in mover_args)
        if is_mover:
            continue
        is_dest = sname in dest_args or any(a.startswith(sname + "_") for a in dest_args)
        if is_dest:
            goal_destinations.append(sname)
        else:
            irrelevant.append(sname)
    return irrelevant, goal_destinations


def _is_object_knocked_over(
    name: str,
    p0: Any,
    p: Any,
    *,
    up0_map: dict[str, Any],
    up_map: dict[str, Any],
    tilted_map: dict[str, Any],
    upright0_map: dict[str, Any],
    upright_map: dict[str, Any],
) -> bool:
    """True iff object `name` was knocked over (tilted > 45 deg vs opening up-vector, or fallback z-drop)."""
    if name in tilted_map:
        return bool(tilted_map[name])
    if name in up_map and name in up0_map:
        u = up_map[name]
        u0 = up0_map[name]
        if isinstance(u, (list, tuple)) and isinstance(u0, (list, tuple)) and len(u) >= 3 and len(u0) >= 3:
            dot = float(u[0]) * float(u0[0]) + float(u[1]) * float(u0[1]) + float(u[2]) * float(u0[2])
            return dot < DISTURBANCE_TILT_COS_MIN
    if name in upright_map:
        u_val = float(upright_map[name]) if not isinstance(upright_map[name], bool) else (1.0 if upright_map[name] else 0.0)
        u0_raw = upright0_map.get(name, 1.0)
        u0_val = float(u0_raw) if not isinstance(u0_raw, bool) else (1.0 if u0_raw else 0.0)
        return u0_val >= DISTURBANCE_TILT_COS_MIN and u_val < DISTURBANCE_TILT_COS_MIN
    z0, z = float(p0[2]), float(p[2])
    return z < DISTURBANCE_OFF_TABLE_Z_M or (z0 - z) >= DISTURBANCE_FALL_Z_DROP_M


def compute_material_snapshot_disturbance(
    snap: dict[str, Any],
    snap0: dict[str, Any],
    *,
    disp_thresh_m: float = DISTURBANCE_MATERIAL_DISP_M,
) -> tuple[float, int, bool]:
    """Compute material-only per-object disturbance sum.

    Reuses the exact `has_material_disturbance` definition so sub-2cm settling jitter scores
    EXACT 0.0:
      - Irrelevant objects: contribute ONLY if horiz disp >= `disp_thresh_m` (default 2 cm) OR
        knocked over (> 45 deg), with `s_i = 1.0` if knocked over else `clip(d_xy / 0.05, 0, 1)`.
      - Goal destination containers: contribute `1.0` ONLY if knocked over (> 45 deg).
      - Goal movers: excluded completely.

    Returns `(score_sum, n_material_objects, has_material)`.
    """
    if not is_valid_judge_snapshot(snap) or not is_valid_judge_snapshot(snap0):
        return 0.0, 0, False
    poses0 = snap0.get("obj_poses") or {}
    if not isinstance(poses0, dict) or not poses0:
        return 0.0, 0, False
    goal0 = (snap0.get("goal") or snap.get("goal") or {})
    preds = goal0.get("predicates") or []
    irrelevant, goal_destinations = _classify_disturbance_objects(preds, poses0)
    if not irrelevant and not goal_destinations:
        return 0.0, 0, False

    poses = snap.get("obj_poses") or {}
    up0_map = snap0.get("obj_up") if isinstance(snap0.get("obj_up"), dict) else {}
    up_map = snap.get("obj_up") if isinstance(snap.get("obj_up"), dict) else {}
    tilted_map = snap.get("obj_tilted") if isinstance(snap.get("obj_tilted"), dict) else {}
    upright0_map = snap0.get("obj_upright") if isinstance(snap0.get("obj_upright"), dict) else {}
    upright_map = snap.get("obj_upright") if isinstance(snap.get("obj_upright"), dict) else {}

    score_sum = 0.0
    n_mat = 0
    for name in irrelevant:
        p0 = poses0.get(name)
        p = poses.get(name)
        if p0 is None:
            continue
        if p is None:
            score_sum += 1.0
            n_mat += 1
            continue
        d_xy = _dist_xy(p, p0)
        knocked = _is_object_knocked_over(
            name, p0, p,
            up0_map=up0_map, up_map=up_map, tilted_map=tilted_map,
            upright0_map=upright0_map, upright_map=upright_map,
        )
        if knocked:
            score_sum += 1.0
            n_mat += 1
        elif d_xy >= float(disp_thresh_m):
            score_sum += _clip01(d_xy / DISTURBANCE_DISP_SCALE_M)
            n_mat += 1

    for name in goal_destinations:
        p0 = poses0.get(name)
        p = poses.get(name)
        if p0 is None:
            continue
        if p is None:
            score_sum += 1.0
            n_mat += 1
            continue
        knocked = _is_object_knocked_over(
            name, p0, p,
            up0_map=up0_map, up_map=up_map, tilted_map=tilted_map,
            upright0_map=upright0_map, upright_map=upright_map,
        )
        if knocked:
            score_sum += 1.0
            n_mat += 1

    return float(score_sum), n_mat, (n_mat > 0)
