"""Deterministic kinematics, 180-deg parallel-jaw symmetry, joint-margin, and observed-depth clearance math.

Strictly uses robot proprioception (FK / joint limits), adapter dry-run IK, and observed RGB-D frames.
Zero simulator ground truth, zero task semantics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from simple_rua.envs.base import rot_angle_deg, rot_from_rpy_deg, rpy_from_rot
from simple_rua.harness.geom.pose_math import back_project_pixels, valid_depth_mask
from simple_rua.harness.types import CameraFrame, fmt_num, fmt_xyz

# Published physical joint limits of Franka Emika Panda (rad); used when running over warm-sim socket
# where adapter._sim is in the remote worker process. When in-process, adapter._sim.arm_limits is read directly.
PANDA_JOINT_LIMITS_RAD = np.array(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ],
    dtype=np.float64,
)

# Canonical Panda gripper palm/wrist sample points in tool frame (m): +x = toward fingertips, +y = closing line.
# Used as fallback if adapter.get_hand_points_tool_m returns empty.
_FALLBACK_WRIST_TOOL_M = np.array(
    [
        [-0.055, 0.00, 0.00],
        [-0.085, 0.00, 0.00],
        [-0.070, 0.05, 0.00],
        [-0.070, -0.05, 0.00],
        [-0.070, 0.00, 0.03],
        [-0.070, 0.00, -0.03],
        [-0.115, 0.00, 0.00],
    ],
    dtype=np.float64,
)


def fmt_vec(v: Sequence[float], dp: int = 2) -> str:
    return "(" + ", ".join(fmt_num(float(x), dp) for x in v) + ")"


def get_arm_limits_rad(adapter: Any, arm: str | None = None) -> np.ndarray | None:
    """Return per-arm joint limits `(N, 2)` in radians from adapter/sim; never apply wrong-robot limits."""
    fn = getattr(adapter, "get_arm_limits_rad", None)
    if callable(fn):
        lim = fn(arm) if arm is not None else fn()
        if lim is not None:
            return np.asarray(lim, dtype=np.float64)
    sim = getattr(adapter, "_sim", None)
    if sim is not None and getattr(sim, "arm_limits", None) is not None:
        return np.asarray(sim.arm_limits, dtype=np.float64)
    prof = getattr(adapter, "profile", None)
    if prof is not None and getattr(prof, "name", "") == "panda_libero":
        return PANDA_JOINT_LIMITS_RAD
    return None


def joint_margins_deg(joints_rad: Sequence[float] | None, limits_rad: np.ndarray | None) -> tuple[float, int, list[tuple[int, float]]]:
    """Return `(min_margin_deg, worst_joint_1based, tight_list)` for joints within 15 deg of a limit."""
    if joints_rad is None or len(joints_rad) == 0 or limits_rad is None or len(limits_rad) == 0:
        return (180.0, 0, [])
    q = np.asarray(joints_rad, dtype=np.float64).reshape(-1)
    n = min(len(q), len(limits_rad))
    margins_rad = np.minimum(q[:n] - limits_rad[:n, 0], limits_rad[:n, 1] - q[:n])
    margins_deg = np.degrees(margins_rad)
    worst_i = int(np.argmin(margins_deg))
    tight = [(i + 1, round(float(margins_deg[i]), 1)) for i in range(n) if float(margins_deg[i]) < 15.0]
    tight.sort(key=lambda kv: kv[1])
    return (round(float(margins_deg[worst_i]), 1), worst_i + 1, tight)


def hand_pads_cm(xyz_cm: Sequence[float], R_table: np.ndarray, opening_cm: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3D table-frame coordinates (cm) of the two parallel-jaw finger pads (+closing and -closing)."""
    c = np.asarray(xyz_cm, dtype=np.float64).reshape(3)
    closing = np.asarray(R_table, dtype=np.float64)[:3, 1]
    half = 0.5 * float(opening_cm)
    return (c + half * closing, c - half * closing)


def format_eef_hand_line(
    label: str,
    xyz_cm: Sequence[float],
    R_table: np.ndarray,
    opening_cm: float,
    opening_tag: str,
    held: str,
    *,
    joints_rad: Sequence[float] | None = None,
    limits_rad: np.ndarray | None = None,
) -> str:
    """Enriched proprioceptive hand line with exact pointing/closing vectors, 3D finger pads, and tight joint alerts."""
    prefix = f"{label} hand:" if label else "hand:"
    r, p, y = rpy_from_rot(R_table)
    pointing = R_table[:, 0]
    closing = R_table[:, 1]
    pad_a, pad_b = hand_pads_cm(xyz_cm, R_table, opening_cm)
    base = (
        f"{prefix} xyz={fmt_xyz(xyz_cm, 1)} rpy=({int(round(r))}, {int(round(p))}, {int(round(y))}) "
        f"pointing={fmt_vec(pointing, 2)} closing={fmt_vec(closing, 2)} "
        f"pads=[{fmt_xyz(pad_a, 1)}, {fmt_xyz(pad_b, 1)}] "
        f"opening={float(opening_cm):.1f} cm ({opening_tag}) held={held}"
    )
    if joints_rad is not None and limits_rad is not None:
        _, _, tight = joint_margins_deg(joints_rad, limits_rad)
        if tight:
            t_str = ", ".join(f"J{j}({m:.0f} deg)" for j, m in tight)
            base += f" | tight: {t_str}"
    return base


def rot_from_vectors(
    point_dir: Sequence[float] | None,
    close_dir: Sequence[float] | None,
    fallback_R: np.ndarray,
) -> tuple[np.ndarray | None, str | None]:
    """Construct exact right-handed tool rotation matrix `[pointing, closing, pointing x closing]`.

    Returns `(R_3x3, error_message_or_None)`.
    """
    R0 = np.asarray(fallback_R, dtype=np.float64).reshape(3, 3)
    if point_dir is not None:
        px = np.asarray(point_dir, dtype=np.float64).reshape(3)
        nx = float(np.linalg.norm(px))
        if not np.all(np.isfinite(px)) or nx < 1e-6:
            return None, "point_dir must be a non-zero 3-vector"
        x = px / nx
    else:
        x = R0[:, 0].copy()
        x /= max(1e-9, float(np.linalg.norm(x)))

    if close_dir is not None:
        cy = np.asarray(close_dir, dtype=np.float64).reshape(3)
        ny = float(np.linalg.norm(cy))
        if not np.all(np.isfinite(cy)) or ny < 1e-6:
            return None, "close_dir must be a non-zero 3-vector"
        y_raw = cy - float(np.dot(cy, x)) * x
        ny_raw = float(np.linalg.norm(y_raw))
        if ny_raw < 1e-3 * ny:
            return None, "close_dir is parallel to point_dir; give a perpendicular axis"
        y = y_raw / ny_raw
    else:
        # Pick perpendicular closing axis closest to current hand's closing line (or level fallback)
        for cand in (R0[:, 1], np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])):
            y_raw = cand - float(np.dot(cand, x)) * x
            if float(np.linalg.norm(y_raw)) > 1e-3:
                y = y_raw / float(np.linalg.norm(y_raw))
                break
        else:
            return None, "could not construct perpendicular closing axis"

    z = np.cross(x, y)
    z /= max(1e-9, float(np.linalg.norm(z)))
    y = np.cross(z, x)
    y /= max(1e-9, float(np.linalg.norm(y)))
    R = np.column_stack([x, y, z])
    return R, None


def flip_180_rot(R: np.ndarray) -> np.ndarray:
    """Physically equivalent 180-deg parallel-jaw rotation about the finger-pointing axis (+x_tool)."""
    return np.asarray(R, dtype=np.float64).reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])


@dataclass
class PoseEval:
    R: np.ndarray
    rpy_deg: tuple[float, float, float]
    flipped: bool
    line_reachable: bool
    end_reachable: bool
    why: str
    joints: np.ndarray | None
    line_min_margin_deg: float | None
    end_min_margin_deg: float
    end_worst_joint: int
    end_tight: list[tuple[int, float]]
    turn_deg: float
    planned_steps: int


def select_best_symmetric_pose(
    motion: Any,
    xyz_cm: Sequence[float],
    R_req: np.ndarray,
    arm: str,
    *,
    allow_flip: bool = True,
    path_mode: str = "auto",
) -> PoseEval:
    """Evaluate `R_req` and optionally its 180-deg parallel-jaw flip via dry-run path_check, selecting the best."""
    _, R_cur, _ = motion.hand(arm)
    limits = get_arm_limits_rad(motion.adapter, arm)
    cands: list[tuple[np.ndarray, bool]] = [(np.asarray(R_req, dtype=np.float64), False)]
    if allow_flip:
        cands.append((flip_180_rot(R_req), True))

    evals: list[PoseEval] = []
    for R_cand, flipped in cands:
        pose_b = motion.base_pose(xyz_cm, R_cand)
        chk = motion.adapter.path_check(pose_b, arm=arm, line_chain=True)
        joints = chk.get("joints")
        if joints is not None:
            j_arr = np.asarray(joints, dtype=np.float64)
            end_m, worst_j, tight = joint_margins_deg(j_arr, limits)
        else:
            j_arr = None
            end_m, worst_j, tight = (-1.0, 0, [])
        l_m = chk.get("line_min_margin_deg")
        l_m_f = round(float(l_m), 1) if l_m is not None else None
        evals.append(
            PoseEval(
                R=R_cand,
                rpy_deg=rpy_from_rot(R_cand),
                flipped=flipped,
                line_reachable=bool(chk.get("ok")),
                end_reachable=bool(chk.get("end_ok")),
                why=str(chk.get("why") or ""),
                joints=j_arr,
                line_min_margin_deg=l_m_f,
                end_min_margin_deg=end_m,
                end_worst_joint=worst_j,
                end_tight=tight,
                turn_deg=round(float(rot_angle_deg(R_cur, R_cand)), 1),
                planned_steps=int(chk.get("planned_steps") or 0),
            )
        )

    def _score(ev: PoseEval) -> tuple[float, ...]:
        if path_mode == "line":
            eff = float(ev.line_min_margin_deg if ev.line_min_margin_deg is not None else ev.end_min_margin_deg)
            return (
                1.0 if ev.line_reachable else 0.0,
                1.0 if ev.end_reachable else 0.0,
                1.0 if eff >= 15.0 else 0.0,
                -ev.turn_deg if eff >= 15.0 else eff,
                0.0 if not ev.flipped else -0.01,
            )
        if path_mode == "joint":
            eff = float(ev.end_min_margin_deg)
            return (
                1.0 if ev.end_reachable else 0.0,
                1.0 if eff >= 15.0 else 0.0,
                -ev.turn_deg if eff >= 15.0 else eff,
                0.0 if not ev.flipped else -0.01,
            )
        # auto: prefer line_reachable -> end_reachable -> safe joint margin (>=15 deg) -> minimum wrist rotation
        eff_margin = float(ev.line_min_margin_deg if (ev.line_reachable and ev.line_min_margin_deg is not None) else ev.end_min_margin_deg)
        safe = eff_margin >= 15.0
        return (
            1.0 if ev.line_reachable else 0.0,
            1.0 if ev.end_reachable else 0.0,
            1.0 if safe else 0.0,
            -ev.turn_deg if safe else eff_margin,
            0.0 if not ev.flipped else -0.01,
        )

    return max(evals, key=_score)


def build_observed_cloud_table_cm(
    frames: dict[str, CameraFrame],
    T_base_to_table: np.ndarray,
    *,
    stride: int = 4,
) -> np.ndarray:
    """Build observed non-robot 3D point cloud in table cm strictly from sensor-depth camera frames."""
    T = np.asarray(T_base_to_table, dtype=np.float64)
    chunks: list[np.ndarray] = []
    st = max(1, int(stride))
    for cam, fr in frames.items():
        if fr is None or fr.depth_native_m is None:
            continue
        if getattr(fr, "depth_source", "sensor") != "sensor":
            continue
        valid = valid_depth_mask(fr, exclude_robot=True, dilate_robot_px=3)
        sub = valid[::st, ::st]
        ys_s, xs_s = np.nonzero(sub)
        if len(xs_s) == 0:
            continue
        xs = xs_s * st
        ys = ys_s * st
        pts_b = back_project_pixels(fr, xs, ys)
        if len(pts_b) == 0:
            continue
        pts_t_cm = 100.0 * (pts_b @ T[:3, :3].T + T[:3, 3])
        # Keep finite points inside plausible workspace
        ok = np.all(np.isfinite(pts_t_cm), axis=1) & (pts_t_cm[:, 2] > -8.0) & (pts_t_cm[:, 2] < 90.0)
        if np.any(ok):
            chunks.append(pts_t_cm[ok])
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def _nearest_obj_tag(pt_table_cm: np.ndarray, objects: Sequence[Any] | None, max_cm: float = 12.0) -> str:
    """Match a 3D observed surface point to the nearest perceived object (from SAM3/table, zero sim GT)."""
    if not objects:
        return ""
    best_d = max_cm
    best_id: int | None = None
    for obj in objects:
        # Accept pre-converted `(obj_id, xyz_table_cm, radius_cm)` tuples from perceived objects (zero sim GT).
        if isinstance(obj, tuple) and len(obj) >= 3:
            oid, oxyz, orad = int(obj[0]), np.asarray(obj[1], dtype=np.float64), float(obj[2])
            d = float(np.linalg.norm(pt_table_cm - oxyz)) - orad
            if d < best_d:
                best_d = d
                best_id = oid
    if best_id is not None:
        return f" near #{best_id}"
    if float(pt_table_cm[2]) < 1.2:
        return " near table"
    return ""


@dataclass
class ClearanceReport:
    pad_a_cm: float | None = None
    pad_a_near: str = ""
    pad_b_cm: float | None = None
    pad_b_near: str = ""
    wrist_cm: float | None = None
    wrist_near: str = ""
    arm_cm: float | None = None
    arm_near: str = ""
    n_cloud_pts: int = 0
    summary: str = "unobserved (no valid depth cloud)"


def observed_depth_clearance(
    adapter: Any,
    T_base_to_table: np.ndarray,
    tcp_table_cm: Sequence[float],
    R_table: np.ndarray,
    opening_cm: float,
    *,
    arm: str | None = None,
    joints_rad: Sequence[float] | None = None,
    frames: dict[str, CameraFrame] | None = None,
    perceived_spheres: Sequence[tuple[int, np.ndarray, float]] | None = None,
) -> ClearanceReport:
    """Compute minimum distance from planned/actual gripper pads, palm/wrist, and arm links to observed RGB-D cloud."""
    if frames is not None:
        fr_map = frames
    else:
        lf = getattr(adapter, "last_frames", {})
        fr_map = lf() if callable(lf) else lf
    cloud = build_observed_cloud_table_cm(fr_map, T_base_to_table, stride=4)
    if len(cloud) < 20:
        return ClearanceReport(n_cloud_pts=len(cloud))

    tree = cKDTree(cloud)
    tcp = np.asarray(tcp_table_cm, dtype=np.float64).reshape(3)
    R = np.asarray(R_table, dtype=np.float64).reshape(3, 3)
    pointing = R[:, 0]
    closing = R[:, 1]
    half = 0.5 * float(opening_cm)

    # Sample pad A & pad B along each finger blade (-3.5 cm to +0.8 cm along pointing)
    offsets = np.linspace(-3.5, 0.8, 5)
    pts_a = np.array([tcp + half * closing + s * pointing for s in offsets], dtype=np.float64)
    pts_b = np.array([tcp - half * closing + s * pointing for s in offsets], dtype=np.float64)

    # Gripper palm/wrist collision points from robot self-model (strictly x_tool < -3.0 cm)
    wrist_pts_t = None
    try:
        hp_m = adapter.get_hand_points_tool_m(arm=arm, stride=6)
        if hp_m is not None and len(hp_m) > 0:
            back = hp_m[hp_m[:, 0] < -0.032]
            if len(back) >= 6:
                wrist_pts_t = (back * 100.0) @ R.T + tcp
    except Exception:
        wrist_pts_t = None
    if wrist_pts_t is None or len(wrist_pts_t) == 0:
        wrist_pts_t = (_FALLBACK_WRIST_TOOL_M * 100.0) @ R.T + tcp

    def _query_min(pts: np.ndarray) -> tuple[float, str]:
        dists, idxs = tree.query(pts, k=1)
        k = int(np.argmin(dists))
        d_cm = round(float(dists[k]), 1)
        near = _nearest_obj_tag(cloud[int(idxs[k])], perceived_spheres) if d_cm < 4.5 else ""
        return d_cm, near

    da, na = _query_min(pts_a)
    db, nb = _query_min(pts_b)
    dw, nw = _query_min(wrist_pts_t)

    # Optional arm link FK check when in-process & joints available
    d_arm, n_arm = None, ""
    sim = getattr(adapter, "_sim", None)
    if sim is not None and joints_rad is not None and hasattr(adapter, "_link_positions_at_joints"):
        try:
            links_b = np.asarray(adapter._link_positions_at_joints(np.asarray(joints_rad, dtype=np.float64)), dtype=np.float64)
            # Exclude base link0/link1 which sit near mount; check links 2..6 (upper arm, elbow, forearm)
            if len(links_b) >= 6:
                T = np.asarray(T_base_to_table, dtype=np.float64)
                links_t = 100.0 * (links_b[2:6] @ T[:3, :3].T + T[:3, 3])
                # Subtract ~4 cm link radius roughly or report centerline-to-surface clearly
                d_raw, n_arm = _query_min(links_t)
                d_arm = round(max(0.0, d_raw - 4.0), 1)
        except Exception:
            d_arm = None

    parts = [
        f"padA {da:.1f} cm{na}",
        f"padB {db:.1f} cm{nb}",
        f"wrist/palm {dw:.1f} cm{nw}",
    ]
    if d_arm is not None:
        parts.append(f"arm_links {d_arm:.1f} cm{n_arm}")
    return ClearanceReport(
        pad_a_cm=da, pad_a_near=na,
        pad_b_cm=db, pad_b_near=nb,
        wrist_cm=dw, wrist_near=nw,
        arm_cm=d_arm, arm_near=n_arm,
        n_cloud_pts=len(cloud),
        summary=", ".join(parts),
    )
