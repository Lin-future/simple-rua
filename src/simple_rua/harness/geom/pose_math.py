"""Pure 3D SE(3)/SO(3), pinhole back-projection, and point-cloud geometry primitives.

Strictly observable camera intrinsics/extrinsics, RGB-D arrays, and robot kinematics only.
Zero simulator ground truth, zero task/asset names, zero monkey-patches.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from simple_rua.harness.types import CameraFrame

DEPTH_NEAR_M = 0.02
DEPTH_FAR_M = 6.0
_VERTICAL_SIN = math.sin(math.radians(1.0))


def wrap180(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def fold_yaw(yaw_deg: float, near_deg: float = 0.0) -> float:
    """Parallel-jaw grippers are 180-deg symmetric; pick yaw or yaw+180 closer to `near_deg`."""
    a = wrap180(yaw_deg)
    b = wrap180(yaw_deg + 180.0)
    return a if abs(wrap180(a - near_deg)) <= abs(wrap180(b - near_deg)) else b


def yaw_closing_along(direction_xy: Any) -> float:
    """Gripper yaw (deg) at pitch=90 deg whose fingers close along level vector `direction_xy`.

    At pitch=90, roll=0, tool rotation Rz(yaw) @ Ry(90) has finger-closing axis (-sin(yaw), cos(yaw), 0).
    """
    dx, dy = float(direction_xy[0]), float(direction_xy[1])
    return math.degrees(math.atan2(-dx, dy))


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotation_of(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Tool 3x3 rotation matrix: columns = (approach, finger_closing_line, approach x finger_line).

    Convention: `Rz(yaw) @ Ry(pitch) @ Rx(roll)` with pitch=90 pointing straight down (-z),
    pitch=0 level forward (+x at yaw=0, +y at yaw=90).
    """
    return (
        _rot_z(math.radians(float(yaw_deg)))
        @ _rot_y(math.radians(float(pitch_deg)))
        @ _rot_x(math.radians(float(roll_deg)))
    )


def pyr_from_rot(rot_3x3: Any) -> tuple[float, float, float]:
    """Extract `(pitch_deg, yaw_deg, roll_deg)` from a tool 3x3 rotation matrix."""
    R = np.asarray(rot_3x3, dtype=np.float64)[:3, :3]
    approach = R[:, 0]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(approach[2])))))
    if math.hypot(float(approach[0]), float(approach[1])) < _VERTICAL_SIN:
        fingers = R[:, 1]
        yaw = math.degrees(math.atan2(-float(fingers[0]), float(fingers[1])))
        return (round(pitch, 2), round(wrap180(yaw), 2), 0.0)
    yaw = math.degrees(math.atan2(float(approach[1]), float(approach[0])))
    frame = _rot_z(math.radians(yaw)) @ _rot_y(math.radians(pitch))
    rest = frame.T @ R
    roll = math.degrees(math.atan2(float(rest[2, 1]), float(rest[1, 1])))
    return (round(pitch, 2), round(wrap180(yaw), 2), round(wrap180(roll), 2))


def rpy_from_rot(rot_3x3: Any) -> tuple[float, float, float]:
    """Extract `(roll_deg, pitch_deg, yaw_deg)` matching `ArmProprio.tcp_rpy_deg`."""
    p, y, r = pyr_from_rot(rot_3x3)
    return (r, p, y)


def pose_4x4(
    xyz_m: Any,
    *,
    pitch_deg: float = 90.0,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation_of(pitch_deg, yaw_deg, roll_deg)
    T[:3, 3] = np.asarray(xyz_m, dtype=np.float64)[:3]
    return T


def approach_dir(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    return rotation_of(pitch_deg, yaw_deg, roll_deg)[:, 0].copy()


def so3_log(rot_3x3: Any) -> np.ndarray:
    R = np.asarray(rot_3x3, dtype=np.float64)[:3, :3]
    cos_a = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    ang = math.acos(cos_a)
    if ang < 1e-9:
        return np.zeros(3, dtype=np.float64)
    if ang > math.pi - 1e-5:
        m = 0.5 * (R + np.eye(3))
        axis = np.sqrt(np.clip(np.diag(m), 0.0, None))
        k = int(np.argmax(axis))
        axis = m[:, k] / max(float(axis[k]), 1e-12)
        return (axis / max(float(np.linalg.norm(axis)), 1e-12)) * ang
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64) / (2.0 * math.sin(ang))
    return w * ang


def so3_exp(omega: Any) -> np.ndarray:
    v = np.asarray(omega, dtype=np.float64)[:3]
    ang = float(np.linalg.norm(v))
    if ang < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = v / ang
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(ang) * kx + (1.0 - math.cos(ang)) * (kx @ kx)


def turn_angle_deg(R0: Any, R1: Any) -> float:
    A = np.asarray(R0, dtype=np.float64)[:3, :3]
    B = np.asarray(R1, dtype=np.float64)[:3, :3]
    cos_a = max(-1.0, min(1.0, 0.5 * (float(np.trace(A.T @ B)) - 1.0)))
    return math.degrees(math.acos(cos_a))


def dilate_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if radius_px <= 0:
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(radius_px) + 1, 2 * int(radius_px) + 1))
    return cv2.dilate(m.astype(np.uint8), k).astype(bool)


def erode_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if radius_px <= 0:
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(radius_px) + 1, 2 * int(radius_px) + 1))
    return cv2.erode(m.astype(np.uint8), k).astype(bool)


def valid_depth_mask(frame: CameraFrame, *, exclude_robot: bool = True, dilate_robot_px: int = 3) -> np.ndarray:
    d = np.asarray(frame.depth_native_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > DEPTH_NEAR_M) & (d < DEPTH_FAR_M)
    if exclude_robot and frame.robot_mask_native is not None:
        rm = np.asarray(frame.robot_mask_native, dtype=bool)
        if rm.shape == d.shape:
            valid &= ~dilate_mask(rm, dilate_robot_px)
    return valid


def _is_opencv_cam_frame(T_c2w: np.ndarray, cam_name: str) -> bool:
    """Detect whether `cam_to_world_4x4` uses OpenCV (+z forward, +y down) vs OpenGL/MuJoCo (-z forward, +y up).

    For overview cameras situated outside the origin (`||t|| > 0.30 m`), the table center `[0.45, 0, 0.08]` lies
    in front of the camera. In OpenGL/MuJoCo `-R[:, 2]` points toward the scene; in OpenCV `+R[:, 2]` does.
    Default is OpenGL/MuJoCo (`False`), matching MuJoCo `cam_xmat` and `hexashell.vision.rgbd`.
    """
    t = T_c2w[:3, 3]
    R = T_c2w[:3, :3]
    if float(np.linalg.norm(t)) > 0.35 and "wrist" not in cam_name.lower():
        to_ws = np.array([0.45, 0.0, 0.08], dtype=np.float64) - t
        dot_z = float(to_ws @ R[:, 2])
        if dot_z > 0.10:
            return True
        if dot_z < -0.10:
            return False
    return False


def back_project_pixels(
    frame: CameraFrame,
    xs: np.ndarray,
    ys: np.ndarray,
    depths_m: np.ndarray | None = None,
) -> np.ndarray:
    """Back-project pixel coordinates `(xs, ys)` in native image space to 3D robot-frame meters `(N, 3)`."""
    xs_f = np.asarray(xs, dtype=np.float64).reshape(-1)
    ys_f = np.asarray(ys, dtype=np.float64).reshape(-1)
    if not len(xs_f):
        return np.zeros((0, 3), dtype=np.float64)
    if depths_m is None:
        d_img = np.asarray(frame.depth_native_m, dtype=np.float64)
        depths_f = d_img[ys_f.astype(int), xs_f.astype(int)]
    else:
        depths_f = np.asarray(depths_m, dtype=np.float64).reshape(-1)

    T = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
    fx, fy, cx, cy = float(frame.fx), float(frame.fy), float(frame.cx), float(frame.cy)
    if _is_opencv_cam_frame(T, frame.cam):
        local = np.stack([(xs_f - cx) / fx * depths_f, (ys_f - cy) / fy * depths_f, depths_f], axis=1)
    else:
        local = np.stack([(xs_f - cx) / fx * depths_f, -(ys_f - cy) / fy * depths_f, -depths_f], axis=1)
    return local @ T[:3, :3].T + T[:3, 3]


def project_points(frame: CameraFrame, pts_m: Any) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D robot-frame points `(N, 3)` to `(uv_px (N, 2), optical_depth_m (N,))`."""
    P = np.asarray(pts_m, dtype=np.float64).reshape(-1, 3)
    if not len(P):
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    T = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    local = (P - t) @ R
    fx, fy, cx, cy = float(frame.fx), float(frame.fy), float(frame.cx), float(frame.cy)
    if _is_opencv_cam_frame(T, frame.cam):
        dep = local[:, 2]
        safe_d = np.where(np.abs(dep) > 1e-9, dep, 1e-9)
        u = cx + fx * (local[:, 0] / safe_d)
        v = cy + fy * (local[:, 1] / safe_d)
    else:
        dep = -local[:, 2]
        safe_d = np.where(np.abs(dep) > 1e-9, dep, 1e-9)
        u = cx + fx * (local[:, 0] / safe_d)
        v = cy - fy * (local[:, 1] / safe_d)
    return np.stack([u, v], axis=1), dep


def frame_masked_points(
    frame: CameraFrame,
    mask: np.ndarray | None = None,
    *,
    stride: int = 1,
    exclude_robot: bool = True,
    dilate_robot_px: int = 1,
    reject_depth_outliers: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pts_m (N, 3), rc_yx (N, 2))` of valid pixels inside `mask`."""
    valid = valid_depth_mask(frame, exclude_robot=exclude_robot, dilate_robot_px=dilate_robot_px)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    st = max(1, int(stride))
    ys_s, xs_s = np.nonzero(valid[::st, ::st])
    if not len(xs_s):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.int64)
    ys = ys_s * st
    xs = xs_s * st
    d = np.asarray(frame.depth_native_m, dtype=np.float64)[ys, xs]
    if reject_depth_outliers and len(d) >= 12:
        med = float(np.median(d))
        mad = 1.4826 * float(np.median(np.abs(d - med)))
        keep = np.abs(d - med) <= max(0.08, 5.0 * mad)
        ys, xs, d = ys[keep], xs[keep], d[keep]
    pts = back_project_pixels(frame, xs, ys, d)
    fin = np.isfinite(pts).all(axis=1)
    return pts[fin], np.stack([ys[fin], xs[fin]], axis=1)


def drop_arm_link_points(
    pts_m: np.ndarray,
    arm_links_m: Any,
    *,
    radius_m: float = 0.075,
    shoulder_m: Sequence[float] = (0.0, 0.0, 0.333),
) -> np.ndarray:
    """Filter scene 3D points lying within `radius_m` of robot link segments (forward-kinematics self-mask)."""
    P = np.asarray(pts_m, dtype=np.float64)
    if not len(P) or arm_links_m is None:
        return P
    L = np.asarray(arm_links_m, dtype=np.float64)
    if L.ndim != 2 or len(L) < 2:
        return P
    chain = np.vstack([np.asarray(shoulder_m, dtype=np.float64)[:3], L[:, :3]])
    keep = np.ones(len(P), dtype=bool)
    r = float(radius_m)
    for a, b in zip(chain[:-1], chain[1:]):
        ab = b - a
        denom = max(float(ab @ ab), 1e-9)
        t = np.clip(((P - a) @ ab) / denom, 0.0, 1.0)
        keep &= np.linalg.norm(P - (a + t[:, None] * ab), axis=1) > r
    return P[keep]


def collect_scene_points(
    frames: Mapping[str, CameraFrame],
    *,
    camera_order: Sequence[str] | None = None,
    center_xy_m: Any | None = None,
    radius_m: float | None = None,
    z_min_m: float | None = None,
    z_max_m: float | None = None,
    exclude_xy_m: Any | None = None,
    exclude_radius_m: float = 0.0,
    arm_links_m: Any | None = None,
    arm_self_radius_m: float = 0.070,
    exclude_masks: Mapping[str, np.ndarray | None] | None = None,
    stride: int = 2,
) -> tuple[np.ndarray, dict[str, int]]:
    """Collect valid non-robot 3D scene points across cameras."""
    cams = list(camera_order) if camera_order is not None else list(frames.keys())
    ctr = None if center_xy_m is None else np.asarray(center_xy_m, dtype=np.float64)[:2]
    ex_xy = None if exclude_xy_m is None else np.asarray(exclude_xy_m, dtype=np.float64)[:2]
    pts_list: list[np.ndarray] = []
    cam_counts: dict[str, int] = {}

    for cam in cams:
        fr = frames.get(cam)
        if fr is None:
            continue
        valid = valid_depth_mask(fr, exclude_robot=True, dilate_robot_px=3)
        if exclude_masks and cam in exclude_masks and exclude_masks[cam] is not None:
            em = np.asarray(exclude_masks[cam], dtype=bool)
            if em.shape == valid.shape:
                valid &= ~dilate_mask(em, 3)
        P, _ = frame_masked_points(fr, valid, stride=stride, exclude_robot=False)
        if not len(P):
            continue
        if ctr is not None and radius_m is not None:
            P = P[np.linalg.norm(P[:, :2] - ctr, axis=1) <= float(radius_m)]
        if z_min_m is not None and len(P):
            P = P[P[:, 2] >= float(z_min_m)]
        if z_max_m is not None and len(P):
            P = P[P[:, 2] <= float(z_max_m)]
        if ex_xy is not None and exclude_radius_m > 0.0 and len(P):
            P = P[np.linalg.norm(P[:, :2] - ex_xy, axis=1) > float(exclude_radius_m)]
        if len(P):
            cam_counts[cam] = int(len(P))
            pts_list.append(P)

    if not pts_list:
        return np.zeros((0, 3), dtype=np.float64), cam_counts
    out = np.concatenate(pts_list, axis=0)
    if arm_links_m is not None and len(out):
        out = drop_arm_link_points(out, arm_links_m, radius_m=arm_self_radius_m)
    return out, cam_counts


def new_points_vs_pre(pts_post_m: Any, pts_pre_m: Any | None, tol_m: float = 0.015) -> np.ndarray:
    """KD-Tree point-cloud subtraction `P_post - P_pre`: points in `P_post` > `tol_m` from all points in `P_pre`."""
    P_post = np.asarray(pts_post_m, dtype=np.float64)
    if not len(P_post):
        return np.zeros((0, 3), dtype=np.float64)
    if pts_pre_m is None:
        return P_post
    P_pre = np.asarray(pts_pre_m, dtype=np.float64)
    if not len(P_pre):
        return P_post
    dists, _ = cKDTree(P_pre).query(P_post, distance_upper_bound=float(tol_m))
    return P_post[~np.isfinite(dists)]


def pca_xy(xy_m: Any) -> dict[str, Any]:
    xy = np.asarray(xy_m, dtype=np.float64)[:, :2]
    c = np.median(xy, axis=0)
    cov = np.cov((xy - c).T) if len(xy) > 2 else np.eye(2, dtype=np.float64) * 1e-6
    _, v = np.linalg.eigh(cov)
    major, minor = v[:, 1], v[:, 0]
    a = (xy - c) @ major
    b = (xy - c) @ minor
    lo_a, hi_a = np.percentile(a, [3, 97])
    lo_b, hi_b = np.percentile(b, [3, 97])
    mid = c + major * (0.5 * (lo_a + hi_a)) + minor * (0.5 * (lo_b + hi_b))
    yaw_deg = math.degrees(math.atan2(float(major[1]), float(major[0])))
    return {
        "center": mid,
        "major": major,
        "minor": minor,
        "len_major": float(hi_a - lo_a),
        "len_minor": float(hi_b - lo_b),
        "yaw_deg": wrap180(yaw_deg),
    }


def fit_circle(xy_m: Any) -> tuple[np.ndarray, float] | None:
    xy = np.asarray(xy_m, dtype=np.float64)[:, :2]
    if len(xy) < 3:
        return None
    A = np.c_[2.0 * xy, np.ones(len(xy), dtype=np.float64)]
    sol, *_ = np.linalg.lstsq(A, (xy ** 2).sum(axis=1), rcond=None)
    c = sol[:2]
    r2 = float(sol[2] + c @ c)
    if r2 <= 0.0:
        return None
    return c, math.sqrt(r2)


def ransac_circle(
    xy_m: Any,
    *,
    rmin_m: float,
    rmax_m: float,
    tol_m: float = 0.004,
    iters: int = 300,
    seed: int = 0,
) -> dict[str, Any] | None:
    xy = np.asarray(xy_m, dtype=np.float64)[:, :2]
    n = len(xy)
    if n < 12:
        return None
    rng = np.random.default_rng(seed)
    best: tuple[int, tuple[np.ndarray, float]] | None = None
    for _ in range(iters):
        f = fit_circle(xy[rng.choice(n, 3, replace=False)])
        if f is None or not (rmin_m <= f[1] <= rmax_m):
            continue
        d = np.abs(np.hypot(*(xy - f[0]).T) - f[1])
        k = int(np.sum(d < tol_m))
        if best is None or k > best[0]:
            best = (k, f)
    if best is None:
        return None
    c, r = best[1]
    inl = np.abs(np.hypot(*(xy - c).T) - r) < tol_m
    if int(inl.sum()) >= 3:
        f2 = fit_circle(xy[inl])
        if f2 is not None and (rmin_m <= f2[1] <= rmax_m):
            c, r = f2
            inl = np.abs(np.hypot(*(xy - c).T) - r) < tol_m
    if not np.any(inl):
        return None
    ang = np.degrees(np.arctan2(xy[inl, 1] - c[1], xy[inl, 0] - c[0]))
    bins = np.unique(np.floor((ang + 180.0) / 15.0).astype(int))
    return {
        "center": c,
        "radius": float(r),
        "share": float(inl.mean()),
        "coverage_deg": 15.0 * len(bins),
        "n": int(n),
    }


def support_level(z_m: Any, obj_low_m: float, *, bin_m: float = 0.004, min_pts: int = 25) -> float | None:
    z = np.asarray(z_m, dtype=np.float64)
    z = z[np.isfinite(z) & (z < float(obj_low_m) + 0.015) & (z > float(obj_low_m) - 0.30)]
    if len(z) < min_pts:
        return None
    edges = np.arange(float(z.min()) - bin_m, float(z.max()) + 2.0 * bin_m, bin_m)
    if len(edges) < 2:
        return float(np.median(z))
    hist, edges = np.histogram(z, bins=edges)
    sm = hist + np.r_[hist[1:], 0] + np.r_[0, hist[:-1]]
    need = max(min_pts, 0.15 * float(sm.max()))
    good = np.nonzero(sm >= need)[0]
    if not len(good):
        return None
    k = int(good[-1])
    lo, hi = edges[max(0, k - 1)], edges[min(len(edges) - 1, k + 2)]
    band = z[(z >= lo) & (z <= hi)]
    return float(np.median(band)) if len(band) else None
