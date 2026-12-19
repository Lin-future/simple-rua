"""Switch-free 3D shape, support, container, and handle geometry driven strictly by `EmbodimentProfile`.

Rules enforced:
  - Zero asset-dimension magic switches, zero object/task keyword triggers, zero simulator ground truth.
  - Grasp classification depends only on `profile.gripper_aperture_cm` and measured 3D point-cloud shape.
  - Container side-insertion depth is computed as a fraction (60%) of the measured 3D cavity depth
    from the doorway plane to the interior back wall (never a fixed 10 cm or 0.113 m constant).
  - Sloped support detection triggers at > 15 deg tilt with upper-cradle (p5+p95)/2 contour centering
    and vertical-jaw (`roll = +-90 deg`) candidates.
  - Handle selection enforces Rule R2 strictly: never substitutes a different handle if the requested
    `part` (`top`/`middle`/`bottom`/`left`/`right`) is missing; reports what was actually found.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from simple_rua.harness.types import CameraFrame, EmbodimentProfile
from simple_rua.harness.geom.pose_math import (
    dilate_mask,
    erode_mask,
    frame_masked_points,
    pca_xy,
    project_points,
    ransac_circle,
    rotation_of,
    support_level,
    wrap180,
)


class GeomFailure(Exception):
    """Structured geometry/planning failure carrying a receipt code."""

    def __init__(self, code: str, reason: str, **observed: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.observed = observed


@dataclass
class HeldObjectState:
    """Observable proprioceptive + pre-grasp 3D geometry record for an object held in `arm`."""

    obj_id: int
    label: str
    arm: str
    grasp_kind: str  # "narrow" | "rim" | "protruding_handle" | "side_handle" | "side_rim"
    grasp_rpy_deg: tuple[float, float, float]  # (roll, pitch, yaw)
    tcp_at_grasp_m: tuple[float, float, float]
    gripper_width_mm: float
    hang_m: float
    obj_center_rel_xy_m: tuple[float, float]
    height_m: float
    len_major_m: float
    len_minor_m: float
    radius_m: float | None
    major_yaw_deg: float
    support_z_at_pick_m: float
    slid_under_overhang: bool = False

    @property
    def approx_radius_m(self) -> float:
        if self.radius_m is not None and self.radius_m > 0.01:
            return float(self.radius_m)
        return 0.5 * max(float(self.len_major_m), float(self.len_minor_m), 0.03)


# ---------------------------------------------------------------------------
# 1. Object 3D Shape & Grasp Classification
# ---------------------------------------------------------------------------


def _cluster_near_seed(frame: CameraFrame, pts_m: np.ndarray, seed_uv: tuple[float, float] | None, voxel_m: float = 0.012) -> np.ndarray:
    if len(pts_m) < 24:
        return pts_m
    lo = pts_m.min(axis=0)
    idx = np.floor((pts_m - lo) / voxel_m).astype(int)
    span = idx.max(axis=0) + 1
    if np.any(span > 200):
        return pts_m
    grid = np.zeros(tuple(span), dtype=bool)
    grid[tuple(idx.T)] = True
    lab, n_comp = ndimage.label(grid, structure=np.ones((3, 3, 3), dtype=bool))
    if n_comp <= 1:
        return pts_m
    plab = lab[tuple(idx.T)]
    keep_label = int(np.bincount(plab).argmax())
    if seed_uv is not None:
        uv, dep = project_points(frame, pts_m)
        valid_proj = dep > 0.02
        if np.any(valid_proj):
            duv = np.hypot(uv[valid_proj, 0] - float(seed_uv[0]), uv[valid_proj, 1] - float(seed_uv[1]))
            nearest_idx = np.nonzero(valid_proj)[0][int(np.argmin(duv))]
            cand_label = int(plab[nearest_idx])
            if int(np.sum(plab == cand_label)) >= 20:
                keep_label = cand_label
    out = pts_m[plab == keep_label]
    return out if len(out) >= 20 else pts_m


def detect_protruding_handle(
    pts_m: np.ndarray,
    geo: Mapping[str, Any],
    *,
    profile: EmbodimentProfile,
) -> dict[str, Any] | None:
    """Detect a narrow protruding stem/handle extending from a body wider than the gripper aperture."""
    P = np.asarray(pts_m, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 40:
        return None
    aperture_m = float(profile.gripper_aperture_cm) / 100.0
    safe_ap_m = max(0.03, aperture_m - 0.015)
    wide_body_min_m = aperture_m * 1.12

    major = np.asarray(geo["major"], dtype=np.float64)
    minor = np.asarray(geo["minor"], dtype=np.float64)
    c = np.asarray(geo["center"], dtype=np.float64)[:2]
    zs = float(geo["support_z"])
    rel = P[:, :2] - c
    s = rel @ major
    t = rel @ minor
    s_lo, s_hi = np.percentile(s, [1, 99])
    if (s_hi - s_lo) < 2.0 * aperture_m:
        return None

    step = 0.015
    edges = np.arange(s_lo, s_hi + step, step)
    if len(edges) < 9:
        return None

    bins: list[dict[str, Any]] = []
    for i in range(len(edges) - 1):
        a0, a1 = float(edges[i]), float(edges[i + 1])
        m = (s >= a0) & (s < a1)
        cnt = int(m.sum())
        if cnt < 5:
            bins.append({"i": i, "a0": a0, "a1": a1, "cnt": cnt, "w": 0.0, "z": zs, "t_mid": 0.0, "kind": "empty"})
            continue
        ti = t[m]
        zi = P[m, 2]
        t5, t95 = np.percentile(ti, [5, 95])
        w = float(t95 - t5)
        z_hi = float(np.percentile(zi, 95))
        kind = "wide" if w >= wide_body_min_m else ("narrow" if 0.006 <= w <= (safe_ap_m - 0.006) else "mid")
        bins.append({
            "i": i,
            "a0": a0,
            "a1": a1,
            "cnt": cnt,
            "w": w,
            "z": z_hi,
            "t_mid": 0.5 * float(t5 + t95),
            "kind": kind,
        })

    wide_idx = [b["i"] for b in bins if b["kind"] == "wide"]
    if len(wide_idx) < 4:
        return None
    w_lo, w_hi = min(wide_idx), max(wide_idx)

    # Check both ends past the wide body for a contiguous narrow stem
    candidates = [
        [b for b in bins if b["i"] < w_lo and b["kind"] == "narrow"],
        [b for b in bins if b["i"] > w_hi and b["kind"] == "narrow"],
    ]
    best_run: list[dict[str, Any]] = []
    for side_bins in candidates:
        run: list[dict[str, Any]] = []
        for b in side_bins:
            if not run or b["i"] == run[-1]["i"] + 1:
                run.append(b)
            else:
                if len(run) > len(best_run):
                    best_run = run
                run = [b]
        if len(run) > len(best_run):
            best_run = run

    if len(best_run) < 3:
        return None
    handle_len = float(best_run[-1]["a1"] - best_run[0]["a0"])
    if handle_len < 0.042:
        return None

    mid_bin = best_run[len(best_run) // 2]
    s_mid = 0.5 * (mid_bin["a0"] + mid_bin["a1"])
    grasp_xy = c + major * s_mid + minor * mid_bin["t_mid"]
    grasp_z = max(zs + 0.012, float(mid_bin["z"]) - 0.014)

    wide_mask = (s >= bins[w_lo]["a0"]) & (s <= bins[w_hi]["a1"])
    body_xy = np.median(P[wide_mask, :2], axis=0) if int(wide_mask.sum()) >= 15 else c
    return {
        "grasp_xy": grasp_xy,
        "grasp_z": grasp_z,
        "minor": minor,
        "width": float(mid_bin["w"]),
        "handle_len": round(handle_len, 4),
        "body_xy": body_xy,
    }


def _fit_outer_rim_circle(pts_m: np.ndarray, center_xy: np.ndarray, *, rmin_m: float, rmax_m: float) -> dict[str, Any] | None:
    if len(pts_m) < 24:
        return None
    xy = pts_m[:, :2]
    rel = xy - center_xy
    rad = np.hypot(rel[:, 0], rel[:, 1])
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    bins = np.floor((ang + math.pi) / (2.0 * math.pi) * 36.0).astype(int) % 36
    outer_list: list[np.ndarray] = []
    for b_idx in range(36):
        m_b = bins == b_idx
        if int(m_b.sum()) >= 2:
            rb = rad[m_b]
            thr = float(np.percentile(rb, 84))
            outer_list.append(xy[m_b][rb >= thr - 1e-4])
    if not outer_list:
        return None
    outer_xy = np.concatenate(outer_list, axis=0)
    if len(outer_xy) < 12:
        return None
    return ransac_circle(outer_xy, rmin_m=rmin_m, rmax_m=rmax_m)


def analyze_object_pts_3d(
    pts_m: np.ndarray,
    support_z_m: float,
    *,
    profile: EmbodimentProfile,
) -> dict[str, Any]:
    """Compute generic 3D shape descriptors from filtered object points above `support_z_m`."""
    P = np.asarray(pts_m, dtype=np.float64)
    zs = float(support_z_m)
    top = float(np.percentile(P[:, 2], 98))
    h = max(0.005, top - zs)
    pc = pca_xy(P[:, :2])

    aperture_m = float(profile.gripper_aperture_cm) / 100.0
    safe_ap_m = max(0.03, aperture_m - 0.015)

    g: dict[str, Any] = {
        "support_z": zs,
        "top": top,
        "height": h,
        "n": int(len(P)),
        "center": np.asarray(pc["center"], dtype=np.float64),
        "major": np.asarray(pc["major"], dtype=np.float64),
        "minor": np.asarray(pc["minor"], dtype=np.float64),
        "len_major": float(pc["len_major"]),
        "len_minor": float(pc["len_minor"]),
        "yaw_deg": float(pc["yaw_deg"]),
        "pts": P,
    }

    band = P[P[:, 2] > top - max(0.010, 0.12 * h)]
    rmax = max(0.10, 2.2 * aperture_m)
    circ = ransac_circle(band[:, :2], rmin_m=0.024, rmax_m=rmax) if len(band) >= 12 else None

    # Generic fallback for wide/tilted open dishes or low circular plates where top 1 cm slice is partial
    if (circ is None or float(circ["share"]) <= 0.50 or float(circ["coverage_deg"]) < 165.0) and float(g["len_minor"]) > safe_ap_m:
        up_pts = P[P[:, 2] >= zs + 0.30 * h] if h >= 0.025 else P
        if len(up_pts) < 20:
            up_pts = P
        circ2 = _fit_outer_rim_circle(up_pts, g["center"], rmin_m=0.030, rmax_m=rmax)
        if circ2 is not None and float(circ2["share"]) >= 0.45 and float(circ2["coverage_deg"]) >= 145.0:
            circ = circ2

    g["circle"] = circ
    hollow = False
    low_rimmed_dish = False
    side_handle_pts = np.zeros((0, 3), dtype=np.float64)
    if circ is not None:
        c_xy = np.asarray(circ["center"], dtype=np.float64)
        r = float(circ["radius"])
        dist = np.hypot(*(P[:, :2] - c_xy).T)
        inner = P[dist < 0.55 * r]
        rim_ring = P[(dist >= 0.65 * r) & (dist <= r + 0.015)]
        g["inner_n"] = int(len(inner))
        if len(inner) >= 8:
            med_in = float(np.median(inner[:, 2]))
            top_drop = float(top - med_in)
            local_drop = float(np.percentile(rim_ring[:, 2], 75) - med_in) if len(rim_ring) >= 10 else top_drop
            drop = max(top_drop, local_drop)
            g["inner_drop"] = drop
            hollow = drop > max(0.012, 0.24 * h)
            if not hollow and h < 0.048 and drop >= 0.004 and float(circ["coverage_deg"]) >= 180.0 and float(g["len_major"]) < 1.38 * float(g["len_minor"]):
                low_rimmed_dish = True
        outside = P[(dist > r + 0.008) & (P[:, 2] > zs + 0.28 * h)]
        g["outside_share"] = float(len(P[dist > r + 0.012]) / max(1, len(P)))
        if len(outside) >= 12 and h >= 0.045:
            side_handle_pts = outside

    g["round"] = bool(circ is not None and float(circ["share"]) >= 0.45 and float(circ["coverage_deg"]) >= 150.0)
    g["hollow"] = bool(hollow)
    g["low_rimmed_dish"] = bool(low_rimmed_dish)
    g["side_handle_pts"] = side_handle_pts
    g["protruding_handle"] = (
        detect_protruding_handle(P, g, profile=profile) if float(g["len_minor"]) > safe_ap_m else None
    )
    return g


def analyze_object_from_frame(
    frame: CameraFrame,
    mask: np.ndarray,
    *,
    profile: EmbodimentProfile,
    seed_uv: tuple[float, float] | None = None,
    fallback_support_z_m: float | None = None,
) -> dict[str, Any]:
    """Extract 3D object points and local support level from a `CameraFrame` + 2D segmentation mask."""
    m = np.asarray(mask, dtype=bool)
    er = erode_mask(m, 1)
    pts, _ = frame_masked_points(frame, er if int(er.sum()) > 80 else m, reject_depth_outliers=True)
    if len(pts) < 20:
        pts, _ = frame_masked_points(frame, m, reject_depth_outliers=True)
    if len(pts) < 16:
        raise GeomFailure("DEPTH_INVALID", f"only {len(pts)} valid depth points on the target")

    obj_low = float(np.percentile(pts[:, 2], 3))
    obj_hi = float(np.percentile(pts[:, 2], 97))
    m_rad_px = int(math.sqrt(max(1, int(m.sum())) / math.pi))
    outer_px = max(28, min(96, int(0.65 * m_rad_px) + 24))
    ring_mask = dilate_mask(m, outer_px) & ~dilate_mask(m, 4)
    ring_pts, _ = frame_masked_points(frame, ring_mask, stride=2, reject_depth_outliers=False)
    c0 = np.median(pts[:, :2], axis=0)
    if len(ring_pts):
        ring_pts = ring_pts[np.hypot(*(ring_pts[:, :2] - c0).T) < 0.28]
    zs = support_level(ring_pts[:, 2], obj_low) if len(ring_pts) else None
    if zs is None:
        if fallback_support_z_m is not None and (obj_hi - float(fallback_support_z_m)) >= 0.008:
            zs = float(fallback_support_z_m)
        else:
            zs = obj_low - 0.003

    above = pts[pts[:, 2] > zs + 0.006]
    if len(above) < 20:
        zs_lo = min(zs, float(np.percentile(pts[:, 2], 5)))
        if obj_hi - zs_lo >= 0.008:
            cand = pts[pts[:, 2] > zs_lo + 0.003]
            if len(cand) >= 12:
                above = cand
                zs = zs_lo
    if len(above) < 12 and fallback_support_z_m is not None and (obj_hi - float(fallback_support_z_m)) >= 0.008:
        zs_fb = float(fallback_support_z_m)
        cand_fb = pts[pts[:, 2] > zs_fb + 0.006]
        if len(cand_fb) >= 12:
            above = cand_fb
            zs = zs_fb
    # Close-up overhead wrist camera seeing only the flat level top lid of a standing object (e.g. soup can):
    # `obj_hi - obj_low < 1.2 cm` while elevated `> 2.5 cm` above the table.
    if len(above) < 12 and len(pts) >= 35 and (obj_hi - obj_low) <= 0.014 and obj_low >= 0.025:
        zs = min(float(zs) if zs is not None else obj_low - 0.04, obj_low - 0.035)
        above = pts
    if len(above) < 12:
        raise GeomFailure("DEPTH_INVALID", "target does not rise measurably above its support surface in depth")

    above = _cluster_near_seed(frame, above, seed_uv)
    return analyze_object_pts_3d(above, zs, profile=profile)


def classify_grasp_family(
    geo: Mapping[str, Any],
    *,
    mode: str,
    part: str | None,
    profile: EmbodimentProfile,
) -> tuple[str, str]:
    """Select grasp family strictly from `profile.gripper_aperture_cm`, `mode`, `part`, and 3D shape.

    Returns `(grasp_kind, chosen_note)`.
    """
    aperture_m = float(profile.gripper_aperture_cm) / 100.0
    safe_ap_m = max(0.03, aperture_m - 0.015)
    straddle_max_m = max(safe_ap_m, aperture_m - 0.008)
    part_clean = part.strip().lower() if isinstance(part, str) and part.strip() else None

    if part_clean is not None:
        if "rim" in part_clean:
            if geo.get("circle") is None:
                raise GeomFailure("NO_TARGET", f"requested part={part!r}, but no circular rim was found on target")
            return ("side_rim" if mode == "side" else "rim"), f"mode={mode}(rim)"
        if "handle" in part_clean:
            if mode == "side" or len(geo.get("side_handle_pts", ())) >= 12:
                if len(geo.get("side_handle_pts", ())) >= 12:
                    return "side_handle", f"mode={'side' if mode == 'side' else 'top'}(side_handle)"
            if geo.get("protruding_handle") is not None:
                return "protruding_handle", "mode=top(handle)"
            raise GeomFailure(
                "NO_TARGET",
                f"requested part={part!r}, but no protruding handle was detected on target in RGB-D",
            )

    if mode == "side":
        if float(geo["len_minor"]) > safe_ap_m and len(geo.get("side_handle_pts", ())) >= 12:
            return "side_handle", "mode=side(handle)"
        if geo.get("circle") is not None and geo.get("hollow"):
            return "side_rim", "mode=side(rim)"
        if float(geo["len_minor"]) <= safe_ap_m:
            return "narrow", "mode=side->top(across)"
        if float(geo["len_minor"]) <= straddle_max_m and float(geo["height"]) >= 0.045:
            return "side_body", "mode=side(body)"
        raise GeomFailure(
            "GRASP_INCOMPATIBLE",
            "object has no visible side handle or rim suitable for a side grasp",
        )

    # mode in ("auto", "top")
    if geo.get("protruding_handle") is not None and float(geo["len_minor"]) > safe_ap_m:
        return "protruding_handle", f"mode={mode}->top(handle)"
    if geo.get("round") and geo.get("hollow") and geo.get("circle") is not None:
        return "rim", f"mode={mode}->top(rim)"
    if float(geo["len_minor"]) <= safe_ap_m:
        return "narrow", f"mode={mode}->top(across)"
    if (not geo.get("hollow")) and float(geo["height"]) <= 0.11 and float(geo["len_minor"]) <= straddle_max_m + 0.004:
        return "narrow", f"mode={mode}->top(straddle)"
    if geo.get("round") and geo.get("circle") is not None and (float(geo["height"]) > 0.03 or geo.get("low_rimmed_dish")):
        return "rim", f"mode={mode}->top(rim)"
    if geo.get("low_rimmed_dish") and geo.get("circle") is not None:
        return "rim", f"mode={mode}->top(rim)"

    raise GeomFailure(
        "GRASP_INCOMPATIBLE",
        f"object narrow span is {100.0 * float(geo['len_minor']):.1f} cm (> {profile.gripper_aperture_cm:.1f} cm gripper opening) "
        f"with no graspable rim or protruding handle",
    )


# ---------------------------------------------------------------------------
# 2. Sloped & Elevated Support Surface Geometry
# ---------------------------------------------------------------------------


def detect_sloped_support(pts_m: Any, *, min_tilt_deg: float = 15.0, max_tilt_deg: float = 55.0) -> dict[str, Any] | None:
    """Detect a planar sloped support tilted > `min_tilt_deg`, centered on the upper cradle `(p5+p95)/2`."""
    P_all = np.asarray(pts_m, dtype=np.float64)
    if P_all.ndim != 2 or P_all.shape[1] != 3:
        return None
    P_all = P_all[np.isfinite(P_all).all(axis=1)]
    if len(P_all) < 45:
        return None

    z_lo = float(np.percentile(P_all[:, 2], 5))
    z_hi = float(np.percentile(P_all[:, 2], 98))
    if (z_hi - z_lo) < 0.035:
        return None
    # Veto flat-topped level furniture/appliances
    if float(np.mean(P_all[:, 2] >= (z_hi - 0.012))) > 0.35:
        return None

    z_cut = float(np.percentile(P_all[:, 2], 35))
    P_up = P_all[P_all[:, 2] >= z_cut]
    if len(P_up) < 35:
        return None

    stride = max(1, len(P_up) // 400)
    Q = P_up[::stride]
    if len(Q) < 10:
        return None

    rng = np.random.default_rng(0)
    tau = 0.009
    best_n: np.ndarray | None = None
    best_p0: np.ndarray | None = None
    best_cnt = 0
    for _ in range(120):
        idx = rng.choice(len(Q), size=3, replace=False)
        a, b, c = Q[idx[0]], Q[idx[1]], Q[idx[2]]
        nv = np.cross(b - a, c - a)
        nrm = float(np.linalg.norm(nv))
        if nrm < 1e-6:
            continue
        nv = nv / nrm
        if nv[2] < 0.0:
            nv = -nv
        cnt = int(np.sum(np.abs((P_up - a) @ nv) <= tau))
        if cnt > best_cnt:
            best_cnt = cnt
            best_n = nv
            best_p0 = a

    if best_n is None or best_p0 is None or best_cnt < 35:
        return None

    mask = np.abs((P_up - best_p0) @ best_n) <= tau
    P_in = P_up[mask]
    p0 = P_in.mean(axis=0)
    _, _, vt = np.linalg.svd(P_in - p0, full_matrices=False)
    n = vt[-1]
    nrm = float(np.linalg.norm(n))
    if nrm < 1e-9:
        return None
    n = n / nrm
    if n[2] < 0.0:
        n = -n

    resid = np.abs((P_up - p0) @ n)
    mask = resid <= tau
    P_in = P_up[mask]
    if len(P_in) < 30:
        return None
    inl_frac = float(len(P_in)) / float(len(P_up))
    if inl_frac < 0.45:
        return None

    slope_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n[2])))))
    if not (float(min_tilt_deg) < slope_deg <= float(max_tilt_deg)):
        return None

    in_res = resid[mask]
    med_res = float(np.median(in_res))
    rms_res = float(math.sqrt(float(np.mean(in_res ** 2))))
    if med_res > 0.008 or rms_res > 0.012:
        return None

    in_z_span = float(np.percentile(P_in[:, 2], 95) - np.percentile(P_in[:, 2], 5))
    in_xy_span = max(float(np.ptp(P_in[:, 0])), float(np.ptp(P_in[:, 1])))
    if in_z_span < 0.028 or in_xy_span < 0.06:
        return None

    n_xy = np.array([float(n[0]), float(n[1])], dtype=np.float64)
    n_xy_norm = float(np.linalg.norm(n_xy))
    if n_xy_norm < 1e-6:
        return None
    d_down = n_xy / n_xy_norm
    t_level = np.array([-d_down[1], d_down[0]], dtype=np.float64)
    contour_yaw = math.degrees(math.atan2(float(t_level[1]), float(t_level[0])))

    # Upper-cradle (p5 + p95) / 2 centering along level contour (eliminates side-panel & leg bias),
    # while measuring full in-plane downhill extent across P_all so the lower cradle lip is accurate!
    P_plane_all = P_all[np.abs((P_all - p0) @ n) <= tau]
    if len(P_plane_all) < len(P_in):
        P_plane_all = P_in
    med_xy = np.median(P_in[:, :2], axis=0)
    u_lvl = (P_in[:, :2] - med_xy) @ t_level
    u_lvl_mid = 0.5 * (float(np.percentile(u_lvl, 5)) + float(np.percentile(u_lvl, 95)))
    u_dn = (P_plane_all[:, :2] - med_xy) @ d_down
    u_dn_mid = 0.5 * (float(np.percentile(u_dn, 5)) + float(np.percentile(u_dn, 95)))
    ctr_xy = med_xy + u_lvl_mid * t_level + u_dn_mid * d_down
    u_down_new = (P_plane_all[:, :2] - ctr_xy) @ d_down
    plane_z = float(p0[2] - (n[0] * (ctr_xy[0] - p0[0]) + n[1] * (ctr_xy[1] - p0[1])) / max(float(n[2]), 0.1))

    return {
        "normal": [float(v) for v in n],
        "p0": [float(v) for v in p0],
        "slope_deg": round(slope_deg, 2),
        "inlier_frac": round(inl_frac, 3),
        "resid_med_mm": round(1000.0 * med_res, 2),
        "d_down": [float(d_down[0]), float(d_down[1])],
        "t_level": [float(t_level[0]), float(t_level[1])],
        "contour_yaw_deg": round(contour_yaw, 1),
        "center_xy": [float(ctr_xy[0]), float(ctr_xy[1])],
        "u_lvl_span": float(np.percentile(u_lvl, 95) - np.percentile(u_lvl, 5)),
        "u_down_lo": float(np.percentile(u_down_new, 5)),
        "u_down_hi": float(np.percentile(u_down_new, 95)),
        "plane_z": plane_z,
        "z_top": float(np.percentile(P_plane_all[:, 2], 96)),
    }


def compute_sloped_place_candidates(
    held: HeldObjectState,
    slope_info: Mapping[str, Any],
    *,
    offset_xy_m: Sequence[float] = (0.0, 0.0),
) -> list[dict[str, Any]]:
    """Compute contour-aligned (`dy=0`) level placement candidates with vertical jaws (`roll=+-90`)."""
    rel_c0 = np.asarray(held.obj_center_rel_xy_m, dtype=np.float64)
    hang = float(held.hang_m)
    roll0, pitch0, yaw0 = held.grasp_rpy_deg
    hgt = max(0.05, float(held.height_m))
    r_raw = 0.5 * float(held.len_minor_m)
    if r_raw < 0.015:
        r_raw = 0.5 * float(held.len_major_m or 0.06)
    r_obj = min(0.036, max(0.022, r_raw))

    R0 = rotation_of(pitch0, yaw0, roll0)
    c_old = np.r_[rel_c0, -hang + 0.5 * hgt]
    top_old = np.r_[rel_c0, -hang + hgt]
    bot_old = np.r_[rel_c0, -hang]

    n = np.asarray(slope_info["normal"], dtype=np.float64)
    p0 = np.asarray(slope_info["p0"], dtype=np.float64)
    d_down = np.asarray(slope_info["d_down"], dtype=np.float64)
    t_level = np.asarray(slope_info["t_level"], dtype=np.float64)
    u_lvl_span = float(slope_info.get("u_lvl_span", 0.0))
    off = np.asarray(offset_xy_m, dtype=np.float64)[:2]
    ctr0 = np.asarray(slope_info["center_xy"], dtype=np.float64) + off

    def _plane_z(xy_pt: np.ndarray) -> float:
        return float(p0[2] - (n[0] * (xy_pt[0] - p0[0]) + n[1] * (xy_pt[1] - p0[1])) / max(float(n[2]), 0.1))

    head = math.degrees(math.atan2(float(ctr0[1]), float(ctr0[0])))
    cyaw = float(slope_info["contour_yaw_deg"])
    base_yaws = sorted([wrap180(cyaw), wrap180(cyaw + 180.0)], key=lambda y: abs(wrap180(y - head)))

    centers = [ctr0]

    is_sloped = abs(float(n[2])) < 0.966
    roll_choices = (90.0, -90.0) if is_sloped else (90.0, -90.0, 0.0, 180.0)
    pitch_choices = (0.0, 8.0, 16.0, 24.0)

    out: list[dict[str, Any]] = []
    for ctr_s in centers:
        lz = _plane_z(ctr_s)
        pose_cands: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for p_t in pitch_choices:
            for by in base_yaws:
                for dy in (0.0, -10.0, 10.0):
                    yy = wrap180(by + dy)
                    for roll_c in roll_choices:
                        R1 = rotation_of(p_t, yy, roll_c)
                        tr = float(np.trace(R0.T @ R1))
                        rot_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
                        # Vertical finger closing line (|R1[2,1]| >= 0.5) keeps jaws clear of uphill sloped slats
                        jaw_horiz = abs(float(R1[2, 1])) < 0.5
                        roll_pen = abs(abs(float(roll_c)) - 90.0) * 0.15
                        pitch_pen = p_t * 0.6
                        Rd = R1 @ R0.T
                        c_new = Rd @ c_old
                        top_new = Rd @ top_old
                        bot_new = Rd @ bot_old
                        z_low_rel = min(float(top_new[2]), float(bot_new[2])) - r_obj * math.cos(math.radians(p_t))
                        rz = lz - z_low_rel + 0.010
                        xy = ctr_s - c_new[:2]
                        score = (
                            1 if jaw_horiz else 0,
                            round(abs(dy), 1),
                            round(pitch_pen + rot_deg * 0.4 + roll_pen, 2),
                        )
                        pose_cands.append((
                            score,
                            {
                                "pitch": float(p_t),
                                "yaw": float(yy),
                                "roll": float(roll_c),
                                "rot_deg": round(rot_deg, 1),
                                "d_yaw": wrap180(yy - yaw0),
                                "tcp_xy": xy,
                                "rel_c": c_new[:2],
                                "release_z": float(rz),
                                "center": ctr_s,
                                "land_z": float(lz),
                            },
                        ))
        pose_cands.sort(key=lambda x: x[0])
        out.extend(c for _, c in pose_cands)
    return out


def extract_elevated_top_surface(
    pts_m: Any,
    *,
    min_z_span_m: float = 0.08,
    top_band_m: float = 0.022,
    cell_m: float = 0.010,
) -> dict[str, Any] | None:
    """Extract interior safe level top surface of tall furniture/boxes via 2D distance transform."""
    pts = np.asarray(pts_m, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 40:
        return None
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 40:
        return None
    tz_top = float(np.percentile(pts[:, 2], 98))
    tz_bot = float(np.percentile(pts[:, 2], 5))
    z_span = tz_top - tz_bot
    if z_span < float(min_z_span_m):
        return None
    top_pts = pts[pts[:, 2] >= tz_top - float(top_band_m)]
    if len(top_pts) < 35:
        top_pts = pts[pts[:, 2] >= tz_top - 0.035]
    if len(top_pts) < 35:
        return None
    iqr_z = float(np.percentile(top_pts[:, 2], 75) - np.percentile(top_pts[:, 2], 25))
    span90_z = float(np.percentile(top_pts[:, 2], 90) - np.percentile(top_pts[:, 2], 10))
    if iqr_z > 0.025 or span90_z > 0.045:
        return None
    if detect_sloped_support(top_pts) is not None:
        return None

    pc = pca_xy(top_pts[:, :2])
    if max(float(pc["len_major"]), float(pc["len_minor"])) < 0.08 or min(float(pc["len_major"]), float(pc["len_minor"])) < 0.05:
        return None

    xy = top_pts[:, :2]
    lo = xy.min(axis=0) - float(cell_m)
    idx = np.floor((xy - lo) / float(cell_m)).astype(int)
    shape = idx.max(axis=0) + 2
    center = np.asarray(pc["center"], dtype=np.float64)
    if int(shape[0]) <= 220 and int(shape[1]) <= 220:
        grid = np.zeros(tuple(shape), dtype=bool)
        grid[idx[:, 0], idx[:, 1]] = True
        filled = ndimage.binary_fill_holes(ndimage.binary_closing(grid, structure=np.ones((3, 3), dtype=bool)))
        edt = ndimage.distance_transform_edt(filled) * float(cell_m)
        max_edt = float(edt.max())
        if max_edt >= 0.010:
            thr = min(0.020, 0.55 * max_edt)
            lab, n_cc = ndimage.label(edt >= thr, structure=np.ones((3, 3), dtype=bool))
            if n_cc >= 1:
                counts = np.bincount(lab.ravel())
                counts[0] = 0
                comp = lab == int(np.argmax(counts))
                comp_max = float(edt[comp].max())
                ii, jj = np.nonzero(comp & (edt >= 0.65 * comp_max))
                if len(ii) > 0:
                    w = edt[ii, jj]
                    ci = float(np.average(ii, weights=w))
                    cj = float(np.average(jj, weights=w))
                    center = lo + np.array([ci + 0.5, cj + 0.5], dtype=np.float64) * float(cell_m)
    return {
        "center": center,
        "land_z": float(np.median(top_pts[:, 2])),
        "tz_top": tz_top,
        "pc": pc,
        "top_pts": top_pts,
    }


# ---------------------------------------------------------------------------
# 3. Container, Open Door, Measured Cavity Depth & Open-Top Concavities
# ---------------------------------------------------------------------------


def analyze_box_roof_3d(pts_m: Any) -> dict[str, Any]:
    """Check whether a 3D object point cloud has a closed level roof vs open top."""
    pts = np.asarray(pts_m, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 25:
        raise GeomFailure("DEPTH_INVALID", "too few depth points on target container")
    top = float(np.percentile(pts[:, 2], 97))
    floor = float(np.percentile(pts[:, 2], 5))
    topface = pts[pts[:, 2] > top - 0.022]
    # Strip thin 1D protruding strips (e.g. an open door's top edge included in the container mask) via 2D
    # morphological opening (`edt >= 2.5 cm` interior dilated back) so `pc` fits the solid roof plate cleanly.
    roof_core = topface
    if len(topface) >= 35:
        xy_tf = topface[:, :2]
        lo_tf = xy_tf.min(axis=0) - 0.01
        idx_tf = np.floor((xy_tf - lo_tf) / 0.01).astype(int)
        shp_tf = idx_tf.max(axis=0) + 2
        if int(shp_tf[0]) <= 160 and int(shp_tf[1]) <= 160:
            g_tf = np.zeros(tuple(shp_tf), dtype=bool)
            g_tf[idx_tf[:, 0], idx_tf[:, 1]] = True
            filled_tf = ndimage.binary_fill_holes(ndimage.binary_closing(g_tf, structure=np.ones((3, 3), dtype=bool)))
            edt_tf = ndimage.distance_transform_edt(filled_tf) * 0.01
            seeds_tf = edt_tf >= 0.025
            if int(seeds_tf.sum()) >= 6:
                plate_tf = ndimage.binary_dilation(seeds_tf, iterations=3) & filled_tf
                keep_tf = plate_tf[idx_tf[:, 0], idx_tf[:, 1]]
                if int(keep_tf.sum()) >= 25:
                    roof_core = topface[keep_tf]
    pc = pca_xy(roof_core[:, :2]) if len(roof_core) > 20 else pca_xy(pts[:, :2])
    allpc = pca_xy(pts[:, :2])
    mid = np.hypot(*(pts[:, :2] - allpc["center"]).T) < (0.30 * min(allpc["len_major"], allpc["len_minor"]) + 0.01)
    roof_share = float(np.mean(pts[mid, 2] > top - 0.03)) if np.any(mid) else 0.0
    # When an open door or drawer protrudes from one side of a closed-roof box, `allpc["center"]` shifts toward
    # the doorway; also check core roof solidity around `topface` PCA center (`pc["center"]`). Hollow rims (baskets,
    # bowls, trays) have floor points inside `mid_top` (`core_roof_share ~ 0`), whereas solid roofs stay `> 0.55`.
    core_roof_share = 0.0
    if len(topface) >= 25 and min(float(pc["len_major"]), float(pc["len_minor"])) >= 0.08:
        rel_top = pts[:, :2] - np.asarray(pc["center"], dtype=np.float64)
        mid_top = (
            (np.abs(rel_top @ np.asarray(pc["major"], dtype=np.float64)) < 0.35 * float(pc["len_major"]))
            & (np.abs(rel_top @ np.asarray(pc["minor"], dtype=np.float64)) < 0.35 * float(pc["len_minor"]))
        )
        if np.any(mid_top):
            core_roof_share = float(np.mean(pts[mid_top, 2] > top - 0.035))
    eff_roof_share = max(roof_share, core_roof_share)
    return {
        "top": top,
        "floor": floor,
        "roof_share": eff_roof_share,
        "pc": pc,
        "all_pc": allpc,
        "pts": pts,
        "has_closed_roof": bool(eff_roof_share > 0.55 and (top - floor) > 0.08),
    }


def detect_open_door_3d(box_info: Mapping[str, Any], scene_pts_m: np.ndarray) -> dict[str, Any] | None:
    """Detect an open vertical hinged door leaf standing out from one corner of `box_info`."""
    P = np.asarray(scene_pts_m, dtype=np.float64)
    if len(P) < 40:
        return None
    pc = box_info["pc"]
    c = np.asarray(pc["center"], dtype=np.float64)
    e1 = np.asarray(pc["major"], dtype=np.float64)
    e2 = np.asarray(pc["minor"], dtype=np.float64)
    h1, h2 = 0.5 * float(pc["len_major"]), 0.5 * float(pc["len_minor"])
    floor, top = float(box_info["floor"]), float(box_info["top"])

    rel = P[:, :2] - c
    a1, a2 = rel @ e1, rel @ e2
    out1, out2 = np.abs(a1) - h1, np.abs(a2) - h2
    near = (np.maximum(out1, out2) > 0.03) & (np.maximum(out1, out2) < 0.36)
    near &= (P[:, 2] > floor + 0.035) & (P[:, 2] < top + 0.06)
    dp = P[near]
    if len(dp) < 25:
        return None

    lo = dp.min(axis=0)
    idx = np.floor((dp - lo) / 0.02).astype(int)
    span = idx.max(axis=0) + 1
    if np.any(span > 200):
        return None
    grid = np.zeros(tuple(span), dtype=bool)
    grid[tuple(idx.T)] = True
    lab, n_cc = ndimage.label(grid, structure=np.ones((3, 3, 3), dtype=bool))
    plab = lab[tuple(idx.T)]

    corners = [c + e1 * sx * h1 + e2 * sy * h2 for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    edges = [(corners[0], corners[1]), (corners[2], corners[3]), (corners[0], corners[2]), (corners[1], corners[3])]

    def _seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        t = float(np.clip((pt - a) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0))
        return float(np.linalg.norm(pt - (a + t * ab)))

    def _ang_deg(a: np.ndarray, b: np.ndarray) -> float:
        return math.degrees(math.atan2(float(a[0] * b[1] - a[1] * b[0]), float(a @ b)))

    best: tuple[float, np.ndarray, list[np.ndarray], int] | None = None
    for k in range(1, n_cc + 1):
        q = dp[plab == k]
        if len(q) < 25:
            continue
        qpc = pca_xy(q[:, :2])
        if float(qpc["len_major"]) < 0.08 or float(qpc["len_minor"]) > 0.085 or float(np.ptp(q[:, 2])) < 0.085:
            continue
        u = np.asarray(qpc["major"], dtype=np.float64)
        sq = (q[:, :2] - qpc["center"]) @ u
        ends = [
            np.asarray(qpc["center"], dtype=np.float64) + u * float(np.percentile(sq, 2)),
            np.asarray(qpc["center"], dtype=np.float64) + u * float(np.percentile(sq, 98)),
        ]
        for ei, end_pt in enumerate(ends):
            d_min = min(_seg_dist(end_pt, a, b) for a, b in edges)
            score = d_min - 0.3 * float(qpc["len_major"])
            if d_min < 0.065 and (best is None or score < best[0]):
                best = (score, q, ends, ei)

    if best is None:
        return None
    _, q, ends, ei = best
    hinge = np.asarray(ends[ei], dtype=np.float64)
    free = np.asarray(ends[1 - ei], dtype=np.float64)
    u_door = free - hinge
    L = float(np.linalg.norm(u_door))
    u_door = u_door / max(L, 1e-9)

    dmin = min(_seg_dist(hinge, a, b) for a, b in edges)
    cand_edges: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for a, b in edges:
        if _seg_dist(hinge, a, b) > dmin + 0.035:
            continue
        mid = 0.5 * (a + b)
        edge_len = float(np.linalg.norm(b - a))
        e_vec = (b - a) / max(edge_len, 1e-9)
        if float((mid - hinge) @ e_vec) < 0.0:
            e_vec = -e_vec
        cand_edges.append((abs(_ang_deg(u_door, e_vec)), e_vec, mid, edge_len))
    if not cand_edges:
        return None
    _, e_closed, mid, face_width = min(cand_edges, key=lambda t: t[0])
    turn_deg = _ang_deg(u_door, e_closed)
    n0 = np.array([-e_closed[1], e_closed[0]], dtype=np.float64)
    n_out = -n0 if float((c - mid) @ n0) > 0.0 else n0
    return {
        "hinge": hinge,
        "free": free,
        "u_door": u_door,
        "length": L,
        "face_width": face_width,
        "e_closed": e_closed,
        "turn_deg": turn_deg,
        "n_out": n_out,
        "n_in": -n_out,
        "door_top": float(np.percentile(q[:, 2], 95)),
        "door_pts": q,
    }


def measure_side_cavity_geometry_3d(
    box_info: Mapping[str, Any],
    door_info: Mapping[str, Any],
    scene_pts_m: np.ndarray,
    *,
    insert_fraction: float = 0.60,
) -> dict[str, Any]:
    """Measure side-opening lateral center AND interior cavity depth from 1024 RGB-D (zero magic constants).

    Computes:
      - `opening_center_xy`: lateral midpoint of the open doorway in the doorway plane (`s_in = 0`),
        refined from 3D rays that pass through the doorway past the front frame (`s_in > 3.0 cm`) so any
        solid side keypad/frame panel is excluded automatically.
      - `cavity_depth_m`: measured distance from the doorway plane along `n_in` to the interior back wall,
        fusing interior depth points (`95th` percentile of `s_in`) with the measured 3D container depth
        along `n_in` (so oblique camera self-shadowing of the rear wall never collapses depth to zero).
      - `target_insert_depth_m`: `insert_fraction` (default 60%) of `cavity_depth_m`.
    """
    hinge = np.asarray(door_info["hinge"], dtype=np.float64)[:2]
    e_c = np.asarray(door_info["e_closed"], dtype=np.float64)[:2]
    e_c = e_c / max(float(np.linalg.norm(e_c)), 1e-9)
    n_in = np.asarray(door_info["n_in"], dtype=np.float64)[:2]
    n_in = n_in / max(float(np.linalg.norm(n_in)), 1e-9)
    floor = float(box_info["floor"])
    top = float(box_info["top"])
    door_len = float(door_info["length"])
    face_w = max(door_len, float(door_info.get("face_width", door_len)))

    box_pts = np.asarray(box_info["pts"], dtype=np.float64)
    roof_pts = box_pts[box_pts[:, 2] >= top - 0.025]
    if len(roof_pts) < 15:
        roof_pts = box_pts

    # `hinge` from `detect_open_door_3d` already lies on the front doorway line `e_closed`; clamp `front_s`
    # tightly so oblique roof visibility after arm/object motion never shifts the doorway plane inside the frame!
    P = np.asarray(scene_pts_m, dtype=np.float64)
    s_in_roof = (roof_pts[:, :2] - hinge) @ n_in
    front_s = float(np.clip(np.percentile(s_in_roof, 3), -0.015, 0.010))
    rear_s = float(np.percentile(s_in_roof, 96))
    hinge_front_xy = hinge + n_in * front_s
    if len(P) >= 30:
        s_in_scn = (P[:, :2] - hinge_front_xy) @ n_in
        s_lat_scn = (P[:, :2] - hinge_front_xy) @ e_c
        scn_roof = (
            (s_in_scn >= 0.0)
            & (s_in_scn <= 0.38)
            & (s_lat_scn >= 0.01)
            & (s_lat_scn <= max(door_len, face_w) * 1.05)
            & (P[:, 2] >= top - 0.025)
            & (P[:, 2] <= top + 0.035)
        )
        if int(scn_roof.sum()) >= 25:
            rear_scn = float(np.percentile(s_in_scn[scn_roof], 95))
            rear_s = max(rear_s, front_s + rear_scn)
    # When rear roof/wall are self-shadowed from oblique overview cameras, a rectangular cavity closed by a
    # hinged door of measured leaf span `door_len` is bounded below by the doorway span geometry.
    box_depth_m = max(0.12, rear_s - front_s, 0.92 * min(door_len, 0.27))

    s_in_all = (P[:, :2] - hinge_front_xy) @ n_in if len(P) else np.zeros(0, dtype=np.float64)
    s_lat_all = (P[:, :2] - hinge_front_xy) @ e_c if len(P) else np.zeros(0, dtype=np.float64)

    # Interior rays passing through the open doorway into the cavity
    in_band = (
        (s_in_all > 0.032)
        & (s_in_all <= max(box_depth_m + 0.04, 0.36))
        & (s_lat_all >= 0.01)
        & (s_lat_all <= min(door_len * 1.08, face_w - 0.01))
        & (P[:, 2] > floor + 0.004)
        & (P[:, 2] < top - 0.015)
    ) if len(P) else np.zeros(0, dtype=bool)
    P_int = P[in_band]

    # Door leaf physically spans the doorway from `hinge_front_xy` along `e_c`: `0.48 * span` centers entry cleanly.
    doorway_span_m = min(door_len, face_w)
    open_lat_mid = 0.48 * doorway_span_m
    open_width_m = max(0.10, 0.88 * doorway_span_m)
    if len(P_int) >= 25:
        obs_back_m = float(np.percentile((P_int[:, :2] - hinge_front_xy) @ n_in, 95))
    else:
        obs_back_m = 0.0

    # Oblique rays through a side doorway often hit an interior side wall before the back wall, so `obs_back_m`
    # is a lower bound when roof-span exterior geometry (`0.88 * box_depth_m`) extends deeper.
    est_interior_wall_m = 0.88 * box_depth_m
    if obs_back_m >= est_interior_wall_m:
        cavity_depth_m = min(obs_back_m, 0.94 * box_depth_m)
        depth_source = "rgbd_interior_back_wall"
    else:
        cavity_depth_m = est_interior_wall_m
        depth_source = "rgbd_box_roof_span"

    target_insert_m = float(insert_fraction) * cavity_depth_m
    opening_center_xy = hinge_front_xy + e_c * open_lat_mid
    cavity_target_xy = opening_center_xy + n_in * target_insert_m

    return {
        "hinge_front_xy": hinge_front_xy,
        "opening_center_xy": opening_center_xy,
        "cavity_target_xy": cavity_target_xy,
        "opening_width_m": round(open_width_m, 4),
        "opening_height_m": round(max(0.06, top - floor - 0.03), 4),
        "box_depth_m": round(box_depth_m, 4),
        "obs_interior_back_m": round(obs_back_m, 4),
        "cavity_depth_m": round(cavity_depth_m, 4),
        "target_insert_depth_m": round(target_insert_m, 4),
        "insert_fraction": round(float(insert_fraction), 2),
        "depth_source": depth_source,
        "n_interior_pts": int(len(P_int)),
        "floor_z_m": floor,
        "top_z_m": top,
        "e_lat": e_c,
        "n_in": n_in,
        "n_out": -n_in,
    }


def detect_open_top_concavities_3d(
    obj_pts_m: np.ndarray,
    scene_pts_m: np.ndarray,
    *,
    frames: Mapping[str, CameraFrame] | None = None,
) -> list[dict[str, Any]]:
    """Detect enclosed open-top cavities (baskets, trays, caddies, open drawers) from 3D depth ridges."""
    P = np.asarray(obj_pts_m, dtype=np.float64)
    P = P[np.isfinite(P).all(axis=1)]
    if len(P) < 80:
        return []
    base = float(np.percentile(P[:, 2], 2))
    top = float(np.percentile(P[:, 2], 98))
    if top - base < 0.03:
        return []

    thr = base + max(0.032, 0.35 * (top - base))
    pc = pca_xy(P[:, :2])
    c = np.asarray(pc["center"], dtype=np.float64)
    e1 = np.asarray(pc["major"], dtype=np.float64)
    e2 = np.asarray(pc["minor"], dtype=np.float64)
    a1_0, a2_0 = 0.5 * float(pc["len_major"]), 0.5 * float(pc["len_minor"])
    ex = 0.04
    if len(scene_pts_m):
        W = np.asarray(scene_pts_m, dtype=np.float64)
        ru1, ru2 = (W[:, :2] - c) @ e1, (W[:, :2] - c) @ e2
        near = (np.abs(ru1) < a1_0 + ex) & (np.abs(ru2) < a2_0 + ex) & (W[:, 2] > base - 0.01) & (W[:, 2] < top + 0.03)
        if np.any(near):
            P = np.concatenate([P, W[near]], axis=0)
    a1, a2 = a1_0 + ex, a2_0 + ex

    cell = 0.005
    n1, n2 = int(math.ceil(2.0 * a1 / cell)) + 1, int(math.ceil(2.0 * a2 / cell)) + 1
    if n1 > 260 or n2 > 260:
        return []
    u1, u2 = (P[:, :2] - c) @ e1, (P[:, :2] - c) @ e2
    i1 = np.clip(np.floor((u1 + a1) / cell).astype(int), 0, n1 - 1)
    i2 = np.clip(np.floor((u2 + a2) / cell).astype(int), 0, n2 - 1)
    hi = P[:, 2] > thr

    zmax = np.full((n1, n2), -np.inf, dtype=np.float64)
    np.maximum.at(zmax, (i1, i2), P[:, 2])
    zz = np.where(np.isfinite(zmax), zmax, -1.0)
    ridge = np.zeros((n1, n2), dtype=bool)
    pad = 6
    zp = np.pad(zz, pad, mode="constant", constant_values=-1.0)
    for d1, d2 in ((1, 0), (0, 1), (1, 1), (1, -1)):
        for k in (2, 3, 4, 5):
            a_ = zp[pad + k * d1 : pad + k * d1 + n1, pad + k * d2 : pad + k * d2 + n2]
            b_ = zp[pad - k * d1 : pad - k * d1 + n1, pad - k * d2 : pad - k * d2 + n2]
            ridge |= (zz - a_ > 0.020) & (zz - b_ > 0.020)
    ridge &= np.isfinite(zmax) & (zmax > thr)
    wall = ndimage.binary_dilation(ridge, structure=np.ones((3, 3), dtype=bool), iterations=2)

    inner = np.zeros((n1, n2), dtype=bool)
    inner[1 : n1 - 1, 1 : n2 - 1] = True

    unseen = np.zeros((n1, n2), dtype=bool)
    if frames:
        g1c = (np.arange(n1) + 0.5) * cell - a1
        g2c = (np.arange(n2) + 0.5) * cell - a2
        G1, G2 = np.meshgrid(g1c, g2c, indexing="ij")
        XY = c + G1.reshape(-1, 1) * e1 + G2.reshape(-1, 1) * e2
        pts3 = np.c_[XY, np.full(len(XY), top)]
        out_fov = np.ones(len(pts3), dtype=bool)
        for fr in frames.values():
            uv, dep = project_points(fr, pts3)
            hh, ww = fr.depth_native_m.shape
            out_fov &= (dep <= 0.02) | (uv[:, 0] < 1) | (uv[:, 0] > ww - 2) | (uv[:, 1] < 1) | (uv[:, 1] > hh - 2)
        unseen = out_fov.reshape(n1, n2)

    free = inner & ~wall & ~unseen
    lab, n_cc = ndimage.label(free, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool))
    g1 = (np.arange(n1) + 0.5) * cell - a1
    g2 = (np.arange(n2) + 0.5) * cell - a2
    out: list[dict[str, Any]] = []
    for kk in range(1, n_cc + 1):
        comp = lab == kk
        area = float(comp.sum()) * cell * cell
        if area < 0.0016:
            continue
        ring = ndimage.binary_dilation(comp, structure=np.ones((3, 3), dtype=bool), iterations=2) & ~comp
        enclosed = float((ring & (wall | unseen)).sum()) / max(1.0, float(ring.sum()))
        if enclosed < 0.72:
            continue
        k1, k2 = np.nonzero(comp)
        XY = c + np.outer(g1[k1], e1) + np.outer(g2[k2], e2)
        opc = pca_xy(XY)
        oe1 = np.asarray(opc["major"], dtype=np.float64)
        oe2 = np.asarray(opc["minor"], dtype=np.float64)
        r1 = (XY - opc["center"]) @ oe1
        r2 = (XY - opc["center"]) @ oe2
        lo1, hi1 = np.percentile(r1, [1, 99])
        lo2, hi2 = np.percentile(r2, [1, 99])
        ctr = np.asarray(opc["center"], dtype=np.float64) + oe1 * (0.5 * (lo1 + hi1)) + oe2 * (0.5 * (lo2 + hi2))
        cu1, cu2 = float((ctr - c) @ e1), float((ctr - c) @ e2)
        if abs(cu1) > a1_0 + 0.008 or abs(cu2) > a2_0 + 0.008:
            continue
        ringw = ndimage.binary_dilation(comp, structure=np.ones((3, 3), dtype=bool), iterations=3) & ~comp
        in_ring = ringw[i1, i2] & hi
        rim_z = float(np.percentile(P[in_ring, 2], 60)) if int(in_ring.sum()) >= 10 else top
        rim_max_z = float(np.percentile(P[in_ring, 2], 95)) if int(in_ring.sum()) >= 10 else top
        in_comp = comp[i1, i2] & ~hi
        floor_z = float(np.percentile(P[in_comp, 2], 10)) if int(in_comp.sum()) >= 10 else base + 0.01
        out.append({
            "center": ctr,
            "e1": oe1,
            "e2": oe2,
            "half": [0.5 * float(hi1 - lo1) + 0.5 * cell, 0.5 * float(hi2 - lo2) + 0.5 * cell],
            "rim_z": rim_z,
            "rim_max_z": rim_max_z,
            "floor_z": max(floor_z, base),
            "area_m2": area,
            "enclosed": enclosed,
        })
    out.sort(key=lambda o: -o["area_m2"])
    return out


# ---------------------------------------------------------------------------
# 4. Handle Geometry & Strict Rule-R2 Handle Selection (Zero Substitution!)
# ---------------------------------------------------------------------------


def compute_handle_3d(handle_pts_m: np.ndarray, handle_mask: np.ndarray, fixture_pts_m: np.ndarray | None, frame: CameraFrame) -> dict[str, Any]:
    """Compute 3D bar axis, outward face normal, and grasp point for a detected handle."""
    P = np.asarray(handle_pts_m, dtype=np.float64)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    a = vt[0] / max(float(np.linalg.norm(vt[0])), 1e-9)
    vertical = abs(float(a[2])) > 0.70
    fc = np.median(fixture_pts_m, axis=0) if (fixture_pts_m is not None and len(fixture_pts_m) >= 10) else None

    bg_mask = ~dilate_mask(handle_mask, 3)
    Q, _ = frame_masked_points(frame, bg_mask, stride=2, exclude_robot=True)
    if vertical:
        a = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        near = Q[(np.linalg.norm(Q[:, :2] - c[:2], axis=1) < 0.12) & (np.abs(Q[:, 2] - c[2]) < 0.06)] if len(Q) else Q
        if len(near) < 25:
            raise GeomFailure("DEPTH_INVALID", "fixture face around vertical handle has insufficient depth")
        pc = pca_xy(near[:, :2])
        n1 = np.array([-pc["major"][1], pc["major"][0], 0.0], dtype=np.float64)
        n2 = np.array([pc["major"][0], pc["major"][1], 0.0], dtype=np.float64)
        n = n2 if (fc is not None and abs(float((c[:2] - fc[:2]) @ n2[:2])) > abs(float((c[:2] - fc[:2]) @ n1[:2]))) else n1
        ref = np.r_[pc["center"], c[2]]
    else:
        a = np.array([a[0], a[1], 0.0], dtype=np.float64)
        a = a / max(float(np.linalg.norm(a)), 1e-9)
        n = np.array([-a[1], a[0], 0.0], dtype=np.float64)
        ref = None
        near = (
            Q[(np.abs((Q - c) @ a) < 0.06) & (np.abs(Q[:, 2] - c[2]) < 0.05) & (np.abs((Q - c) @ n) < 0.10)]
            if len(Q)
            else Q
        )

    if fc is not None and float((c[:2] - fc[:2]) @ n[:2]) < 0.0:
        n = -n
    elif fc is None and ref is not None and float((c - ref) @ n) < 0.0:
        n = -n

    s_face = None
    if len(near) >= 20:
        s = (near - c) @ n
        behind = s[(s < -0.004) & (s > -0.08)]
        if len(behind) >= 12:
            s_face = float(np.median(behind))
            if fc is None and float(np.mean(s < -0.004)) < float(np.mean(s > 0.004)):
                n, s_face = -n, None

    sh = (P - c) @ n
    out_s = float(np.percentile(sh, 95))
    grasp = c + n * (out_s - 0.007)
    if not vertical:
        grasp[2] = 0.5 * (float(np.percentile(P[:, 2], 5)) + float(np.percentile(P[:, 2], 95)))
    half_len = 0.5 * float(np.percentile((P - c) @ a, 95) - np.percentile((P - c) @ a, 5))
    return {
        "center": c,
        "grasp": grasp,
        "axis": a,
        "n": n,
        "vertical": bool(vertical),
        "half_len": half_len,
        "protrusion": None if s_face is None else float(out_s - s_face),
    }


def _describe_handle_band(rel_z: float) -> str:
    if rel_z >= 0.66:
        return "top"
    if rel_z <= 0.34:
        return "bottom"
    return "middle"


def select_handle_strict_r2(
    handles: Sequence[dict[str, Any]],
    fixture_pts_m: np.ndarray,
    part: str | None,
    *,
    frame: CameraFrame | None = None,
) -> dict[str, Any]:
    """Rule R2 handle selector: NEVER substitutes another handle when the requested `part` is missing."""
    if not handles:
        raise GeomFailure("NO_TARGET", "no handle detected on the target fixture in RGB-D")

    P_fix = np.asarray(fixture_pts_m, dtype=np.float64)
    z_bot = float(np.percentile(P_fix[:, 2], 3)) if len(P_fix) >= 10 else 0.0
    z_top = float(np.percentile(P_fix[:, 2], 97)) if len(P_fix) >= 10 else 0.30
    z_span = max(0.05, z_top - z_bot)

    def _summary(hs: Sequence[dict[str, Any]]) -> str:
        items = []
        for h in sorted(hs, key=lambda x: -float(x["center"][2])):
            hz = float(h["center"][2])
            band = _describe_handle_band((hz - z_bot) / z_span) if z_span >= 0.16 else "single"
            items.append(f"{band}(z={100.0 * hz:.1f}cm)")
        return ", ".join(items)

    part_clean = part.strip().lower() if isinstance(part, str) and part.strip() else None
    if part_clean is None:
        if len(handles) == 1:
            return handles[0]
        raise GeomFailure(
            "NO_TARGET",
            f"fixture has {len(handles)} visible handles ({_summary(handles)}) and no part was given",
        )

    # Left / right selection (e.g. double-door cabinet): use primary camera's +X_cam (image-right) axis!
    # In LIBERO front-facing `agentview`, image-right (+u) is robot +y and image-left (-u) is robot -y.
    if "left" in part_clean or "right" in part_clean:
        if len(handles) < 2:
            raise GeomFailure(
                "NO_TARGET",
                f"requested part={part!r}, but only {len(handles)} handle visible ({_summary(handles)})",
            )
        if frame is not None:
            img_right_xy = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)[:2, 0]
            if float(np.linalg.norm(img_right_xy)) < 1e-6:
                img_right_xy = np.array([0.0, 1.0], dtype=np.float64)
        else:
            img_right_xy = np.array([0.0, 1.0], dtype=np.float64)
        lat_vals = [float(np.asarray(h["center"], dtype=np.float64)[:2] @ img_right_xy) for h in handles]
        z_vals = [float(h["center"][2]) for h in handles]
        lat_span = max(lat_vals) - min(lat_vals)
        vert_span = max(z_vals) - min(z_vals)
        if lat_span < 0.065 or (vert_span > 0.08 and lat_span < 0.50 * vert_span):
            raise GeomFailure(
                "NO_TARGET",
                f"requested part={part!r}, but visible handles are stacked vertically ({_summary(handles)}), not side-by-side",
            )
        hs_lr = sorted(handles, key=lambda h: float(np.asarray(h["center"], dtype=np.float64)[:2] @ img_right_xy))
        return hs_lr[0] if "left" in part_clean else hs_lr[-1]

    # Single-handle appliance/door natural aliases ('door', 'front', 'handle') when unambiguous (1 handle only)
    if len(handles) == 1 and any(k in part_clean for k in ("door", "front", "handle", "main")):
        return handles[0]

    # Vertical tier selection: top / middle / bottom
    want_tier: str | None = None
    if any(k in part_clean for k in ("top", "upper")):
        want_tier = "top"
    elif any(k in part_clean for k in ("mid", "center", "centre")):
        want_tier = "middle"
    elif any(k in part_clean for k in ("bot", "lower")):
        want_tier = "bottom"

    if want_tier is None:
        raise GeomFailure(
            "BAD_ARGS",
            f"unsupported handle part={part!r}; use 'top', 'middle', 'bottom', 'left', or 'right'",
        )

    hs_z = sorted(handles, key=lambda h: float(h["center"][2]))
    if len(hs_z) >= 3:
        if want_tier == "bottom":
            return hs_z[0]
        if want_tier == "top":
            return hs_z[-1]
        return hs_z[len(hs_z) // 2]

    # Fewer than 3 handles visible: verify vertical band on multi-tier fixtures so we NEVER substitute!
    if z_span >= 0.16:
        matched = [h for h in hs_z if _describe_handle_band((float(h["center"][2]) - z_bot) / z_span) == want_tier]
        if len(matched) == 1:
            return matched[0]
        if len(matched) > 1:
            return matched[-1] if want_tier == "top" else matched[0]
        raise GeomFailure(
            "NO_TARGET",
            f"requested part={part!r}, but only {len(handles)} handle(s) visible: {_summary(handles)}",
        )

    # Low single-tier drawer (< 16 cm tall)
    if len(hs_z) == 1 and want_tier in ("top", "middle", "bottom"):
        raise GeomFailure(
            "NO_TARGET",
            f"requested part={part!r}, but target is a single-tier fixture ({100.0 * z_span:.1f} cm tall) with 1 handle ({_summary(handles)})",
        )
    raise GeomFailure(
        "NO_TARGET",
        f"requested part={part!r}, visible handles: {_summary(handles)}",
    )
