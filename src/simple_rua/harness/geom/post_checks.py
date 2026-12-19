"""Rule R1 Observable Post-Checks for every physical action (ZERO simulator ground truth).

All checks operate strictly on:
  - Native 1024x1024 `CameraFrame` RGB-D point clouds (`P_pre` vs `P_post` KD-Tree subtraction),
  - Robot forward-kinematics link self-masking,
  - Robot proprioception (`ArmProprio.tcp_xyz_cm`, `gripper_width_mm`).

Never imports or reads MuJoCo `qpos`/`xpos`, BDDL predicates, or `judge_trace`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from simple_rua.harness.types import CameraFrame, EmbodimentProfile
from simple_rua.harness.geom.pose_math import (
    back_project_pixels,
    collect_scene_points,
    new_points_vs_pre,
    pca_xy,
    project_points,
    ransac_circle,
    valid_depth_mask,
)
from simple_rua.harness.geom.shapes import detect_open_door_3d


def _fmt_vec_cm(vec_m: Sequence[float]) -> list[float]:
    return [round(100.0 * float(v), 1) for v in vec_m]


# ---------------------------------------------------------------------------
# 1. Pick Post-Check (`EMPTY_GRASP` vs `OK`)
# ---------------------------------------------------------------------------


def capture_pick_reference(
    frames_pre: Mapping[str, CameraFrame],
    primary_cam: str,
    target_mask_primary: np.ndarray | None,
) -> dict[str, Any]:
    fr = frames_pre.get(primary_cam)
    if fr is None or target_mask_primary is None:
        return {"cam": primary_cam, "mask0": None}
    m0 = np.asarray(target_mask_primary, dtype=bool)
    if m0.shape != fr.depth_native_m.shape:
        return {"cam": primary_cam, "mask0": None}
    return {
        "cam": primary_cam,
        "mask0": m0.copy(),
        "depth0": np.asarray(fr.depth_native_m, dtype=np.float32).copy(),
        "valid0": valid_depth_mask(fr, exclude_robot=True, dilate_robot_px=2),
    }


def capture_wrist_close_reference(
    wrist_frame_at_close: CameraFrame | None,
    obj_pts_hover_m: np.ndarray | None,
) -> dict[str, Any]:
    if wrist_frame_at_close is None or obj_pts_hover_m is None or len(obj_pts_hover_m) < 20:
        return {}
    uv, dep = project_points(wrist_frame_at_close, obj_pts_hover_m)
    h, w = wrist_frame_at_close.depth_native_m.shape
    ok = (dep > 0.03) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if int(ok.sum()) < 20:
        return {}
    xi = uv[ok, 0].astype(int)
    yi = uv[ok, 1].astype(int)
    valid = valid_depth_mask(wrist_frame_at_close, exclude_robot=True, dilate_robot_px=1)
    d_obs = np.asarray(wrist_frame_at_close.depth_native_m, dtype=np.float64)[yi, xi]
    good = valid[yi, xi] & (np.abs(d_obs - dep[ok]) < 0.018)
    if int(good.sum()) < 20:
        return {}
    return {
        "yi": yi[good],
        "xi": xi[good],
        "d1": d_obs[good].copy(),
        "frame_close": wrist_frame_at_close,
    }


def verify_pick_post(
    *,
    gripper_width_mm: float,
    frames_post: Mapping[str, CameraFrame],
    pick_ref: Mapping[str, Any],
    wrist_close_ref: Mapping[str, Any],
    wrist_cam: str | None,
    profile: EmbodimentProfile,
) -> dict[str, Any]:
    """Verify via gripper width + original-spot depth change + wrist lift rise that an object is held."""
    min_mm = float(profile.empty_grasp_width_mm)
    max_open_mm = float(profile.gripper_aperture_cm) * 10.0 - 1.2
    width_ok = (gripper_width_mm >= min_mm) and (gripper_width_mm <= max_open_mm)

    # 1. Primary camera spot-emptying check (including lower-base pixels so tall lifted vessels
    # whose upper body still overlaps the diagonal camera ray are not misclassified as unmoved).
    left_spot: bool | None = None
    changed_frac: float | None = None
    cam0 = pick_ref.get("cam")
    m0 = pick_ref.get("mask0")
    fr_post = frames_post.get(str(cam0)) if cam0 else None
    if fr_post is not None and m0 is not None:
        v_now = valid_depth_mask(fr_post, exclude_robot=True, dilate_robot_px=2)
        vis = m0 & v_now & pick_ref["valid0"]
        n_vis = int(vis.sum())
        if n_vis >= 40:
            d_post = np.asarray(fr_post.depth_native_m, dtype=np.float64)
            d_pre = np.asarray(pick_ref["depth0"], dtype=np.float64)
            d_diff = np.abs(d_post[vis] - d_pre[vis])
            changed_frac = float(np.mean(d_diff > 0.012))
            ys_m0, _ = np.nonzero(m0)
            y_base_cut = float(np.percentile(ys_m0, 62)) if len(ys_m0) else 0.0
            yy_grid = np.broadcast_to(np.arange(m0.shape[0])[:, None], m0.shape)
            vis_base = vis & (yy_grid >= y_base_cut)
            base_changed = (
                float(np.mean(np.abs(d_post[vis_base] - d_pre[vis_base]) > 0.012))
                if int(vis_base.sum()) >= 20
                else changed_frac
            )
            left_spot = (changed_frac >= 0.22) or (base_changed >= 0.38)

    # 2. Wrist camera rigid-rise check (object rides upward with wrist)
    rigid_ok: bool | None = None
    rise_cm: float | None = None
    fr_wrist = frames_post.get(wrist_cam) if wrist_cam else None
    if fr_wrist is not None and "yi" in wrist_close_ref:
        yi = wrist_close_ref["yi"]
        xi = wrist_close_ref["xi"]
        d1 = wrist_close_ref["d1"]
        fr_close: CameraFrame = wrist_close_ref["frame_close"]
        v_w = valid_depth_mask(fr_wrist, exclude_robot=True, dilate_robot_px=1)
        vis_w = v_w[yi, xi]
        if int(vis_w.sum()) >= 15:
            d2 = np.asarray(fr_wrist.depth_native_m, dtype=np.float64)[yi[vis_w], xi[vis_w]]
            w1 = back_project_pixels(fr_close, xi[vis_w], yi[vis_w], d1[vis_w])
            w2 = back_project_pixels(fr_wrist, xi[vis_w], yi[vis_w], d2)
            rise_m = float(np.median(w2[:, 2] - w1[:, 2]))
            rise_cm = round(100.0 * rise_m, 1)
            rigid_ok = rise_m >= 0.026

    # If >=15 wrist depth pixels rose >= 2.6 cm with the gripper and fingers hold solid width, spot overlap/occlusion is harmless
    if rigid_ok and rise_cm is not None and rise_cm >= 2.6 and gripper_width_mm >= min_mm + 2.0:
        left_spot = True

    # Combine observable signals conservatively
    holding = bool(
        width_ok
        and (left_spot is None or left_spot)
        and (rigid_ok is None or rigid_ok or (left_spot is True and gripper_width_mm >= min_mm + 1.5))
    )
    if not width_ok:
        if gripper_width_mm < min_mm:
            why = f"fingers closed empty ({gripper_width_mm:.1f} mm < {min_mm:.1f} mm)"
        else:
            why = f"fingers stayed open ({gripper_width_mm:.1f} mm) and did not pinch the target"
    elif left_spot is False:
        why = f"gripper closed to {gripper_width_mm:.1f} mm, but camera depth at target spot is unchanged"
    elif not holding:
        why = f"object did not lift with the gripper (wrist rise={rise_cm} cm)"
    else:
        why = f"grasped and lifted object (gripper={gripper_width_mm:.1f} mm)"

    return {
        "ok": holding,
        "code": "OK" if holding else "EMPTY_GRASP",
        "reason": why,
        "spot_left": left_spot,
        "spot_changed_frac": None if changed_frac is None else round(changed_frac, 2),
        "wrist_rise_cm": rise_cm,
    }


# ---------------------------------------------------------------------------
# 2. Place Post-Checks (`MISPLACED` vs `OK` / `occluded=True`)
# ---------------------------------------------------------------------------


def verify_sloped_place_post(
    frames_post: Mapping[str, CameraFrame],
    pts_pre_m: np.ndarray | None,
    slope_info: Mapping[str, Any],
    target_center_xy_m: Sequence[float],
    land_z_m: float,
    *,
    held_len_major_m: float,
    tcp_z_post_m: float,
    arm_links_m: Any | None,
    camera_order: Sequence[str],
    pre_hole_xy_m: Sequence[float] | None = None,
    pre_hole_r_m: float = 0.0,
) -> dict[str, Any]:
    """`P_post - P_pre` check on a tilted support (> 15 deg): is the released object resting on the support?

    OK needs new depth points standing above the support plane inside the support's measured footprint, and no
    comparable mass of new points on the table next to the support. `pts_pre_m` and `camera_order` must come from
    the same static camera(s): a moved wrist camera reveals surfaces that would count as "new".
    """
    ctr = np.asarray(target_center_xy_m, dtype=np.float64)[:2]
    n = np.asarray(slope_info["normal"], dtype=np.float64)
    p0 = np.asarray(slope_info["p0"], dtype=np.float64)
    r_support = max(0.085, 0.55 * float(held_len_major_m) + 0.035)
    z_ceil = float(tcp_z_post_m) - 0.025

    P_post, cam_counts = collect_scene_points(
        frames_post,
        camera_order=camera_order,
        center_xy_m=ctr,
        radius_m=max(0.34, r_support + 0.18),
        z_min_m=float(land_z_m) - 0.32,
        z_max_m=z_ceil,
        arm_links_m=arm_links_m,
    )
    target_xyz = np.array([ctr[0], ctr[1], float(land_z_m)], dtype=np.float64)
    if len(P_post) < 20:
        return {
            "ok": False,
            "code": "UNVERIFIED",
            "occluded": True,
            "inside": None,
            "landed_vs_target_cm": None,
            "reason": "released on the sloped support, but the landing area is hidden from the cameras; nothing was confirmed",
            "cams": cam_counts,
        }

    Q_new = new_points_vs_pre(P_post, pts_pre_m, tol_m=0.015)
    if len(Q_new) and pre_hole_xy_m is not None and float(pre_hole_r_m) > 0.0:
        # The pre-release cloud left out the held object's own neighbourhood; points there were simply not observed.
        hole_xy = np.asarray(pre_hole_xy_m, dtype=np.float64)[:2]
        Q_new = Q_new[np.linalg.norm(Q_new[:, :2] - hole_xy, axis=1) > float(pre_hole_r_m)]
    dxy = np.linalg.norm(Q_new[:, :2] - ctr, axis=1) if len(Q_new) else np.zeros(0, dtype=np.float64)
    h_norm = ((Q_new - p0) @ n) if len(Q_new) else np.zeros(0, dtype=np.float64)

    on_mask = (
        (dxy <= r_support)
        & (Q_new[:, 2] >= float(land_z_m) - 0.038)
        & (h_norm >= 0.008)
    ) if len(Q_new) else np.zeros(0, dtype=bool)
    n_on_slope = int(np.sum(on_mask))
    norm_rise_m = float(np.percentile(h_norm[on_mask], 90)) if n_on_slope >= 5 else 0.0

    # New points on the table beside the support (below the support plane, at table height, within the drop zone).
    base_pool = pts_pre_m if (pts_pre_m is not None and len(pts_pre_m) >= 40) else P_post
    table_z_est = float(np.percentile(base_pool[:, 2], 5))
    r_fall = max(0.12, 0.5 * float(held_len_major_m) + 0.02)
    fallen_mask = (
        (Q_new[:, 2] <= table_z_est + 0.085)
        & (Q_new[:, 2] >= table_z_est + 0.026)
        & (h_norm < -0.015)
        & (dxy <= r_fall)
    ) if len(Q_new) else np.zeros(0, dtype=bool)
    n_fallen = int(np.sum(fallen_mask))

    ok_on_slope = (n_on_slope >= 18) and (norm_rise_m >= 0.018) and (n_fallen < max(30, int(0.30 * n_on_slope)))
    if ok_on_slope:
        med_on = np.median(Q_new[on_mask], axis=0)
        delta_cm = _fmt_vec_cm(med_on - target_xyz)
        # Footprint test: the object's points, projected onto the support plane, lie within the support's measured
        # extent (downhill span u_down_lo..u_down_hi, level span u_lvl_span) with a 3 cm margin.
        med_proj = med_on - float((med_on - p0) @ n) * n
        s_ctr = np.asarray(slope_info.get("center_xy", ctr), dtype=np.float64)[:2]
        d_dn = np.asarray(slope_info.get("d_down", [1.0, 0.0]), dtype=np.float64)[:2]
        d_dn = d_dn / max(float(np.linalg.norm(d_dn)), 1e-9)
        d_lat = np.array([-d_dn[1], d_dn[0]], dtype=np.float64)
        dn_off_m = float((med_proj[:2] - s_ctr) @ d_dn)
        lat_off_m = abs(float((med_proj[:2] - s_ctr) @ d_lat))
        dn_lo = float(slope_info.get("u_down_lo", -0.035)) - 0.03
        dn_hi = float(slope_info.get("u_down_hi", 0.035)) + 0.03
        lat_max = 0.5 * float(slope_info.get("u_lvl_span", 0.10)) + 0.03
        if dn_off_m < dn_lo or dn_off_m > dn_hi or lat_off_m > lat_max:
            return {
                "ok": False,
                "code": "MISPLACED",
                "occluded": False,
                "inside": False,
                "landed_vs_target_cm": delta_cm,
                "reason": (
                    f"object rests outside the sloped support's footprint "
                    f"(downhill {100.0 * dn_off_m:+.1f} cm, sideways {100.0 * lat_off_m:.1f} cm from its centre)"
                ),
                "n_on_slope": n_on_slope,
                "n_fallen": n_fallen,
            }
        return {
            "ok": True,
            "code": "OK",
            "occluded": False,
            "inside": True,
            "landed_vs_target_cm": delta_cm,
            "reason": f"object rests on sloped support ({n_on_slope} new pts, +{100.0 * norm_rise_m:.1f} cm above its plane)",
            "n_on_slope": n_on_slope,
            "n_fallen": n_fallen,
        }

    if n_fallen >= 8:
        med_fall = np.median(Q_new[fallen_mask], axis=0)
        delta_cm = _fmt_vec_cm(med_fall - target_xyz)
        fall_note = f"new points on the table at ({100.0 * med_fall[0]:.1f}, {100.0 * med_fall[1]:.1f}, {100.0 * med_fall[2]:.1f}) cm"
    else:
        delta_cm = None
        fall_note = f"only {n_on_slope} new points on sloped support"
    return {
        "ok": False,
        "code": "MISPLACED",
        "occluded": False,
        "inside": False,
        "landed_vs_target_cm": delta_cm,
        "reason": f"object is not resting on sloped support after release ({fall_note})",
        "n_on_slope": n_on_slope,
        "n_fallen": n_fallen,
    }


def verify_side_cavity_place_post(
    frames_post: Mapping[str, CameraFrame],
    pts_pre_m: np.ndarray | None,
    cavity_geo: Mapping[str, Any],
    *,
    est_release_obj_xy_m: Sequence[float] | None,
    tcp_z_post_m: float,
    tcp_xyz_post_m: Sequence[float] | None = None,
    door_hinge_xy_m: Sequence[float] | None = None,
    wrist_cam_name: str | None = None,
    arm_links_m: Any | None,
    camera_order: Sequence[str],
) -> dict[str, Any]:
    """Honest R1 verification for side-opening closed-roof containers (e.g. microwave)."""
    open_c = np.asarray(cavity_geo["opening_center_xy"], dtype=np.float64)[:2]
    target_xy = np.asarray(cavity_geo["cavity_target_xy"], dtype=np.float64)[:2]
    n_in = np.asarray(cavity_geo["n_in"], dtype=np.float64)[:2]
    e_lat = np.asarray(cavity_geo["e_lat"], dtype=np.float64)[:2]
    floor = float(cavity_geo["floor_z_m"])
    top = float(cavity_geo["top_z_m"])
    open_w = float(cavity_geo["opening_width_m"])
    half_lat = 0.55 * open_w + 0.015
    target_xyz = np.array([target_xy[0], target_xy[1], floor + 0.03], dtype=np.float64)

    # Subtract `P_post - P_pre` STRICTLY on static camera(s) matching `pts_pre_m` (`camera_order`) so newly-revealed
    # side walls from the moved wrist camera are never miscounted as exterior fallen objects!
    P_post, cam_counts = collect_scene_points(
        frames_post,
        camera_order=camera_order,
        center_xy_m=open_c,
        radius_m=0.44,
        z_min_m=floor - 0.14,
        z_max_m=top + 0.14,
        arm_links_m=arm_links_m,
    )
    Q_new = new_points_vs_pre(P_post, pts_pre_m, tol_m=0.015)

    # Filter out unmasked open gripper fingertips around post-withdrawal TCP pose
    if len(Q_new) and tcp_xyz_post_m is not None:
        tx, ty, tz = float(tcp_xyz_post_m[0]), float(tcp_xyz_post_m[1]), float(tcp_xyz_post_m[2])
        hand_ghost = (np.hypot(Q_new[:, 0] - tx, Q_new[:, 1] - ty) <= 0.115) & (Q_new[:, 2] >= tz - 0.110)
        Q_new = Q_new[~hand_ghost]

    s_in = (Q_new[:, :2] - open_c) @ n_in if len(Q_new) else np.zeros(0, dtype=np.float64)
    s_lat = (Q_new[:, :2] - open_c) @ e_lat if len(Q_new) else np.zeros(0, dtype=np.float64)

    # Filter out slight open-door hinge deflection laterally on the hinge side (tall vertical door leaf > 10.5 cm Z span)
    not_door_leaf = np.ones(len(Q_new), dtype=bool)
    if len(Q_new) and door_hinge_xy_m is not None:
        h_xy = np.asarray(door_hinge_xy_m, dtype=np.float64)[:2]
        h_sgn = 1.0 if float((h_xy - open_c) @ e_lat) >= 0.0 else -1.0
        hinge_side = (s_lat * h_sgn >= 0.12 * open_w) & (s_in < 0.020)
        if int(np.sum(hinge_side)) >= 12:
            z_sp_h = float(np.percentile(Q_new[hinge_side, 2], 95) - np.percentile(Q_new[hinge_side, 2], 5))
            if z_sp_h >= 0.105:
                not_door_leaf = ~hinge_side
            else:
                not_door_leaf = ~((s_lat * h_sgn >= 0.45 * open_w) & (s_in < 0.015))
        else:
            not_door_leaf = ~((s_lat * h_sgn >= 0.45 * open_w) & (s_in < 0.015))

    min_in_depth_m = max(0.042, 0.25 * float(cavity_geo["cavity_depth_m"]))
    in_mask = (
        (s_in >= min_in_depth_m)
        & (np.abs(s_lat) <= half_lat)
        & (Q_new[:, 2] >= floor + 0.005)
        & (Q_new[:, 2] <= top - 0.012)
    ) if len(Q_new) else np.zeros(0, dtype=bool)

    out_mask = (
        not_door_leaf
        & (np.linalg.norm(Q_new[:, :2] - open_c, axis=1) <= 0.34)
        & (
            ((s_in < 0.025) & (np.abs(s_lat) <= half_lat + 0.07) & (Q_new[:, 2] >= max(0.015, floor - 0.08)) & (Q_new[:, 2] <= top - 0.005))
            | ((s_in >= -0.02) & (np.abs(s_lat) <= half_lat + 0.06) & (Q_new[:, 2] > top + 0.006))
        )
    ) if len(Q_new) else np.zeros(0, dtype=bool)

    n_inside = int(np.sum(in_mask))
    n_outside = int(np.sum(out_mask))
    del wrist_cam_name

    est_s_in_m: float | None = None
    if est_release_obj_xy_m is not None:
        rel_xy = np.asarray(est_release_obj_xy_m, dtype=np.float64)[:2]
        est_s_in_m = float((rel_xy - open_c) @ n_in)

    deep_release = est_s_in_m is not None and est_s_in_m >= (min_in_depth_m + 0.035)
    out_hi_n = 180 if deep_release else 35
    out_lo_n = 90 if deep_release else 18
    clearly_outside = (n_outside >= out_hi_n) or ((n_outside >= out_lo_n) and (n_outside > n_inside))
    short_release = (n_inside < 16) and (est_s_in_m is None or est_s_in_m < min_in_depth_m)

    if clearly_outside or short_release:
        if n_outside >= 8:
            med_out = np.median(Q_new[out_mask], axis=0)
            delta_cm = _fmt_vec_cm(med_out - target_xyz)
            loc_s = f"observed outside cavity at ({100.0 * med_out[0]:.1f}, {100.0 * med_out[1]:.1f}, {100.0 * med_out[2]:.1f}) cm"
        elif est_release_obj_xy_m is not None:
            rel3 = np.array([est_release_obj_xy_m[0], est_release_obj_xy_m[1], floor], dtype=np.float64)
            delta_cm = _fmt_vec_cm(rel3 - target_xyz)
            loc_s = f"release depth {100.0 * (est_s_in_m or 0.0):.1f} cm stopped short of cavity interior ({100.0 * min_in_depth_m:.1f} cm min)"
        else:
            delta_cm = None
            loc_s = "object did not enter container cavity"
        return {
            "ok": False,
            "code": "MISPLACED",
            "occluded": False,
            "inside": False,
            "landed_vs_target_cm": delta_cm,
            "reason": f"object landed outside side-opening cavity ({loc_s})",
            "n_inside": n_inside,
            "n_outside": n_outside,
            "cams": cam_counts,
        }

    if n_inside >= 14:
        med_in = np.median(Q_new[in_mask], axis=0)
        delta_cm = _fmt_vec_cm(med_in - target_xyz)
        return {
            "ok": True,
            "code": "OK",
            "occluded": False,
            "inside": True,
            "landed_vs_target_cm": delta_cm,
            "reason": f"object confirmed inside side cavity ({n_inside} interior depth pts seen)",
            "n_inside": n_inside,
            "n_outside": n_outside,
            "cams": cam_counts,
        }

    # Deep inside closed-roof cavity where camera line-of-sight is blocked by roof/walls:
    # Rule R1 / Audit 2.1(c): NEVER claim OK when interior result cannot be seen!
    depth_cm = round(100.0 * float(est_s_in_m or 0.0), 1)
    cav_cm = round(100.0 * float(cavity_geo["cavity_depth_m"]), 1)
    return {
        "ok": False,
        "code": "UNVERIFIED",
        "occluded": True,
        "inside": None,
        "landed_vs_target_cm": None,
        "reason": (
            f"gripper opened {depth_cm:.1f} cm inside {cav_cm:.1f} cm cavity, but interior is occluded from cameras "
            f"({n_inside} interior pts, {n_outside} exterior pts seen)"
        ),
        "n_inside": n_inside,
        "n_outside": n_outside,
        "cams": cam_counts,
    }


def verify_flat_or_open_place_post(
    frames_post: Mapping[str, CameraFrame],
    pts_pre_m: np.ndarray | None,
    target_center_xy_m: Sequence[float],
    land_z_m: float,
    *,
    rel: str,
    region_radius_m: float,
    held_height_m: float,
    tcp_z_post_m: float,
    is_concave_dish: bool = False,
    container_roof_z_m: float | None = None,
    has_closed_roof: bool = False,
    arm_links_m: Any | None = None,
    camera_order: Sequence[str],
) -> dict[str, Any]:
    """KD-Tree `P_post - P_pre` verification for flat `rel='on'` and open-top / drawer `rel='in'`."""
    ctr = np.asarray(target_center_xy_m, dtype=np.float64)[:2]
    lz = float(land_z_m)
    r_reg = max(0.045 if is_concave_dish else 0.055, float(region_radius_m))
    z_ceil = float(tcp_z_post_m) - 0.026
    target_xyz = np.array([ctr[0], ctr[1], lz + 0.5 * float(held_height_m)], dtype=np.float64)

    P_post, cam_counts = collect_scene_points(
        frames_post,
        camera_order=camera_order,
        center_xy_m=ctr,
        radius_m=max(0.32, r_reg + 0.18),
        z_min_m=lz - 0.25,
        z_max_m=z_ceil,
        arm_links_m=arm_links_m,
    )
    Q_new = new_points_vs_pre(P_post, pts_pre_m, tol_m=0.013)
    if len(Q_new):
        Q_new = Q_new[Q_new[:, 2] < z_ceil]

    # Guard against closed-roof false-inside when rel='in'
    if rel == "in" and has_closed_roof and container_roof_z_m is not None and len(Q_new):
        dxy_all = np.linalg.norm(Q_new[:, :2] - ctr, axis=1)
        roof_mask = (dxy_all <= r_reg + 0.04) & (Q_new[:, 2] >= float(container_roof_z_m) - 0.008)
        if int(np.sum(roof_mask)) >= 25:
            med_roof = np.median(Q_new[roof_mask], axis=0)
            return {
                "ok": False,
                "code": "MISPLACED",
                "occluded": False,
                "inside": False,
                "landed_vs_target_cm": _fmt_vec_cm(med_roof - target_xyz),
                "reason": f"object landed on top of closed roof (z={100.0 * med_roof[2]:.1f} cm) instead of inside container",
                "cams": cam_counts,
            }

    dxy = np.linalg.norm(Q_new[:, :2] - ctr, axis=1) if len(Q_new) else np.zeros(0, dtype=np.float64)
    z_min_in = (lz - 0.025) if rel == "in" else (lz + 0.014 if float(held_height_m) >= 0.030 else lz - 0.008)
    z_max_in = lz + max(0.06, float(held_height_m) + 0.05)
    in_mask = (dxy <= r_reg) & (Q_new[:, 2] >= z_min_in) & (Q_new[:, 2] <= z_max_in) if len(Q_new) else np.zeros(0, dtype=bool)
    out_mask = (~in_mask) if len(Q_new) else np.zeros(0, dtype=bool)

    n_in = int(np.sum(in_mask))
    n_out = int(np.sum(out_mask))

    if n_in >= 12:
        if rel == "on":
            near_mask = (dxy <= r_reg + 0.08) & (Q_new[:, 2] >= lz - 0.006) & (Q_new[:, 2] <= z_max_in + 0.04)
            n_near = int(np.sum(near_mask))
            if n_near >= 16:
                near_pts = Q_new[near_mask]
                med_near = np.median(near_pts, axis=0)
                # For circular cups/bowls with side handles, fit top-rim circle when available so handle points
                # do not bias the body center estimate; enforce tight flat-well seating on concave dishes (Audit 3.1).
                body_xy = med_near[:2].copy()
                z92 = float(np.percentile(near_pts[:, 2], 92))
                top_band = near_pts[near_pts[:, 2] >= z92 - 0.014]
                if len(top_band) >= 14:
                    c_fit = ransac_circle(top_band[:, :2], rmin_m=0.022, rmax_m=0.068)
                    if c_fit is not None and float(c_fit["coverage_deg"]) >= 170.0 and float(c_fit["share"]) >= 0.35:
                        c_xy = np.asarray(c_fit["center"], dtype=np.float64)
                        # Sanity reference: the rim band's own centroid. The median of all new points leans toward
                        # the camera (only the near wall is seen), by up to the object's radius.
                        band_ctr = np.mean(top_band[:, :2], axis=0)
                        if float(np.linalg.norm(c_xy - band_ctr)) <= max(0.028, 0.6 * float(c_fit["radius"])):
                            body_xy = c_xy
                in_frac = float(n_in) / float(n_near)
                off_xy_m = float(np.linalg.norm(body_xy - ctr))
                max_off_m = 0.019 if is_concave_dish else (r_reg * 0.82)
                if (in_frac < 0.42 and off_xy_m > r_reg * 0.50) or off_xy_m > max_off_m:
                    est3 = np.array([body_xy[0], body_xy[1], float(med_near[2])], dtype=np.float64)
                    return {
                        "ok": False,
                        "code": "MISPLACED",
                        "occluded": False,
                        "inside": False,
                        "landed_vs_target_cm": _fmt_vec_cm(est3 - target_xyz),
                        "reason": (
                            f"object landed {100.0 * off_xy_m:.1f} cm off target support center "
                            f"(resting on outer rim; max well offset {100.0 * max_off_m:.1f} cm)"
                        ),
                        "cams": cam_counts,
                    }
        med_in = np.median(Q_new[in_mask], axis=0)
        delta_cm = _fmt_vec_cm(med_in - target_xyz)
        if rel == "in":
            # Seated check: if a quarter of the object's new points lie above the height its top would have when
            # standing on the container floor, it rests on the rim or on something else, not inside.
            z25 = float(np.percentile(Q_new[in_mask][:, 2], 25))
            seat_top = lz + float(held_height_m)
            if z25 > seat_top + 0.008:
                return {
                    "ok": False,
                    "code": "MISPLACED",
                    "occluded": False,
                    "inside": False,
                    "landed_vs_target_cm": delta_cm,
                    "reason": (
                        f"object rests {100.0 * (z25 - seat_top):.1f} cm higher than it would standing on the container "
                        f"floor (on the rim or on another object, not inside)"
                    ),
                    "cams": cam_counts,
                }
        return {
            "ok": True,
            "code": "OK",
            "occluded": False,
            "inside": True,
            "landed_vs_target_cm": delta_cm,
            "reason": f"object confirmed at target ({n_in} new object pts in region)",
            "cams": cam_counts,
        }

    # Check if object clearly landed outside target region or fell onto table below
    if n_out >= 18:
        med_out = np.median(Q_new[out_mask], axis=0)
        delta_cm = _fmt_vec_cm(med_out - target_xyz)
        return {
            "ok": False,
            "code": "MISPLACED",
            "occluded": False,
            "inside": False,
            "landed_vs_target_cm": delta_cm,
            "reason": (
                f"object landed outside target region at "
                f"({100.0 * med_out[0]:.1f}, {100.0 * med_out[1]:.1f}, {100.0 * med_out[2]:.1f}) cm"
            ),
            "cams": cam_counts,
        }

    # Check whether target region itself is visible in P_post or occluded (e.g. inside drawer under shelf)
    # Rule R1 / Audit 2.1(b): NEVER claim OK when target is occluded, and report exact exterior point count!
    dxy_post = np.linalg.norm(P_post[:, :2] - ctr, axis=1) if len(P_post) else np.zeros(0, dtype=np.float64)
    n_vis_target = int(np.sum((dxy_post <= r_reg) & (P_post[:, 2] >= lz - 0.02)))
    if n_vis_target < 20:
        return {
            "ok": False,
            "code": "UNVERIFIED",
            "occluded": True,
            "inside": None,
            "landed_vs_target_cm": None,
            "reason": (
                f"released at target, but landing region is occluded from cameras "
                f"({n_vis_target} target depth pts, {n_out} exterior diff pts)"
            ),
            "cams": cam_counts,
        }

    # Fallback static rise check for tiny/thin objects (< 1.8 cm) when P_pre had partial arm shadow
    if n_vis_target >= 20:
        patch = P_post[(dxy_post <= min(r_reg, 0.065)) & (P_post[:, 2] >= lz - 0.015)]
        if len(patch) >= 15:
            rise_m = float(np.percentile(patch[:, 2], 95)) - lz
            if float(held_height_m) < 0.022 and rise_m >= 0.006:
                med_p = np.median(patch, axis=0)
                return {
                    "ok": True,
                    "code": "OK",
                    "occluded": False,
                    "inside": True,
                    "landed_vs_target_cm": _fmt_vec_cm(med_p - target_xyz),
                    "reason": f"thin object present on target surface (+{100.0 * rise_m:.1f} cm rise)",
                    "cams": cam_counts,
                }

    return {
        "ok": False,
        "code": "MISPLACED",
        "occluded": False,
        "inside": False,
        "landed_vs_target_cm": None,
        "reason": "target region is visible in camera depth, but placed object is not resting there",
        "cams": cam_counts,
    }


# ---------------------------------------------------------------------------
# 3. Articulate Post-Checks (`turn`, `open`, `close` -> `OK` vs `NO_EFFECT` / `STOPPED`)
# ---------------------------------------------------------------------------


def measure_rotary_bar_rgbd(
    frames: Mapping[str, CameraFrame],
    center_xy_m: Sequence[float],
    *,
    camera_order: Sequence[str],
    z_ceil_m: float | None = None,
    arm_links_m: Any | None = None,
    patch_radius_m: float = 0.052,
    surround_inner_m: float = 0.055,
    surround_outer_m: float = 0.110,
    bar_slice_m: float = 0.014,
) -> dict[str, Any]:
    """Measure local 3D height relief and rotary bar orientation in `[0, 180)` deg from RGB-D."""
    ctr = np.asarray(center_xy_m, dtype=np.float64)[:2]
    P_near, cam_counts = collect_scene_points(
        frames,
        camera_order=camera_order,
        center_xy_m=ctr,
        radius_m=surround_outer_m,
        z_max_m=z_ceil_m,
        arm_links_m=arm_links_m,
        stride=1,
    )
    if len(P_near) < 20:
        return {"seen": False, "n_pts": int(len(P_near)), "cams": cam_counts}

    dxy = np.linalg.norm(P_near[:, :2] - ctr, axis=1)
    core = P_near[dxy <= patch_radius_m]
    inner_core = P_near[dxy <= 0.022]
    mid_ring = P_near[(dxy >= 0.032) & (dxy <= 0.068)]
    ring = P_near[(dxy >= surround_inner_m) & (dxy <= surround_outer_m)]
    if len(core) < 12:
        return {"seen": False, "n_pts": int(len(core)), "cams": cam_counts}

    top = float(np.percentile(core[:, 2], 97))
    base = float(np.percentile(ring[:, 2], 20)) if len(ring) >= 15 else float(np.percentile(core[:, 2], 10))
    relief = top - base
    if len(inner_core) >= 6 and len(mid_ring) >= 8:
        center_prominence = float(np.percentile(inner_core[:, 2], 95)) - float(np.percentile(mid_ring[:, 2], 75))
    else:
        center_prominence = relief
    bar = core[core[:, 2] >= top - bar_slice_m]
    if len(bar) < 12:
        return {
            "seen": True,
            "valid_bar": False,
            "top_m": round(top, 4),
            "base_m": round(base, 4),
            "relief_m": round(relief, 4),
            "center_prominence_m": round(center_prominence, 4),
            "cams": cam_counts,
        }
    pc = pca_xy(bar[:, :2])
    maj = np.asarray(pc["major"], dtype=np.float64)
    ang_180 = float(math.degrees(math.atan2(float(maj[1]), float(maj[0]))) % 180.0)
    len_maj = float(pc["len_major"])
    len_min = max(1e-4, float(pc["len_minor"]))
    return {
        "seen": True,
        "valid_bar": True,
        "top_m": round(top, 4),
        "base_m": round(base, 4),
        "relief_m": round(relief, 4),
        "center_prominence_m": round(center_prominence, 4),
        "len_major_cm": round(100.0 * len_maj, 2),
        "len_minor_cm": round(100.0 * len_min, 2),
        "aspect": round(len_maj / len_min, 2),
        "axis_deg_180": round(ang_180, 2),
        "cams": cam_counts,
    }


def axis_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    d = abs(float(a_deg) - float(b_deg)) % 180.0
    return min(d, 180.0 - d)


def verify_open_rgbd_post(
    frames_post: Mapping[str, CameraFrame],
    pts_pre_m: np.ndarray,
    *,
    mechanism_kind: str,
    handle_start_xyz_m: Sequence[float],
    out_dir_xy: Sequence[float],
    hand_travel_m: float,
    hand_turn_deg: float,
    requested_amount: float | None,
    box_info: Mapping[str, Any] | None,
    arm_links_m: Any | None,
    camera_order: Sequence[str],
) -> dict[str, Any]:
    """Observable RGB-D post-check for `articulate(action='open')` (sliding drawer or hinged door)."""
    h0 = np.asarray(handle_start_xyz_m, dtype=np.float64)
    u_out = np.asarray(out_dir_xy, dtype=np.float64)[:2]
    u_out = u_out / max(float(np.linalg.norm(u_out)), 1e-9)

    P_post, _ = collect_scene_points(
        frames_post,
        camera_order=camera_order,
        center_xy_m=h0[:2] + u_out * 0.08,
        radius_m=0.42,
        z_min_m=max(-0.02, float(h0[2]) - 0.16),
        z_max_m=float(h0[2]) + 0.22,
        arm_links_m=arm_links_m,
    )
    Q_new = new_points_vs_pre(P_post, pts_pre_m, tol_m=0.018)

    if mechanism_kind == "slide":
        if len(P_post) < 20:
            return {
                "ok": False,
                "code": "UNVERIFIED",
                "occluded": True,
                "moved_cm": None,
                "reason": "drawer region is occluded from cameras after pull",
            }
        # Rule R1 / Audit 2.1(f): measure drawer displacement strictly from 3D camera depth inside the drawer pull-out
        # corridor around `h0` (so foreground table objects 25 cm away never inflate `front_pre`!).
        u_perp = np.array([-u_out[1], u_out[0]], dtype=np.float64)
        if len(pts_pre_m):
            rel_pre = pts_pre_m[:, :2] - h0[:2]
            s_all_pre = rel_pre @ u_out
            lat_pre = np.abs(rel_pre @ u_perp)
            m_pre = (
                (pts_pre_m[:, 2] >= float(h0[2]) - 0.060)
                & (pts_pre_m[:, 2] <= float(h0[2]) + 0.060)
                & (lat_pre <= 0.12)
                & (s_all_pre >= -0.04)
                & (s_all_pre <= 0.035)
            )
            front_pre = float(np.percentile(s_all_pre[m_pre], 95)) if int(np.sum(m_pre)) >= 10 else 0.0
        else:
            front_pre = 0.0

        if len(Q_new):
            rel_new = Q_new[:, :2] - h0[:2]
            s_all_new = rel_new @ u_out
            lat_new = np.abs(rel_new @ u_perp)
            m_new = (
                (Q_new[:, 2] >= float(h0[2]) - 0.065)
                & (Q_new[:, 2] <= float(h0[2]) + 0.065)
                & (lat_new <= 0.14)
                & (s_all_new >= 0.015)
                & (s_all_new <= 0.28)
            )
            Q_band = Q_new[m_new]
        else:
            Q_band = Q_new

        if len(Q_band) >= 14:
            s_new = (Q_band[:, :2] - h0[:2]) @ u_out
            moved_m = max(0.0, float(np.percentile(s_new, 92)) - max(0.0, front_pre))
        else:
            # Check if drawer pull-out corridor itself is occluded in `P_post`
            rel_post = (P_post[:, :2] - h0[:2]) if len(P_post) else np.zeros((0, 2), dtype=np.float64)
            in_corr = (
                (P_post[:, 2] >= float(h0[2]) - 0.060)
                & (P_post[:, 2] <= float(h0[2]) + 0.060)
                & (np.abs(rel_post @ u_perp) <= 0.12)
                & ((rel_post @ u_out) >= -0.02)
                & ((rel_post @ u_out) <= 0.22)
            ) if len(P_post) else np.zeros(0, dtype=bool)
            if int(np.sum(in_corr)) < 18:
                return {
                    "ok": False,
                    "code": "UNVERIFIED",
                    "occluded": True,
                    "moved_cm": None,
                    "reason": "drawer pull-out corridor is occluded from cameras",
                }
            moved_m = 0.0
        del hand_travel_m

        moved_cm = round(100.0 * moved_m, 1)
        min_full_cm = (float(requested_amount) * 0.70) if requested_amount is not None else 10.5
        if moved_cm < 1.8:
            return {
                "ok": False,
                "code": "NO_EFFECT",
                "moved_cm": moved_cm,
                "reason": f"drawer did not move in camera depth (moved {moved_cm:.1f} cm)",
            }
        if moved_cm < min_full_cm:
            return {
                "ok": False,
                "code": "STOPPED",
                "moved_cm": moved_cm,
                "reason": f"drawer opened only {moved_cm:.1f} cm before stopping/slipping (target >= {min_full_cm:.1f} cm)",
            }
        return {
            "ok": True,
            "code": "OK",
            "moved_cm": moved_cm,
            "reason": f"drawer opened {moved_cm:.1f} cm in camera depth",
        }

    # Hinged door (Rule R1 / Audit 2.1: never substitute hand_turn_deg when door angle cannot be seen!)
    del hand_turn_deg
    if len(P_post) < 25:
        return {
            "ok": False,
            "code": "UNVERIFIED",
            "occluded": True,
            "moved_deg": None,
            "reason": "door region is occluded from cameras after pull",
        }
    obs_deg: float | None = None
    if box_info is not None and len(P_post) >= 40:
        d_post = detect_open_door_3d(box_info, P_post)
        if d_post is not None:
            obs_deg = abs(float(d_post["turn_deg"]))
    if obs_deg is None:
        if len(Q_new) >= 35:
            return {
                "ok": False,
                "code": "UNVERIFIED",
                "occluded": True,
                "moved_deg": None,
                "reason": "scene depth changed near door, but open door leaf angle could not be measured",
            }
        return {
            "ok": False,
            "code": "NO_EFFECT",
            "moved_deg": 0.0,
            "reason": "door did not open in camera depth (0.0 deg)",
        }
    moved_deg = round(obs_deg, 1)
    min_deg = (float(requested_amount) * 0.70) if requested_amount is not None else 55.0
    if moved_deg < 8.0:
        return {
            "ok": False,
            "code": "NO_EFFECT",
            "moved_deg": moved_deg,
            "reason": f"door did not open in camera depth ({moved_deg:.1f} deg)",
        }
    if moved_deg < min_deg:
        return {
            "ok": False,
            "code": "STOPPED",
            "moved_deg": moved_deg,
            "reason": f"door opened only {moved_deg:.1f} deg before stopping (target >= {min_deg:.0f} deg)",
        }
    return {
        "ok": True,
        "code": "OK",
        "moved_deg": moved_deg,
        "reason": f"door opened {moved_deg:.1f} deg in camera depth",
    }


def verify_close_rgbd_post(
    frames_post: Mapping[str, CameraFrame],
    pts_pre_m: np.ndarray,
    *,
    part_kind: str,
    center_xy_m: Sequence[float],
    z_range_m: tuple[float, float],
    push_dir_xy: Sequence[float],
    hand_pushed_m: float,
    box_info: Mapping[str, Any] | None,
    pre_door_deg: float | None,
    drawer_z_band_m: tuple[float, float] | None = None,
    handle_xy_m: Sequence[float] | None = None,
    expected_travel_m: float | None = None,
    arm_links_m: Any | None,
    camera_order: Sequence[str],
) -> dict[str, Any]:
    """Observable RGB-D post-check for `articulate(action='close')` (sliding drawer or hinged door)."""
    ctr = np.asarray(center_xy_m, dtype=np.float64)[:2]
    P_post, _ = collect_scene_points(
        frames_post,
        camera_order=camera_order,
        center_xy_m=ctr,
        radius_m=0.44,
        z_min_m=z_range_m[0] - 0.05,
        z_max_m=z_range_m[1] + 0.06,
        arm_links_m=arm_links_m,
    )
    if len(P_post) < 25:
        return {
            "ok": False,
            "code": "UNVERIFIED",
            "occluded": True,
            "reason": f"{part_kind} region is occluded from cameras after push",
        }
    # Points of the previously open door/drawer that disappeared when pushed shut
    Q_vanished = new_points_vs_pre(pts_pre_m, P_post, tol_m=0.018)

    if part_kind == "door":
        post_door = detect_open_door_3d(box_info, P_post) if (box_info is not None and len(P_post) >= 40) else None
        post_deg = abs(float(post_door["turn_deg"])) if post_door is not None else 0.0
        start_deg = float(pre_door_deg) if pre_door_deg is not None else 75.0
        moved_deg = round(max(0.0, start_deg - post_deg) if len(Q_vanished) >= 25 else 0.0, 1)
        if len(Q_vanished) < 25:
            return {
                "ok": False,
                "code": "NO_EFFECT",
                "moved_deg": 0.0,
                "reason": f"door did not move in camera depth (still stands ~{max(post_deg, start_deg):.0f} deg open)",
            }
        if post_door is not None and post_deg > 5.0:
            return {
                "ok": False,
                "code": "STOPPED",
                "moved_deg": moved_deg,
                "reason": f"door moved {moved_deg:.0f} deg but remains ~{post_deg:.0f} deg ajar",
            }
        if start_deg >= 35.0 and float(hand_pushed_m) < 0.10:
            return {
                "ok": False,
                "code": "STOPPED",
                "moved_deg": round(min(moved_deg, 25.0), 1),
                "reason": "door sweep stopped short before latching shut",
            }
        return {
            "ok": True,
            "code": "OK",
            "moved_deg": max(moved_deg, round(start_deg, 1)),
            "reason": "door closed flush in camera depth",
        }

    # Sliding drawer close (Rule R1 / Audit 2.1e: measure strictly from 3D point cloud displacement, never hand travel!)
    del hand_pushed_m
    d_in = np.asarray(push_dir_xy, dtype=np.float64)[:2]
    d_in = d_in / max(float(np.linalg.norm(d_in)), 1e-9)
    n_out = -d_in
    lat_axis = np.array([-n_out[1], n_out[0]], dtype=np.float64)
    ref_xy = np.asarray(handle_xy_m, dtype=np.float64)[:2] if handle_xy_m is not None else ctr
    max_s_from_ctr = float((ref_xy - ctr) @ n_out) + 0.085 if handle_xy_m is not None else 0.42
    z_lo_d, z_hi_d = drawer_z_band_m if drawer_z_band_m is not None else z_range_m

    def _corridor(pts: np.ndarray) -> np.ndarray:
        if not len(pts):
            return pts
        m = (
            (pts[:, 2] >= z_lo_d)
            & (pts[:, 2] <= z_hi_d)
            & (np.abs((pts[:, :2] - ref_xy) @ lat_axis) <= 0.16)
            & (((pts[:, :2] - ctr) @ n_out) <= max_s_from_ctr + 0.04)
        )
        return pts[m]

    pre_band = _corridor(pts_pre_m)
    post_band = _corridor(P_post)
    van_band = _corridor(Q_vanished)
    if len(post_band) < 15:
        return {
            "ok": False,
            "code": "UNVERIFIED",
            "occluded": True,
            "moved_cm": None,
            "reason": "drawer front band is occluded from cameras after push",
        }
    s_pre = (pre_band[:, :2] - ctr) @ n_out if len(pre_band) else np.zeros(0, dtype=np.float64)
    s_post = (post_band[:, :2] - ctr) @ n_out if len(post_band) else np.zeros(0, dtype=np.float64)
    out_pre = float(np.percentile(s_pre, 97)) if len(s_pre) >= 15 else 0.0
    out_post = float(np.percentile(s_post, 97)) if len(s_post) >= 15 else out_pre
    obs_in_m = max(0.0, out_pre - out_post) if len(van_band) >= 6 else 0.0
    moved_cm = round(100.0 * obs_in_m, 1)
    if moved_cm < 2.0:
        return {
            "ok": False,
            "code": "NO_EFFECT",
            "moved_cm": moved_cm,
            "reason": f"drawer did not move inward in camera depth (moved {moved_cm:.1f} cm)",
        }
    if expected_travel_m is not None and float(expected_travel_m) >= 0.05 and obs_in_m < max(0.025, 0.72 * float(expected_travel_m)):
        rem_cm = round(100.0 * max(0.005, float(expected_travel_m) - obs_in_m), 1)
        return {
            "ok": False,
            "code": "STOPPED",
            "moved_cm": moved_cm,
            "reason": f"drawer moved inward {moved_cm:.1f} cm in camera depth but remains ~{rem_cm:.1f} cm ajar",
        }
    return {
        "ok": True,
        "code": "OK",
        "moved_cm": moved_cm,
        "reason": f"drawer moved inward {moved_cm:.1f} cm in camera depth",
    }
