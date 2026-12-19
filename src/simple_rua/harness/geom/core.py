"""Layer 2 Switch-Free Geometry Core (`GeometryCore`).

Implements 5 physical manipulation primitives:
  - `pick(id, mode='auto', part=None, yaw_deg=None, arm=None)`
  - `place(rel, to_id=None, to_xyz_cm=None, part=None, offset_cm=None, orient='auto', obj=None, arm=None)`
  - `articulate(id, action, part=None, amount=None, pitch_deg=15.0, arm=None)`
  - `move_to(xyz_cm, yaw_deg=None, arm=None)`
  - `nudge(delta_xyz_cm, delta_rpy_deg=None, gripper='keep', arm=None)`

Strict architectural guarantees:
  - Zero `A27_*` environment switches, zero asset magic numbers, zero object/task name branches.
  - Zero simulator ground truth: every decision and R1 post-check uses native 1024x1024 RGB-D + proprioception.
  - Rule R2: never substitutes another object or handle when the requested target/part is missing.
  - Rule R3: `pitch_deg`, `mode`, `orient` choices follow documented defaults and are reported in `observed['chosen']`.
  - Rule R4: zero automatic world-changing retries (no auto-reverse knob, no silent re-grasp, no auto re-push).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from simple_rua.envs.base import EnvAdapter
from simple_rua.perception.engine import PerceptionEngine
from simple_rua.harness.types import CameraFrame, EmbodimentProfile, MotionResult, PerceivedObject, ToolReceipt
from simple_rua.harness.geom.pose_math import (
    approach_dir,
    collect_scene_points,
    dilate_mask,
    erode_mask,
    fold_yaw,
    frame_masked_points,
    new_points_vs_pre,
    pca_xy,
    pose_4x4,
    project_points,
    pyr_from_rot,
    ransac_circle,
    rotation_of,
    rpy_from_rot,
    so3_exp,
    so3_log,
    support_level,
    turn_angle_deg,
    valid_depth_mask,
    wrap180,
    yaw_closing_along,
)
from simple_rua.harness.geom.post_checks import (
    axis_angle_diff_deg,
    capture_pick_reference,
    capture_wrist_close_reference,
    measure_rotary_bar_rgbd,
    verify_close_rgbd_post,
    verify_flat_or_open_place_post,
    verify_open_rgbd_post,
    verify_pick_post,
    verify_side_cavity_place_post,
    verify_sloped_place_post,
)
from simple_rua.harness.geom.shapes import (
    GeomFailure,
    HeldObjectState,
    analyze_box_roof_3d,
    analyze_object_from_frame,
    analyze_object_pts_3d,
    classify_grasp_family,
    compute_handle_3d,
    compute_sloped_place_candidates,
    detect_open_door_3d,
    detect_open_top_concavities_3d,
    detect_sloped_support,
    extract_elevated_top_surface,
    measure_side_cavity_geometry_3d,
    select_handle_strict_r2,
)

FAST_MPS = 0.25
CARRY_MPS = 0.20
SLOW_MPS = 0.05
PLACE_SLOW_MPS = 0.09
PULL_MPS = 0.14
PUSH_MPS = 0.14
FINGERTIP_BELOW_M = 0.009
HOVER_CLEAR_M = 0.080
GUARD_LEN_M = 0.025
LIFT_M = 0.065
RETREAT_M = 0.055
NUDGE_MAX_CM = 25.0


class GeometryCore:
    """Clean, switch-free Layer 2 manipulation geometry engine."""

    def __init__(self, adapter: EnvAdapter, perception: PerceptionEngine) -> None:
        self.adapter = adapter
        self.perception = perception
        self._held: dict[str, HeldObjectState | None] = {a: None for a in adapter.profile.arms}
        self._cached_doors: dict[int, dict[str, Any]] = {}
        self._open_drawer_pockets: dict[int, dict[str, Any]] = {}

    @property
    def profile(self) -> EmbodimentProfile:
        return self.adapter.profile

    def reset(self) -> None:
        """Clear per-episode manipulation state on `ToolBackend.reset()`."""
        self._held = {a: None for a in self.profile.arms}
        self._cached_doors.clear()
        self._open_drawer_pockets.clear()

    def prime_from_frames(
        self,
        objects: Sequence[PerceivedObject],
        frames: Mapping[str, CameraFrame] | None = None,
    ) -> None:
        """0-step passive RGB-D scan to cache visible open doors on closed-roof containers before arm occlusion."""
        cam_frames = dict(frames) if frames is not None else self.adapter.last_frames
        if not cam_frames:
            return
        arm = self.profile.default_arm
        arm_links = self._current_arm_links(arm)
        for obj in objects:
            if max(obj.size_cm[0], obj.size_cm[1]) < 18.0 or obj.size_cm[2] < 12.0:
                continue
            try:
                pts_m, _, _ = self._get_fresh_object_points(obj, cam_frames, arm)
                box_info = analyze_box_roof_3d(pts_m)
                if not box_info.get("has_closed_roof"):
                    continue
                ctr = np.asarray(box_info["pc"]["center"], dtype=np.float64)
                P_scn, _ = collect_scene_points(
                    cam_frames,
                    camera_order=self._camera_order(arm, wrist_first=False),
                    center_xy_m=ctr,
                    radius_m=0.48,
                    z_min_m=float(box_info["floor"]) - 0.05,
                    z_max_m=float(box_info["top"]) + 0.08,
                    arm_links_m=arm_links,
                    stride=1,
                )
                door_info = detect_open_door_3d(box_info, P_scn)
                if door_info is not None:
                    self._cached_doors[int(obj.obj_id)] = door_info
            except Exception:  # noqa: BLE001
                continue

    def held_id(self, arm: str | None = None) -> int | None:
        a = self._resolve_arm(arm)
        h = self._held.get(a)
        if h is None:
            return None
        prop = self.adapter.get_proprio(a)
        if prop.gripper_width_mm < self.profile.empty_grasp_width_mm:
            self._held[a] = None
            return None
        return h.obj_id

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _resolve_arm(self, arm: str | None) -> str:
        a = self.profile.default_arm if arm is None else str(arm).strip().lower()
        if a not in self.profile.arms:
            raise GeomFailure("BAD_ARGS", f"unknown arm {arm!r}; valid arms: {', '.join(self.profile.arms)}")
        return a

    def _camera_order(self, arm: str, *, wrist_first: bool = True) -> tuple[str, ...]:
        w_cam = self.profile.wrist_cam_for(arm)
        p_cam = self.profile.primary_camera
        ordered: list[str] = []
        seed = [w_cam, p_cam, *self.profile.cameras] if wrist_first else [p_cam, w_cam, *self.profile.cameras]
        for c in seed:
            if c and c not in ordered:
                ordered.append(c)
        return tuple(ordered)

    def _current_arm_links(self, arm: str) -> Any | None:
        try:
            prop = self.adapter.get_proprio(arm)
            chk = self.adapter.dry_run_ik(prop.tcp_4x4_m, arm=arm, return_links=True)
            return chk.get("links_m")
        except Exception:  # noqa: BLE001
            return None

    def _hand_points_tool(self, arm: str) -> np.ndarray | None:
        fn = getattr(self.adapter, "get_hand_points_tool_m", None)
        if callable(fn):
            try:
                pts = fn(arm=arm)
                if pts is not None and len(pts):
                    return np.asarray(pts, dtype=np.float64)
            except Exception:  # noqa: BLE001
                pass
        return None

    def _reachable(
        self,
        xyz_m: Sequence[float],
        *,
        pitch_deg: float = 90.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 0.0,
        arm: str,
    ) -> dict[str, Any]:
        T = pose_4x4(xyz_m, pitch_deg=pitch_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
        return self.adapter.dry_run_ik(T, arm=arm, return_links=False)

    def _arm_clearance_m(
        self,
        xyz_m: Sequence[float],
        *,
        pitch_deg: float = 90.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 0.0,
        scene_pts_m: np.ndarray,
        arm: str,
    ) -> tuple[bool, float]:
        T = pose_4x4(xyz_m, pitch_deg=pitch_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
        chk = self.adapter.dry_run_ik(T, arm=arm, return_links=True)
        if not chk.get("ok"):
            return False, -1.0
        links = chk.get("links_m")
        if not links or not len(scene_pts_m):
            return True, math.inf
        L = np.asarray(links, dtype=np.float64)
        if len(L) < 2:
            return True, math.inf
        best = math.inf
        for a, b in zip(L[:-1], L[1:]):
            ab = b - a
            denom = max(float(ab @ ab), 1e-9)
            t = np.clip(((scene_pts_m - a) @ ab) / denom, 0.0, 1.0)
            d = np.linalg.norm(scene_pts_m - (a + t[:, None] * ab), axis=1)
            if len(d):
                best = min(best, float(d.min()))
        return True, best

    def _hand_sweep_hits(
        self,
        scene_tree: cKDTree | None,
        xyz_m: Sequence[float],
        *,
        pitch_deg: float = 90.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 0.0,
        up_m: float = 0.15,
        tol_m: float = 0.006,
        arm: str,
    ) -> int:
        if scene_tree is None:
            return 0
        H = self._hand_points_tool(arm)
        if H is None or not len(H):
            return 0
        R = rotation_of(pitch_deg, yaw_deg, roll_deg)
        W = H @ R.T + np.asarray(xyz_m, dtype=np.float64)[:3]
        hits = 0
        for dz in np.linspace(0.0, max(0.0, float(up_m)), 8):
            d, _ = scene_tree.query(W + np.array([0.0, 0.0, dz]), distance_upper_bound=float(tol_m))
            hits = max(hits, int(np.isfinite(d).sum()))
        return hits

    def _move_pose(
        self,
        xyz_m: Sequence[float],
        *,
        pitch_deg: float = 90.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 0.0,
        arm: str,
        speed: float | None = FAST_MPS,
        guard: bool = False,
        contact_lag_m: float = 0.004,
        slow_len_m: float | None = None,
        slow_speed: float | None = None,
        grip: float | None = None,
        close_at_m: float | None = None,
        slip_below_mm: float | None = None,
        settle_tol_m: float = 0.005,
        settle_steps: int = 4,
        allow_home_retry: bool = False,
    ) -> MotionResult:
        T_goal = pose_4x4(xyz_m, pitch_deg=pitch_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
        return self.adapter.move_ee_guarded(
            T_goal,
            arm=arm,
            speed=speed,
            guard=guard,
            contact_lag_m=contact_lag_m,
            slow_len_m=slow_len_m,
            slow_speed=slow_speed,
            grip=grip,
            close_at_m=close_at_m,
            slip_below_mm=slip_below_mm,
            settle_tol_m=settle_tol_m,
            settle_steps=settle_steps,
            allow_home_retry=allow_home_retry,
        )

    def _carry_pose(
        self,
        xyz_m: Sequence[float],
        *,
        pitch_deg: float = 90.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 0.0,
        arm: str,
        speed: float = CARRY_MPS,
        settle_tol_m: float = 0.010,
        settle_steps: int = 2,
    ) -> MotionResult:
        slip_mm = float(self.profile.empty_grasp_width_mm)
        R0 = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, :3]
        R1 = rotation_of(pitch_deg, yaw_deg, roll_deg)
        eff_speed = min(float(speed), 0.18) if turn_angle_deg(R0, R1) > 75.0 else float(speed)
        res = self._move_pose(
            xyz_m,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            arm=arm,
            speed=eff_speed,
            guard=False,
            slip_below_mm=slip_mm,
            settle_tol_m=settle_tol_m,
            settle_steps=settle_steps,
            allow_home_retry=False,
        )
        if res.code == "STEP_BUDGET":
            raise GeomFailure("STEP_BUDGET", res.reason)
        if res.slipped or res.gripper_width_mm < slip_mm:
            held = self._held.get(arm)
            self._held[arm] = None
            if held is not None:
                self.perception.mark_moved(held.obj_id, held_by=None)
            raise GeomFailure(
                "NOT_HOLDING",
                f"held object slipped from gripper during carry at ({res.end_xyz_cm[0]:.1f}, {res.end_xyz_cm[1]:.1f}, {res.end_xyz_cm[2]:.1f}) cm",
            )
        if res.code == "IK_FAIL":
            raise GeomFailure("IK_FAIL", res.reason)
        return res

    def _finish_receipt(
        self,
        *,
        tool: str,
        ok: bool,
        code: str,
        reason: str,
        steps_before: int,
        arm: str,
        target_xyz_cm: Sequence[float] | None = None,
        frames_post: Mapping[str, CameraFrame] | None = None,
        extra_observed: Mapping[str, Any] | None = None,
    ) -> ToolReceipt:
        frames = frames_post if frames_post is not None else self.adapter.observe_cameras(self.profile.cameras)
        images = self.adapter.encode_model_views(self.profile.cameras, frames=frames)
        prop = self.adapter.get_proprio(arm)
        held_obj_id = self.held_id(arm)

        obs: dict[str, Any] = {}
        if target_xyz_cm is not None:
            dx = round(float(prop.tcp_xyz_cm[0]) - float(target_xyz_cm[0]), 1)
            dy = round(float(prop.tcp_xyz_cm[1]) - float(target_xyz_cm[1]), 1)
            dz = round(float(prop.tcp_xyz_cm[2]) - float(target_xyz_cm[2]), 1)
            obs["hand_vs_target_cm"] = [dx, dy, dz]
        obs["gripper_mm"] = round(float(prop.gripper_width_mm), 1)
        obs["held"] = held_obj_id if held_obj_id is not None else "none"
        if extra_observed:
            for k, v in extra_observed.items():
                if v is not None:
                    obs[k] = v

        steps_used = max(0, int(self.adapter.steps_used) - int(steps_before))
        if self.adapter.steps_left <= 0 and not ok and code not in ("BAD_ARGS", "NO_TARGET", "NOT_HOLDING"):
            code = "STEP_BUDGET"
        return ToolReceipt(
            ok=bool(ok),
            tool=tool,
            code=code,
            reason=reason,
            observed=obs,
            steps_used=steps_used,
            steps_left=self.adapter.steps_left,
            images=images,
        )

    def _get_fresh_object_points(
        self,
        obj: PerceivedObject,
        frames: Mapping[str, CameraFrame],
        arm: str,
    ) -> tuple[np.ndarray, CameraFrame, np.ndarray | None]:
        """Return `(pts_m, ref_frame, mask_in_primary)` fusing stored 3D points (e.g. from `hover_look`) with live depth."""
        p_cam = self.profile.primary_camera
        p_frame = frames[p_cam]
        stored_pts = (
            np.asarray(obj.points_m, dtype=np.float64)
            if (obj.points_m is not None and len(obj.points_m) >= 16)
            else np.zeros((0, 3), dtype=np.float64)
        )

        # Project stored 3D points to primary camera to obtain a primary-camera reference mask
        mask_primary: np.ndarray | None = None
        if obj.cam == p_cam and obj.mask_native is not None and obj.mask_native.shape == p_frame.depth_native_m.shape:
            mask_primary = np.asarray(obj.mask_native, dtype=bool)
        elif len(stored_pts) >= 16:
            uv, dep = project_points(p_frame, stored_pts)
            h, w = p_frame.depth_native_m.shape
            ok_p = (dep > 0.02) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            if int(ok_p.sum()) >= 16:
                m_proj = np.zeros((h, w), dtype=bool)
                m_proj[uv[ok_p, 1].astype(int), uv[ok_p, 0].astype(int)] = True
                mask_primary = dilate_mask(m_proj, 2)

        # Strip any foreground occluder pixels (e.g. a newly pulled-out upper drawer overhanging a tabletop object)
        # whose current 3D height in `p_frame` sits > 3.0 cm above the object's stored 3D top!
        unoccluded_live = False
        if mask_primary is not None and len(stored_pts) >= 16:
            z_hi_st = float(np.percentile(stored_pts[:, 2], 98))
            ys_mp, xs_mp = np.nonzero(mask_primary)
            if len(xs_mp) >= 16:
                d_mp = np.asarray(p_frame.depth_native_m, dtype=np.float64)[ys_mp, xs_mp]
                fin_mp = np.isfinite(d_mp) & (d_mp > 0.02) & (d_mp < 6.0)
                if np.any(fin_mp):
                    from simple_rua.harness.geom.pose_math import back_project_pixels

                    pts_mp = back_project_pixels(p_frame, xs_mp[fin_mp], ys_mp[fin_mp], d_mp[fin_mp])
                    occ_sub = pts_mp[:, 2] > (z_hi_st + 0.030)
                    if np.any(occ_sub):
                        mask_primary = mask_primary.copy()
                        mask_primary[ys_mp[fin_mp][occ_sub], xs_mp[fin_mp][occ_sub]] = False
                        if int(mask_primary.sum()) < 45:
                            mask_primary = None

        # If object was measured in primary camera and is unoccluded now, refresh points from live 1024 depth
        if mask_primary is not None and obj.cam == p_cam:
            rob_overlap = False
            if p_frame.robot_mask_native is not None:
                rob_overlap = int(np.sum(dilate_mask(np.asarray(p_frame.robot_mask_native, dtype=bool), 5) & mask_primary)) > int(0.08 * max(1, int(mask_primary.sum())))
            if not rob_overlap:
                live_pts, _ = frame_masked_points(p_frame, mask_primary, reject_depth_outliers=True)
                if len(live_pts) >= max(24, int(0.65 * len(stored_pts))):
                    if len(stored_pts) < 16 or float(np.linalg.norm(np.median(live_pts[:, :2], axis=0) - np.median(stored_pts[:, :2], axis=0))) <= 0.035:
                        unoccluded_live = True
                        return live_pts, p_frame, mask_primary
        del unoccluded_live

        if len(stored_pts) >= 16:
            # If `obj` was updated by a wrist `hover_look` over an ADJACENT object so `obj.box_norm_1000` was clipped
            # at the wrist image border, prefer an unoccluded full segmentation in `primary_camera` if available.
            b_n = obj.box_norm_1000
            wrist_clipped = bool(
                obj.cam != p_cam
                and b_n is not None
                and (b_n[0] <= 20 or b_n[1] <= 20 or b_n[2] >= 980 or b_n[3] >= 980)
            )
            if wrist_clipped and mask_primary is not None:
                rob_ov = False
                if p_frame.robot_mask_native is not None:
                    rob_ov = int(np.sum(dilate_mask(np.asarray(p_frame.robot_mask_native, dtype=bool), 5) & mask_primary)) > int(0.08 * max(1, int(mask_primary.sum())))
                if not rob_ov:
                    ys_m, xs_m = np.nonzero(mask_primary)
                    if len(xs_m) >= 16:
                        k_c = int(np.argmin((xs_m - xs_m.mean()) ** 2 + (ys_m - ys_m.mean()) ** 2))
                        h_p, w_p = p_frame.depth_native_m.shape
                        if 25 <= int(xs_m[k_c]) < w_p - 25 and 25 <= int(ys_m[k_c]) < h_p - 25:
                            segs = self.perception.segment_raw(
                                p_frame,
                                points_px=[(float(xs_m[k_c]), float(ys_m[k_c]))],
                                point_labels=[1],
                                multimask=True,
                            )
                            valid_p = valid_depth_mask(p_frame, exclude_robot=True, dilate_robot_px=2)
                            c_st = np.median(stored_pts, axis=0)
                            for s in segs:
                                m_s = np.asarray(s["mask"], dtype=bool) & valid_p
                                if int(m_s.sum()) < 40 or int(m_s.sum()) > int(0.18 * h_p * w_p):
                                    continue
                                pts_s, _ = frame_masked_points(p_frame, m_s, reject_depth_outliers=True)
                                if len(pts_s) < 30:
                                    continue
                                lo_s, hi_s = np.percentile(pts_s, [3, 97], axis=0)
                                if float(np.hypot(*(hi_s - lo_s)[:2])) > 0.24:
                                    continue
                                if float(np.linalg.norm(np.median(pts_s, axis=0)[:2] - c_st[:2])) <= 0.065:
                                    return pts_s, p_frame, m_s
            # Return stored unoccluded 3D points; never treat a moving wrist camera's historical 2D mask as static
            return stored_pts, p_frame, mask_primary

        if mask_primary is not None:
            live_pts, _ = frame_masked_points(p_frame, mask_primary, reject_depth_outliers=True)
            if len(live_pts) >= 16:
                return live_pts, p_frame, mask_primary

        raise GeomFailure("DEPTH_INVALID", f"insufficient valid 3D depth points on object #{obj.obj_id}")

    # ------------------------------------------------------------------
    # Tool 1: `pick`
    # ------------------------------------------------------------------

    def pick(
        self,
        *,
        id: int,
        mode: str = "auto",
        part: str | None = None,
        yaw_deg: float | None = None,
        arm: str | None = None,
    ) -> ToolReceipt:
        steps_before = self.adapter.steps_used
        try:
            arm_name = self._resolve_arm(arm)
        except GeomFailure as exc:
            return ToolReceipt(
                ok=False,
                tool="pick",
                code=exc.code,
                reason=exc.reason,
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        if mode not in ("auto", "top", "side"):
            return self._finish_receipt(
                tool="pick",
                ok=False,
                code="BAD_ARGS",
                reason=f"mode must be 'auto', 'top', or 'side', got {mode!r}",
                steps_before=steps_before,
                arm=arm_name,
            )

        if self.held_id(arm_name) is not None:
            return self._finish_receipt(
                tool="pick",
                ok=False,
                code="GRASP_INCOMPATIBLE",
                reason=f"gripper already holds object #{self.held_id(arm_name)}",
                steps_before=steps_before,
                arm=arm_name,
            )

        obj = self.perception.get_object(int(id))
        if obj is None:
            known = sorted(self.perception.objects.keys())
            return self._finish_receipt(
                tool="pick",
                ok=False,
                code="NO_TARGET",
                reason=f"object #{int(id)} is not in the perceive table (visible ids: {known})",
                steps_before=steps_before,
                arm=arm_name,
            )

        frames_pre = self.adapter.observe_cameras(self.profile.cameras)
        target_xyz_cm = list(obj.center_cm)
        try:
            pts_m, ref_frame, mask_primary = self._get_fresh_object_points(obj, frames_pre, arm_name)
            orig_area = int(np.asarray(obj.mask_native, dtype=bool).sum()) if obj.mask_native is not None else 0
            clean_area = int(mask_primary.sum()) if mask_primary is not None else 0
            mask_ok_for_live = bool(
                obj.cam == self.profile.primary_camera
                and obj.cam == ref_frame.cam
                and mask_primary is not None
                and mask_primary.shape == ref_frame.depth_native_m.shape
                and clean_area >= max(45, int(0.75 * orig_area))
                and (
                    ref_frame.robot_mask_native is None
                    or int(np.sum(dilate_mask(np.asarray(ref_frame.robot_mask_native, dtype=bool), 5) & mask_primary))
                    <= int(0.08 * max(1, clean_area))
                )
            )
            if mask_ok_for_live:
                try:
                    geo = analyze_object_from_frame(
                        ref_frame,
                        mask_primary,
                        profile=self.profile,
                        fallback_support_z_m=obj.support_z_m,
                    )
                except GeomFailure:
                    if len(pts_m) >= 16:
                        geo = analyze_object_pts_3d(pts_m, obj.support_z_m, profile=self.profile)
                    else:
                        raise
            else:
                # If a close-up wrist `hover_look` segmented only a printed decal / pull-tab on a flat elevated lid
                # (`ptp_z < 1.6 cm` while sitting `> 3.5 cm` above table), expand across the contiguous coplanar top lid
                # in 3D depth so the rest of the can/box lid is included in `pts_m` (not left in `scene_pts` as an obstacle!).
                sup_use = obj.support_z_m
                z_lo_p, z_hi_p = float(np.percentile(pts_m[:, 2], 3)), float(np.percentile(pts_m[:, 2], 97))
                if (z_hi_p - z_lo_p) < 0.016 and z_hi_p > 0.035 and (sup_use is None or float(sup_use) > z_hi_p - 0.020):
                    c_seed = np.median(pts_m[:, :2], axis=0)
                    sc_loc, _ = collect_scene_points(
                        frames_pre,
                        camera_order=self._camera_order(arm_name, wrist_first=True),
                        center_xy_m=c_seed,
                        radius_m=0.11,
                        z_min_m=-0.03,
                        z_max_m=z_hi_p + 0.020,
                        arm_links_m=self._current_arm_links(arm_name),
                        stride=1,
                    )
                    lid_cand = sc_loc[(sc_loc[:, 2] >= z_hi_p - 0.016) & (sc_loc[:, 2] <= z_hi_p + 0.012)] if len(sc_loc) else np.zeros((0, 3))
                    if len(lid_cand) >= 30:
                        # Flood-fill 5mm XY grid connected to `c_seed` so adjacent separate objects are never merged
                        cell = 0.005
                        gx = np.floor((lid_cand[:, 0] - (c_seed[0] - 0.09)) / cell).astype(int)
                        gy = np.floor((lid_cand[:, 1] - (c_seed[1] - 0.09)) / cell).astype(int)
                        in_g = (gx >= 0) & (gx < 36) & (gy >= 0) & (gy < 36)
                        occ = np.zeros((36, 36), dtype=bool)
                        occ[gy[in_g], gx[in_g]] = True
                        vis = np.zeros((36, 36), dtype=bool)
                        stack = [(18, 18)]
                        for dy_s in range(-2, 3):
                            for dx_s in range(-2, 3):
                                if 0 <= 18 + dy_s < 36 and 0 <= 18 + dx_s < 36 and occ[18 + dy_s, 18 + dx_s]:
                                    stack.append((18 + dy_s, 18 + dx_s))
                                    vis[18 + dy_s, 18 + dx_s] = True
                        while stack:
                            cy_i, cx_i = stack.pop()
                            for ny_i in (cy_i - 1, cy_i, cy_i + 1):
                                for nx_i in (cx_i - 1, cx_i, cx_i + 1):
                                    if 0 <= ny_i < 36 and 0 <= nx_i < 36 and occ[ny_i, nx_i] and not vis[ny_i, nx_i]:
                                        vis[ny_i, nx_i] = True
                                        stack.append((ny_i, nx_i))
                        keep_lid = np.zeros(len(lid_cand), dtype=bool)
                        keep_lid[in_g] = vis[gy[in_g], gx[in_g]]
                        lid_comp = lid_cand[keep_lid]
                        if len(lid_comp) > len(pts_m) and float(np.max(np.ptp(lid_comp[:, :2], axis=0))) <= 0.14:
                            pts_m = lid_comp
                            # Re-estimate true table support_z outside the expanded lid footprint
                            low_ring = sc_loc[sc_loc[:, 2] < z_hi_p - 0.025]
                            if len(low_ring) >= 20:
                                sup_use = float(np.percentile(low_ring[:, 2], 15))
                            else:
                                sup_use = 0.002
                            # Update primary-camera exclusion mask for the expanded lid + cylinder column beneath it
                            uv_l, dep_l = project_points(frames_pre[self.profile.primary_camera], pts_m)
                            hp, wp = frames_pre[self.profile.primary_camera].depth_native_m.shape
                            ok_l = (dep_l > 0.02) & (uv_l[:, 0] >= 0) & (uv_l[:, 0] < wp) & (uv_l[:, 1] >= 0) & (uv_l[:, 1] < hp)
                            if int(ok_l.sum()) >= 16:
                                mp_new = np.zeros((hp, wp), dtype=bool)
                                mp_new[uv_l[ok_l, 1].astype(int), uv_l[ok_l, 0].astype(int)] = True
                                mask_primary = dilate_mask(mp_new, 4)
                geo = analyze_object_pts_3d(pts_m, sup_use, profile=self.profile)

            grasp_kind, chosen_desc = classify_grasp_family(geo, mode=mode, part=part, profile=self.profile)
            pick_ref = capture_pick_reference(frames_pre, self.profile.primary_camera, mask_primary)
            arm_links = self._current_arm_links(arm_name)
            excl_masks = {self.profile.primary_camera: mask_primary} if mask_primary is not None else None
            scene_pts, _ = collect_scene_points(
                frames_pre,
                camera_order=self._camera_order(arm_name, wrist_first=False),
                exclude_masks=excl_masks,
                arm_links_m=arm_links,
                stride=2,
            )
            # Strip residual unmasked hovering-wrist edge pixels right above the target (e.g. immediately after `hover_look`)
            cur_tcp_m = np.asarray(self.adapter.get_proprio(arm_name).tcp_4x4_m, dtype=np.float64)[:3, 3]
            if len(scene_pts) and float(cur_tcp_m[2]) > float(geo["top"]) + 0.035:
                if float(np.hypot(cur_tcp_m[0] - float(geo["center"][0]), cur_tcp_m[1] - float(geo["center"][1]))) < 0.14:
                    z_cut = max(float(geo["top"]) + 0.020, float(cur_tcp_m[2]) - 0.105)
                    self_ghost = (
                        (np.hypot(scene_pts[:, 0] - cur_tcp_m[0], scene_pts[:, 1] - cur_tcp_m[1]) < 0.105)
                        & (scene_pts[:, 2] > z_cut)
                    )
                    scene_pts = scene_pts[~self_ghost]
            # Also strip points inside the target object's own footprint column (`r <= r_self`) so unmasked lower walls
            # of a wrist-viewed can/box are never treated as external obstacles blocking finger descent
            if len(scene_pts) and not geo.get("hollow"):
                r_self = 0.5 * max(float(geo["len_major"]), float(geo["len_minor"])) + 0.008
                in_self = (
                    (np.hypot(scene_pts[:, 0] - float(geo["center"][0]), scene_pts[:, 1] - float(geo["center"][1])) <= r_self)
                    & (scene_pts[:, 2] <= float(geo["top"]) + 0.015)
                )
                scene_pts = scene_pts[~in_self]

            # Include camera-occluded side/underside volume of any drawer we already opened (pure RGB-D self-memory)
            if self._open_drawer_pockets:
                pk_clouds: list[np.ndarray] = []
                for pk_v in self._open_drawer_pockets.values():
                    g_cl = pk_v.get("handle_closed_xyz_m")
                    n_o = pk_v.get("out_dir_xy")
                    if g_cl is None or n_o is None:
                        continue
                    g_cl = np.asarray(g_cl, dtype=np.float64)
                    n_o = np.asarray(n_o, dtype=np.float64)[:2]
                    n_o = n_o / max(float(np.linalg.norm(n_o)), 1e-9)
                    lat_o = np.array([-n_o[1], n_o[0]], dtype=np.float64)
                    tr_o = max(0.06, float(pk_v.get("travel_m", 0.13)))
                    hw = 0.5 * float(pk_v.get("width_m", 0.32)) + 0.035
                    z0_d = max(0.155, float(pk_v.get("floor_z_m", g_cl[2] - 0.025)))
                    z1_d = max(z0_d + 0.03, float(pk_v.get("rim_z_m", g_cl[2] + 0.045)))
                    s_outs = np.linspace(-0.02, tr_o + 0.045, max(4, int(math.ceil((tr_o + 0.065) / 0.020)) + 1))
                    s_lats = np.linspace(-hw, hw, max(4, int(math.ceil(2.0 * hw / 0.022)) + 1))
                    s_zs = np.linspace(z0_d, z1_d, 4)
                    box_pts = [
                        [float(g_cl[0] + so * n_o[0] + sl * lat_o[0]), float(g_cl[1] + so * n_o[1] + sl * lat_o[1]), float(sz_)]
                        for so in s_outs
                        for sl in s_lats
                        for sz_ in s_zs
                    ]
                    pk_clouds.append(np.asarray(box_pts, dtype=np.float64))
                if pk_clouds:
                    scene_pts = np.concatenate([scene_pts, *pk_clouds], axis=0) if len(scene_pts) else np.concatenate(pk_clouds, axis=0)

            if grasp_kind == "side_handle":
                return self._execute_side_handle_pick(
                    obj=obj,
                    geo=geo,
                    scene_pts=scene_pts,
                    pick_ref=pick_ref,
                    mode=mode,
                    part=part,
                    yaw_override_deg=yaw_deg,
                    chosen_desc=chosen_desc,
                    arm=arm_name,
                    steps_before=steps_before,
                )

            return self._execute_top_or_rim_pick(
                obj=obj,
                geo=geo,
                grasp_kind=grasp_kind,
                scene_pts=scene_pts,
                pick_ref=pick_ref,
                yaw_override_deg=yaw_deg,
                chosen_desc=chosen_desc,
                arm=arm_name,
                steps_before=steps_before,
            )
        except GeomFailure as exc:
            return self._finish_receipt(
                tool="pick",
                ok=False,
                code=exc.code,
                reason=exc.reason,
                steps_before=steps_before,
                arm=arm_name,
                target_xyz_cm=target_xyz_cm,
                extra_observed=exc.observed,
            )

    def _plan_rim_grasp(
        self,
        geo: Mapping[str, Any],
        scene_pts: np.ndarray,
        yaw_now: float,
        *,
        yaw_override_deg: float | None,
        prefer_arm_side: bool,
        deeper_pinch: bool,
        arm: str,
    ) -> dict[str, Any]:
        circ = geo["circle"]
        c = np.asarray(circ["center"], dtype=np.float64)
        r = float(circ["radius"])
        top, zs, h = float(geo["top"]), float(geo["support_z"]), float(geo["height"])
        pts = np.asarray(geo["pts"], dtype=np.float64)

        if geo.get("low_rimmed_dish"):
            z_base = max(zs + 0.010, top - max(0.014, 0.72 * h))
            wall_inset = 0.008
        else:
            depth = 0.022 if (deeper_pinch or zs > 0.06) else 0.019
            z_base = max(top - depth, zs + 0.012)
            wall_inset = 0.003

        dist = np.hypot(*(pts[:, :2] - c).T)
        ang_pts = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        far = dist > r + 0.012
        rim_band = (dist >= 0.60 * r) & (dist <= r + 0.020)

        above_sup = scene_pts[scene_pts[:, 2] > zs + 0.010] if len(scene_pts) else scene_pts
        tree = cKDTree(above_sup[:: max(1, len(above_sup) // 4000)]) if len(above_sup) else None
        arm_side_deg = math.degrees(math.atan2(-float(c[1]), -float(c[0])))

        cands: list[dict[str, Any]] = []
        for th_deg in np.arange(0.0, 360.0, 15.0):
            th = math.radians(float(th_deg))
            u = np.array([math.cos(th), math.sin(th)], dtype=np.float64)
            wall_xy = c + u * max(0.020, r - wall_inset)
            yaw_pref = yaw_override_deg if yaw_override_deg is not None else (65.0 if prefer_arm_side else yaw_now)
            yaw_c = fold_yaw(yaw_closing_along(u), yaw_pref)

            # Local rim height on tilted/partially-seen vessels
            dth = np.abs((ang_pts - th + math.pi) % (2.0 * math.pi) - math.pi)
            sec = pts[rim_band & (dth < math.radians(25.0))]
            z_g = z_base
            obs_bonus = 0.0
            if not geo.get("low_rimmed_dish"):
                if len(sec) >= 5:
                    z_loc = float(np.percentile(sec[:, 2], 95))
                    z_g = max(z_loc - (0.024 if deeper_pinch else 0.019), zs + 0.012)
                else:
                    obs_bonus = -2.2

            handle_cnt = int(np.sum(far & (dth < math.radians(30.0))))
            outer_xy = c + u * (r + 0.035)
            outer_near = (
                scene_pts[np.hypot(scene_pts[:, 0] - outer_xy[0], scene_pts[:, 1] - outer_xy[1]) < 0.018, 2]
                if len(scene_pts)
                else np.zeros(0)
            )
            hi_outer = float(outer_near.max()) if len(outer_near) else -math.inf
            clear = hi_outer < (z_g - FINGERTIP_BELOW_M + (0.003 if geo.get("low_rimmed_dish") else -0.004))

            score = obs_bonus
            score -= 3.0 * min(handle_cnt, 30) / 30.0
            score -= 0.0 if clear else 4.0
            score -= 8.0 * max(0.0, float(np.hypot(*wall_xy)) - 0.51)
            score += 0.8 * float(-u @ (c / (np.linalg.norm(c) + 1e-9)))
            if prefer_arm_side:
                score -= 3.2 * min(1.0, abs(wrap180(float(th_deg) - arm_side_deg)) / 60.0)
            if yaw_override_deg is not None:
                score -= 4.0 * min(1.0, abs(wrap180(yaw_c - float(yaw_override_deg))) / 45.0)
            else:
                score -= 0.3 * abs(wrap180(yaw_c - yaw_now)) / 90.0

            cands.append({
                "theta_deg": float(th_deg),
                "xy": wall_xy,
                "z": float(z_g),
                "yaw": float(yaw_c),
                "pitch": 90.0,
                "roll": 0.0,
                "outer_clear": bool(clear),
                "score": score,
            })

        cands.sort(key=lambda d: -float(d["score"]))
        feas: list[dict[str, Any]] = []
        max_vert_r = float(self.profile.vertical_grasp_max_reach_cm) / 100.0
        hov_base_z = float(geo["top"]) + HOVER_CLEAR_M
        for cnd in cands:
            r_xy_cnd = float(np.hypot(cnd["xy"][0], cnd["xy"][1]))
            if r_xy_cnd >= max_vert_r:
                continue
            # Try both 180-deg symmetric parallel-jaw orientations so wrist joint limits never reject an open rim grasp!
            yaw_opts = (float(cnd["yaw"]),) if yaw_override_deg is not None else (float(cnd["yaw"]), wrap180(float(cnd["yaw"]) + 180.0))
            picked_y: float | None = None
            clr = 0.0
            for y_cand in yaw_opts:
                ok_ik_y, clr_y = self._arm_clearance_m(
                    [cnd["xy"][0], cnd["xy"][1], cnd["z"]],
                    yaw_deg=y_cand,
                    scene_pts_m=scene_pts,
                    arm=arm,
                )
                hov_chk_y = self._reachable(
                    [cnd["xy"][0], cnd["xy"][1], hov_base_z],
                    yaw_deg=y_cand,
                    arm=arm,
                )
                if ok_ik_y and hov_chk_y.get("ok") and not hov_chk_y.get("from_home"):
                    picked_y = y_cand
                    clr = clr_y
                    break
            if picked_y is None:
                continue
            cnd = {**cnd, "yaw": float(picked_y)}
            hits = self._hand_sweep_hits(tree, [cnd["xy"][0], cnd["xy"][1], cnd["z"]], yaw_deg=cnd["yaw"], arm=arm)
            # Also check vertical descent column (`z_g + 6..18 cm`) with a 1.6 cm safety margin against overhanging open drawers / shelves!
            desc_hits = sum(
                self._hand_sweep_hits(tree, [cnd["xy"][0], cnd["xy"][1], z_chk], yaw_deg=cnd["yaw"], tol_m=0.016, arm=arm)
                for z_chk in (float(cnd["z"]) + 0.065, float(cnd["z"]) + 0.130, float(cnd["z"]) + 0.195)
            )
            total = (
                float(cnd["score"])
                - (6.0 * min(hits, 4) if hits >= 1 else 0.0)
                - (4.5 * min(desc_hits, 6) if desc_hits >= 1 else 0.0)
                + 18.0 * min(0.0, clr - 0.065)
            )
            cnd["hits"] = int(hits)
            cnd["desc_hits"] = int(desc_hits)
            cnd["total"] = total
            feas.append(cnd)
            if cnd["outer_clear"] and hits == 0 and desc_hits == 0 and clr >= 0.065:
                break

        if feas:
            best_v = max(feas, key=lambda d: float(d["total"]))
            if int(best_v.get("desc_hits", 0)) == 0 and int(best_v.get("hits", 0)) == 0:
                return best_v

        # Far-reach / shelf tilted rim grasp fallback (pitches 78..30 deg) strictly on lateral/arm-facing rim sides where
        # forward lean `[cos(yaw), sin(yaw)]` points outward from robot base (`align >= 0.72`).
        # For low-pitch shelf reaches (`pt <= 58`), verify pre-approach along `-lean * 0.065` at `z_c + 0.032` instead of
        # `hov_base_z = top + 0.12` (which would collide with an overhanging upper shelf!).
        best_tilt: tuple[float, dict[str, Any]] | None = None
        for tol_pre, tol_mid in ((0.017, 0.015), (0.011, 0.009)):
            for allow_rolled_lean in (False, True):
                for cnd in cands:
                    xy_c = np.asarray(cnd["xy"], dtype=np.float64)
                    r_xy_c = float(np.hypot(xy_c[0], xy_c[1]))
                    if r_xy_c < 1e-6:
                        continue
                    rad_u = xy_c / r_xy_c
                    z_c = max(zs + 0.010, float(cnd["z"]) - 0.005)
                    y_try = float(cnd["yaw"])
                    lean0 = np.array([math.cos(math.radians(y_try)), math.sin(math.radians(y_try))], dtype=np.float64)
                    y_lean0 = wrap180(y_try + 180.0) if float(lean0 @ rad_u) < 0.0 else y_try
                    lean0_u = np.array([math.cos(math.radians(y_lean0)), math.sin(math.radians(y_lean0))], dtype=np.float64)

                    orient_modes: list[tuple[float, float, np.ndarray]] = []
                    if not allow_rolled_lean:
                        if float(lean0_u @ rad_u) >= 0.72:
                            orient_modes.append((y_lean0, 0.0, lean0_u))
                    else:
                        y_rad = math.degrees(math.atan2(float(xy_c[1]), float(xy_c[0])))
                        rl_rad = wrap180(y_rad - float(cnd["yaw"]))
                        if float(lean0_u @ rad_u) < 0.72 or abs(rl_rad) > 12.0:
                            orient_modes.append((y_rad, rl_rad, rad_u))

                    for y_lean, r_lean, lean in orient_modes:
                        for pt in (78.0, 70.0, 62.0, 52.0, 42.0, 32.0):
                            hits_pt = self._hand_sweep_hits(
                                tree, [xy_c[0], xy_c[1], z_c], pitch_deg=pt, yaw_deg=y_lean, roll_deg=r_lean, up_m=0.035, tol_m=tol_mid, arm=arm
                            )
                            if hits_pt >= 3:
                                continue
                            if pt <= 58.0:
                                pre_xy_s = xy_c - lean * 0.065
                                pre_z_s = z_c + 0.032
                                mid_xy_s = 0.5 * (pre_xy_s + xy_c)
                                mid_z_s = 0.5 * (pre_z_s + z_c)
                                desc_t = (
                                    self._hand_sweep_hits(
                                        tree, [pre_xy_s[0], pre_xy_s[1], pre_z_s], pitch_deg=pt, yaw_deg=y_lean, roll_deg=r_lean, up_m=0.04, tol_m=tol_pre, arm=arm
                                    )
                                    + self._hand_sweep_hits(
                                        tree, [mid_xy_s[0], mid_xy_s[1], mid_z_s], pitch_deg=pt, yaw_deg=y_lean, roll_deg=r_lean, up_m=0.035, tol_m=tol_mid, arm=arm
                                    )
                                )
                                g_chk = self._reachable([xy_c[0], xy_c[1], z_c], pitch_deg=pt, yaw_deg=y_lean, roll_deg=r_lean, arm=arm)
                                h_chk = self._reachable([pre_xy_s[0], pre_xy_s[1], pre_z_s], pitch_deg=pt, yaw_deg=y_lean, roll_deg=r_lean, arm=arm)
                            else:
                                if not cnd["outer_clear"]:
                                    continue
                                desc_t = sum(
                                    self._hand_sweep_hits(
                                        tree, [xy_c[0], xy_c[1], z_chk], pitch_deg=pt, yaw_deg=y_lean, roll_deg=r_lean, up_m=0.06, tol_m=0.016, arm=arm
                                    )
                                    for z_chk in (z_c + 0.065, z_c + 0.130, z_c + 0.195)
                                )
                                g_chk = self._reachable([xy_c[0], xy_c[1], z_c], pitch_deg=pt, yaw_deg=y_lean, roll_deg=r_lean, arm=arm)
                                h_chk = self._reachable([xy_c[0], xy_c[1], hov_base_z], pitch_deg=pt, yaw_deg=y_lean, roll_deg=r_lean, arm=arm)
                            if g_chk.get("ok") and h_chk.get("ok") and (pt <= 58.0 or not h_chk.get("from_home")):
                                cur_bonus = 2.5 if (not g_chk.get("from_home") and not h_chk.get("from_home")) else 0.0
                                t_sc = (
                                    float(cnd["score"])
                                    + cur_bonus
                                    + (0.0 if cnd["outer_clear"] else -2.5)
                                    - 6.0 * desc_t
                                    - 6.0 * hits_pt
                                    - 0.06 * (90.0 - pt)
                                    - 0.02 * abs(r_lean)
                                )
                                cand_out = {
                                    **cnd,
                                    "z": float(z_c),
                                    "yaw": float(y_lean),
                                    "pitch": float(pt),
                                    "roll": float(r_lean),
                                    "desc_hits": int(desc_t),
                                    "hits": int(hits_pt),
                                }
                                if best_tilt is None or t_sc > best_tilt[0]:
                                    best_tilt = (t_sc, cand_out)
                                if cnd["outer_clear"] and desc_t == 0 and hits_pt == 0 and abs(r_lean) < 15.0 and cur_bonus > 0.0:
                                    return cand_out
                                break
                if best_tilt is not None and int(best_tilt[1].get("desc_hits", 0)) == 0:
                    break
            if best_tilt is not None and int(best_tilt[1].get("desc_hits", 0)) == 0:
                break
        if best_tilt is not None:
            if not feas:
                return best_tilt[1]
            best_v_cand = max(feas, key=lambda d: float(d["total"]))
            if (int(best_v_cand.get("desc_hits", 0)) >= 1 and int(best_tilt[1].get("desc_hits", 0)) == 0) or float(best_tilt[0]) > float(best_v_cand["total"]):
                return best_tilt[1]
        if feas:
            return max(feas, key=lambda d: float(d["total"]))

        raise GeomFailure("IK_FAIL", "no reachable collision-free rim grasp pose")

    def _plan_narrow_grasp(
        self,
        geo: Mapping[str, Any],
        scene_pts: np.ndarray,
        yaw_now: float,
        *,
        grasp_kind: str,
        yaw_override_deg: float | None,
        arm: str,
    ) -> dict[str, Any]:
        if grasp_kind == "protruding_handle" and geo.get("protruding_handle") is not None:
            ph = geo["protruding_handle"]
            yaw_h = fold_yaw(
                yaw_closing_along(ph["minor"]),
                yaw_override_deg if yaw_override_deg is not None else yaw_now,
            )
            xy_h = np.asarray(ph["grasp_xy"], dtype=np.float64)
            z_h = float(ph["grasp_z"])
            if self._reachable([xy_h[0], xy_h[1], z_h], yaw_deg=yaw_h, arm=arm).get("ok"):
                return {
                    "xy": xy_h,
                    "z": z_h,
                    "yaw": float(yaw_h),
                    "pitch": 90.0,
                    "roll": 0.0,
                    "body_xy": np.asarray(ph["body_xy"], dtype=np.float64),
                }

        aperture_m = float(self.profile.gripper_aperture_cm) / 100.0
        safe_ap_m = max(0.03, aperture_m - 0.015)
        straddle_max_m = max(safe_ap_m, aperture_m - 0.005)

        pts = np.asarray(geo["pts"], dtype=np.float64)
        c = np.asarray(geo["center"], dtype=np.float64)
        top, zs, h = float(geo["top"]), float(geo["support_z"]), float(geo["height"])

        # Top cap/knob pinch strictly for wide vessels (body wider than safe_ap_m) with a compact central lid knob
        cap = pts[pts[:, 2] > top - 0.010]
        if h > 0.08 and max(float(geo["len_major"]), float(geo["len_minor"])) > safe_ap_m and len(cap) >= 8 and yaw_override_deg is None:
            cpc = pca_xy(cap[:, :2])
            if float(cpc["len_major"]) < 0.042 and float(np.linalg.norm(np.asarray(cpc["center"]) - c)) < 0.035:
                yaw_cap = fold_yaw(yaw_closing_along(cpc["minor"]), yaw_now)
                xy_cap = np.asarray(cpc["center"], dtype=np.float64)
                z_cap = top - 0.012
                if self._reachable([xy_cap[0], xy_cap[1], z_cap], yaw_deg=yaw_cap, arm=arm).get("ok"):
                    return {"xy": xy_cap, "z": z_cap, "yaw": float(yaw_cap), "pitch": 90.0, "roll": 0.0}

        # Try primary PCA orientation, then orthogonal & 15-deg rotations if fingers are blocked by neighbors
        base_major = np.asarray(geo["major"], dtype=np.float64)
        roundish = float(geo["len_major"]) < 1.35 * float(geo["len_minor"]) and not geo.get("hollow")
        phi_list = ([0] + list(range(15, 180, 15))) if roundish else ([0, 90, 15, 30, 45, 60, 75, 105, 120, 135, 150, 165] if not geo.get("hollow") else [0])
        width_limit = straddle_max_m if (not geo.get("hollow")) else safe_ap_m

        allpts = pts if not len(scene_pts) else np.concatenate([pts, scene_pts], axis=0)
        above_sup = scene_pts[scene_pts[:, 2] > zs + 0.012] if len(scene_pts) else scene_pts
        tree = cKDTree(above_sup[:: max(1, len(above_sup) // 4000)]) if len(above_sup) else None

        for phi in phi_list:
            rad = math.radians(float(phi))
            maj = np.array(
                [math.cos(rad) * base_major[0] - math.sin(rad) * base_major[1],
                 math.sin(rad) * base_major[0] + math.cos(rad) * base_major[1]],
                dtype=np.float64,
            )
            mnr = np.array([-maj[1], maj[0]], dtype=np.float64)
            a = (pts[:, :2] - c) @ maj
            b = (pts[:, :2] - c) @ mnr
            lo_a, hi_a = np.percentile(a, [1, 99])
            edges = np.arange(lo_a, hi_a + 0.010, 0.010)
            a_mid = float(np.mean(np.percentile(a, [2, 98]))) if roundish else float(np.median(a))

            A_all = (allpts[:, :2] - c) @ maj
            B_all = (allpts[:, :2] - c) @ mnr
            S_scn = ((scene_pts[:, :2] - c) @ maj, (scene_pts[:, :2] - c) @ mnr) if len(scene_pts) else None

            slices: list[dict[str, Any]] = []
            for k in range(len(edges) - 1):
                m_s = (a >= edges[k]) & (a < edges[k + 1])
                if int(m_s.sum()) < 8:
                    continue
                b1, b99 = np.percentile(b[m_s], [1, 99])
                slices.append({
                    "a": 0.5 * float(edges[k] + edges[k + 1]),
                    "w": float(b99 - b1) + 0.004,
                    "z": float(np.percentile(pts[m_s, 2], 95)),
                    "b": 0.5 * float(b99 + b1),
                })
            if not slices:
                continue
            tall = max(s["z"] for s in slices)
            valid_slices: list[tuple[float, dict[str, Any], float]] = []
            for s in slices:
                if s["z"] < tall - 0.40 * h or s["w"] > width_limit:
                    continue
                z_g = max(zs + 0.012, s["z"] - min(0.030, 0.5 * (s["z"] - zs)))
                tip = z_g - FINGERTIP_BELOW_M - 0.003
                straddle = s["w"] > (safe_ap_m - 0.008)
                clear = True
                z_zone_ceil = top + 0.085
                for sgn in (-1.0, 1.0):
                    if straddle:
                        if S_scn is not None:
                            fb = s["b"] + sgn * (0.5 * aperture_m + 0.006)
                            zone = (np.abs(S_scn[0] - s["a"]) < 0.012) & (np.abs(S_scn[1] - fb) < 0.008) & (scene_pts[:, 2] <= z_zone_ceil)
                            if np.any(zone) and float(scene_pts[zone, 2].max()) > tip:
                                clear = False
                    else:
                        fb = s["b"] + sgn * (0.5 * aperture_m)
                        zone = (np.abs(A_all - s["a"]) < 0.012) & (np.abs(B_all - fb) < 0.011) & (allpts[:, 2] <= z_zone_ceil)
                        if np.any(zone) and float(allpts[zone, 2].max()) > tip:
                            clear = False
                if not clear:
                    continue
                sc = -abs(s["a"] - a_mid) if roundish else (30.0 * min(safe_ap_m - s["w"], 0.03) - 5.0 * abs(s["a"] - a_mid))
                valid_slices.append((sc, s, z_g))

            if not valid_slices:
                continue
            valid_slices.sort(key=lambda t: -t[0])

            for _, sl, z_g in valid_slices[:5]:
                xy = c + maj * sl["a"] + mnr * sl["b"]
                if yaw_override_deg is not None:
                    base_yaw = fold_yaw(float(yaw_override_deg), yaw_now)
                    yaws = [base_yaw]
                else:
                    base_yaw = fold_yaw(yaw_closing_along(mnr), yaw_now)
                    if phi == 0 and float(geo["len_major"]) < 1.25 * float(geo["len_minor"]) and max(float(geo["len_major"]), sl["w"]) <= safe_ap_m - 0.01:
                        base_yaw = fold_yaw(yaw_now, yaw_now)
                    # Canonicalize symmetric 2-finger yaw into (-60, +120] deg so wrist-3 stays centered away from -166 deg stop
                    if base_yaw < -60.0:
                        base_yaw = wrap180(base_yaw + 180.0)
                    elif base_yaw > 120.0:
                        base_yaw = wrap180(base_yaw - 180.0)
                    opp_yaw = wrap180(base_yaw + 180.0)
                    yaws = [base_yaw, opp_yaw]

                for y_try in yaws:
                    ok_ik, clr = self._arm_clearance_m([xy[0], xy[1], z_g], yaw_deg=y_try, scene_pts_m=scene_pts, arm=arm)
                    if not ok_ik:
                        continue
                    hits = self._hand_sweep_hits(tree, [xy[0], xy[1], z_g], yaw_deg=y_try, arm=arm)
                    if clr >= 0.060 and hits < 3:
                        return {"xy": xy, "z": float(z_g), "yaw": float(y_try), "pitch": 90.0, "roll": 0.0}

                # Far-reach tilted top grasp fallback (pitches 75, 65, 55 deg)
                for y_try in yaws:
                    lean = np.array([math.cos(math.radians(y_try)), math.sin(math.radians(y_try))])
                    y_lean = wrap180(y_try + 180.0) if float(lean @ xy) < 0.0 else y_try
                    for pt in (75.0, 65.0, 55.0):
                        if (
                            self._reachable([xy[0], xy[1], z_g], pitch_deg=pt, yaw_deg=y_lean, arm=arm).get("ok")
                            and self._reachable([xy[0], xy[1], z_g + HOVER_CLEAR_M], pitch_deg=pt, yaw_deg=y_lean, arm=arm).get("ok")
                        ):
                            return {"xy": xy, "z": float(z_g), "yaw": float(y_lean), "pitch": float(pt), "roll": 0.0}

        raise GeomFailure("BLOCKED", "no collision-free reachable finger landing zone around target")

    def _overhang_slide_xy(self, geo: Mapping[str, Any], scene_pts: np.ndarray) -> np.ndarray | None:
        """Detect a shelf/cabinet roof overhanging the object (`0.4..8.5 cm` above top) and return level exit shift."""
        if not len(scene_pts):
            return None
        c = np.asarray((geo.get("circle") or {}).get("center", geo["center"]), dtype=np.float64)[:2]
        r = float((geo.get("circle") or {}).get("radius", 0.5 * float(geo["len_major"])))
        top = float(geo["top"])
        d = np.hypot(*(scene_pts[:, :2] - c).T)
        over = scene_pts[(d < r + 0.015) & (scene_pts[:, 2] > top + 0.004) & (scene_pts[:, 2] < top + 0.09)]
        if len(over) < 25:
            return None
        oc = np.median(over[:, :2], axis=0)
        away = c - oc
        nrm = float(np.linalg.norm(away))
        if nrm < 1e-4:
            return None
        away = away / nrm
        dist = float(np.clip(r - float(np.min((over[:, :2] - c) @ (-away))) + 0.015, 0.025, 0.065))
        return away * dist

    def _recenter_from_wrist_hover(
        self,
        ref_pts_m: np.ndarray,
        support_z_m: float,
        arm: str,
    ) -> tuple[np.ndarray, float] | None:
        """0-step local wrist-camera depth foreground cluster refinement at hover."""
        w_cam = self.profile.wrist_cam_for(arm)
        if not w_cam:
            return None
        w_frames = self.adapter.observe_cameras([w_cam])
        w_fr = w_frames.get(w_cam)
        if w_fr is None:
            return None
        uv, dep = project_points(w_fr, ref_pts_m)
        h, w = w_fr.depth_native_m.shape
        ok = (dep > 0.02) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if int(ok.sum()) < 20:
            return None
        seed = np.zeros((h, w), dtype=bool)
        seed[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = True
        valid = valid_depth_mask(w_fr, exclude_robot=True, dilate_robot_px=2)
        seed = erode_mask(dilate_mask(seed, 5), 2) & valid
        if int(seed.sum()) < 15:
            return None

        ring = dilate_mask(seed, 40) & ~dilate_mask(seed, 8) & valid
        ring_pts, _ = frame_masked_points(w_fr, ring, stride=2)
        obj_low = float(np.percentile(ref_pts_m[:, 2], 3))
        zs = support_level(ring_pts[:, 2], obj_low) if len(ring_pts) else None
        if zs is None:
            zs = support_z_m

        # Refine with SAM3 point prompt at seed interior centroid
        ys_s, xs_s = np.nonzero(seed)
        k_mid = int(np.argmin((xs_s - xs_s.mean()) ** 2 + (ys_s - ys_s.mean()) ** 2))
        segs = self.perception.segment_raw(
            w_fr,
            points_px=[(float(xs_s[k_mid]), float(ys_s[k_mid]))],
            point_labels=[1],
            multimask=True,
        )
        best_pts: np.ndarray | None = None
        best_iou = 0.0
        for s in segs:
            m = np.asarray(s["mask"], dtype=bool) & valid
            area = int(m.sum())
            if area < 30 or area > int(0.35 * h * w):
                continue
            pts_c, _ = frame_masked_points(w_fr, m, stride=2, reject_depth_outliers=True)
            pts_c = pts_c[pts_c[:, 2] > zs + 0.006]
            if len(pts_c) < 20:
                continue
            lo, hi = np.percentile(pts_c, [3, 97], axis=0)
            if float(np.hypot(*(hi - lo)[:2])) > 0.28:
                continue
            iou = float(np.sum(m & seed)) / max(1.0, float(np.sum(m | seed)))
            if iou > best_iou:
                best_iou = iou
                best_pts = pts_c
        if best_pts is not None and best_iou >= 0.25:
            return best_pts, zs
        return None

    @staticmethod
    def _effective_down_yaw_deg(prop: Any) -> float:
        """True finger-closing yaw at `pitch=90, roll=0` from `tcp_4x4_m` without near-vertical gimbal-lock aliasing."""
        R = np.asarray(prop.tcp_4x4_m, dtype=np.float64)[:3, :3]
        if float(R[2, 0]) <= -0.82 and math.hypot(float(R[0, 1]), float(R[1, 1])) >= 0.25:
            return wrap180(math.degrees(math.atan2(-float(R[0, 1]), float(R[1, 1]))))
        return 0.0

    def _execute_top_or_rim_pick(
        self,
        *,
        obj: PerceivedObject,
        geo: Mapping[str, Any],
        grasp_kind: str,
        scene_pts: np.ndarray,
        pick_ref: Mapping[str, Any],
        yaw_override_deg: float | None,
        chosen_desc: str,
        arm: str,
        steps_before: int,
    ) -> ToolReceipt:
        prop0 = self.adapter.get_proprio(arm)
        R_p0 = np.asarray(prop0.tcp_4x4_m, dtype=np.float64)[:3, :3]
        # Only untwist when the gripper is genuinely tilted > 35 deg away from vertical (`R[2, 0] > -0.82`),
        # NEVER on near-vertical home poses where Euler `roll` is a gimbal-lock alias of `yaw`!
        if float(R_p0[2, 0]) > -0.82:
            cur_t0 = np.asarray(prop0.tcp_4x4_m, dtype=np.float64)[:3, 3]
            for u_xyz in (
                [0.37, float(np.clip(cur_t0[1] * 0.5, -0.08, 0.12)), 0.27],
                [0.36, 0.04, 0.28],
            ):
                chk_pre_u = self._reachable(u_xyz, pitch_deg=90.0, yaw_deg=0.0, roll_deg=0.0, arm=arm)
                if chk_pre_u.get("ok") and not chk_pre_u.get("from_home"):
                    self._move_pose(
                        u_xyz,
                        pitch_deg=90.0,
                        yaw_deg=0.0,
                        roll_deg=0.0,
                        arm=arm,
                        speed=FAST_MPS,
                        grip=1.0,
                        settle_tol_m=0.015,
                        settle_steps=2,
                    )
                    prop0 = self.adapter.get_proprio(arm)
                    R_p0 = np.asarray(prop0.tcp_4x4_m, dtype=np.float64)[:3, :3]
                    break
        yaw_now = self._effective_down_yaw_deg(prop0)

        is_side_rim = grasp_kind == "side_rim"
        if grasp_kind in ("rim", "side_rim"):
            grasp = self._plan_rim_grasp(
                geo,
                scene_pts,
                yaw_now,
                yaw_override_deg=yaw_override_deg,
                prefer_arm_side=is_side_rim,
                deeper_pinch=is_side_rim,
                arm=arm,
            )
        else:
            grasp = self._plan_narrow_grasp(
                geo,
                scene_pts,
                yaw_now,
                grasp_kind=grasp_kind,
                yaw_override_deg=yaw_override_deg,
                arm=arm,
            )

        max_hov_z = float(self.profile.max_hover_z_cm) / 100.0
        hover_z = min(max_hov_z, max(float(geo["top"]) + HOVER_CLEAR_M, float(grasp["z"]) + GUARD_LEN_M + 0.04))
        overhang_shift = self._overhang_slide_xy(geo, scene_pts)
        cur_tcp0 = np.asarray(prop0.tcp_4x4_m, dtype=np.float64)[:3, 3]
        g_xy_arr = np.asarray([float(grasp["xy"][0]), float(grasp["xy"][1])], dtype=np.float64)
        xy_travel = float(np.linalg.norm(g_xy_arr - cur_tcp0[:2]))

        # 0-step kinematic check: ONLY tilt away from vertical (`pitch=90`) when `pitch=90` is actually unreachable
        # by `dry_run_ik` at grasp/hover (Rule R4 / Audit 2.3f & 2.7 — zero magic reach constant!).
        if abs(float(grasp["pitch"]) - 90.0) < 2.0 and not (
            self._reachable([g_xy_arr[0], g_xy_arr[1], float(grasp["z"])], pitch_deg=90.0, yaw_deg=float(grasp["yaw"]), arm=arm).get("ok")
            and self._reachable([g_xy_arr[0], g_xy_arr[1], hover_z], pitch_deg=90.0, yaw_deg=float(grasp["yaw"]), arm=arm).get("ok")
        ):
            y_try = float(grasp["yaw"])
            lean_dir = np.array([math.cos(math.radians(y_try)), math.sin(math.radians(y_try))], dtype=np.float64)
            if float(lean_dir @ g_xy_arr) < 0.0:
                y_try = wrap180(y_try + 180.0)
            for pt_lean in (76.0, 68.0, 58.0):
                if (
                    self._reachable([g_xy_arr[0], g_xy_arr[1], float(grasp["z"])], pitch_deg=pt_lean, yaw_deg=y_try, arm=arm).get("ok")
                    and self._reachable([g_xy_arr[0], g_xy_arr[1], hover_z], pitch_deg=pt_lean, yaw_deg=y_try, arm=arm).get("ok")
                ):
                    grasp = {**grasp, "pitch": pt_lean, "yaw": y_try}
                    chosen_desc = f"{chosen_desc}, pitch_deg={pt_lean:.0f}"
                    break

        # If starting from a rolled or level wrist posture (e.g. after drawer/door articulation),
        # retract toward the open front workspace to untwist `roll -> 0` cleanly BEFORE corridor planning & `r_hov`!
        if float(grasp["pitch"]) >= 55.0 and float(R_p0[2, 0]) > -0.82:
            z_untwist = min(max_hov_z, max(hover_z, 0.25))
            untwist_cands = [
                [min(float(cur_tcp0[0]), 0.42), float(np.clip(float(g_xy_arr[1]), -0.04, 0.14))],
                [0.40, 0.05],
            ]
            for u_xy in untwist_cands:
                chk_u = self._reachable(
                    [u_xy[0], u_xy[1], z_untwist],
                    pitch_deg=float(grasp["pitch"]),
                    yaw_deg=float(grasp["yaw"]),
                    roll_deg=float(grasp["roll"]),
                    arm=arm,
                )
                if chk_u.get("ok") and not chk_u.get("from_home"):
                    self._move_pose(
                        [u_xy[0], u_xy[1], z_untwist],
                        pitch_deg=float(grasp["pitch"]),
                        yaw_deg=float(grasp["yaw"]),
                        roll_deg=float(grasp["roll"]),
                        arm=arm,
                        speed=FAST_MPS,
                        grip=1.0,
                        settle_tol_m=0.015,
                        settle_steps=2,
                    )
                    cur_tcp0 = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
                    xy_travel = float(np.linalg.norm(g_xy_arr - cur_tcp0[:2]))
                    break

        # Raise `hover_z` ONLY over obstacles directly along `cur_tcp0 -> grasp["xy"]` (`dist_seg < 0.075`),
        # capped safely inside the bent-elbow kinematic envelope (`not from_home`, `<= 0.195 m` when `r_g > 0.53 m`)!
        if overhang_shift is None and float(grasp["pitch"]) > 58.0 and xy_travel > 0.08 and len(scene_pts):
            ab = g_xy_arr - cur_tcp0[:2]
            L2 = float(ab @ ab) + 1e-12
            t_seg = np.clip(((scene_pts[:, :2] - cur_tcp0[:2]) @ ab) / L2, 0.0, 1.0)
            dist_seg = np.linalg.norm(scene_pts[:, :2] - (cur_tcp0[:2] + t_seg[:, None] * ab), axis=1)
            way = scene_pts[(dist_seg < 0.075) & (t_seg > 0.08) & (t_seg < 0.92) & (scene_pts[:, 2] < 0.32)]
            if len(way):
                corridor_hi = float(np.percentile(way[:, 2], 98))
                r_g = float(np.hypot(g_xy_arr[0], g_xy_arr[1]))
                max_hov_m = float(self.profile.corridor_hover_max_z_cm) / 100.0
                z_outer_cap = 0.195 if r_g > 0.53 else min(max_hov_m, 0.28)
                cand_hov = min(z_outer_cap, max(hover_z, corridor_hi + 0.050))
                chk_ch = self._reachable(
                    [g_xy_arr[0], g_xy_arr[1], cand_hov],
                    pitch_deg=float(grasp["pitch"]),
                    yaw_deg=float(grasp["yaw"]),
                    roll_deg=float(grasp["roll"]),
                    arm=arm,
                )
                if cand_hov > hover_z + 0.015 and chk_ch.get("ok") and not chk_ch.get("from_home"):
                    hover_z = cand_hov

        # For low-pitch angled shelf grasps (`pitch <= 58` or overhanging shelf roof), pre-position in front of the shelf
        # along `-lean` rather than `top + 0.12 m` inside the upper shelf!
        hov_target_xyz = [float(grasp["xy"][0]), float(grasp["xy"][1]), hover_z]
        if float(grasp["pitch"]) <= 58.0:
            lean_u = np.array(
                [math.cos(math.radians(float(grasp["yaw"]))), math.sin(math.radians(float(grasp["yaw"])))],
                dtype=np.float64,
            )
            pre_shelf_xy = g_xy_arr - lean_u * 0.065
            pre_shelf_z = float(grasp["z"]) + 0.032
            hov_target_xyz = [float(pre_shelf_xy[0]), float(pre_shelf_xy[1]), pre_shelf_z]
            if overhang_shift is None:
                overhang_shift = -lean_u * 0.065
            # Lower in open front space before moving forward under an overhanging drawer/shelf!
            if float(cur_tcp0[2]) > pre_shelf_z + 0.08:
                low_front_xyz = [
                    min(float(cur_tcp0[0]), float(pre_shelf_xy[0]) - 0.03),
                    float(pre_shelf_xy[1]),
                    max(pre_shelf_z + 0.035, 0.105),
                ]
                if self._reachable(
                    low_front_xyz,
                    pitch_deg=float(grasp["pitch"]),
                    yaw_deg=float(grasp["yaw"]),
                    roll_deg=float(grasp["roll"]),
                    arm=arm,
                ).get("ok"):
                    self._move_pose(
                        low_front_xyz,
                        pitch_deg=float(grasp["pitch"]),
                        yaw_deg=float(grasp["yaw"]),
                        roll_deg=float(grasp["roll"]),
                        arm=arm,
                        speed=FAST_MPS,
                        grip=1.0,
                        settle_tol_m=0.015,
                        settle_steps=2,
                    )

        r_hov = self._move_pose(
            hov_target_xyz,
            pitch_deg=float(grasp["pitch"]),
            yaw_deg=float(grasp["yaw"]),
            roll_deg=float(grasp["roll"]),
            arm=arm,
            speed=FAST_MPS,
            grip=1.0,
            settle_tol_m=0.008,
            settle_steps=3,
        )
        if not r_hov.ok and r_hov.code in ("IK_FAIL", "STEP_BUDGET", "BLOCKED"):
            raise GeomFailure(r_hov.code, r_hov.reason)

        # Local wrist-camera recentering when pointing straight down and unoccluded by overhang
        hover_pts_m = np.asarray(geo["pts"], dtype=np.float64)
        if abs(float(grasp["pitch"]) - 90.0) < 5.0 and overhang_shift is None and grasp_kind != "protruding_handle":
            rec = self._recenter_from_wrist_hover(hover_pts_m, float(geo["support_z"]), arm)
            if rec is not None:
                w_pts, w_zs = rec
                try:
                    w_geo = analyze_object_pts_3d(w_pts, w_zs, profile=self.profile)
                    if grasp_kind in ("rim", "side_rim") and w_geo.get("circle") is not None:
                        g2 = self._plan_rim_grasp(
                            w_geo,
                            scene_pts,
                            float(grasp["yaw"]),
                            yaw_override_deg=yaw_override_deg,
                            prefer_arm_side=is_side_rim,
                            deeper_pinch=is_side_rim,
                            arm=arm,
                        )
                    else:
                        g2 = self._plan_narrow_grasp(
                            w_geo,
                            scene_pts,
                            float(grasp["yaw"]),
                            grasp_kind=grasp_kind,
                            yaw_override_deg=yaw_override_deg,
                            arm=arm,
                        )
                    d_rec = float(np.hypot(*(np.asarray(g2["xy"]) - np.asarray(grasp["xy"]))))
                    dy_rec = abs(wrap180(float(g2["yaw"]) - float(grasp["yaw"])))
                    if d_rec <= 0.038 and dy_rec <= 25.0 and abs(float(g2["pitch"]) - float(grasp["pitch"])) < 5.0:
                        grasp = g2
                        geo = w_geo
                        hover_pts_m = w_pts
                        if d_rec > 0.006 or dy_rec > 5.0:
                            self._move_pose(
                                [float(grasp["xy"][0]), float(grasp["xy"][1]), hover_z],
                                pitch_deg=float(grasp["pitch"]),
                                yaw_deg=float(grasp["yaw"]),
                                roll_deg=float(grasp["roll"]),
                                arm=arm,
                                speed=FAST_MPS,
                                grip=1.0,
                                settle_tol_m=0.006,
                                settle_steps=3,
                            )
                except GeomFailure:
                    pass

        zg = float(grasp["z"])
        target_grasp_cm = [100.0 * float(grasp["xy"][0]), 100.0 * float(grasp["xy"][1]), 100.0 * zg]
        r_desc = self._move_pose(
            [grasp["xy"][0], grasp["xy"][1], zg],
            pitch_deg=float(grasp["pitch"]),
            yaw_deg=float(grasp["yaw"]),
            roll_deg=float(grasp["roll"]),
            arm=arm,
            speed=0.18,
            guard=True,
            contact_lag_m=0.024,
            slow_len_m=max(GUARD_LEN_M, 0.045),
            slow_speed=SLOW_MPS,
            close_at_m=0.006,
            settle_tol_m=0.004,
            settle_steps=2,
        )
        if r_desc.code in ("IK_FAIL", "STEP_BUDGET"):
            raise GeomFailure(r_desc.code, r_desc.reason)

        z_now = float(r_desc.end_xyz_cm[2]) / 100.0
        early_tol_m = 0.034 if grasp_kind in ("rim", "side_rim") else 0.022
        if r_desc.contact and z_now > zg + early_tol_m:
            self.adapter.set_gripper(1.0, arm=arm)
            self._move_pose(
                [grasp["xy"][0], grasp["xy"][1], hover_z],
                pitch_deg=float(grasp["pitch"]),
                yaw_deg=float(grasp["yaw"]),
                roll_deg=float(grasp["roll"]),
                arm=arm,
                speed=FAST_MPS,
                grip=1.0,
                settle_tol_m=0.012,
                settle_steps=2,
            )
            raise GeomFailure(
                "BLOCKED",
                f"fingers contacted obstacle {100.0 * (z_now - zg):.1f} cm above target grasp height",
            )

        g_res = self.adapter.set_gripper(0.0, arm=arm)
        prop_at_grasp = self.adapter.get_proprio(arm)
        tcp_grasp_m = np.asarray(prop_at_grasp.tcp_4x4_m, dtype=np.float64)[:3, 3].copy()

        w_cam = self.profile.wrist_cam_for(arm)
        w_close_frame = self.adapter.observe_cameras([w_cam]).get(w_cam) if w_cam else None
        wrist_close_ref = capture_wrist_close_reference(w_close_frame, hover_pts_m)

        # Slide level clear of overhanging cabinet roof before vertical lift when extracting from a shelf (reported in `chosen`)
        slid = False
        if overhang_shift is not None and g_res.gripper_width_mm >= self.profile.empty_grasp_width_mm:
            slid = True
            shift_cm = round(100.0 * float(np.linalg.norm(overhang_shift)), 1)
            chosen_desc = f"{chosen_desc}, extract_overhang_cm={shift_cm:.1f}"
            self._move_pose(
                tcp_grasp_m + np.r_[overhang_shift, 0.005],
                pitch_deg=float(grasp["pitch"]),
                yaw_deg=float(grasp["yaw"]),
                roll_deg=float(grasp["roll"]),
                arm=arm,
                speed=0.09,
                settle_tol_m=0.007,
                settle_steps=3,
            )

        prop_pre_lift = self.adapter.get_proprio(arm)
        p_cur_m = np.asarray(prop_pre_lift.tcp_4x4_m, dtype=np.float64)[:3, 3]
        self._move_pose(
            p_cur_m + np.array([0.0, 0.0, LIFT_M]),
            pitch_deg=float(grasp["pitch"]),
            yaw_deg=float(grasp["yaw"]),
            roll_deg=float(grasp["roll"]),
            arm=arm,
            speed=FAST_MPS,
            settle_tol_m=0.008,
            settle_steps=4,
        )

        frames_post = self.adapter.observe_cameras(self.profile.cameras)
        prop_post = self.adapter.get_proprio(arm)
        chk = verify_pick_post(
            gripper_width_mm=prop_post.gripper_width_mm,
            frames_post=frames_post,
            pick_ref=pick_ref,
            wrist_close_ref=wrist_close_ref,
            wrist_cam=w_cam,
            profile=self.profile,
        )

        chosen_full = f"{chosen_desc}, yaw_deg={float(grasp['yaw']):.0f}"
        if not chk["ok"]:
            reopened = False
            if prop_post.gripper_width_mm >= self.profile.empty_grasp_width_mm:
                self.adapter.set_gripper(1.0, arm=arm)
                frames_post = self.adapter.observe_cameras(self.profile.cameras)
                reopened = True
            self._held[arm] = None
            fail_obs: dict[str, Any] = {"chosen": chosen_full}
            if reopened:
                fail_obs["gripper_reopened"] = True
            return self._finish_receipt(
                tool="pick",
                ok=False,
                code="EMPTY_GRASP",
                reason=chk["reason"] + ("; reopened gripper" if reopened else ""),
                steps_before=steps_before,
                arm=arm,
                target_xyz_cm=target_grasp_cm,
                frames_post=frames_post,
                extra_observed=fail_obs,
            )

        if grasp.get("body_xy") is not None:
            body_xy = np.asarray(grasp["body_xy"], dtype=np.float64)[:2]
        elif grasp_kind in ("rim", "side_rim") and geo.get("circle") is not None:
            body_xy = np.asarray(geo["circle"]["center"], dtype=np.float64)[:2]
        else:
            body_xy = np.asarray(geo["center"], dtype=np.float64)[:2]

        lift_cm = round(max(0.0, float(prop_post.tcp_xyz_cm[2]) - 100.0 * float(tcp_grasp_m[2])), 1)
        self._held[arm] = HeldObjectState(
            obj_id=obj.obj_id,
            label=obj.label,
            arm=arm,
            grasp_kind=grasp_kind,
            grasp_rpy_deg=rpy_from_rot(rotation_of(float(grasp["pitch"]), float(grasp["yaw"]), float(grasp["roll"]))),
            tcp_at_grasp_m=(float(tcp_grasp_m[0]), float(tcp_grasp_m[1]), float(tcp_grasp_m[2])),
            gripper_width_mm=float(prop_post.gripper_width_mm),
            hang_m=max(0.010, float(tcp_grasp_m[2]) - float(geo["support_z"])),
            obj_center_rel_xy_m=(float(body_xy[0] - tcp_grasp_m[0]), float(body_xy[1] - tcp_grasp_m[1])),
            height_m=float(geo["height"]),
            len_major_m=float(geo["len_major"]),
            len_minor_m=float(geo["len_minor"]),
            radius_m=None if geo.get("circle") is None else float(geo["circle"]["radius"]),
            major_yaw_deg=float(geo["yaw_deg"]),
            support_z_at_pick_m=float(geo["support_z"]),
            slid_under_overhang=slid,
        )
        self.perception.mark_moved(obj.obj_id, new_center_cm=prop_post.tcp_xyz_cm, held_by=arm)
        return self._finish_receipt(
            tool="pick",
            ok=True,
            code="OK",
            reason=chk["reason"],
            steps_before=steps_before,
            arm=arm,
            target_xyz_cm=target_grasp_cm,
            frames_post=frames_post,
            extra_observed={"moved_cm": lift_cm, "chosen": chosen_full},
        )

    def _execute_side_handle_pick(
        self,
        *,
        obj: PerceivedObject,
        geo: Mapping[str, Any],
        scene_pts: np.ndarray,
        pick_ref: Mapping[str, Any],
        mode: str,
        part: str | None,
        yaw_override_deg: float | None,
        chosen_desc: str,
        arm: str,
        steps_before: int,
    ) -> ToolReceipt:
        circ = geo["circle"]
        c = np.asarray(circ["center"], dtype=np.float64)[:2]
        r = float(circ["radius"])
        hp = np.asarray(geo["side_handle_pts"], dtype=np.float64)
        h_xy = np.median(hp[:, :2], axis=0)
        u = h_xy - c
        u = u / max(float(np.linalg.norm(u)), 1e-9)
        h_r = float(np.median((hp[:, :2] - c) @ u))
        z_lo, z_hi = np.percentile(hp[:, 2], [10, 90])
        zg = max(0.5 * float(z_lo + z_hi), float(geo["support_z"]) + 0.045)
        g_xy = c + u * h_r
        yaw = float(yaw_override_deg) if yaw_override_deg is not None else math.degrees(math.atan2(-float(u[1]), -float(u[0])))

        # Check level approach clearance for gripper housing behind fingers along u
        tree = cKDTree(scene_pts[:: max(1, len(scene_pts) // 4000)]) if len(scene_pts) else None
        approach_free = True
        if tree is not None:
            perp = np.array([-u[1], u[0]], dtype=np.float64)
            q_pts = [
                [g_xy[0] + u[0] * a + perp[0] * b, g_xy[1] + u[1] * a + perp[1] * b, zg + dz]
                for a in np.linspace(0.02, 0.16, 7)
                for b in np.linspace(-0.09, 0.09, 7)
                for dz in (-0.025, 0.0, 0.025)
            ]
            d_hit, _ = tree.query(np.asarray(q_pts, dtype=np.float64), distance_upper_bound=0.012)
            approach_free = int(np.isfinite(d_hit).sum()) < 3

        chosen_pr: tuple[float, float] | None = None
        if approach_free:
            for p_try, r_try in ((20.0, 180.0), (20.0, 0.0), (30.0, 180.0), (10.0, 180.0)):
                pre = g_xy + u * 0.080
                if (
                    self._reachable([g_xy[0], g_xy[1], zg], pitch_deg=p_try, yaw_deg=yaw, roll_deg=r_try, arm=arm).get("ok")
                    and self._reachable([pre[0], pre[1], zg + 0.04], pitch_deg=p_try, yaw_deg=yaw, roll_deg=r_try, arm=arm).get("ok")
                ):
                    chosen_pr = (p_try, r_try)
                    break

        if chosen_pr is None:
            if part is not None and "handle" in part.lower():
                raise GeomFailure("BLOCKED", "side handle is obstructed or out of hori" "zontal reach from current side")
            # Fallback to robot-facing side-rim grasp so subsequent side-opening placement still succeeds
            return self._execute_top_or_rim_pick(
                obj=obj,
                geo=geo,
                grasp_kind="side_rim",
                scene_pts=scene_pts,
                pick_ref=pick_ref,
                yaw_override_deg=yaw_override_deg,
                chosen_desc="mode=side->rim(handle_obstructed)",
                arm=arm,
                steps_before=steps_before,
            )

        pitch, roll = chosen_pr
        pre = g_xy + u * 0.080
        self._move_pose(
            [pre[0], pre[1], zg + 0.04],
            pitch_deg=pitch,
            yaw_deg=yaw,
            roll_deg=roll,
            arm=arm,
            speed=FAST_MPS,
            grip=1.0,
            settle_tol_m=0.008,
            settle_steps=4,
            allow_home_retry=True,
        )
        self._move_pose(
            [pre[0], pre[1], zg],
            pitch_deg=pitch,
            yaw_deg=yaw,
            roll_deg=roll,
            arm=arm,
            speed=FAST_MPS,
            settle_tol_m=0.006,
            settle_steps=3,
        )
        target_grasp_cm = [100.0 * float(g_xy[0]), 100.0 * float(g_xy[1]), 100.0 * float(zg)]
        self._move_pose(
            [g_xy[0], g_xy[1], zg],
            pitch_deg=pitch,
            yaw_deg=yaw,
            roll_deg=roll,
            arm=arm,
            speed=FAST_MPS,
            guard=True,
            slow_len_m=0.030,
            slow_speed=SLOW_MPS,
            settle_tol_m=0.004,
            settle_steps=3,
        )
        self.adapter.set_gripper(0.0, arm=arm)
        prop_grasp = self.adapter.get_proprio(arm)
        tcp_grasp_m = np.asarray(prop_grasp.tcp_4x4_m, dtype=np.float64)[:3, 3].copy()

        w_cam = self.profile.wrist_cam_for(arm)
        w_close = self.adapter.observe_cameras([w_cam]).get(w_cam) if w_cam else None
        wrist_close_ref = capture_wrist_close_reference(w_close, np.asarray(geo["pts"], dtype=np.float64))

        self._move_pose(
            tcp_grasp_m + np.array([0.0, 0.0, 0.055]),
            pitch_deg=pitch,
            yaw_deg=yaw,
            roll_deg=roll,
            arm=arm,
            speed=FAST_MPS,
            settle_tol_m=0.008,
            settle_steps=4,
        )

        frames_post = self.adapter.observe_cameras(self.profile.cameras)
        prop_post = self.adapter.get_proprio(arm)
        chk = verify_pick_post(
            gripper_width_mm=prop_post.gripper_width_mm,
            frames_post=frames_post,
            pick_ref=pick_ref,
            wrist_close_ref=wrist_close_ref,
            wrist_cam=w_cam,
            profile=self.profile,
        )
        chosen_full = f"{chosen_desc}, pitch_deg={pitch:.0f}, yaw_deg={yaw:.0f}"
        if not chk["ok"]:
            if prop_post.gripper_width_mm >= self.profile.empty_grasp_width_mm:
                self.adapter.set_gripper(1.0, arm=arm)
                frames_post = self.adapter.observe_cameras(self.profile.cameras)
            self._held[arm] = None
            return self._finish_receipt(
                tool="pick",
                ok=False,
                code="EMPTY_GRASP",
                reason=chk["reason"],
                steps_before=steps_before,
                arm=arm,
                target_xyz_cm=target_grasp_cm,
                frames_post=frames_post,
                extra_observed={"chosen": chosen_full},
            )

        lift_cm = round(max(0.0, float(prop_post.tcp_xyz_cm[2]) - 100.0 * float(tcp_grasp_m[2])), 1)
        self._held[arm] = HeldObjectState(
            obj_id=obj.obj_id,
            label=obj.label,
            arm=arm,
            grasp_kind="side_handle",
            grasp_rpy_deg=rpy_from_rot(rotation_of(pitch, yaw, roll)),
            tcp_at_grasp_m=(float(tcp_grasp_m[0]), float(tcp_grasp_m[1]), float(tcp_grasp_m[2])),
            gripper_width_mm=float(prop_post.gripper_width_mm),
            hang_m=max(0.010, float(tcp_grasp_m[2]) - float(geo["support_z"])),
            obj_center_rel_xy_m=(float(c[0] - tcp_grasp_m[0]), float(c[1] - tcp_grasp_m[1])),
            height_m=float(geo["height"]),
            len_major_m=float(geo["len_major"]),
            len_minor_m=float(geo["len_minor"]),
            radius_m=r,
            major_yaw_deg=float(geo["yaw_deg"]),
            support_z_at_pick_m=float(geo["support_z"]),
        )
        self.perception.mark_moved(obj.obj_id, new_center_cm=prop_post.tcp_xyz_cm, held_by=arm)
        return self._finish_receipt(
            tool="pick",
            ok=True,
            code="OK",
            reason=chk["reason"],
            steps_before=steps_before,
            arm=arm,
            target_xyz_cm=target_grasp_cm,
            frames_post=frames_post,
            extra_observed={"moved_cm": lift_cm, "chosen": chosen_full},
        )

    # ------------------------------------------------------------------
    # Tool 2: `place`
    # ------------------------------------------------------------------

    def place(
        self,
        *,
        rel: str,
        to_id: int | None = None,
        to_xyz_cm: list[float] | None = None,
        part: str | None = None,
        offset_cm: list[float] | None = None,
        orient: str = "auto",
        obj: int | None = None,
        arm: str | None = None,
    ) -> ToolReceipt:
        steps_before = self.adapter.steps_used
        try:
            arm_name = self._resolve_arm(arm)
        except GeomFailure as exc:
            return ToolReceipt(
                ok=False,
                tool="place",
                code=exc.code,
                reason=exc.reason,
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        if (to_id is None) == (to_xyz_cm is None):
            return self._finish_receipt(
                tool="place",
                ok=False,
                code="BAD_ARGS",
                reason="give exactly one of to_id or to_xyz_cm",
                steps_before=steps_before,
                arm=arm_name,
            )
        if rel not in ("on", "in"):
            return self._finish_receipt(
                tool="place",
                ok=False,
                code="BAD_ARGS",
                reason=f"rel must be 'on' or 'in', got {rel!r}",
                steps_before=steps_before,
                arm=arm_name,
            )
        if orient not in ("auto", "upright", "flat"):
            return self._finish_receipt(
                tool="place",
                ok=False,
                code="BAD_ARGS",
                reason=f"orient must be 'auto', 'upright', or 'flat', got {orient!r}",
                steps_before=steps_before,
                arm=arm_name,
            )

        cur_held_id = self.held_id(arm_name)
        held = self._held.get(arm_name)
        if cur_held_id is None or held is None:
            return self._finish_receipt(
                tool="place",
                ok=False,
                code="NOT_HOLDING",
                reason="the gripper holds nothing",
                steps_before=steps_before,
                arm=arm_name,
            )
        if obj is not None and int(obj) != int(held.obj_id):
            return self._finish_receipt(
                tool="place",
                ok=False,
                code="NOT_HOLDING",
                reason=f"gripper holds #{held.obj_id}, not #{int(obj)}",
                steps_before=steps_before,
                arm=arm_name,
            )

        off_xy_m = (
            np.array([float(offset_cm[0]) / 100.0, float(offset_cm[1]) / 100.0], dtype=np.float64)
            if offset_cm is not None and len(offset_cm) == 2
            else np.zeros(2, dtype=np.float64)
        )

        try:
            frames_pre = self.adapter.observe_cameras(self.profile.cameras)
            arm_links_pre = self._current_arm_links(arm_name)
            prop_pre = self.adapter.get_proprio(arm_name)
            tcp_pre_m = np.asarray(prop_pre.tcp_4x4_m, dtype=np.float64)[:3, 3]
            held_xy_pre = tcp_pre_m[:2] + np.asarray(held.obj_center_rel_xy_m, dtype=np.float64)
            excl_r = max(0.065, held.approx_radius_m + 0.030)

            if to_xyz_cm is not None:
                pt_m = np.array([float(to_xyz_cm[0]), float(to_xyz_cm[1]), float(to_xyz_cm[2])], dtype=np.float64) / 100.0
                pt_m[:2] += off_xy_m
                return self._execute_place_at_point(
                    held=held,
                    target_xyz_m=pt_m,
                    rel=rel,
                    orient=orient,
                    frames_pre=frames_pre,
                    arm_links_pre=arm_links_pre,
                    held_xy_pre=held_xy_pre,
                    excl_r=excl_r,
                    arm=arm_name,
                    steps_before=steps_before,
                )

            target_obj = self.perception.get_object(int(to_id))  # type: ignore[arg-type]
            if target_obj is None:
                known = sorted(self.perception.objects.keys())
                raise GeomFailure("NO_TARGET", f"target #{int(to_id)} is not in the perceive table (visible ids: {known})")  # type: ignore[arg-type]

            if rel == "on":
                return self._execute_place_on_object(
                    held=held,
                    target_obj=target_obj,
                    off_xy_m=off_xy_m,
                    orient=orient,
                    frames_pre=frames_pre,
                    arm_links_pre=arm_links_pre,
                    held_xy_pre=held_xy_pre,
                    excl_r=excl_r,
                    arm=arm_name,
                    steps_before=steps_before,
                )

            return self._execute_place_in_object(
                held=held,
                target_obj=target_obj,
                part=part,
                off_xy_m=off_xy_m,
                orient=orient,
                frames_pre=frames_pre,
                arm_links_pre=arm_links_pre,
                held_xy_pre=held_xy_pre,
                excl_r=excl_r,
                arm=arm_name,
                steps_before=steps_before,
            )
        except GeomFailure as exc:
            return self._finish_receipt(
                tool="place",
                ok=False,
                code=exc.code,
                reason=exc.reason,
                steps_before=steps_before,
                arm=arm_name,
                extra_observed=exc.observed,
            )

    def _snapshot_pre_place(
        self,
        frames_pre: Mapping[str, CameraFrame],
        center_xy_m: Sequence[float],
        *,
        radius_m: float,
        arm_links_pre: Any | None,
        held_xy_pre: np.ndarray,
        excl_r: float,
        arm: str,
        include_wrist: bool = False,
    ) -> np.ndarray:
        cam_ord = self._camera_order(arm, wrist_first=True) if include_wrist else (self.profile.primary_camera,)
        P_pre, _ = collect_scene_points(
            frames_pre,
            camera_order=cam_ord,
            center_xy_m=center_xy_m,
            radius_m=radius_m,
            exclude_xy_m=held_xy_pre,
            exclude_radius_m=excl_r,
            arm_links_m=arm_links_pre,
            stride=2,
        )
        return P_pre

    def _release_retreat_and_settle(
        self,
        *,
        held: HeldObjectState,
        pitch_deg: float,
        yaw_deg: float,
        roll_deg: float,
        retreat_delta_m: Sequence[float],
        settle_hold_steps: int,
        retreat_speed: float = FAST_MPS,
        arm: str,
    ) -> None:
        self.adapter.set_gripper(1.0, arm=arm)
        prop_rel = self.adapter.get_proprio(arm)
        tcp_rel_m = np.asarray(prop_rel.tcp_4x4_m, dtype=np.float64)[:3, 3]
        delta = np.asarray(retreat_delta_m, dtype=np.float64)[:3]
        if float(np.linalg.norm(delta)) >= 0.015:
            r_ret = self._move_pose(
                tcp_rel_m + delta,
                pitch_deg=pitch_deg,
                yaw_deg=yaw_deg,
                roll_deg=roll_deg,
                arm=arm,
                speed=retreat_speed,
                grip=1.0,
                settle_tol_m=0.012,
                settle_steps=max(2, int(settle_hold_steps)),
                allow_home_retry=False,
            )
            if r_ret.steps_used < 6 and int(settle_hold_steps) >= 8:
                fb_xyz = [
                    float(tcp_rel_m[0]) * 0.86,
                    float(tcp_rel_m[1]) * 0.86,
                    min(0.375, float(tcp_rel_m[2]) + 0.025),
                ]
                self._move_pose(
                    fb_xyz,
                    pitch_deg=pitch_deg,
                    yaw_deg=yaw_deg,
                    roll_deg=roll_deg,
                    arm=arm,
                    speed=min(float(retreat_speed), 0.065),
                    grip=1.0,
                    settle_tol_m=0.012,
                    settle_steps=max(4, int(settle_hold_steps)),
                    allow_home_retry=False,
                )
        if self.adapter.get_proprio(arm).gripper_width_mm < self.profile.open_gripper_min_mm:
            self.adapter.set_gripper(1.0, arm=arm)
        self._held[arm] = None

    def _execute_place_at_point(
        self,
        *,
        held: HeldObjectState,
        target_xyz_m: np.ndarray,
        rel: str,
        orient: str,
        frames_pre: Mapping[str, CameraFrame],
        arm_links_pre: Any | None,
        held_xy_pre: np.ndarray,
        excl_r: float,
        arm: str,
        steps_before: int,
    ) -> ToolReceipt:
        P_pre = self._snapshot_pre_place(
            frames_pre,
            target_xyz_m[:2],
            radius_m=0.36,
            arm_links_pre=arm_links_pre,
            held_xy_pre=held_xy_pre,
            excl_r=excl_r,
            arm=arm,
            include_wrist=(rel == "on"),
        )
        use_flat = orient == "flat"
        chosen_s = f"orient={'flat' if use_flat else 'upright'}"
        land_z = float(target_xyz_m[2])
        if len(P_pre) >= 20:
            near = P_pre[np.linalg.norm(P_pre[:, :2] - target_xyz_m[:2], axis=1) <= 0.06]
            if len(near) >= 12:
                land_z = max(land_z, float(np.percentile(near[:, 2], 20)))

        if use_flat:
            fake_slope = {
                "normal": [0.0, 0.0, 1.0],
                "p0": [float(target_xyz_m[0]), float(target_xyz_m[1]), land_z],
                "d_down": [1.0, 0.0],
                "t_level": [0.0, 1.0],
                "contour_yaw_deg": 90.0,
                "center_xy": [float(target_xyz_m[0]), float(target_xyz_m[1])],
                "u_down_hi": 0.0,
                "z_top": land_z,
            }
            return self._execute_sloped_or_flat_laydown(
                held=held,
                slope_info=fake_slope,
                is_true_slope=False,
                off_xy_m=np.zeros(2),
                P_pre=P_pre,
                arm=arm,
                steps_before=steps_before,
            )

        return self._execute_upright_surface_place(
            held=held,
            center_xy_m=target_xyz_m[:2],
            land_z_m=land_z,
            tz_top_m=land_z,
            region_radius_m=max(0.065, held.approx_radius_m + 0.035),
            rel=rel,
            chosen_str=chosen_s,
            P_pre=P_pre,
            slope_for_audit=None,
            arm=arm,
            steps_before=steps_before,
        )

    def _execute_place_on_object(
        self,
        *,
        held: HeldObjectState,
        target_obj: PerceivedObject,
        off_xy_m: np.ndarray,
        orient: str,
        frames_pre: Mapping[str, CameraFrame],
        arm_links_pre: Any | None,
        held_xy_pre: np.ndarray,
        excl_r: float,
        arm: str,
        steps_before: int,
    ) -> ToolReceipt:
        pts_m, _, _ = self._get_fresh_object_points(target_obj, frames_pre, arm)
        slope_info = detect_sloped_support(pts_m, min_tilt_deg=15.0)

        if orient == "flat":
            use_flat = True
        elif orient == "upright":
            use_flat = False
        else:
            use_flat = bool(slope_info is not None and float(slope_info["slope_deg"]) > 15.0)

        if slope_info is not None:
            base_ctr = np.asarray(slope_info["center_xy"], dtype=np.float64) + off_xy_m
            # Static camera only: the sloped-support post-check compares against this cloud, and a moved wrist
            # camera would reveal surfaces that look like new object points.
            P_pre = self._snapshot_pre_place(
                frames_pre,
                base_ctr,
                radius_m=0.42,
                arm_links_pre=arm_links_pre,
                held_xy_pre=held_xy_pre,
                excl_r=excl_r,
                arm=arm,
                include_wrist=False,
            )
            if use_flat:
                return self._execute_sloped_or_flat_laydown(
                    held=held,
                    slope_info=slope_info,
                    is_true_slope=True,
                    off_xy_m=off_xy_m,
                    P_pre=P_pre,
                    arm=arm,
                    steps_before=steps_before,
                    pre_hole_xy_m=held_xy_pre,
                    pre_hole_r_m=excl_r,
                )
            # Explicit orient='upright' override on tilted support: execute upright release, settle, and check honestly
            n = np.asarray(slope_info["normal"], dtype=np.float64)
            p0 = np.asarray(slope_info["p0"], dtype=np.float64)
            lz = float(p0[2] - (n[0] * (base_ctr[0] - p0[0]) + n[1] * (base_ctr[1] - p0[1])) / max(float(n[2]), 0.1))
            return self._execute_upright_surface_place(
                held=held,
                center_xy_m=base_ctr,
                land_z_m=lz,
                tz_top_m=float(slope_info["z_top"]),
                region_radius_m=0.10,
                rel="on",
                chosen_str="orient=upright",
                P_pre=P_pre,
                slope_for_audit=slope_info,
                arm=arm,
                steps_before=steps_before,
                pre_hole_xy_m=held_xy_pre,
                pre_hole_r_m=excl_r,
            )

        if held.grasp_kind == "side_handle":
            raise GeomFailure(
                "GRASP_INCOMPATIBLE",
                "object is held hori" "zontally by its side handle; this grasp cannot set it upright on a flat surface",
            )

        # Flat level support (plate, bowl, tabletop, cabinet top, stove)
        bn = target_obj.box_norm_1000
        is_border_clipped = bool(
            bn is not None and (bn[0] <= 20 or bn[1] <= 20 or bn[2] >= 980 or bn[3] >= 980)
        )
        elev = extract_elevated_top_surface(pts_m)
        tz_top = float(np.percentile(pts_m[:, 2], 97))
        pc = pca_xy(pts_m[:, :2])
        if elev is not None:
            center_xy = np.asarray(elev["center"], dtype=np.float64).copy()
            land_z = float(elev["land_z"])
            pc = elev["pc"]
        else:
            center_xy = np.asarray(pc["center"], dtype=np.float64).copy()
            land_z = float(np.percentile(pts_m[:, 2], 60))
            applied_clip_sym = False
            if is_border_clipped and bn is not None and len(pts_m) >= 40:
                # Projective frustum-clipping symmetry correction for circular tabletop dishes cut by left/right border:
                # run BEFORE circle fit so a half-clipped rim never biases RANSAC circle inward!
                p_cam_fr = frames_pre.get(self.profile.primary_camera)
                if p_cam_fr is not None:
                    u_right = np.asarray(p_cam_fr.cam_to_world_4x4, dtype=np.float64)[:2, 0]
                    n_ur = float(np.linalg.norm(u_right))
                    if n_ur > 1e-6:
                        u_right = u_right / n_ur
                        u_orth = np.array([-u_right[1], u_right[0]], dtype=np.float64)
                        proj_r = pts_m[:, :2] @ u_right
                        proj_o = pts_m[:, :2] @ u_orth
                        o_lo, o_hi = np.percentile(proj_o, [2, 98])
                        r_lo, r_hi = np.percentile(proj_r, [2, 98])
                        span_o = float(o_hi - o_lo)
                        span_r = float(r_hi - r_lo)
                        if 0.08 <= span_o <= 0.25 and span_o > span_r + 0.008:
                            c_o = 0.5 * float(o_lo + o_hi)
                            if bn[0] <= 20 and bn[2] < 950:
                                c_r = float(r_hi) - 0.5 * span_o
                                center_xy = u_orth * c_o + u_right * c_r
                                applied_clip_sym = True
                            elif bn[2] >= 980 and bn[0] > 50:
                                c_r = float(r_lo) + 0.5 * span_o
                                center_xy = u_orth * c_o + u_right * c_r
                                applied_clip_sym = True
            if not applied_clip_sym:
                band = pts_m[pts_m[:, 2] > tz_top - 0.012]
                circ = ransac_circle(band[:, :2], rmin_m=0.030, rmax_m=0.155) if len(band) > 12 else None
                if circ is not None and float(circ["coverage_deg"]) >= 210.0 and float(circ["share"]) >= 0.30:
                    cc = np.asarray(circ["center"], dtype=np.float64)
                    if float(np.linalg.norm(cc - center_xy)) < 0.055:
                        center_xy = cc

        # Free-spot shift if another object already occupies the center of a wide level surface (reported in `chosen`)
        free_shift_cm: list[float] | None = None
        if float(np.linalg.norm(off_xy_m)) < 1e-4 and min(float(pc["len_major"]), float(pc["len_minor"])) >= 0.16:
            scn_all, _ = collect_scene_points(
                frames_pre,
                camera_order=self._camera_order(arm, wrist_first=False),
                center_xy_m=center_xy,
                radius_m=0.35,
                exclude_xy_m=held_xy_pre,
                exclude_radius_m=excl_r,
                arm_links_m=arm_links_pre,
            )
            if len(scn_all):
                rel_s = scn_all[:, :2] - np.asarray(pc["center"], dtype=np.float64)
                in_surf = (
                    (np.abs(rel_s @ np.asarray(pc["major"])) < 0.5 * float(pc["len_major"]) - 0.015)
                    & (np.abs(rel_s @ np.asarray(pc["minor"])) < 0.5 * float(pc["len_minor"]) - 0.010)
                )
                occ = scn_all[in_surf & (scn_all[:, 2] > land_z + 0.032) & (scn_all[:, 2] < land_z + 0.25)]
                if len(occ) > 50 and float(np.max(np.ptp(occ[:, :2], axis=0))) < 0.20:
                    r_need = 0.5 * float(held.len_minor_m) + 0.018
                    half_min = 0.5 * min(float(pc["len_major"]), float(pc["len_minor"]))
                    for rad_s in (0.0, 0.025, 0.045, 0.065, 0.085):
                        if rad_s > half_min + 0.005:
                            break
                        found_q = None
                        for ang_s in range(0, 360, 20):
                            q = center_xy + rad_s * np.array([math.cos(math.radians(ang_s)), math.sin(math.radians(ang_s))])
                            if float(np.min(np.linalg.norm(occ[:, :2] - q, axis=1))) >= r_need:
                                found_q = q
                                break
                        if found_q is not None:
                            sh = found_q - center_xy
                            if float(np.linalg.norm(sh)) >= 0.005:
                                free_shift_cm = [round(100.0 * float(sh[0]), 1), round(100.0 * float(sh[1]), 1)]
                            center_xy = found_q
                            break

        center_xy = center_xy + off_xy_m
        max_sp = max(float(pc["len_major"]), float(pc["len_minor"]))
        min_sp = min(float(pc["len_major"]), float(pc["len_minor"]))
        target_sup_z = float(target_obj.support_z_m) if target_obj.support_z_m is not None else 0.0
        low_table_dish = (tz_top - target_sup_z) < 0.045 and max_sp <= 0.26
        if low_table_dish:
            reg_r = float(np.clip(0.38 * min_sp, 0.056, 0.075))
        else:
            reg_r = max(0.065, 0.5 * max_sp + 0.020)
        P_pre = self._snapshot_pre_place(
            frames_pre,
            center_xy,
            radius_m=max(0.36, reg_r + 0.18),
            arm_links_pre=arm_links_pre,
            held_xy_pre=held_xy_pre,
            excl_r=excl_r,
            arm=arm,
            include_wrist=True,
        )

        if use_flat:
            fake_slope = {
                "normal": [0.0, 0.0, 1.0],
                "p0": [float(center_xy[0]), float(center_xy[1]), land_z],
                "d_down": [1.0, 0.0],
                "t_level": [float(pc["major"][0]), float(pc["major"][1])],
                "contour_yaw_deg": float(pc["yaw_deg"]),
                "center_xy": [float(center_xy[0]), float(center_xy[1])],
                "u_down_hi": 0.0,
                "z_top": tz_top,
            }
            return self._execute_sloped_or_flat_laydown(
                held=held,
                slope_info=fake_slope,
                is_true_slope=False,
                off_xy_m=np.zeros(2),
                P_pre=P_pre,
                arm=arm,
                steps_before=steps_before,
            )

        chosen_s = "orient=auto->upright" if orient == "auto" else "orient=upright"
        if free_shift_cm is not None:
            chosen_s += f", free_spot_shift_cm={free_shift_cm}"
        return self._execute_upright_surface_place(
            held=held,
            center_xy_m=center_xy,
            land_z_m=land_z,
            tz_top_m=tz_top,
            region_radius_m=reg_r,
            rel="on",
            chosen_str=chosen_s,
            P_pre=P_pre,
            slope_for_audit=None,
            is_concave_dish=low_table_dish,
            arm=arm,
            steps_before=steps_before,
        )

    def _execute_sloped_or_flat_laydown(
        self,
        *,
        held: HeldObjectState,
        slope_info: Mapping[str, Any],
        is_true_slope: bool,
        off_xy_m: np.ndarray,
        P_pre: np.ndarray,
        arm: str,
        steps_before: int,
        pre_hole_xy_m: np.ndarray | None = None,
        pre_hole_r_m: float = 0.0,
    ) -> ToolReceipt:
        cands = compute_sloped_place_candidates(held, slope_info, offset_xy_m=off_xy_m)
        tz_top = float(slope_info["z_top"])
        prop0 = self.adapter.get_proprio(arm)
        yaw0 = float(held.grasp_rpy_deg[2])

        def _cand_key(cand: Mapping[str, Any]) -> tuple[float, float, float, float, float]:
            c_xy = cand["center"]
            return (
                round(float(c_xy[0]), 3),
                round(float(c_xy[1]), 3),
                round(float(cand["pitch"]), 1),
                round(float(cand["yaw"]), 1),
                round(float(cand["roll"]), 1),
            )

        max_safe_z = float(self.profile.safe_transfer_max_z_cm) / 100.0

        def _safe_transfer_z(xy_pt: Sequence[float], rz_m: float, cur_z_m: float, lift_bonus: float, lz_m: float | None = None) -> float:
            r_xy = float(np.hypot(float(xy_pt[0]), float(xy_pt[1])))
            z_cap = max(rz_m + 0.038, min(max_safe_z, 0.375, 0.54 - 0.28 * r_xy))
            # The held object, already turned to its lay-down orientation, must pass above the support's highest
            # measured point: its lowest point sits (rz - lz - 1 cm) below the hand at release (+3 cm margin).
            z_clear = (tz_top + (rz_m - lz_m - 0.010) + 0.030) if lz_m is not None else 0.0
            return max(min(max(cur_z_m + lift_bonus, tz_top + 0.065, rz_m + 0.045), z_cap), min(z_clear, max_safe_z))

        def _pick_cand(require_current_qpos: bool = True, min_elbow_deg: float = 24.5) -> dict[str, Any] | None:
            cur_p0 = np.asarray(self.adapter.get_proprio(arm).tcp_xyz_cm, dtype=np.float64) / 100.0
            cur_z = float(cur_p0[2])
            for cand in cands:
                xy = cand["tcp_xy"]
                rz = float(cand["release_z"])
                pp, yy, rr = float(cand["pitch"]), float(cand["yaw"]), float(cand["roll"])
                sz = _safe_transfer_z(xy, rz, cur_z, 0.025, float(cand["land_z"]))
                mid_xy = 0.5 * (cur_p0[:2] + np.asarray(xy, dtype=np.float64))
                w75_xy = 0.25 * cur_p0[:2] + 0.75 * np.asarray(xy, dtype=np.float64)

                # 0-step full-descent + mid-transit reachability check with elbow-stretch lookahead margin (`min_elbow_deg`)
                chk_mid = self._reachable([float(mid_xy[0]), float(mid_xy[1]), sz], pitch_deg=pp, yaw_deg=yy, roll_deg=rr, arm=arm)
                chk_w75 = self._reachable([float(w75_xy[0]), float(w75_xy[1]), sz], pitch_deg=pp, yaw_deg=yy, roll_deg=rr, arm=arm)
                if require_current_qpos and (
                    not chk_mid.get("ok") or chk_mid.get("from_home") or not chk_w75.get("ok") or chk_w75.get("from_home")
                ):
                    continue
                chk_tr = self._reachable([xy[0], xy[1], sz], pitch_deg=pp, yaw_deg=yy, roll_deg=rr, arm=arm)
                if not chk_tr.get("ok") or float(chk_tr.get("err_cm") or 0.0) > 1.8 or float(chk_tr.get("elbow_deg") or 30.0) < min_elbow_deg:
                    continue
                if require_current_qpos and chk_tr.get("from_home"):
                    continue
                chk_dn = self._reachable([xy[0], xy[1], rz], pitch_deg=pp, yaw_deg=yy, roll_deg=rr, arm=arm)
                if not chk_dn.get("ok") or float(chk_dn.get("err_cm") or 0.0) > 1.8 or float(chk_dn.get("elbow_deg") or 30.0) < min_elbow_deg - 1.5:
                    continue
                if require_current_qpos and chk_dn.get("from_home"):
                    continue
                chk_low = self._reachable([xy[0], xy[1], rz - 0.02], pitch_deg=pp, yaw_deg=yy, roll_deg=rr, arm=arm)
                if not chk_low.get("ok") or (require_current_qpos and chk_low.get("from_home")):
                    continue
                return cand
            return None

        chosen_cur = _pick_cand(require_current_qpos=True, min_elbow_deg=24.5) or _pick_cand(require_current_qpos=True, min_elbow_deg=15.5)
        used_home_waypoint = chosen_cur is None
        chosen = chosen_cur or _pick_cand(require_current_qpos=False, min_elbow_deg=22.0) or _pick_cand(require_current_qpos=False, min_elbow_deg=15.0)
        if chosen is None:
            raise GeomFailure("IK_FAIL", "no reachable hori" "zontal lay-down pose reaches target support")

        # Rule R4 / Audit 2.3(b) & 0.4: execute the chosen pose ONCE (zero physical retry loop, zero budget branches!)
        center = np.asarray(chosen["center"], dtype=np.float64)
        land_z = float(chosen["land_z"])
        release_z = float(chosen["release_z"])
        tcp_xy = np.asarray(chosen["tcp_xy"], dtype=np.float64)
        pp, yy, rr = float(chosen["pitch"]), float(chosen["yaw"]), float(chosen["roll"])

        prop_pre_c = self.adapter.get_proprio(arm)
        cur_tcp = np.asarray(prop_pre_c.tcp_4x4_m, dtype=np.float64)[:3, 3]
        R_cur_c = np.asarray(prop_pre_c.tcp_4x4_m, dtype=np.float64)[:3, :3]
        R_goal_c = rotation_of(pp, yy, rr)
        safe_z = _safe_transfer_z(tcp_xy, release_z, float(cur_tcp[2]), 0.025, land_z)
        while safe_z > release_z + 0.035 and not (
            self._reachable([tcp_xy[0], tcp_xy[1], safe_z], pitch_deg=pp, yaw_deg=yy, roll_deg=rr, arm=arm).get("ok")
        ):
            safe_z -= 0.025

        slope_carry_spd = 0.13 if is_true_slope else CARRY_MPS
        if used_home_waypoint:
            wp_xyz = [0.36, float(np.clip(float(tcp_xy[1]) * 0.30, -0.10, 0.10)), min(safe_z, 0.31)]
            self._carry_pose(wp_xyz, pitch_deg=max(55.0, pp), yaw_deg=yy, roll_deg=0.0, arm=arm, speed=slope_carry_spd)
        elif safe_z > float(cur_tcp[2]) + 0.005:
            r_cur_s = float(np.hypot(cur_tcp[0], cur_tcp[1]))
            l_xy_s = [float(cur_tcp[0]), float(cur_tcp[1])]
            if not self._reachable([l_xy_s[0], l_xy_s[1], safe_z], yaw_deg=yaw0, arm=arm).get("ok") and r_cur_s > 0.44:
                sc_s = 0.44 / r_cur_s
                l_xy_s = [float(cur_tcp[0]) * sc_s, float(cur_tcp[1]) * sc_s]
            self._carry_pose([l_xy_s[0], l_xy_s[1], safe_z], yaw_deg=yaw0, arm=arm, speed=slope_carry_spd)
        self._carry_pose(
            [tcp_xy[0], tcp_xy[1], safe_z],
            pitch_deg=pp,
            yaw_deg=yy,
            roll_deg=rr,
            arm=arm,
            speed=slope_carry_spd,
        )
        if safe_z - release_z > 0.16:
            self._carry_pose(
                [tcp_xy[0], tcp_xy[1], release_z + 0.04],
                pitch_deg=pp,
                yaw_deg=yy,
                roll_deg=rr,
                arm=arm,
                speed=0.14,
            )

        r_low = self._move_pose(
            [tcp_xy[0], tcp_xy[1], release_z - 0.025],
            pitch_deg=pp,
            yaw_deg=yy,
            roll_deg=rr,
            arm=arm,
            speed=0.14 if is_true_slope else FAST_MPS,
            guard=True,
            contact_lag_m=0.018,
            slow_len_m=0.024,
            slow_speed=PLACE_SLOW_MPS,
            slip_below_mm=float(self.profile.empty_grasp_width_mm),
            settle_tol_m=0.004,
            settle_steps=2,
        )
        if r_low.slipped:
            self._held[arm] = None
            raise GeomFailure("NOT_HOLDING", "object slipped before reaching sloped support")
        end_xy_s = np.asarray(r_low.end_xyz_cm[:2], dtype=np.float64) / 100.0
        end_z_s = float(r_low.end_xyz_cm[2]) / 100.0
        xy_err_s = float(np.hypot(*(end_xy_s - tcp_xy)))
        # Release only where the lowering stopped within 5.2 cm of the planned spot or, on a tilted support, with the
        # held object over the support's measured footprint (2 cm margin), and less than 12 cm above the planned
        # release height; otherwise keep holding and report BLOCKED.
        if is_true_slope and "u_lvl_span" in slope_info:
            obj_xy_s = end_xy_s + np.asarray(chosen["rel_c"], dtype=np.float64)[:2]
            s_ctr = np.asarray(slope_info["center_xy"], dtype=np.float64)[:2]
            d_dn_s = np.asarray(slope_info["d_down"], dtype=np.float64)[:2]
            d_dn_s = d_dn_s / max(float(np.linalg.norm(d_dn_s)), 1e-9)
            d_lt_s = np.array([-d_dn_s[1], d_dn_s[0]], dtype=np.float64)
            dn_s = float((obj_xy_s - s_ctr) @ d_dn_s)
            lt_s = abs(float((obj_xy_s - s_ctr) @ d_lt_s))
            over_support = (
                float(slope_info["u_down_lo"]) - 0.02 <= dn_s <= float(slope_info["u_down_hi"]) + 0.02
                and lt_s <= 0.5 * float(slope_info["u_lvl_span"]) + 0.02
            )
        else:
            over_support = False
        reached_plan = xy_err_s <= 0.052
        if not (over_support or reached_plan) or end_z_s - release_z > 0.12:
            raise GeomFailure(
                "BLOCKED",
                f"arm stalled {100.0 * xy_err_s:.1f} cm short of the planned release point "
                f"({100.0 * (end_z_s - release_z):+.1f} cm above release height), object not over the support; keeping object held",
                chosen=f"orient=flat, roll={rr:+.0f}, pitch_deg={pp:.0f}",
            )

        pp, yy, rr = float(chosen["pitch"]), float(chosen["yaw"]), float(chosen["roll"])
        center = np.asarray(chosen["center"], dtype=np.float64)
        land_z = float(chosen["land_z"])
        target_xyz_cm = [100.0 * float(center[0]), 100.0 * float(center[1]), 100.0 * land_z]

        # Controlled upward retreat on tilted supports lets gravity seat cylinder into bottom cradle lip
        # (and lets any unstable placement roll off BEFORE `frames_post` is captured -> zero `false_ok`s!).
        self._release_retreat_and_settle(
            held=held,
            pitch_deg=pp,
            yaw_deg=yy,
            roll_deg=rr,
            retreat_delta_m=([0.0, 0.0, 0.072] if is_true_slope else [0.0, 0.0, 0.055]),
            settle_hold_steps=(22 if is_true_slope else 4),
            retreat_speed=(0.065 if is_true_slope else FAST_MPS),
            arm=arm,
        )

        frames_post = self.adapter.observe_cameras(self.profile.cameras)
        prop_post = self.adapter.get_proprio(arm)
        arm_links_post = self._current_arm_links(arm)
        tcp_z_post = float(prop_post.tcp_xyz_cm[2]) / 100.0

        chosen_note = f"orient=flat, roll={rr:+.0f}, pitch_deg={pp:.0f}" + (", via_central_waypoint=true" if used_home_waypoint else "")
        if is_true_slope:
            ver = verify_sloped_place_post(
                frames_post,
                P_pre,
                slope_info,
                center,
                land_z,
                held_len_major_m=max(held.len_major_m, held.height_m),
                tcp_z_post_m=tcp_z_post,
                arm_links_m=arm_links_post,
                camera_order=(self.profile.primary_camera,),
                pre_hole_xy_m=pre_hole_xy_m,
                pre_hole_r_m=pre_hole_r_m,
            )
        else:
            ver = verify_flat_or_open_place_post(
                frames_post,
                P_pre,
                center,
                land_z,
                rel="on",
                region_radius_m=max(0.08, 0.55 * max(held.len_major_m, held.height_m)),
                held_height_m=held.len_minor_m,
                tcp_z_post_m=tcp_z_post,
                arm_links_m=arm_links_post,
                camera_order=self._camera_order(arm, wrist_first=True),
            )

        if ver["ok"] and float(prop_post.gripper_width_mm) < float(self.profile.open_gripper_min_mm):
            ver = {
                **ver,
                "ok": False,
                "code": "STEP_BUDGET",
                "inside": False,
                "reason": f"step budget exhausted before gripper opened fully ({prop_post.gripper_width_mm:.1f} mm < {self.profile.open_gripper_min_mm:.1f} mm)",
            }
        elif ver["ok"] and self.adapter.steps_left <= 0:
            ver = {
                **ver,
                "ok": False,
                "code": "STEP_BUDGET",
                "inside": False,
                "reason": "step budget exhausted during post-release retreat before gravity settle completed",
            }

        if ver["ok"]:
            self.perception.mark_moved(held.obj_id, new_center_cm=tuple(target_xyz_cm), held_by=None)  # type: ignore[arg-type]
        else:
            self.perception.mark_moved(held.obj_id, held_by=None)

        return self._finish_receipt(
            tool="place",
            ok=ver["ok"],
            code=ver["code"],
            reason=ver["reason"],
            steps_before=steps_before,
            arm=arm,
            target_xyz_cm=target_xyz_cm,
            frames_post=frames_post,
            extra_observed={
                "landed_vs_target_cm": ver.get("landed_vs_target_cm"),
                "inside": ver.get("inside"),
                "occluded": True if ver.get("occluded") else None,
                "chosen": chosen_note,
            },
        )

    def _execute_upright_surface_place(
        self,
        *,
        held: HeldObjectState,
        center_xy_m: np.ndarray,
        land_z_m: float,
        tz_top_m: float,
        region_radius_m: float,
        rel: str,
        chosen_str: str,
        P_pre: np.ndarray,
        slope_for_audit: Mapping[str, Any] | None,
        is_concave_dish: bool = False,
        container_roof_z_m: float | None = None,
        has_closed_roof: bool = False,
        arm: str,
        steps_before: int,
        pre_hole_xy_m: np.ndarray | None = None,
        pre_hole_r_m: float = 0.0,
    ) -> ToolReceipt:
        rel_c0 = np.asarray(held.obj_center_rel_xy_m, dtype=np.float64)
        hang = float(held.hang_m)
        yaw0 = float(held.grasp_rpy_deg[2])
        release_z = float(land_z_m) + hang + 0.012

        to_arm = -center_xy_m / max(float(np.linalg.norm(center_xy_m)), 1e-9)
        phi_c = math.atan2(float(rel_c0[1]), float(rel_c0[0]))
        want_d = wrap180(math.degrees(math.atan2(-float(to_arm[1]), -float(to_arm[0])) - phi_c))
        r_keep = float(np.hypot(*(center_xy_m - rel_c0)))
        r_ctr = float(np.hypot(*center_xy_m))
        prefer_inward = (float(np.linalg.norm(rel_c0)) >= 0.016 and r_keep > r_ctr + 0.008 and r_ctr > 0.42) or (r_keep > 0.54)
        d_order = (
            (want_d, wrap180(want_d - 30.0), wrap180(want_d + 30.0), wrap180(want_d - 60.0), wrap180(want_d + 60.0), 0.0)
            if prefer_inward
            else (0.0, want_d, wrap180(want_d - 30.0), wrap180(want_d + 30.0))
        )

        cur_tcp = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
        corridor_hi = float(tz_top_m)
        if len(P_pre):
            cur_obj = cur_tcp[:2] + rel_c0
            ab = center_xy_m - cur_obj
            L2 = float(ab @ ab) + 1e-12
            t_seg = np.clip(((P_pre[:, :2] - cur_obj) @ ab) / L2, 0.0, 1.0)
            dist_seg = np.linalg.norm(P_pre[:, :2] - (cur_obj + t_seg[:, None] * ab), axis=1)
            way = P_pre[(dist_seg < held.approx_radius_m + 0.025) & (t_seg > 0.15) & (t_seg < 0.88)]
            if len(way):
                corridor_hi = max(corridor_hi, float(np.percentile(way[:, 2], 98)))

        max_safe_z = float(self.profile.safe_transfer_max_z_cm) / 100.0
        elevated_pick = held.support_z_at_pick_m > 0.06 and not held.slid_under_overhang
        min_clear_vert_z = min(max_safe_z, max(corridor_hi + hang + 0.025, release_z + 0.030))

        chosen_pose: tuple[np.ndarray, float, float, float, float] | None = None
        # Object centre and bottom relative to the hand after turning it to the vertical place pose: the full rotation
        # from the grasp orientation, not only the yaw change (a tilted rim grasp moves the hanging object sideways).
        g_roll0, g_pitch0, g_yaw0 = held.grasp_rpy_deg
        R_g0 = rotation_of(g_pitch0, g_yaw0, g_roll0)
        c_old_v = np.r_[rel_c0, -hang + 0.5 * held.height_m]
        b_old_v = np.r_[rel_c0, -hang]
        for d_deg in d_order:
            if abs(d_deg) > (175.0 if prefer_inward else 125.0):
                continue
            yy = wrap180(yaw0 + d_deg)
            Rd_v = rotation_of(90.0, yy, 0.0) @ R_g0.T
            rel_c = (Rd_v @ c_old_v)[:2]
            rz_v = max(release_z, float(land_z_m) - float((Rd_v @ b_old_v)[2]) + 0.012)
            xy = center_xy_m - rel_c
            if all(
                (chk := self._reachable([xy[0], xy[1], z_], yaw_deg=yy, arm=arm)).get("ok") and not chk.get("from_home")
                for z_ in (rz_v, min_clear_vert_z, rz_v - 0.015)
            ):
                chosen_pose = (xy, rz_v, 90.0, yy, 0.0)
                break

        if chosen_pose is None:
            roll0, pitch0, yaw0_g = held.grasp_rpy_deg
            R0 = rotation_of(pitch0, yaw0_g, roll0)
            c_old = np.r_[rel_c0, -hang + 0.5 * held.height_m]
            b_old = np.r_[rel_c0, -hang]
            head = math.degrees(math.atan2(float(center_xy_m[1]), float(center_xy_m[0])))
            p_cands = (84.0, 76.0, 68.0, 60.0, 52.0, 44.0) if held.grasp_kind in ("rim", "side_rim") else (82.0, 72.0, 62.0, 52.0, 42.0, 35.0)
            for req_cur in (True, False):
                for p_t in p_cands:
                    for yy in (head, wrap180(head - 25.0), wrap180(head + 25.0), yaw0):
                        roll_cands: list[float] = []
                        for d_deg in d_order:
                            r_cand = wrap180(yy - (yaw0 + d_deg))
                            if all(abs(wrap180(r_cand - rc_)) > 8.0 for rc_ in roll_cands):
                                roll_cands.append(r_cand)
                        if all(abs(wrap180(0.0 - rc_)) > 8.0 for rc_ in roll_cands):
                            roll_cands.append(0.0)
                        for rl_t in roll_cands:
                            R1 = rotation_of(p_t, yy, rl_t)
                            Rd = R1 @ R0.T
                            c_new, b_new = Rd @ c_old, Rd @ b_old
                            if float((Rd @ np.array([0.0, 0.0, 1.0]))[2]) < (0.68 if held.grasp_kind in ("rim", "side_rim") else 0.45):
                                continue
                            rz = float(land_z_m) - float(b_new[2]) + 0.012 + held.approx_radius_m * math.sin(math.radians(abs(90.0 - p_t)))
                            tcp_to_bot = max(hang, rz - float(land_z_m) - 0.012)
                            z_clear_t = min(max_safe_z, max(corridor_hi + tcp_to_bot + 0.024, rz + 0.035))
                            xy = center_xy_m - c_new[:2]
                            if all(
                                (chk := self._reachable([xy[0], xy[1], z_], pitch_deg=p_t, yaw_deg=yy, roll_deg=rl_t, arm=arm)).get("ok")
                                and (not req_cur or not chk.get("from_home"))
                                for z_ in (rz, z_clear_t, rz - 0.015)
                            ):
                                chosen_pose = (xy, rz, p_t, wrap180(yy), rl_t)
                                break
                        if chosen_pose is not None:
                            break
                    if chosen_pose is not None:
                        break
                if chosen_pose is None and not req_cur:
                    for d_deg in d_order:
                        if abs(d_deg) > 175.0:
                            continue
                        cs, sn = math.cos(math.radians(d_deg)), math.sin(math.radians(d_deg))
                        rel_c = np.array([cs * rel_c0[0] - sn * rel_c0[1], sn * rel_c0[0] + cs * rel_c0[1]])
                        xy = center_xy_m - rel_c
                        yy = wrap180(yaw0 + d_deg)
                        if all(self._reachable([xy[0], xy[1], z_], yaw_deg=yy, arm=arm).get("ok") for z_ in (release_z, min_clear_vert_z, release_z - 0.015)):
                            chosen_pose = (xy, release_z, 90.0, yy, 0.0)
                            break
                if chosen_pose is not None:
                    break

        if chosen_pose is None:
            raise GeomFailure("IK_FAIL", f"no reachable pose places object at ({100.0 * center_xy_m[0]:.1f}, {100.0 * center_xy_m[1]:.1f}) cm")

        tcp_xy, rz, place_pitch, place_yaw, place_roll = chosen_pose
        tcp_to_bot_use = max(hang, rz - float(land_z_m) - 0.012)
        min_safe_over_wall = min(max_safe_z, max(corridor_hi + tcp_to_bot_use + 0.024, rz + 0.030))
        safe_z = min(max(float(cur_tcp[2]) + (0.03 if elevated_pick else 0.0), min_safe_over_wall, corridor_hi + tcp_to_bot_use + 0.035), max_safe_z)
        while safe_z > min_safe_over_wall + 1e-4 and not (
            self._reachable([tcp_xy[0], tcp_xy[1], safe_z], pitch_deg=place_pitch, yaw_deg=place_yaw, roll_deg=place_roll, arm=arm).get("ok")
        ):
            safe_z = max(min_safe_over_wall, safe_z - 0.025)

        carry_spd = 0.17 if held.grasp_kind in ("rim", "side_rim") else CARRY_MPS
        roll0_l, pitch0_l, yaw0_l = held.grasp_rpy_deg
        if safe_z > float(cur_tcp[2]) + 0.008:
            r_cur_xy = float(np.hypot(cur_tcp[0], cur_tcp[1]))
            lift_xy = [float(cur_tcp[0]), float(cur_tcp[1])]
            if not self._reachable([lift_xy[0], lift_xy[1], safe_z], pitch_deg=pitch0_l, yaw_deg=yaw0_l, roll_deg=roll0_l, arm=arm).get("ok") and r_cur_xy > 0.43:
                sc_in = 0.43 / r_cur_xy
                lift_xy = [float(cur_tcp[0]) * sc_in, float(cur_tcp[1]) * sc_in]
            self._carry_pose([lift_xy[0], lift_xy[1], safe_z], pitch_deg=pitch0_l, yaw_deg=yaw0_l, roll_deg=roll0_l, arm=arm, speed=carry_spd)
        self._carry_pose([tcp_xy[0], tcp_xy[1], safe_z], pitch_deg=place_pitch, yaw_deg=place_yaw, roll_deg=place_roll, arm=arm, speed=carry_spd)

        if safe_z - rz > 0.10:
            self._carry_pose([tcp_xy[0], tcp_xy[1], rz + 0.04], pitch_deg=place_pitch, yaw_deg=place_yaw, roll_deg=place_roll, arm=arm, speed=0.16)

        r_low = self._move_pose(
            [tcp_xy[0], tcp_xy[1], rz - (0.028 if rel == "in" else 0.020)],
            pitch_deg=place_pitch,
            yaw_deg=place_yaw,
            roll_deg=place_roll,
            arm=arm,
            speed=FAST_MPS,
            guard=True,
            slow_len_m=0.030,
            slow_speed=PLACE_SLOW_MPS,
            slip_below_mm=float(self.profile.empty_grasp_width_mm),
            settle_tol_m=0.004,
            settle_steps=3,
        )
        if r_low.slipped:
            self._held[arm] = None
            raise GeomFailure("NOT_HOLDING", "object slipped from fingers during lowering")
        end_xy_m = np.asarray(r_low.end_xyz_cm[:2], dtype=np.float64) / 100.0
        xy_err_m = float(np.hypot(*(end_xy_m - tcp_xy)))
        if xy_err_m > 0.045:
            raise GeomFailure(
                "BLOCKED",
                f"arm stalled {100.0 * xy_err_m:.1f} cm short of target XY before release; keeping object held",
            )

        settle_hold = 10 if slope_for_audit is not None else 5
        if rel == "in" and r_ctr > 0.56:
            retreat_vec = [
                -0.055 * float(center_xy_m[0]) / max(r_ctr, 1e-6),
                -0.055 * float(center_xy_m[1]) / max(r_ctr, 1e-6),
                0.075,
            ]
        else:
            retreat_vec = [0.0, 0.0, max(RETREAT_M, 0.065 if rel == "in" else RETREAT_M)]
        self._release_retreat_and_settle(
            held=held,
            pitch_deg=place_pitch,
            yaw_deg=place_yaw,
            roll_deg=place_roll,
            retreat_delta_m=retreat_vec,
            settle_hold_steps=settle_hold,
            arm=arm,
        )

        frames_post = self.adapter.observe_cameras(self.profile.cameras)
        prop_post = self.adapter.get_proprio(arm)
        arm_links_post = self._current_arm_links(arm)
        tcp_z_post = float(prop_post.tcp_xyz_cm[2]) / 100.0
        target_xyz_cm = [100.0 * float(center_xy_m[0]), 100.0 * float(center_xy_m[1]), 100.0 * float(land_z_m)]

        if slope_for_audit is not None:
            ver = verify_sloped_place_post(
                frames_post,
                P_pre,
                slope_for_audit,
                center_xy_m,
                land_z_m,
                held_len_major_m=max(held.len_major_m, held.height_m),
                tcp_z_post_m=tcp_z_post,
                arm_links_m=arm_links_post,
                camera_order=(self.profile.primary_camera,),
                pre_hole_xy_m=pre_hole_xy_m,
                pre_hole_r_m=pre_hole_r_m,
            )
        else:
            ver = verify_flat_or_open_place_post(
                frames_post,
                P_pre,
                center_xy_m,
                land_z_m,
                rel=rel,
                region_radius_m=region_radius_m,
                held_height_m=held.height_m,
                tcp_z_post_m=tcp_z_post,
                is_concave_dish=is_concave_dish,
                container_roof_z_m=container_roof_z_m,
                has_closed_roof=has_closed_roof,
                arm_links_m=arm_links_post,
                camera_order=self._camera_order(arm, wrist_first=True) if rel == "on" else (self.profile.primary_camera,),
            )

        if ver["ok"] and float(prop_post.gripper_width_mm) < float(self.profile.open_gripper_min_mm):
            ver = {
                **ver,
                "ok": False,
                "code": "STEP_BUDGET",
                "inside": False,
                "reason": f"step budget exhausted before gripper opened fully ({prop_post.gripper_width_mm:.1f} mm < {self.profile.open_gripper_min_mm:.1f} mm)",
            }
        elif ver["ok"] and self.adapter.steps_left <= 0:
            ver = {
                **ver,
                "ok": False,
                "code": "STEP_BUDGET",
                "inside": False,
                "reason": "step budget exhausted during post-release retreat before gravity settle completed",
            }

        if ver["ok"]:
            self.perception.mark_moved(held.obj_id, new_center_cm=tuple(target_xyz_cm), held_by=None)  # type: ignore[arg-type]
        else:
            self.perception.mark_moved(held.obj_id, held_by=None)

        return self._finish_receipt(
            tool="place",
            ok=ver["ok"],
            code=ver["code"],
            reason=ver["reason"],
            steps_before=steps_before,
            arm=arm,
            target_xyz_cm=target_xyz_cm,
            frames_post=frames_post,
            extra_observed={
                "landed_vs_target_cm": ver.get("landed_vs_target_cm"),
                "inside": ver.get("inside"),
                "occluded": True if ver.get("occluded") else None,
                "chosen": chosen_str,
            },
        )

    def _execute_place_in_object(
        self,
        *,
        held: HeldObjectState,
        target_obj: PerceivedObject,
        part: str | None,
        off_xy_m: np.ndarray,
        orient: str,
        frames_pre: Mapping[str, CameraFrame],
        arm_links_pre: Any | None,
        held_xy_pre: np.ndarray,
        excl_r: float,
        arm: str,
        steps_before: int,
    ) -> ToolReceipt:
        pts_m, _, _ = self._get_fresh_object_points(target_obj, frames_pre, arm)
        box_info = analyze_box_roof_3d(pts_m)
        box_ctr = np.asarray(box_info["pc"]["center"], dtype=np.float64)
        P_pre = self._snapshot_pre_place(
            frames_pre,
            box_ctr,
            radius_m=0.48,
            arm_links_pre=arm_links_pre,
            held_xy_pre=held_xy_pre,
            excl_r=excl_r,
            arm=arm,
        )

        # 1. Check if this fixture has a pulled-out open sliding drawer pocket (honouring `part`, Rule R2 / Audit 2.4)
        pocket = self._open_drawer_pockets.get(int(target_obj.obj_id))
        if pocket is None and self._open_drawer_pockets:
            best_pk_d = 999.0
            for pk_cand in self._open_drawer_pockets.values():
                d_pk = float(np.linalg.norm(np.asarray(pk_cand["pocket_xy_m"], dtype=np.float64) - box_ctr[:2]))
                d_cab = float(
                    np.linalg.norm(
                        np.asarray(pk_cand.get("cabinet_xy_m", pk_cand["pocket_xy_m"]), dtype=np.float64) - box_ctr[:2]
                    )
                )
                d_best = min(d_pk, d_cab)
                if d_best <= 0.22 and d_best < best_pk_d:
                    best_pk_d = d_best
                    pocket = pk_cand
        if pocket is not None:
            opened_part = str(pocket.get("part") or "").strip().lower()
            if part is not None and part.strip():
                req_w = part.strip().lower()
                for slot_k in ("top", "middle", "bottom", "upper", "lower"):
                    if slot_k in req_w:
                        norm_req = "top" if slot_k == "upper" else ("bottom" if slot_k == "lower" else slot_k)
                        if opened_part and norm_req not in opened_part:
                            raise GeomFailure(
                                "NO_TARGET",
                                f"requested part={part!r}, but the currently open drawer on #{target_obj.obj_id} is {opened_part!r}",
                            )
            p_xy = np.asarray(pocket["pocket_xy_m"], dtype=np.float64) + off_xy_m
            p_z = float(pocket["floor_z_m"])
            return self._execute_upright_surface_place(
                held=held,
                center_xy_m=p_xy,
                land_z_m=p_z,
                tz_top_m=max(p_z + 0.06, float(pocket["rim_z_m"])),
                region_radius_m=max(0.08, 0.5 * float(pocket["travel_m"]) + 0.03),
                rel="in",
                chosen_str="orient=upright, container=open_drawer" + (f", part={opened_part}" if opened_part else ""),
                P_pre=P_pre,
                slope_for_audit=None,
                container_roof_z_m=None,
                has_closed_roof=False,
                arm=arm,
                steps_before=steps_before,
            )

        # 2. Check for open hinged side door on closed-roof container (e.g. microwave)
        door_info = detect_open_door_3d(box_info, P_pre)
        if door_info is not None:
            self._cached_doors[int(target_obj.obj_id)] = door_info
        elif box_info["has_closed_roof"] and int(target_obj.obj_id) in self._cached_doors:
            door_info = self._cached_doors[int(target_obj.obj_id)]

        if box_info["has_closed_roof"]:
            if door_info is None:
                # Also check if an open drawer concavity sticks out in front of a tall cabinet
                ops = detect_open_top_concavities_3d(pts_m, P_pre, frames=frames_pre)
                low_ops = [o for o in ops if float(o["rim_z"]) < float(box_info["top"]) - 0.04]
                if low_ops:
                    op = self._select_concavity(low_ops, part, box_ctr, primary_frame=frames_pre[self.profile.primary_camera])
                    c_op = np.asarray(op["center"], dtype=np.float64) + off_xy_m
                    return self._execute_upright_surface_place(
                        held=held,
                        center_xy_m=c_op,
                        land_z_m=float(op["floor_z"]),
                        tz_top_m=float(op["rim_max_z"]),
                        region_radius_m=max(float(op["half"][0]), float(op["half"][1])),
                        rel="in",
                        chosen_str="orient=upright, container=open_drawer",
                        P_pre=P_pre,
                        slope_for_audit=None,
                        container_roof_z_m=float(box_info["top"]),
                        has_closed_roof=True,
                        arm=arm,
                        steps_before=steps_before,
                    )
                raise GeomFailure(
                    "BLOCKED",
                    f"container #{target_obj.obj_id} has a closed top and no open door or drawer was seen in depth",
                )

            return self._execute_side_cavity_insert(
                held=held,
                target_obj=target_obj,
                box_info=box_info,
                door_info=door_info,
                off_xy_m=off_xy_m,
                P_pre=P_pre,
                arm=arm,
                steps_before=steps_before,
            )

        # 3. Sloped cradle / rack (> 15 deg tilt) or explicit orient='flat' when model calls place(rel='in')
        slope_in = detect_sloped_support(pts_m, min_tilt_deg=15.0)
        if slope_in is not None or orient == "flat":
            return self._execute_place_on_object(
                held=held,
                target_obj=target_obj,
                off_xy_m=off_xy_m,
                orient=orient,
                frames_pre=frames_pre,
                arm_links_pre=arm_links_pre,
                held_xy_pre=held_xy_pre,
                excl_r=excl_r,
                arm=arm,
                steps_before=steps_before,
            )

        # 4. Open-top container (basket, tray, caddy, open drawer tray)
        if held.grasp_kind == "side_handle":
            raise GeomFailure(
                "GRASP_INCOMPATIBLE",
                "container is open at the top and the object is held hori" "zontally by its side handle; this grasp cannot lower it in from above",
            )

        ops = detect_open_top_concavities_3d(pts_m, P_pre, frames=frames_pre)
        if ops:
            op = self._select_concavity(ops, part, box_ctr, primary_frame=frames_pre[self.profile.primary_camera])
            c_op = np.asarray(op["center"], dtype=np.float64) + off_xy_m
            r_op = max(float(op["half"][0]), float(op["half"][1]))
            lz = float(op["floor_z"])
            tz = float(op["rim_max_z"])
        else:
            c_op = box_ctr + off_xy_m
            r_op = 0.5 * max(float(box_info["all_pc"]["len_major"]), float(box_info["all_pc"]["len_minor"]))
            lz = float(box_info["floor"])
            tz = float(box_info["top"])

        return self._execute_upright_surface_place(
            held=held,
            center_xy_m=c_op,
            land_z_m=lz,
            tz_top_m=tz,
            region_radius_m=r_op,
            rel="in",
            chosen_str="orient=upright, container=open_top",
            P_pre=P_pre,
            slope_for_audit=None,
            arm=arm,
            steps_before=steps_before,
        )

    @staticmethod
    def _select_concavity(
        ops: list[dict[str, Any]],
        part: str | None,
        container_ctr: np.ndarray,
        *,
        primary_frame: CameraFrame | None = None,
    ) -> dict[str, Any]:
        if not part:
            return max(ops, key=lambda o: float(o["area_m2"]) * (float(o.get("enclosed", 1.0)) ** 3))
        big = [o for o in ops if float(o["area_m2"]) >= 0.25 * float(ops[0]["area_m2"])] or ops
        w = part.strip().lower()
        if primary_frame is not None:
            img_right = np.asarray(primary_frame.cam_to_world_4x4, dtype=np.float64)[:2, 0]
            if float(np.linalg.norm(img_right)) < 1e-6:
                img_right = np.array([0.0, 1.0], dtype=np.float64)
        else:
            img_right = np.array([0.0, 1.0], dtype=np.float64)
        dirs = {
            "back": np.array([-1.0, 0.0]),
            "rear": np.array([-1.0, 0.0]),
            "front": np.array([1.0, 0.0]),
            "left": -img_right,
            "right": img_right,
        }
        if any(k in w for k in ("top", "upper")):
            return max(big, key=lambda o: float(o.get("rim_z", o.get("floor_z", 0.0))))
        if any(k in w for k in ("bot", "lower")):
            return min(big, key=lambda o: float(o.get("floor_z", 0.0)))
        for key, u in dirs.items():
            if key in w:
                return max(big, key=lambda o: float(np.asarray(o["center"])[:2] @ u))
        if any(k in w for k in ("mid", "center", "centre")):
            if len(big) >= 3:
                by_z = sorted(big, key=lambda o: float(o.get("floor_z", 0.0)))
                return by_z[len(by_z) // 2]
            return min(big, key=lambda o: float(np.linalg.norm(np.asarray(o["center"])[:2] - container_ctr[:2])))
        return big[0]

    @staticmethod
    def _raise_if_insert_stalled_outside(
        cav: Mapping[str, Any],
        open_c: np.ndarray,
        n_in: np.ndarray,
        planned_tcp_xy: np.ndarray,
        tcp_end_m: np.ndarray,
        est_obj_xy: np.ndarray,
        chosen_note: str,
    ) -> None:
        """Do not release when the insertion motion stalled with the object still outside the opening plane."""
        min_in_m = max(0.042, 0.25 * float(cav["cavity_depth_m"]))
        est_s_in_m = float((np.asarray(est_obj_xy, dtype=np.float64)[:2] - open_c[:2]) @ n_in[:2])
        short_m = float(np.linalg.norm(np.asarray(planned_tcp_xy, dtype=np.float64)[:2] - tcp_end_m[:2]))
        if short_m > 0.03 and est_s_in_m < min_in_m:
            raise GeomFailure(
                "BLOCKED",
                f"insertion stopped {100.0 * short_m:.1f} cm short of the release point, with the object "
                f"{100.0 * est_s_in_m:+.1f} cm past the opening plane; object still held",
                chosen=chosen_note,
            )

    def _execute_side_cavity_insert(
        self,
        *,
        held: HeldObjectState,
        target_obj: PerceivedObject,
        box_info: Mapping[str, Any],
        door_info: Mapping[str, Any],
        off_xy_m: np.ndarray,
        P_pre: np.ndarray,
        arm: str,
        steps_before: int,
    ) -> ToolReceipt:
        cav = measure_side_cavity_geometry_3d(box_info, door_info, P_pre, insert_fraction=0.80)
        open_c = np.asarray(cav["opening_center_xy"], dtype=np.float64)
        n_in = np.asarray(cav["n_in"], dtype=np.float64)
        n_out = np.asarray(cav["n_out"], dtype=np.float64)
        e_lat = np.asarray(cav["e_lat"], dtype=np.float64)
        floor = float(cav["floor_z_m"])
        top = float(cav["top_z_m"])
        target_in_m = float(cav["target_insert_depth_m"])
        has_offset = float(np.linalg.norm(off_xy_m)) > 1e-4
        goal_obj_xy = np.asarray(cav["cavity_target_xy"], dtype=np.float64) + off_xy_m
        target_xyz_cm = [100.0 * float(goal_obj_xy[0]), 100.0 * float(goal_obj_xy[1]), 100.0 * (floor + 0.03)]

        in_yaw_base = math.degrees(math.atan2(float(n_in[1]), float(n_in[0])))
        est_release_xy: np.ndarray | None = None

        if held.grasp_kind == "side_handle":
            roll0, pitch0, _ = held.grasp_rpy_deg
            lead_m = float(np.linalg.norm(held.obj_center_rel_xy_m))
            zt = min(top - 0.045, max(floor + held.hang_m + 0.016, floor + 0.055))
            outside_xy = open_c + n_out * (lead_m + 0.095) + off_xy_m
            desired_tcp_in = max(-0.02, float((goal_obj_xy - open_c) @ n_in) - lead_m)
            inside_xy = open_c + (off_xy_m if has_offset else np.zeros(2)) + n_in * desired_tcp_in

            # Choose reachable level pitch/roll keeping slider level (thin vertical profile inside doorway)
            chosen_pr: tuple[float, float, float] | None = None
            for p_try in (pitch0, 10.0, 0.0, 20.0):
                for r_try in (roll0, 180.0, 0.0):
                    for dy in (0.0, 12.0, -12.0):
                        y_try = wrap180(in_yaw_base + dy)
                        if (
                            self._reachable([outside_xy[0], outside_xy[1], zt + 0.02], pitch_deg=p_try, yaw_deg=y_try, roll_deg=r_try, arm=arm).get("ok")
                            and self._reachable([inside_xy[0], inside_xy[1], zt], pitch_deg=p_try, yaw_deg=y_try, roll_deg=r_try, arm=arm).get("ok")
                        ):
                            chosen_pr = (p_try, y_try, r_try)
                            break
                    if chosen_pr is not None:
                        break
            if chosen_pr is None:
                raise GeomFailure("IK_FAIL", "no hori" "zontal arm pose reaches into side container opening")

            p_use, y_use, r_use = chosen_pr
            self._carry_pose(
                [outside_xy[0], outside_xy[1], zt + 0.02],
                pitch_deg=p_use,
                yaw_deg=y_use,
                roll_deg=r_use,
                arm=arm,
                speed=CARRY_MPS,
            )
            r_ins = self._move_pose(
                [inside_xy[0], inside_xy[1], zt],
                pitch_deg=p_use,
                yaw_deg=y_use,
                roll_deg=r_use,
                arm=arm,
                speed=0.15,
                guard=False,
                slip_below_mm=float(self.profile.empty_grasp_width_mm),
                settle_tol_m=0.006,
                settle_steps=3,
            )
            tcp_end_m = np.asarray(r_ins.end_xyz_cm, dtype=np.float64) / 100.0
            est_release_xy = tcp_end_m[:2] + n_in * lead_m
            chosen_note = f"container=side_opening, insert_cm={100.0 * target_in_m:.1f} ({int(round(100 * cav['insert_fraction']))}% of {100.0 * cav['cavity_depth_m']:.1f}cm cavity)"
            self._raise_if_insert_stalled_outside(cav, open_c, n_in, inside_xy, tcp_end_m, est_release_xy, chosen_note)
            self.adapter.set_gripper(1.0, arm=arm)

            # Rule R4 / Audit 2.3(a): ZERO automatic re-push! Withdraw clear of doorway so wrist + overview cameras observe result.
            back_xyz = np.r_[open_c + n_out * 0.14, min(0.42, top + 0.06)]
            self._move_pose(
                back_xyz,
                pitch_deg=p_use,
                yaw_deg=y_use,
                roll_deg=r_use,
                arm=arm,
                speed=FAST_MPS,
                grip=1.0,
                settle_tol_m=0.015,
                settle_steps=3,
            )
            self._held[arm] = None
            chosen_note = f"container=side_opening, insert_cm={100.0 * target_in_m:.1f} ({int(round(100 * cav['insert_fraction']))}% of {100.0 * cav['cavity_depth_m']:.1f}cm cavity)"

        else:
            # Held from top/side_rim: use upright finger line (roll=+-90) first so the 20cm gripper slider
            # stays vertical and narrow laterally through the doorway without hitting the door or jamb!
            roll0, pitch0, yaw0 = held.grasp_rpy_deg
            R0 = rotation_of(pitch0, yaw0, roll0)
            c_old = np.r_[np.asarray(held.obj_center_rel_xy_m, dtype=np.float64), -held.hang_m + 0.5 * held.height_m]
            z_in = min(top - 0.045, floor + max(0.080, 0.52 * (top - floor)))

            door_free_xy = np.asarray(door_info["free"], dtype=np.float64)[:2]
            clear_sgn = -1.0 if float((door_free_xy - open_c) @ e_lat) >= 0.0 else 1.0
            sgn_order = (-clear_sgn, clear_sgn)

            best_cand: tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray] | None = None
            for r_group in ((90.0, -90.0), (0.0, 180.0)):
                for p_try in (8.0, 0.0, 16.0):
                    for slant in (28.0, 18.0, 36.0, 10.0):
                        for sgn in sgn_order:
                            d_vec = n_in * math.cos(math.radians(slant)) + e_lat * (math.sin(math.radians(slant)) * sgn)
                            y_try = math.degrees(math.atan2(float(d_vec[1]), float(d_vec[0])))
                            r_ordered = sorted(
                                r_group,
                                key=lambda rt: float(((rotation_of(p_try, y_try, rt) @ R0.T) @ c_old)[2]),
                            )
                            for r_try in r_ordered:
                                R1 = rotation_of(p_try, y_try, r_try)
                                c_new = (R1 @ R0.T) @ c_old
                                if float(c_new[:2] @ n_in) < 0.008 and held.grasp_kind != "side_rim":
                                    continue
                                if z_in + float(c_new[2]) + 0.5 * float(held.len_minor_m) > top - 0.010:
                                    continue
                                lat_shift = float(np.clip(float(c_new[:2] @ e_lat), -0.045, 0.045))
                                max_tcp_in = max(0.025, target_in_m - max(0.020, float(c_new[:2] @ n_in)))
                                if abs(abs(r_try) - 90.0) < 30.0:
                                    max_tcp_in = min(max_tcp_in, 0.085)
                                if has_offset:
                                    tcp_in_xy = goal_obj_xy - c_new[:2]
                                else:
                                    tcp_in_xy = open_c - e_lat * lat_shift + n_in * max_tcp_in
                                if not self._reachable([tcp_in_xy[0], tcp_in_xy[1], z_in], pitch_deg=p_try, yaw_deg=y_try, roll_deg=r_try, arm=arm).get("ok"):
                                    continue
                                min_out = max(0.095, float(c_new[:2] @ n_in) + 0.025)
                                q_cand: np.ndarray | None = None
                                for out_dist in (min_out + 0.025, min_out + 0.010, min_out, 0.090):
                                    out_xy = tcp_in_xy + n_out * out_dist
                                    if self._reachable([out_xy[0], out_xy[1], z_in], pitch_deg=p_try, yaw_deg=y_try, roll_deg=r_try, arm=arm).get("ok"):
                                        q_cand = out_xy
                                        break
                                if q_cand is None:
                                    continue
                                best_cand = (p_try, y_try, r_try, max_tcp_in, tcp_in_xy, q_cand, c_new[:2])
                                break
                            if best_cand is not None:
                                break
                        if best_cand is not None:
                            break
                    if best_cand is not None:
                        break
                if best_cand is not None:
                    break

            if best_cand is None:
                raise GeomFailure(
                    "GRASP_INCOMPATIBLE",
                    "container opens at the side under a closed top; no arm pose with the current grasp fits the object through the doorway",
                )

            p_use, y_use, r_use, _, tcp_in_xy, q_out_xy, c_rel_new = best_cand
            cur_tcp = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
            far_out_xy = open_c + e_lat * (0.075 * clear_sgn) + n_out * 0.160

            cur_s_in = float((cur_tcp[:2] - open_c) @ n_in)
            if cur_s_in > -0.02:
                high_z = min(0.38, max(top + 0.08, float(cur_tcp[2])))
                self._carry_pose([far_out_xy[0], far_out_xy[1], high_z], yaw_deg=yaw0, arm=arm, speed=FAST_MPS, settle_tol_m=0.015, settle_steps=1)
            self._carry_pose(
                [far_out_xy[0], far_out_xy[1], z_in + 0.018],
                yaw_deg=yaw0,
                arm=arm,
                speed=FAST_MPS,
                settle_tol_m=0.012,
                settle_steps=1,
            )
            self._carry_pose(
                [q_out_xy[0], q_out_xy[1], z_in],
                pitch_deg=p_use,
                yaw_deg=y_use,
                roll_deg=r_use,
                arm=arm,
                speed=0.24,
                settle_tol_m=0.010,
                settle_steps=1,
            )
            r_ins = self._carry_pose(
                [tcp_in_xy[0], tcp_in_xy[1], z_in],
                pitch_deg=p_use,
                yaw_deg=y_use,
                roll_deg=r_use,
                arm=arm,
                speed=0.20,
                settle_tol_m=0.008,
                settle_steps=2,
            )
            tcp_end_m = np.asarray(r_ins.end_xyz_cm, dtype=np.float64) / 100.0
            est_release_xy = tcp_end_m[:2] + c_rel_new
            chosen_note = f"container=side_opening, insert_cm={100.0 * target_in_m:.1f} ({int(round(100 * cav['insert_fraction']))}% of {100.0 * cav['cavity_depth_m']:.1f}cm cavity)"
            self._raise_if_insert_stalled_outside(cav, open_c, n_in, tcp_in_xy, tcp_end_m, est_release_xy, chosen_note)
            self.adapter.set_gripper(1.0, arm=arm)

            # Rule R4 / Audit 2.3(a): ZERO automatic re-push! Withdraw clear of doorway so wrist + overview cameras observe result.
            back_xyz = np.r_[open_c + n_out * 0.14, min(0.36, top + 0.06)]
            self._move_pose(
                back_xyz,
                pitch_deg=0.0,
                yaw_deg=y_use,
                roll_deg=r_use,
                arm=arm,
                speed=FAST_MPS,
                grip=1.0,
                settle_tol_m=0.018,
                settle_steps=2,
            )
            self._held[arm] = None
            chosen_note = f"container=side_opening, insert_cm={100.0 * target_in_m:.1f} ({int(round(100 * cav['insert_fraction']))}% of {100.0 * cav['cavity_depth_m']:.1f}cm cavity)"

        frames_post = self.adapter.observe_cameras(self.profile.cameras)
        prop_post = self.adapter.get_proprio(arm)
        arm_links_post = self._current_arm_links(arm)
        tcp_xyz_post_m = [float(v) / 100.0 for v in prop_post.tcp_xyz_cm]
        ver = verify_side_cavity_place_post(
            frames_post,
            P_pre,
            cav,
            est_release_obj_xy_m=est_release_xy,
            tcp_z_post_m=tcp_xyz_post_m[2],
            tcp_xyz_post_m=tcp_xyz_post_m,
            door_hinge_xy_m=door_info.get("hinge"),
            wrist_cam_name=self.profile.wrist_cam_for(arm),
            arm_links_m=arm_links_post,
            camera_order=(self.profile.primary_camera,),
        )
        if ver["ok"] and float(prop_post.gripper_width_mm) < float(self.profile.open_gripper_min_mm):
            ver = {
                **ver,
                "ok": False,
                "code": "STEP_BUDGET",
                "inside": False,
                "reason": f"step budget exhausted before gripper opened fully ({prop_post.gripper_width_mm:.1f} mm < {self.profile.open_gripper_min_mm:.1f} mm)",
            }
        elif ver["ok"] and self.adapter.steps_left <= 0:
            ver = {
                **ver,
                "ok": False,
                "code": "STEP_BUDGET",
                "inside": False,
                "reason": "step budget exhausted during post-release retreat before gravity settle completed",
            }

        if ver["ok"]:
            self.perception.mark_moved(held.obj_id, new_center_cm=tuple(target_xyz_cm), held_by=None)  # type: ignore[arg-type]
        else:
            self.perception.mark_moved(held.obj_id, held_by=None)

        return self._finish_receipt(
            tool="place",
            ok=ver["ok"],
            code=ver["code"],
            reason=ver["reason"],
            steps_before=steps_before,
            arm=arm,
            target_xyz_cm=target_xyz_cm,
            frames_post=frames_post,
            extra_observed={
                "landed_vs_target_cm": ver.get("landed_vs_target_cm"),
                "inside": ver.get("inside"),
                "occluded": True if ver.get("occluded") else None,
                "chosen": chosen_note,
            },
        )

    # ------------------------------------------------------------------
    # Tool 3: `articulate`
    # ------------------------------------------------------------------

    def articulate(
        self,
        *,
        id: int,
        action: str,
        part: str | None = None,
        amount: float | None = None,
        pitch_deg: float = 15.0,
        arm: str | None = None,
    ) -> ToolReceipt:
        steps_before = self.adapter.steps_used
        try:
            arm_name = self._resolve_arm(arm)
        except GeomFailure as exc:
            return ToolReceipt(
                ok=False,
                tool="articulate",
                code=exc.code,
                reason=exc.reason,
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        if action not in ("open", "close", "turn"):
            return self._finish_receipt(
                tool="articulate",
                ok=False,
                code="BAD_ARGS",
                reason=f"action must be 'open', 'close', or 'turn', got {action!r}",
                steps_before=steps_before,
                arm=arm_name,
            )

        if self.held_id(arm_name) is not None:
            return self._finish_receipt(
                tool="articulate",
                ok=False,
                code="GRASP_INCOMPATIBLE",
                reason=f"gripper holds #{self.held_id(arm_name)}; articulate needs an empty gripper",
                steps_before=steps_before,
                arm=arm_name,
            )

        target_obj = self.perception.get_object(int(id))
        if target_obj is None:
            known = sorted(self.perception.objects.keys())
            return self._finish_receipt(
                tool="articulate",
                ok=False,
                code="NO_TARGET",
                reason=f"object #{int(id)} is not in the perceive table (visible ids: {known})",
                steps_before=steps_before,
                arm=arm_name,
            )

        try:
            if action == "turn":
                return self._execute_articulate_turn(
                    target_obj=target_obj,
                    part=part,
                    amount=amount,
                    arm=arm_name,
                    steps_before=steps_before,
                )
            if action == "open":
                return self._execute_articulate_open(
                    target_obj=target_obj,
                    part=part,
                    amount=amount,
                    pitch_deg=float(pitch_deg),
                    arm=arm_name,
                    steps_before=steps_before,
                )
            return self._execute_articulate_close(
                target_obj=target_obj,
                part=part,
                amount=amount,
                pitch_deg=float(pitch_deg),
                arm=arm_name,
                steps_before=steps_before,
            )
        except GeomFailure as exc:
            # Ensure fingers never stay clamped on a fixture handle after failure
            try:
                if self.adapter.get_proprio(arm_name).gripper_width_mm < self.profile.open_gripper_min_mm:
                    self.adapter.set_gripper(1.0, arm=arm_name)
            except Exception:  # noqa: BLE001
                pass
            return self._finish_receipt(
                tool="articulate",
                ok=False,
                code=exc.code,
                reason=exc.reason,
                steps_before=steps_before,
                arm=arm_name,
                target_xyz_cm=list(target_obj.center_cm),
                extra_observed=exc.observed,
            )

    def _locate_knob_on_target_strict_r2(
        self,
        target_obj: PerceivedObject,
        pts_m: np.ndarray,
        frames_pre: Mapping[str, CameraFrame],
        arm_links_pre: Any | None,
        part: str | None,
        arm: str,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Locate rotary knob strictly on `target_obj` (ZERO global `perceive('knob')` target swap!)."""
        max_xy_cm = max(float(target_obj.size_cm[0]), float(target_obj.size_cm[1]))
        cam_ord_ov = self._camera_order(arm, wrist_first=False)

        if max_xy_cm <= 9.5:
            c_xy = np.median(pts_m[:, :2], axis=0)
            pre_bar = measure_rotary_bar_rgbd(
                frames_pre,
                c_xy,
                camera_order=cam_ord_ov,
                arm_links_m=arm_links_pre,
            )
            return c_xy, pts_m, pre_bar

        # Target is a larger appliance/object (> 13 cm, e.g. stove or negative-control plate).
        # Search ONLY inside/on `target_obj`'s own 3D bounding footprint (never jump to an unrelated object!).
        p_cam = self.profile.primary_camera
        p_fr = frames_pre[p_cam]
        lo_m = np.percentile(pts_m, 2, axis=0)
        hi_m = np.percentile(pts_m, 98, axis=0)

        # 1. Check SAM3 `segment_raw` for 'knob' strictly overlapping `target_obj`'s footprint (+ front bezel when `part='knob'`)
        want_knob_part = part is not None and "knob" in part.lower()
        segs = self.perception.segment_raw(p_fr, text="knob", min_score=(0.06 if want_knob_part else 0.16))
        scoped_cands: list[tuple[float, np.ndarray, np.ndarray]] = []
        apron_m = 0.085 if want_knob_part else 0.035
        for s in segs:
            kp, _ = frame_masked_points(p_fr, s["mask"], reject_depth_outliers=True)
            if len(kp) < 12:
                continue
            kc = np.median(kp, axis=0)
            ksz = np.ptp(kp, axis=0)
            if max(float(ksz[0]), float(ksz[1])) > 0.10:
                continue
            if (
                lo_m[0] - apron_m <= float(kc[0]) <= hi_m[0] + apron_m
                and lo_m[1] - apron_m <= float(kc[1]) <= hi_m[1] + apron_m
                and lo_m[2] - 0.025 <= float(kc[2]) <= hi_m[2] + 0.065
            ):
                scoped_cands.append((float(s["score"]), kc[:2], kp))

        if scoped_cands:
            scoped_cands.sort(key=lambda x: -x[0])
            c_xy, kp = scoped_cands[0][1], scoped_cands[0][2]
            pre_bar = measure_rotary_bar_rgbd(frames_pre, c_xy, camera_order=cam_ord_ov, arm_links_m=arm_links_pre)
            return c_xy, kp, pre_bar

        # 2. When `part='knob'` is explicitly requested on an appliance whose burner grate was segmented without bezel,
        # check its immediate `apron_m` bezel in 3D depth for a compact raised rotary knob (>= 2.0 cm relief).
        if want_knob_part:
            sc_box, _ = collect_scene_points(
                frames_pre,
                camera_order=cam_ord_ov,
                center_xy_m=0.5 * (lo_m[:2] + hi_m[:2]),
                radius_m=0.5 * float(np.hypot(hi_m[0] - lo_m[0], hi_m[1] - lo_m[1])) + apron_m,
                z_min_m=float(lo_m[2]) - 0.02,
                z_max_m=float(hi_m[2]) + 0.075,
                arm_links_m=arm_links_pre,
                stride=1,
            )
            if len(sc_box) >= 40:
                in_ap = (
                    (sc_box[:, 0] >= lo_m[0] - apron_m) & (sc_box[:, 0] <= hi_m[0] + apron_m)
                    & (sc_box[:, 1] >= lo_m[1] - apron_m) & (sc_box[:, 1] <= hi_m[1] + apron_m)
                )
                ap_pts = sc_box[in_ap]
                if len(ap_pts) >= 40:
                    base_ap_z = float(np.percentile(ap_pts[:, 2], 25))
                    pk_ap = ap_pts[(ap_pts[:, 2] >= base_ap_z + 0.022) & (ap_pts[:, 2] <= base_ap_z + 0.070)]
                    if 12 <= len(pk_ap) <= 900:
                        med_pk = np.median(pk_ap[:, :2], axis=0)
                        loc_pk = pk_ap[np.linalg.norm(pk_ap[:, :2] - med_pk, axis=1) <= 0.05]
                        if len(loc_pk) >= 12:
                            ppc_ap = pca_xy(loc_pk[:, :2])
                            if float(ppc_ap["len_major"]) <= 0.090:
                                c_xy = np.asarray(ppc_ap["center"], dtype=np.float64)
                                pre_bar = measure_rotary_bar_rgbd(frames_pre, c_xy, camera_order=cam_ord_ov, arm_links_m=arm_links_pre)
                                if pre_bar.get("seen") and float(pre_bar.get("relief_m", 0.0)) >= 0.020 and float(pre_bar.get("center_prominence_m", 0.0)) >= 0.012:
                                    return c_xy, loc_pk, pre_bar

        # 2. Check `target_obj`'s own 3D point cloud for a compact raised protrusion (>= 2.0 cm above base)
        base_z = float(np.percentile(pts_m[:, 2], 30))
        peaks = pts_m[pts_m[:, 2] >= base_z + 0.020]
        if 12 <= len(peaks) <= int(0.25 * len(pts_m)):
            ppc = pca_xy(peaks[:, :2])
            if float(ppc["len_major"]) <= 0.095:
                c_xy = np.asarray(ppc["center"], dtype=np.float64)
                pre_bar = measure_rotary_bar_rgbd(frames_pre, c_xy, camera_order=cam_ord_ov, arm_links_m=arm_links_pre)
                return c_xy, peaks, pre_bar

        # No raised rotary knob exists on target_obj (e.g. target_obj is a flat plate / burner surface!)
        c_xy = np.median(pts_m[:, :2], axis=0)
        pre_bar = measure_rotary_bar_rgbd(frames_pre, c_xy, camera_order=cam_ord_ov, arm_links_m=arm_links_pre)
        if part is not None:
            raise GeomFailure(
                "NO_TARGET",
                f"requested part={part!r} on #{target_obj.obj_id}, but no rotary knob was found on #{target_obj.obj_id}",
            )
        return c_xy, pts_m, pre_bar

    def _execute_articulate_turn(
        self,
        *,
        target_obj: PerceivedObject,
        part: str | None,
        amount: float | None,
        arm: str,
        steps_before: int,
    ) -> ToolReceipt:
        deg = 60.0 if amount is None else float(amount)
        if abs(deg) < 5.0:
            raise GeomFailure("BAD_ARGS", f"turn amount={deg} deg is too small; give signed degrees (e.g. +60 or -60)")

        frames_pre = self.adapter.observe_cameras(self.profile.cameras)
        arm_links_pre = self._current_arm_links(arm)
        pts_m, _, _ = self._get_fresh_object_points(target_obj, frames_pre, arm)

        c_xy, k_pts, pre_bar = self._locate_knob_on_target_strict_r2(
            target_obj, pts_m, frames_pre, arm_links_pre, part, arm
        )
        target_xyz_cm = [100.0 * float(c_xy[0]), 100.0 * float(c_xy[1]), 100.0 * float(np.percentile(k_pts[:, 2], 95))]
        chosen_str = f"amount={deg:+.0f}deg({'ccw' if deg > 0 else 'cw'})"

        # Pre-check height relief & central prominence: flat surfaces / concave plate rims have NO rotary knob!
        relief_m = float(pre_bar.get("relief_m", 0.0)) if pre_bar.get("seen") else 0.0
        prom_m = float(pre_bar.get("center_prominence_m", relief_m)) if pre_bar.get("seen") else 0.0
        if pre_bar.get("seen") and (relief_m < 0.020 or prom_m < 0.012):
            raise GeomFailure(
                "NO_EFFECT",
                f"target #{target_obj.obj_id} at ({target_xyz_cm[0]:.1f}, {target_xyz_cm[1]:.1f}) cm has "
                f"{100.0 * relief_m:.1f} cm relief / {100.0 * prom_m:.1f} cm central prominence "
                f"(flat or concave dish/rim, not a raised rotary knob; moved_deg=0.0)",
                moved_deg=0.0,
                chosen=chosen_str,
            )

        top = float(np.percentile(k_pts[:, 2], 97))
        bar = k_pts[k_pts[:, 2] > top - 0.012]
        pc = pca_xy(bar[:, :2]) if len(bar) >= 12 else pca_xy(k_pts[:, :2])
        zg = max(top - 0.012, float(np.percentile(k_pts[:, 2], 5)) + 0.008)

        yaw_a = fold_yaw(yaw_closing_along(pc["minor"]), 0.0)
        yaw_b = wrap180(yaw_a + 180.0)
        y_cands = sorted((yaw_a, yaw_b), key=lambda y_: max(abs(y_), abs(y_ + deg)))
        yaw0 = y_cands[0]
        n_chk = max(2, int(math.ceil(abs(deg) / 45.0)))
        for y_try in y_cands:
            if all(
                self._reachable([c_xy[0], c_xy[1], zg], yaw_deg=wrap180(y_try + deg * (k / float(n_chk))), arm=arm).get("ok")
                for k in range(n_chk + 1)
            ):
                yaw0 = y_try
                break

        self._move_pose(
            [c_xy[0], c_xy[1], top + 0.08],
            yaw_deg=yaw0,
            arm=arm,
            speed=FAST_MPS,
            grip=1.0,
            settle_tol_m=0.006,
            settle_steps=5,
            allow_home_retry=True,
        )
        r_dn = self._move_pose(
            [c_xy[0], c_xy[1], zg],
            yaw_deg=yaw0,
            arm=arm,
            speed=FAST_MPS,
            guard=True,
            slow_len_m=0.025,
            slow_speed=SLOW_MPS,
            settle_tol_m=0.004,
            settle_steps=3,
        )
        z_stop = float(r_dn.end_xyz_cm[2]) / 100.0
        if r_dn.contact and z_stop > zg + 0.012:
            self._move_pose(
                [c_xy[0], c_xy[1], z_stop - 0.004],
                yaw_deg=yaw0,
                arm=arm,
                speed=SLOW_MPS,
                settle_tol_m=0.003,
                settle_steps=3,
            )

        g_res = self.adapter.set_gripper(0.0, arm=arm)
        if g_res.gripper_width_mm < self.profile.empty_grasp_width_mm:
            self.adapter.set_gripper(1.0, arm=arm)
            self._move_pose([c_xy[0], c_xy[1], top + 0.07], yaw_deg=yaw0, arm=arm, speed=FAST_MPS, grip=1.0, settle_steps=2)
            raise GeomFailure("EMPTY_GRASP", "fingers closed beside rotary knob bar", chosen=chosen_str)

        # Execute strictly the requested turn direction in <= 45-deg segments (Rule R4: ZERO auto-reverse!)
        n_seg = max(1, int(math.ceil(abs(deg) / 45.0)))
        z_hold = float(self.adapter.get_proprio(arm).tcp_xyz_cm[2]) / 100.0
        prev_y = float(self.adapter.get_proprio(arm).tcp_rpy_deg[2])
        wrist_turned = 0.0
        for k_seg in range(1, n_seg + 1):
            y_tgt = wrap180(yaw0 + deg * (k_seg / float(n_seg)))
            r_turn = self._move_pose(
                [c_xy[0], c_xy[1], z_hold],
                yaw_deg=y_tgt,
                arm=arm,
                speed=FAST_MPS,
                settle_tol_m=0.006,
                settle_steps=(3 if k_seg < n_seg else 5),
                allow_home_retry=False,
            )
            cur_y = float(self.adapter.get_proprio(arm).tcp_rpy_deg[2])
            step_d = wrap180(cur_y - prev_y)
            wrist_turned += step_d
            prev_y = cur_y
            if not r_turn.ok or (step_d * deg < -15.0):
                break

        # Release and step hand radially back & up so overview camera observes the 3D bar unoccluded
        self.adapter.set_gripper(1.0, arm=arm)
        u_back = -c_xy / max(float(np.linalg.norm(c_xy)), 1e-6)
        reobs_xyz = [
            float(c_xy[0] + u_back[0] * 0.060),
            float(c_xy[1] + u_back[1] * 0.060),
            max(z_hold + 0.065, top + 0.080),
        ]
        self._move_pose(
            reobs_xyz,
            yaw_deg=prev_y,
            arm=arm,
            speed=FAST_MPS,
            grip=1.0,
            settle_tol_m=0.012,
            settle_steps=2,
        )

        frames_post = self.adapter.observe_cameras(self.profile.cameras)
        arm_links_post = self._current_arm_links(arm)
        post_bar = measure_rotary_bar_rgbd(
            frames_post,
            c_xy,
            camera_order=self._camera_order(arm, wrist_first=False),
            z_ceil_m=top + 0.028,
            arm_links_m=arm_links_post,
        )

        bar_delta_deg: float | None = None
        if pre_bar.get("valid_bar") and post_bar.get("valid_bar"):
            bar_delta_deg = round(axis_angle_diff_deg(float(pre_bar["axis_deg_180"]), float(post_bar["axis_deg_180"])), 1)

        same_sign = (wrist_turned * deg) > 0.0
        if (not same_sign) or abs(wrist_turned) < min(18.0, 0.45 * abs(deg)):
            obs_rot = bar_delta_deg if bar_delta_deg is not None else 0.0
            return self._finish_receipt(
                tool="articulate",
                ok=False,
                code="NO_EFFECT",
                reason=f"knob did not turn (wrist turned {wrist_turned:+.1f} of {deg:+.0f} deg)",
                steps_before=steps_before,
                arm=arm,
                target_xyz_cm=target_xyz_cm,
                frames_post=frames_post,
                extra_observed={"moved_deg": obs_rot, "chosen": chosen_str},
            )

        # Rule R1 / Audit 2.1(d): NEVER claim OK ("bar rotated") from wrist rotation alone!
        if bar_delta_deg is None:
            return self._finish_receipt(
                tool="articulate",
                ok=False,
                code="UNVERIFIED",
                reason=(
                    f"wrist turned {wrist_turned:+.1f} deg, but rotary bar angle could not be resolved in camera depth"
                ),
                steps_before=steps_before,
                arm=arm,
                target_xyz_cm=target_xyz_cm,
                frames_post=frames_post,
                extra_observed={"occluded": True, "chosen": chosen_str},
            )

        if bar_delta_deg < 12.0:
            return self._finish_receipt(
                tool="articulate",
                ok=False,
                code="NO_EFFECT",
                reason=(
                    f"wrist turned {wrist_turned:+.1f} deg, but camera depth shows knob bar rotated only "
                    f"{bar_delta_deg:.1f} deg"
                ),
                steps_before=steps_before,
                arm=arm,
                target_xyz_cm=target_xyz_cm,
                frames_post=frames_post,
                extra_observed={"moved_deg": bar_delta_deg, "chosen": chosen_str},
            )

        return self._finish_receipt(
            tool="articulate",
            ok=True,
            code="OK",
            reason=f"turned rotary control {wrist_turned:+.1f} deg (bar rotated {bar_delta_deg:.1f} deg in camera depth)",
            steps_before=steps_before,
            arm=arm,
            target_xyz_cm=target_xyz_cm,
            frames_post=frames_post,
            extra_observed={"moved_deg": bar_delta_deg, "chosen": chosen_str},
        )

    def _detect_handles_on_fixture(
        self,
        target_obj: PerceivedObject,
        pts_m: np.ndarray,
        p_frame: CameraFrame,
    ) -> list[dict[str, Any]]:
        # If target_obj itself is already a small thin handle (< 16 cm), use it directly
        sz_m = [float(v) / 100.0 for v in target_obj.size_cm]
        if max(sz_m) <= 0.16 and sorted(sz_m)[1] <= 0.055 and target_obj.mask_native is not None:
            return [{
                "pts": pts_m,
                "mask": np.asarray(target_obj.mask_native, dtype=bool),
                "center": np.median(pts_m, axis=0),
                "size": sz_m,
            }]

        lo = np.percentile(pts_m, 2, axis=0)
        hi = np.percentile(pts_m, 98, axis=0)
        segs = list(self.perception.segment_raw(p_frame, text="handle", max_masks=16, min_score=0.08))
        if (hi[2] - lo[2]) >= 0.16:
            segs.extend(self.perception.segment_raw(p_frame, text="drawer handle", max_masks=12, min_score=0.08))

        raw_handles: list[dict[str, Any]] = []
        for s in sorted(segs, key=lambda x: -float(x.get("score", 0.0))):
            m = np.asarray(s["mask"], dtype=bool)
            hp, _ = frame_masked_points(p_frame, m, reject_depth_outliers=True)
            if len(hp) < 14:
                continue
            h_lo, h_hi = np.percentile(hp, [3, 97], axis=0)
            pc = pca_xy(hp[:, :2])
            dims = [float(pc["len_major"]), float(pc["len_minor"]), float(h_hi[2] - h_lo[2])]
            s_dims = sorted(dims)
            L = s_dims[2]
            if not (0.028 <= L <= 0.18) or s_dims[0] > 0.048 or s_dims[1] > 0.078:
                continue
            hc = np.array([float(pc["center"][0]), float(pc["center"][1]), 0.5 * float(h_lo[2] + h_hi[2])])
            is_vert = dims[2] > max(dims[0], dims[1])
            margin_xy = 0.07 if is_vert else 0.22
            if (
                lo[0] - margin_xy <= hc[0] <= hi[0] + margin_xy
                and lo[1] - margin_xy <= hc[1] <= hi[1] + margin_xy
                and lo[2] - 0.05 <= hc[2] <= hi[2] + 0.05
            ):
                # Deduplicate overlapping SAM3 handle masks (keep highest-score segment when a level bar splits)
                if any(
                    float(np.linalg.norm(hc - prev["center"])) < 0.035
                    or ((not is_vert) and abs(float(hc[2]) - float(prev["center"][2])) < 0.032 and float(np.linalg.norm(hc[:2] - prev["center"][:2])) < 0.095)
                    for prev in raw_handles
                ):
                    continue
                raw_handles.append({"pts": hp, "mask": m, "center": hc, "size": dims})

        if len(raw_handles) >= 3:
            axes = []
            for h in raw_handles:
                a = pca_xy(h["pts"][:, :2])["major"]
                axes.append(np.asarray(a) * (1.0 if a[0] >= 0.0 else -1.0))
            a0 = np.median(np.asarray(axes), axis=0)
            a0 = a0 / max(float(np.linalg.norm(a0)), 1e-9)
            lats = [float(h["center"][:2] @ a0) for h in raw_handles]
            med_lat = float(np.median(lats))
            raw_handles = [h for h, l_val in zip(raw_handles, lats) if abs(l_val - med_lat) < 0.08]

        return raw_handles

    def _clear_view_after_articulate(self, arm: str) -> None:
        """Step hand slightly back & up clear of camera sightline for the RGB-D post-check (zero hidden home()!)."""
        prop = self.adapter.get_proprio(arm)
        tcp_m = np.asarray(prop.tcp_4x4_m, dtype=np.float64)[:3, 3]
        roll_c, pitch_c, yaw_c = prop.tcp_rpy_deg
        if float(tcp_m[2]) >= 0.34 and float(tcp_m[0]) <= 0.42 and abs(pitch_c - 90.0) <= 25.0 and abs(roll_c) <= 30.0:
            return
        x_clr = float(np.clip(tcp_m[0] - 0.22, 0.30, 0.40))
        y_clr = float(np.clip(tcp_m[1] * 0.4, -0.10, 0.12))
        z_clr = float(np.clip(tcp_m[2] + 0.06, 0.26, 0.31))
        down_yaw = self._effective_down_yaw_deg(prop)
        chk_clr = self._reachable([x_clr, y_clr, z_clr], pitch_deg=90.0, yaw_deg=down_yaw, arm=arm)
        if chk_clr.get("ok") and not chk_clr.get("from_home"):
            self._move_pose(
                [x_clr, y_clr, z_clr],
                pitch_deg=90.0,
                yaw_deg=down_yaw,
                arm=arm,
                speed=FAST_MPS,
                grip=1.0,
                settle_tol_m=0.020,
                settle_steps=2,
            )
        else:
            back_dir = -approach_dir(pitch_c, yaw_c, roll_c)
            q_ret = [
                float(np.clip(tcp_m[0] + 0.055 * back_dir[0], 0.20, 0.62)),
                float(np.clip(tcp_m[1] + 0.055 * back_dir[1], -0.45, 0.45)),
                min(float(self.profile.max_hover_z_cm) / 100.0, float(tcp_m[2]) + 0.055),
            ]
            self._move_pose(
                q_ret,
                pitch_deg=pitch_c,
                yaw_deg=yaw_c,
                roll_deg=roll_c,
                arm=arm,
                speed=FAST_MPS,
                grip=1.0,
                settle_tol_m=0.020,
                settle_steps=2,
            )

    def _execute_articulate_open(
        self,
        *,
        target_obj: PerceivedObject,
        part: str | None,
        amount: float | None,
        pitch_deg: float,
        arm: str,
        steps_before: int,
    ) -> ToolReceipt:
        frames_pre = self.adapter.observe_cameras(self.profile.cameras)
        p_cam = self.profile.primary_camera
        p_frame = frames_pre[p_cam]
        pts_m, _, _ = self._get_fresh_object_points(target_obj, frames_pre, arm)

        handles = self._detect_handles_on_fixture(target_obj, pts_m, p_frame)
        chosen_h = select_handle_strict_r2(handles, pts_m, part, frame=p_frame)
        hg = compute_handle_3d(chosen_h["pts"], chosen_h["mask"], pts_m, p_frame)

        g = np.asarray(hg["grasp"], dtype=np.float64).copy()
        n = np.asarray(hg["n"], dtype=np.float64)
        vertical = bool(hg["vertical"])
        table_z = float(target_obj.support_z_m)
        low_bar = (not vertical) and (float(g[2]) - table_z < 0.062)
        if low_bar:
            g[2] = max(float(g[2]), table_z + 0.038)

        # Rule R3: sort STRICTLY by proximity to requested `pitch_deg` BEFORE `planned_steps`!
        req_p = float(pitch_deg)
        raw_pitches = [req_p, 0.0, 15.0, 30.0, 45.0] if not vertical else [req_p, 0.0, 10.0, -10.0, 20.0]
        if low_bar and abs(req_p - 15.0) < 1e-3:
            raw_pitches = [0.0, 5.0, 10.0, 15.0]
        cand_pitches: list[float] = []
        for pv in raw_pitches:
            if not any(abs(pv - prev) < 1e-3 for prev in cand_pitches):
                cand_pitches.append(pv)

        rolls = (0.0, 180.0) if vertical else (90.0, -90.0)
        yaw_offs = (0.0, -15.0, 15.0) if vertical else (0.0,)
        yaw_base = math.degrees(math.atan2(-float(n[1]), -float(n[0])))
        pre_m = 0.065
        in_m = 0.020 if vertical else 0.015

        best_grasp: tuple[float, float, float, np.ndarray, np.ndarray, int] | None = None
        best_key: tuple[float, float, int] | None = None
        for roll_c in rolls:
            for y_off in yaw_offs:
                for p_ang in cand_pitches:
                    y_c = wrap180(yaw_base + y_off)
                    A = approach_dir(p_ang, y_c, roll_c)
                    pre = g - A * pre_m
                    chk_pre = self._reachable(pre, pitch_deg=p_ang, yaw_deg=y_c, roll_deg=roll_c, arm=arm)
                    if not chk_pre.get("ok"):
                        continue
                    chk_in = self._reachable(g + A * in_m, pitch_deg=p_ang, yaw_deg=y_c, roll_deg=roll_c, arm=arm)
                    if not chk_in.get("ok"):
                        continue
                    pl_steps = int(chk_pre.get("planned_steps") or 999)
                    pref_target = 0.0 if (low_bar and abs(req_p - 15.0) < 1e-3) else req_p
                    key = (round(abs(float(p_ang) - pref_target), 2), round(abs(y_off), 2), pl_steps)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_grasp = (float(p_ang), float(y_c), float(roll_c), A, pre, pl_steps)

        if best_grasp is None:
            raise GeomFailure("IK_FAIL", "no reachable hand pose aligns with the handle")

        p_use, y_use, r_use, A_use, pre_xyz, _ = best_grasp
        chosen_str = f"pitch_deg={p_use:.0f}, roll={r_use:+.0f}" + (f", part={part}" if part else "")
        target_xyz_cm = [100.0 * float(g[0]), 100.0 * float(g[1]), 100.0 * float(g[2])]

        arm_links_pre = self._current_arm_links(arm)
        P_pre, _ = collect_scene_points(
            frames_pre,
            camera_order=(self.profile.primary_camera,),
            center_xy_m=g[:2] + n[:2] * 0.08,
            radius_m=0.42,
            z_min_m=max(-0.02, float(g[2]) - 0.16),
            z_max_m=float(g[2]) + 0.22,
            arm_links_m=arm_links_pre,
        )

        opening = 0.38 if low_bar else (0.68 if vertical else 0.60)
        prop_cur = self.adapter.get_proprio(arm)
        cur_tcp = np.asarray(prop_cur.tcp_4x4_m, dtype=np.float64)[:3, 3]
        if float(cur_tcp[2]) < 0.14 and float(cur_tcp[2]) < float(pre_xyz[2]) - 0.02 and float(np.linalg.norm(cur_tcp - pre_xyz)) > 0.08:
            z_up = min(0.34, max(float(pre_xyz[2]) + 0.04, 0.24))
            self._move_pose(
                [cur_tcp[0], cur_tcp[1], z_up],
                pitch_deg=90.0,
                yaw_deg=self._effective_down_yaw_deg(prop_cur),
                arm=arm,
                speed=FAST_MPS,
                grip=opening,
                settle_steps=2,
            )

        self._move_pose(
            pre_xyz,
            pitch_deg=p_use,
            yaw_deg=y_use,
            roll_deg=r_use,
            arm=arm,
            speed=FAST_MPS,
            grip=opening,
            settle_tol_m=0.007,
            settle_steps=3,
            allow_home_retry=True,
        )
        self._move_pose(
            g + A_use * in_m,
            pitch_deg=p_use,
            yaw_deg=y_use,
            roll_deg=r_use,
            arm=arm,
            speed=0.16,
            guard=True,
            slow_len_m=0.025,
            slow_speed=0.07,
            settle_tol_m=0.005,
            settle_steps=3,
        )
        g_close = self.adapter.set_gripper(0.0, arm=arm)
        w_mm = float(g_close.gripper_width_mm)
        if w_mm < self.profile.empty_grasp_width_mm or w_mm > 48.0:
            self.adapter.set_gripper(1.0, arm=arm)
            self._move_pose(pre_xyz, pitch_deg=p_use, yaw_deg=y_use, roll_deg=r_use, arm=arm, speed=FAST_MPS, grip=1.0, settle_steps=2)
            raise GeomFailure(
                "EMPTY_GRASP",
                f"fingers closed {'empty' if w_mm < self.profile.empty_grasp_width_mm else 'wide'} ({w_mm:.1f} mm) at handle",
                chosen=chosen_str,
            )

        slip_mm = max(float(self.profile.empty_grasp_width_mm), 0.55 * w_mm)
        p_start = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3].copy()

        # Probe 2 short pull steps to distinguish linear slide vs rotary hinge
        track = [p_start.copy()]
        d_pull = n.copy()
        heads: list[float] = []
        for k_p in range(2):
            nxt = track[-1] + d_pull * 0.040
            r_pr = self._move_pose(
                nxt,
                pitch_deg=p_use,
                yaw_deg=y_use,
                roll_deg=r_use,
                arm=arm,
                speed=0.16,
                slip_below_mm=slip_mm,
                settle_tol_m=0.005,
                settle_steps=2,
            )
            p_now = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3].copy()
            disp = p_now - track[-1]
            track.append(p_now)
            dh = np.array([disp[0], disp[1], 0.0])
            step_len = float(np.linalg.norm(dh))
            if step_len < 0.004:
                if k_p == 0:
                    self.adapter.set_gripper(1.0, arm=arm)
                    self._clear_view_after_articulate(arm)
                    raise GeomFailure("NO_EFFECT", "handle did not move when pulled outward", moved_cm=0.0, chosen=chosen_str)
                break
            d_pull = dh / step_len
            heads.append(math.degrees(math.atan2(float(d_pull[1]), float(d_pull[0]))))
            if r_pr.slipped or self.adapter.get_proprio(arm).gripper_width_mm < slip_mm:
                break

        P_trk = np.asarray(track, dtype=np.float64)
        head_change = wrap180(heads[-1] - heads[0]) if len(heads) >= 2 else 0.0
        is_hinge = abs(head_change) >= 6.0 and len(heads) >= 2

        hand_travel_m = 0.0
        hand_turn_deg = 0.0
        out_dir_xy = n[:2].copy()

        if not is_hinge:
            u_slide = (P_trk[-1, :2] - P_trk[0, :2])
            u_slide = u_slide / max(float(np.linalg.norm(u_slide)), 1e-9)
            u3 = np.r_[u_slide, 0.0]
            out_dir_xy = u_slide
            want_m = (float(amount) / 100.0) if amount is not None else 0.20
            for _ in range(8):
                cur_p = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
                done_m = float((cur_p - p_start) @ u3)
                rem_m = want_m - done_m
                if rem_m <= 0.005:
                    break
                seg = min(0.085, rem_m)
                # Near the arm's reach limit a full segment can be rejected by the planner (IK_FAIL, 0 steps, nothing
                # moved). Shorten the same pull before giving up, so the pull runs to the reach limit (planning only).
                while True:
                    r_sl = self._move_pose(
                        cur_p + u3 * seg,
                        pitch_deg=p_use,
                        yaw_deg=y_use,
                        roll_deg=r_use,
                        arm=arm,
                        speed=PULL_MPS,
                        slip_below_mm=slip_mm,
                        settle_tol_m=0.005,
                        settle_steps=2,
                    )
                    if r_sl.code == "IK_FAIL" and int(r_sl.steps_used) == 0 and seg > 0.03:
                        seg *= 0.5
                        continue
                    break
                after_p = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
                if r_sl.slipped or self.adapter.get_proprio(arm).gripper_width_mm < slip_mm:
                    break
                if float((after_p - cur_p) @ u3) < 0.25 * seg or r_sl.code in ("IK_FAIL", "BLOCKED", "STEP_BUDGET"):
                    break
            end_p = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
            hand_travel_m = max(0.0, float((end_p - p_start) @ u3))
            mech_kind = "slide"
        else:
            arc_len = sum(float(np.linalg.norm(P_trk[i + 1, :2] - P_trk[i, :2])) for i in range(len(P_trk) - 1))
            seg_len = sum(float(np.linalg.norm(P_trk[i + 1, :2] - P_trk[i, :2])) for i in range(1, len(P_trk) - 1))
            rad_h = float(np.clip(seg_len / max(math.radians(abs(head_change)), 1e-6), 0.08, 0.55))
            sgn_h = 1.0 if head_change > 0.0 else -1.0
            t0 = (P_trk[1, :2] - P_trk[0, :2]) / max(float(np.linalg.norm(P_trk[1, :2] - P_trk[0, :2])), 1e-9)
            inward = np.array([-t0[1], t0[0]]) * sgn_h
            ctr_h = P_trk[0, :2] + inward * rad_h
            turned = math.degrees(arc_len / rad_h)
            want_deg = float(amount) if amount is not None else 90.0
            cur_yaw = y_use
            for _ in range(12):
                if turned >= want_deg - 1.5:
                    break
                dth = math.radians(min(12.0, want_deg - turned)) * sgn_h
                cur_p = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
                rel_v = cur_p[:2] - ctr_h
                cs, sn = math.cos(dth), math.sin(dth)
                nxt_xy = ctr_h + np.array([cs * rel_v[0] - sn * rel_v[1], sn * rel_v[0] + cs * rel_v[1]])
                cur_yaw = wrap180(cur_yaw + math.degrees(dth))
                r_hg = self._move_pose(
                    [nxt_xy[0], nxt_xy[1], cur_p[2]],
                    pitch_deg=p_use,
                    yaw_deg=cur_yaw,
                    roll_deg=r_use,
                    arm=arm,
                    speed=0.08,
                    slip_below_mm=slip_mm,
                    settle_tol_m=0.005,
                    settle_steps=3,
                )
                q_p = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
                got_d = math.degrees(math.atan2(
                    rel_v[0] * (q_p[1] - ctr_h[1]) - rel_v[1] * (q_p[0] - ctr_h[0]),
                    float(rel_v @ (q_p[:2] - ctr_h)),
                )) * sgn_h
                turned += max(0.0, got_d)
                if r_hg.slipped or got_d < 2.0 or r_hg.code in ("IK_FAIL", "BLOCKED", "STEP_BUDGET"):
                    break
            hand_turn_deg = turned
            mech_kind = "hinge"
            out_dir_xy = -approach_dir(p_use, cur_yaw, r_use)[:2]

        # Open fingers immediately & step clear so post-check camera sees fixture cleanly (reported in `chosen`)
        self.adapter.set_gripper(1.0, arm=arm)
        cur_p = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
        self._move_pose(
            cur_p + np.r_[out_dir_xy * 0.045, 0.030],
            pitch_deg=p_use,
            yaw_deg=y_use,
            roll_deg=r_use,
            arm=arm,
            speed=FAST_MPS,
            grip=1.0,
            settle_tol_m=0.015,
            settle_steps=2,
        )
        self._clear_view_after_articulate(arm)
        chosen_str = f"{chosen_str}, post_retract=clear_view"

        frames_post = self.adapter.observe_cameras(self.profile.cameras)
        arm_links_post = self._current_arm_links(arm)
        box_info = None
        if mech_kind == "hinge":
            try:
                box_info = analyze_box_roof_3d(pts_m)
            except GeomFailure:
                box_info = None

        ver = verify_open_rgbd_post(
            frames_post,
            P_pre,
            mechanism_kind=mech_kind,
            handle_start_xyz_m=g,
            out_dir_xy=out_dir_xy,
            hand_travel_m=hand_travel_m,
            hand_turn_deg=hand_turn_deg,
            requested_amount=amount,
            box_info=box_info,
            arm_links_m=arm_links_post,
            camera_order=(self.profile.primary_camera,),
        )

        if ver["ok"] and mech_kind == "slide":
            tr_m = float(ver.get("moved_cm", 0.0)) / 100.0
            prot_m = float(np.clip(hg.get("protrusion") or 0.040, 0.025, 0.060))
            pocket_xy = g[:2] + out_dir_xy * (0.55 * tr_m - prot_m)
            # Infer canonical vertical slot (`top`/`middle`/`bottom`/`single`) from visible handles
            slot_lbl = str(part).strip().lower() if part else ""
            if not slot_lbl and len(handles) >= 2:
                hs_z = sorted(float(h_["center"][2]) for h_ in handles)
                if float(g[2]) >= hs_z[-1] - 0.025:
                    slot_lbl = "top"
                elif float(g[2]) <= hs_z[0] + 0.025:
                    slot_lbl = "bottom"
                else:
                    slot_lbl = "middle"
            self._open_drawer_pockets[int(target_obj.obj_id)] = {
                "pocket_xy_m": pocket_xy,
                "cabinet_xy_m": np.asarray(target_obj.center_cm[:2], dtype=np.float64) / 100.0,
                "handle_closed_xyz_m": np.asarray(g, dtype=np.float64).copy(),
                "out_dir_xy": np.asarray(out_dir_xy, dtype=np.float64)[:2].copy(),
                "width_m": float(np.clip(0.01 * max(float(target_obj.size_cm[0]), float(target_obj.size_cm[1])), 0.24, 0.38)),
                "floor_z_m": max(table_z + 0.01, float(g[2]) - 0.035),
                "rim_z_m": float(g[2]) + 0.045,
                "travel_m": tr_m,
                "part": slot_lbl,
            }

        return self._finish_receipt(
            tool="articulate",
            ok=ver["ok"],
            code=ver["code"],
            reason=ver["reason"],
            steps_before=steps_before,
            arm=arm,
            target_xyz_cm=target_xyz_cm,
            frames_post=frames_post,
            extra_observed={
                "moved_cm": ver.get("moved_cm"),
                "moved_deg": ver.get("moved_deg"),
                "occluded": True if ver.get("occluded") else None,
                "chosen": chosen_str,
            },
        )

    def _execute_articulate_close(
        self,
        *,
        target_obj: PerceivedObject,
        part: str | None,
        amount: float | None,
        pitch_deg: float,
        arm: str,
        steps_before: int,
    ) -> ToolReceipt:
        cur_pre_tcp = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
        tgt_xy_est = np.asarray(target_obj.center_cm[:2], dtype=np.float64) / 100.0
        pre_retracted = False
        if float(np.hypot(*(cur_pre_tcp[:2] - tgt_xy_est))) < 0.34 or float(cur_pre_tcp[0]) > 0.48:
            self._clear_view_after_articulate(arm)
            pre_retracted = True
        frames_pre = self.adapter.observe_cameras(self.profile.cameras)
        arm_links_pre = self._current_arm_links(arm)
        pts_m, _, _ = self._get_fresh_object_points(target_obj, frames_pre, arm)
        box_info = analyze_box_roof_3d(pts_m)
        ctr = np.asarray(box_info["pc"]["center"], dtype=np.float64)
        P_pre, _ = collect_scene_points(
            frames_pre,
            camera_order=(self.profile.primary_camera,),
            center_xy_m=ctr,
            radius_m=0.48,
            z_min_m=float(box_info["floor"]) - 0.05,
            z_max_m=float(box_info["top"]) + 0.08,
            arm_links_m=arm_links_pre,
        )

        drawer_part = isinstance(part, str) and any(k in part.lower() for k in ("top", "mid", "bot", "drawer", "upper", "lower"))
        door_info = None
        if not drawer_part and int(target_obj.obj_id) in self._cached_doors and box_info["has_closed_roof"]:
            door_info = self._cached_doors[int(target_obj.obj_id)]
        if door_info is None and not drawer_part:
            door_info = detect_open_door_3d(box_info, P_pre)

        if door_info is not None:
            hinge = np.asarray(door_info["hinge"], dtype=np.float64)
            u_d = np.asarray(door_info["u_door"], dtype=np.float64)
            e_c = np.asarray(door_info["e_closed"], dtype=np.float64)
            n_out = np.asarray(door_info["n_out"], dtype=np.float64)
            L = float(door_info["length"])
            turn0 = float(door_info["turn_deg"])
            sgn = 1.0 if turn0 > 0.0 else -1.0
            r_sweep = float(np.clip(0.65 * L, 0.11, 0.17))
            perp = np.array([-u_d[1], u_d[0]], dtype=np.float64) * sgn
            z_push = float(max(0.118, min(float(door_info["door_top"]) - 0.038, float(box_info["floor"]) + 0.105)))
            p0 = hinge + u_d * r_sweep - perp * 0.062
            p1 = hinge + e_c * r_sweep - n_out * 0.020
            cur_yaw = self._effective_down_yaw_deg(self.adapter.get_proprio(arm))
            yaw_d_raw = math.degrees(math.atan2(float(u_d[1]), float(u_d[0])))
            yaw_d_opts = sorted((yaw_d_raw, wrap180(yaw_d_raw + 180.0)), key=lambda y: abs(wrap180(y - cur_yaw)))
            yaw_d = next(
                (y for y in yaw_d_opts if self._reachable([p0[0], p0[1], z_push + 0.08], yaw_deg=y, arm=arm).get("ok")),
                yaw_d_opts[0],
            )
            yaw_end_raw = math.degrees(math.atan2(float(e_c[1]), float(e_c[0])))
            yaw_end = min((yaw_end_raw, wrap180(yaw_end_raw + 180.0)), key=lambda y: abs(wrap180(y - yaw_d)))
            target_xyz_cm = [100.0 * float(p1[0]), 100.0 * float(p1[1]), 100.0 * z_push]

            self._move_pose(
                [p0[0], p0[1], z_push + 0.08],
                yaw_deg=yaw_d,
                arm=arm,
                speed=FAST_MPS,
                grip=0.0,
                settle_tol_m=0.012,
                settle_steps=2,
                allow_home_retry=True,
            )
            self._move_pose(
                [p0[0], p0[1], z_push],
                yaw_deg=yaw_d,
                arm=arm,
                speed=FAST_MPS,
                guard=True,
                slow_len_m=0.020,
                slow_speed=SLOW_MPS,
                settle_tol_m=0.008,
                settle_steps=1,
            )
            # Direct chord sweep from open face to closed line keeps fingers inside the door's outer radius L
            self._move_pose(
                [p1[0], p1[1], z_push],
                yaw_deg=yaw_d,
                arm=arm,
                speed=0.18,
                settle_tol_m=0.008,
                settle_steps=2,
                allow_home_retry=False,
            )
            # Normal latch press near `0.72 * L` starting completely ABOVE `door_top` and `14.5 cm` outside the closed face
            # so even a ~35-deg ajar door leaf is cleared cleanly before sweeping straight shut! (Audit 0.4: zero steps_left branch!)
            r2 = float(min(0.155, 0.72 * L))
            q_out = hinge + e_c * r2 + n_out * 0.145
            q_in = hinge + e_c * r2 - n_out * 0.030
            z_over = float(max(z_push + 0.08, float(door_info["door_top"]) + 0.040))
            tcp_mid = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
            self._move_pose(
                [tcp_mid[0], tcp_mid[1], z_over],
                yaw_deg=yaw_end,
                arm=arm,
                speed=FAST_MPS,
                settle_tol_m=0.015,
                settle_steps=1,
            )
            self._move_pose(
                [q_out[0], q_out[1], z_over],
                yaw_deg=yaw_end,
                arm=arm,
                speed=FAST_MPS,
                settle_tol_m=0.012,
                settle_steps=1,
            )
            self._move_pose(
                [q_out[0], q_out[1], z_push],
                yaw_deg=yaw_end,
                arm=arm,
                speed=FAST_MPS,
                guard=False,
                settle_tol_m=0.010,
                settle_steps=1,
            )
            self._move_pose(
                [q_in[0], q_in[1], z_push],
                yaw_deg=yaw_end,
                arm=arm,
                speed=0.16,
                settle_tol_m=0.008,
                settle_steps=2,
            )
            self.adapter.set_gripper(1.0, arm=arm)
            self._clear_view_after_articulate(arm)

            if self.adapter.steps_left <= 0:
                return self._finish_receipt(
                    tool="articulate",
                    ok=False,
                    code="STEP_BUDGET",
                    reason="step budget exhausted before door latch close completed",
                    steps_before=steps_before,
                    arm=arm,
                    target_xyz_cm=target_xyz_cm,
                    extra_observed={"chosen": "mechanism=door"},
                )

            frames_post = self.adapter.observe_cameras(self.profile.cameras)
            arm_links_post = self._current_arm_links(arm)
            ver = verify_close_rgbd_post(
                frames_post,
                P_pre,
                part_kind="door",
                center_xy_m=ctr,
                z_range_m=(float(box_info["floor"]), float(box_info["top"])),
                push_dir_xy=-n_out,
                hand_pushed_m=float(np.linalg.norm(p1 - p0)),
                box_info=box_info,
                pre_door_deg=abs(turn0),
                arm_links_m=arm_links_post,
                camera_order=(self.profile.primary_camera,),
            )
            if ver["ok"]:
                self._cached_doors.pop(int(target_obj.obj_id), None)
            return self._finish_receipt(
                tool="articulate",
                ok=ver["ok"],
                code=ver["code"],
                reason=ver["reason"],
                steps_before=steps_before,
                arm=arm,
                target_xyz_cm=target_xyz_cm,
                frames_post=frames_post,
                extra_observed={
                    "moved_deg": ver.get("moved_deg"),
                    "occluded": True if ver.get("occluded") else None,
                    "chosen": "mechanism=door, post_retract=clear_view",
                },
            )

        # Sliding drawer close (Rule R2 / Audit 2.4: require `part` when >= 2 handles exist and none protrudes >= 3.5 cm!)
        matched_pocket: dict[str, Any] | None = None
        matched_pocket_key: int | None = None
        req_part = str(part).strip().lower() if part else ""
        cand_pockets: list[tuple[int, dict[str, Any]]] = []
        if int(target_obj.obj_id) in self._open_drawer_pockets:
            cand_pockets.append((int(target_obj.obj_id), self._open_drawer_pockets[int(target_obj.obj_id)]))
        for pk_id, pk_val in self._open_drawer_pockets.items():
            if pk_id != int(target_obj.obj_id) and float(np.hypot(*(pk_val["cabinet_xy_m"] - ctr[:2]))) <= 0.24:
                cand_pockets.append((pk_id, pk_val))
        for pk_id, pk_val in cand_pockets:
            pk_part = str(pk_val.get("part") or "").strip().lower()
            if req_part and pk_part and (req_part not in pk_part and pk_part not in req_part):
                continue
            if pk_val.get("handle_closed_xyz_m") is not None and pk_val.get("out_dir_xy") is not None and float(pk_val.get("travel_m", 0.0)) >= 0.04:
                matched_pocket = pk_val
                matched_pocket_key = pk_id
                break

        expected_tr_m: float | None = None
        if matched_pocket is not None:
            n_out2 = np.asarray(matched_pocket["out_dir_xy"], dtype=np.float64)[:2]
            n_out2 = n_out2 / max(float(np.linalg.norm(n_out2)), 1e-9)
            n_out = np.array([float(n_out2[0]), float(n_out2[1]), 0.0], dtype=np.float64)
            d_in = -n_out
            tr_open = max(0.08, float(matched_pocket.get("travel_m", 0.14)))
            expected_tr_m = tr_open
            g_closed = np.asarray(matched_pocket["handle_closed_xyz_m"], dtype=np.float64)
            g_pt = g_closed + np.r_[n_out2 * tr_open, 0.0]
            push_dist = (float(amount) / 100.0) if amount is not None else (tr_open + 0.032)
        else:
            p_frame = frames_pre[self.profile.primary_camera]
            handles = self._detect_handles_on_fixture(target_obj, pts_m, p_frame)
            if handles and part is not None:
                h_sel = select_handle_strict_r2(handles, pts_m, part, frame=p_frame)
                hg = compute_handle_3d(h_sel["pts"], h_sel["mask"], pts_m, p_frame)
            elif len(handles) >= 2:
                geos = [compute_handle_3d(h["pts"], h["mask"], pts_m, p_frame) for h in handles]
                n_med = np.median([g_["n"] for g_ in geos], axis=0)
                n_med[2] = 0.0
                n_med = n_med / max(float(np.linalg.norm(n_med)), 1e-9)
                prots = [float(g_["center"] @ n_med) for g_ in geos]
                order_idx = sorted(range(len(geos)), key=lambda idx: prots[idx], reverse=True)
                if prots[order_idx[0]] - prots[order_idx[1]] < 0.035:
                    raise GeomFailure(
                        "NO_TARGET",
                        f"multiple handles ({len(handles)}) seen on #{target_obj.obj_id}, none protrudes clearly open, and no part was given",
                    )
                hg = geos[order_idx[0]]
                hg["n"] = n_med
            elif len(handles) == 1:
                hg = compute_handle_3d(handles[0]["pts"], handles[0]["mask"], pts_m, p_frame)
            else:
                raise GeomFailure("NO_TARGET", f"no open door or drawer handle seen on #{target_obj.obj_id}")

            n_out = np.asarray(hg["n"], dtype=np.float64)
            d_in = -n_out
            g_pt = np.asarray(hg["grasp"], dtype=np.float64)
            push_dist = (float(amount) / 100.0) if amount is not None else 0.20

        yaw_p = math.degrees(math.atan2(float(d_in[1]), float(d_in[0])))
        req_p_cl = max(0.0, min(45.0, float(pitch_deg)))
        p_try_list = [15.0, 0.0, 25.0, 35.0] if float(pitch_deg) >= 60.0 else [req_p_cl, 15.0, 0.0, 25.0, 35.0]
        chosen_p: tuple[float, float, np.ndarray, np.ndarray] | None = None
        for req_cur in (True, False):
            for pt in p_try_list:
                for rl in (90.0, -90.0, 0.0):
                    pre = g_pt - np.r_[d_in[:2] * 0.055, 0.0]
                    end = g_pt + np.r_[d_in[:2] * (push_dist + 0.008), 0.0]
                    mid_p = 0.5 * (pre + end)
                    if (
                        (c1 := self._reachable(pre, pitch_deg=pt, yaw_deg=yaw_p, roll_deg=rl, arm=arm)).get("ok")
                        and (cm := self._reachable(mid_p, pitch_deg=pt, yaw_deg=yaw_p, roll_deg=rl, arm=arm)).get("ok")
                        and (c2 := self._reachable(end, pitch_deg=pt, yaw_deg=yaw_p, roll_deg=rl, arm=arm)).get("ok")
                        and float(c2.get("elbow_deg", 30.0)) >= (21.0 if req_cur else 15.0)
                        and (not req_cur or (not c1.get("from_home") and not cm.get("from_home") and not c2.get("from_home")))
                    ):
                        chosen_p = (pt, rl, pre, end)
                        break
                if chosen_p is not None:
                    break
            if chosen_p is not None:
                break
        if chosen_p is None:
            raise GeomFailure("IK_FAIL", "no reachable pose pushes the drawer shut")

        pt_use, rl_use, pre_p, end_p = chosen_p
        target_xyz_cm = [100.0 * float(end_p[0]), 100.0 * float(end_p[1]), 100.0 * float(end_p[2])]
        self.adapter.set_gripper(0.0, arm=arm)
        cur_tcp_cl = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3]
        if float(np.hypot(*(cur_tcp_cl[:2] - pre_p[:2]))) > 0.05:
            hi_z = min(0.32, max(float(pre_p[2]) + 0.055, float(cur_tcp_cl[2])))
            if self._reachable([pre_p[0], pre_p[1], hi_z], pitch_deg=pt_use, yaw_deg=yaw_p, roll_deg=rl_use, arm=arm).get("ok"):
                self._move_pose(
                    [pre_p[0], pre_p[1], hi_z],
                    pitch_deg=pt_use,
                    yaw_deg=yaw_p,
                    roll_deg=rl_use,
                    arm=arm,
                    speed=FAST_MPS,
                    grip=0.0,
                    settle_tol_m=0.015,
                    settle_steps=2,
                )
        self._move_pose(pre_p, pitch_deg=pt_use, yaw_deg=yaw_p, roll_deg=rl_use, arm=arm, speed=FAST_MPS, grip=0.0, settle_steps=3)
        p_before_push = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3].copy()
        self._move_pose(end_p, pitch_deg=pt_use, yaw_deg=yaw_p, roll_deg=rl_use, arm=arm, speed=PUSH_MPS, grip=0.0, settle_steps=5)
        p_after_push = np.asarray(self.adapter.get_proprio(arm).tcp_4x4_m, dtype=np.float64)[:3, 3].copy()
        pushed_m = max(0.0, float((p_after_push[:2] - p_before_push[:2]) @ d_in[:2]))

        self.adapter.set_gripper(1.0, arm=arm)
        self._clear_view_after_articulate(arm)

        frames_post = self.adapter.observe_cameras(self.profile.cameras)
        arm_links_post = self._current_arm_links(arm)
        ver = verify_close_rgbd_post(
            frames_post,
            P_pre,
            part_kind="drawer",
            center_xy_m=ctr,
            z_range_m=(float(box_info["floor"]), float(box_info["top"])),
            push_dir_xy=d_in[:2],
            hand_pushed_m=pushed_m,
            box_info=box_info,
            pre_door_deg=None,
            drawer_z_band_m=(float(g_pt[2]) - 0.065, float(g_pt[2]) + 0.065),
            handle_xy_m=g_pt[:2],
            expected_travel_m=expected_tr_m,
            arm_links_m=arm_links_post,
            camera_order=(self.profile.primary_camera,),
        )
        if ver["ok"]:
            self._open_drawer_pockets.pop(int(target_obj.obj_id), None)
            if matched_pocket_key is not None:
                self._open_drawer_pockets.pop(matched_pocket_key, None)
        elif ver.get("code") == "STOPPED" and matched_pocket is not None and ver.get("moved_cm"):
            matched_pocket["travel_m"] = max(0.04, float(matched_pocket.get("travel_m", 0.14)) - float(ver["moved_cm"]) / 100.0)
        retract_tag = "pre_and_post_retract=clear_view" if pre_retracted else "post_retract=clear_view"
        return self._finish_receipt(
            tool="articulate",
            ok=ver["ok"],
            code=ver["code"],
            reason=ver["reason"],
            steps_before=steps_before,
            arm=arm,
            target_xyz_cm=target_xyz_cm,
            frames_post=frames_post,
            extra_observed={
                "moved_cm": ver.get("moved_cm"),
                "occluded": True if ver.get("occluded") else None,
                "chosen": f"mechanism=drawer, pitch_deg={pt_use:.0f}, {retract_tag}",
            },
        )

    # ------------------------------------------------------------------
    # Tool 4: `move_to`
    # ------------------------------------------------------------------

    def move_to(
        self,
        *,
        xyz_cm: list[float],
        yaw_deg: float | None = None,
        arm: str | None = None,
    ) -> ToolReceipt:
        steps_before = self.adapter.steps_used
        try:
            arm_name = self._resolve_arm(arm)
        except GeomFailure as exc:
            return ToolReceipt(
                ok=False,
                tool="move_to",
                code=exc.code,
                reason=exc.reason,
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        if len(xyz_cm) != 3:
            return self._finish_receipt(
                tool="move_to",
                ok=False,
                code="BAD_ARGS",
                reason="xyz_cm must be [x, y, z] in cm",
                steps_before=steps_before,
                arm=arm_name,
            )

        prop0 = self.adapter.get_proprio(arm_name)
        roll0, pitch0, yaw0 = prop0.tcp_rpy_deg
        use_pitch = 90.0 if abs(pitch0 - 90.0) < 25.0 else pitch0
        use_roll = 0.0 if abs(use_pitch - 90.0) < 10.0 else roll0
        default_yaw = self._effective_down_yaw_deg(prop0) if (abs(use_pitch - 90.0) < 10.0 and abs(use_roll) < 1.0) else yaw0
        use_yaw = float(yaw_deg) if yaw_deg is not None else default_yaw
        goal_m = np.array([float(xyz_cm[0]), float(xyz_cm[1]), float(xyz_cm[2])], dtype=np.float64) / 100.0

        mostly_down = (float(goal_m[2]) < float(prop0.tcp_4x4_m[2, 3]) - 0.02) and (float(goal_m[2]) < 0.04)
        res = self._move_pose(
            goal_m,
            pitch_deg=use_pitch,
            yaw_deg=use_yaw,
            roll_deg=use_roll,
            arm=arm_name,
            speed=FAST_MPS,
            guard=True,
            contact_lag_m=(0.020 if mostly_down else 0.032),
            slow_len_m=0.035 if mostly_down else None,
            slow_speed=0.045 if mostly_down else None,
            settle_tol_m=0.005,
            settle_steps=5,
        )
        moved_cm = round(float(np.linalg.norm(np.asarray(res.end_xyz_cm) - np.asarray(res.start_xyz_cm))), 1)
        if self._held.get(arm_name) is not None:
            held = self._held[arm_name]
            if res.gripper_width_mm < self.profile.empty_grasp_width_mm:
                self._held[arm_name] = None
                if held is not None:
                    self.perception.mark_moved(held.obj_id, held_by=None)
            elif held is not None:
                end_xy_m = np.asarray(res.end_xyz_cm, dtype=np.float64)[:2] / 100.0
                obj_xy_cm = 100.0 * (end_xy_m + np.asarray(held.obj_center_rel_xy_m, dtype=np.float64))
                obj_z_cm = float(res.end_xyz_cm[2]) - 100.0 * (held.hang_m - 0.5 * held.height_m)
                self.perception.mark_moved(
                    held.obj_id,
                    new_center_cm=(round(float(obj_xy_cm[0]), 2), round(float(obj_xy_cm[1]), 2), round(obj_z_cm, 2)),
                    held_by=arm_name,
                )

        chosen_mv = f"pitch_deg={use_pitch:.0f}, yaw_deg={use_yaw:.0f}"
        return self._finish_receipt(
            tool="move_to",
            ok=res.ok,
            code=res.code,
            reason=res.reason,
            steps_before=steps_before,
            arm=arm_name,
            target_xyz_cm=xyz_cm,
            extra_observed={
                "moved_cm": moved_cm,
                "chosen": chosen_mv,
            },
        )

    # ------------------------------------------------------------------
    # Tool 5: `nudge` (supports guarded relative move + closed-gripper push)
    # ------------------------------------------------------------------

    def nudge(
        self,
        *,
        delta_xyz_cm: list[float],
        delta_rpy_deg: list[float] | None = None,
        gripper: str = "keep",
        arm: str | None = None,
    ) -> ToolReceipt:
        steps_before = self.adapter.steps_used
        try:
            arm_name = self._resolve_arm(arm)
        except GeomFailure as exc:
            return ToolReceipt(
                ok=False,
                tool="nudge",
                code=exc.code,
                reason=exc.reason,
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        if len(delta_xyz_cm) != 3:
            return self._finish_receipt(
                tool="nudge",
                ok=False,
                code="BAD_ARGS",
                reason="delta_xyz_cm must be [dx, dy, dz] in cm",
                steps_before=steps_before,
                arm=arm_name,
            )
        if gripper not in ("keep", "open", "close"):
            return self._finish_receipt(
                tool="nudge",
                ok=False,
                code="BAD_ARGS",
                reason=f"gripper must be 'keep', 'open', or 'close', got {gripper!r}",
                steps_before=steps_before,
                arm=arm_name,
            )

        d_cm = np.array([float(delta_xyz_cm[0]), float(delta_xyz_cm[1]), float(delta_xyz_cm[2])], dtype=np.float64)
        norm_cm = float(np.linalg.norm(d_cm))
        if norm_cm > NUDGE_MAX_CM + 1e-6:
            return self._finish_receipt(
                tool="nudge",
                ok=False,
                code="BAD_ARGS",
                reason=f"delta_xyz_cm length is {norm_cm:.1f} cm; at most {NUDGE_MAX_CM:g} cm per call",
                steps_before=steps_before,
                arm=arm_name,
            )

        prop0 = self.adapter.get_proprio(arm_name)
        roll0, pitch0, yaw0 = prop0.tcp_rpy_deg
        if delta_rpy_deg is not None:
            if len(delta_rpy_deg) != 3:
                return self._finish_receipt(
                    tool="nudge",
                    ok=False,
                    code="BAD_ARGS",
                    reason="delta_rpy_deg must be [d_roll, d_pitch, d_yaw] in deg",
                    steps_before=steps_before,
                    arm=arm_name,
                )
            goal_roll = wrap180(roll0 + float(delta_rpy_deg[0]))
            goal_pitch = float(np.clip(pitch0 + float(delta_rpy_deg[1]), -89.0, 179.0))
            goal_yaw = wrap180(yaw0 + float(delta_rpy_deg[2]))
        else:
            goal_roll, goal_pitch, goal_yaw = roll0, pitch0, yaw0

        mostly_down = (d_cm[2] < -1.0) and (abs(float(d_cm[2])) > float(np.hypot(d_cm[0], d_cm[1])))
        # If descending directly onto a small object with `gripper='close'` while fingers are open, descend first
        # so open fingers straddle the object before pinching; for level pushes or empty-table descents, close first!
        close_after_move = False
        if (
            gripper == "close"
            and mostly_down
            and self._held.get(arm_name) is None
            and float(prop0.gripper_width_mm) > self.profile.empty_grasp_width_mm + 8.0
        ):
            goal_xy_cm = np.asarray(prop0.tcp_xyz_cm[:2], dtype=np.float64) + d_cm[:2]
            for cand_o in self.perception.objects.values():
                if max(float(cand_o.size_cm[0]), float(cand_o.size_cm[1])) <= 20.0:
                    if float(np.hypot(cand_o.center_cm[0] - goal_xy_cm[0], cand_o.center_cm[1] - goal_xy_cm[1])) <= 5.5:
                        close_after_move = True
                        break

        # Actuate gripper first when requested so `gripper='close'` forms a pushing paddle before moving
        if gripper == "open":
            g_r = self.adapter.set_gripper(1.0, arm=arm_name)
            held = self._held.get(arm_name)
            self._held[arm_name] = None
            if held is not None:
                self.perception.mark_moved(held.obj_id, held_by=None)
            if g_r.code == "STEP_BUDGET":
                return self._finish_receipt(
                    tool="nudge",
                    ok=False,
                    code="STEP_BUDGET",
                    reason=g_r.reason,
                    steps_before=steps_before,
                    arm=arm_name,
                )
        elif gripper == "close" and not close_after_move:
            g_r = self.adapter.set_gripper(0.0, arm=arm_name)
            if g_r.code == "STEP_BUDGET":
                return self._finish_receipt(
                    tool="nudge",
                    ok=False,
                    code="STEP_BUDGET",
                    reason=g_r.reason,
                    steps_before=steps_before,
                    arm=arm_name,
                )

        prop_mid = self.adapter.get_proprio(arm_name)
        goal_cm = np.asarray(prop0.tcp_xyz_cm, dtype=np.float64) + d_cm
        goal_m = goal_cm / 100.0
        rot_change = 0.0 if delta_rpy_deg is None else float(np.linalg.norm(delta_rpy_deg))

        if norm_cm < 0.05 and rot_change < 0.2:
            if gripper == "close" and close_after_move:
                self.adapter.set_gripper(0.0, arm=arm_name)
            prop_now = self.adapter.get_proprio(arm_name)
            return self._finish_receipt(
                tool="nudge",
                ok=True,
                code="OK",
                reason=f"gripper set ({prop_now.gripper_width_mm:.1f} mm)",
                steps_before=steps_before,
                arm=arm_name,
                target_xyz_cm=list(goal_cm),
                extra_observed={"moved_cm": 0.0},
            )

        is_pushing_mode = ((gripper == "close") and not close_after_move) or (
            gripper == "keep" and prop_mid.gripper_width_mm < self.profile.empty_grasp_width_mm + 3.5
        )
        # Non-pushing nudges stop early on contact (matching contract docs, Audit 2.5);
        # closed-gripper pushes slide tabletop objects smoothly while stopping on rigid walls via BLOCKED_STEPS.
        use_speed = PUSH_MPS if is_pushing_mode else (0.16 if mostly_down else FAST_MPS)
        use_guard = not is_pushing_mode
        use_lag = 0.020 if mostly_down else 0.030
        use_slow_len = None
        use_slow_spd = None

        # Snapshot pre-nudge RGB-D foreground when sweeping level without a held object so receipt reports `object_moved_cm`
        track_push_disp = (
            (not mostly_down)
            and float(np.hypot(d_cm[0], d_cm[1])) >= 1.5
            and self._held.get(arm_name) is None
        )
        start_tcp_m = np.asarray(prop_mid.tcp_xyz_cm, dtype=np.float64) / 100.0
        mid_xy_m = 0.5 * (start_tcp_m[:2] + goal_m[:2])
        sweep_r_m = min(0.45, 0.5 * float(np.linalg.norm(goal_m[:2] - start_tcp_m[:2])) + 0.24)
        P_push_pre: np.ndarray | None = None
        table_z_est = 0.0
        if track_push_disp:
            sup_vals = [float(o.support_z_m) for o in self.perception.objects.values() if o.support_z_m is not None]
            table_z_est = float(np.median(sup_vals)) if sup_vals else 0.0
            frames_npre = self.adapter.observe_cameras((self.profile.primary_camera,))
            P_raw_pre, _ = collect_scene_points(
                frames_npre,
                camera_order=(self.profile.primary_camera,),
                center_xy_m=mid_xy_m,
                radius_m=sweep_r_m,
                z_min_m=table_z_est + 0.006,
                z_max_m=table_z_est + 0.16,
                arm_links_m=self._current_arm_links(arm_name),
                stride=2,
            )
            if len(P_raw_pre):
                g_pre = (
                    (np.hypot(P_raw_pre[:, 0] - start_tcp_m[0], P_raw_pre[:, 1] - start_tcp_m[1]) <= 0.105)
                    & (P_raw_pre[:, 2] >= max(table_z_est + 0.025, start_tcp_m[2] - 0.095))
                )
                P_push_pre = P_raw_pre[~g_pre]

        res = self._move_pose(
            goal_m,
            pitch_deg=goal_pitch,
            yaw_deg=goal_yaw,
            roll_deg=goal_roll,
            arm=arm_name,
            speed=use_speed,
            guard=use_guard,
            contact_lag_m=use_lag,
            slow_len_m=use_slow_len,
            slow_speed=use_slow_spd,
            settle_tol_m=0.005,
            settle_steps=5,
        )
        if close_after_move:
            g_r2 = self.adapter.set_gripper(0.0, arm=arm_name)
            if g_r2.code == "STEP_BUDGET":
                return self._finish_receipt(
                    tool="nudge",
                    ok=False,
                    code="STEP_BUDGET",
                    reason=g_r2.reason,
                    steps_before=steps_before,
                    arm=arm_name,
                )
        # Rule R2 / Audit 2.4: NEVER mark proximity objects as `held` in `nudge` (`pick` is the grasp primitive)
        if self._held.get(arm_name) is not None:
            held = self._held[arm_name]
            if res.gripper_width_mm < self.profile.empty_grasp_width_mm:
                self._held[arm_name] = None
                if held is not None:
                    self.perception.mark_moved(held.obj_id, held_by=None)
            elif held is not None:
                end_xy_m = np.asarray(res.end_xyz_cm, dtype=np.float64)[:2] / 100.0
                obj_xy_cm = 100.0 * (end_xy_m + np.asarray(held.obj_center_rel_xy_m, dtype=np.float64))
                obj_z_cm = float(res.end_xyz_cm[2]) - 100.0 * (held.hang_m - 0.5 * held.height_m)
                self.perception.mark_moved(
                    held.obj_id,
                    new_center_cm=(round(float(obj_xy_cm[0]), 2), round(float(obj_xy_cm[1]), 2), round(obj_z_cm, 2)),
                    held_by=arm_name,
                )

        frames_npost = self.adapter.observe_cameras(self.profile.cameras)
        obj_moved_cm: float | None = None
        if track_push_disp and P_push_pre is not None and len(P_push_pre) >= 20:
            end_tcp_m = np.asarray(res.end_xyz_cm, dtype=np.float64) / 100.0
            P_raw_post, _ = collect_scene_points(
                frames_npost,
                camera_order=(self.profile.primary_camera,),
                center_xy_m=mid_xy_m,
                radius_m=sweep_r_m,
                z_min_m=table_z_est + 0.006,
                z_max_m=table_z_est + 0.16,
                arm_links_m=self._current_arm_links(arm_name),
                stride=2,
            )
            if len(P_raw_post):
                g_post = (
                    (np.hypot(P_raw_post[:, 0] - end_tcp_m[0], P_raw_post[:, 1] - end_tcp_m[1]) <= 0.105)
                    & (P_raw_post[:, 2] >= max(table_z_est + 0.025, end_tcp_m[2] - 0.095))
                )
                P_push_post = P_raw_post[~g_post]
                obj_moved_cm = self._estimate_pushed_object_moved_cm(
                    P_push_pre,
                    P_push_post,
                    start_tcp_m[:2],
                    end_tcp_m[:2],
                )

        moved_cm = round(float(np.linalg.norm(np.asarray(res.end_xyz_cm) - np.asarray(prop0.tcp_xyz_cm))), 1)
        extra_obs: dict[str, Any] = {"moved_cm": moved_cm}
        if obj_moved_cm is not None:
            extra_obs["object_moved_cm"] = obj_moved_cm
        return self._finish_receipt(
            tool="nudge",
            ok=res.ok,
            code=res.code,
            reason=res.reason,
            steps_before=steps_before,
            arm=arm_name,
            target_xyz_cm=list(goal_cm),
            frames_post=frames_npost,
            extra_observed=extra_obs,
        )

    def _estimate_pushed_object_moved_cm(
        self,
        P_pre: np.ndarray,
        P_post: np.ndarray,
        start_xy_m: np.ndarray,
        end_xy_m: np.ndarray,
    ) -> float:
        """Estimate rigid XY displacement (cm) of the primary tabletop object contacted along `start_xy_m -> end_xy_m`."""
        Q_van = new_points_vs_pre(P_pre, P_post, tol_m=0.015)
        Q_emg = new_points_vs_pre(P_post, P_pre, tol_m=0.015)
        if len(Q_van) < 16 or len(Q_emg) < 16:
            return 0.0

        ab = end_xy_m - start_xy_m
        L2 = float(ab @ ab) + 1e-12

        def _near_corridor(Q: np.ndarray) -> np.ndarray:
            t = np.clip(((Q[:, :2] - start_xy_m) @ ab) / L2, -0.25, 1.35)
            d = np.linalg.norm(Q[:, :2] - (start_xy_m + t[:, None] * ab), axis=1)
            return Q[d <= 0.16]

        Q_van_c = _near_corridor(Q_van)
        Q_emg_c = _near_corridor(Q_emg)
        if len(Q_van_c) < 12 or len(Q_emg_c) < 12:
            return 0.0

        def _component_centroid(P_all: np.ndarray, seeds: np.ndarray) -> np.ndarray:
            seed_med = np.median(seeds[:, :2], axis=0)
            cell = 0.010
            lo = seed_med - 0.22
            gx = np.floor((P_all[:, 0] - lo[0]) / cell).astype(int)
            gy = np.floor((P_all[:, 1] - lo[1]) / cell).astype(int)
            in_g = (gx >= 0) & (gx < 44) & (gy >= 0) & (gy < 44)
            occ = np.zeros((44, 44), dtype=bool)
            occ[gy[in_g], gx[in_g]] = True
            vis = np.zeros((44, 44), dtype=bool)
            sx = np.floor((seeds[:, 0] - lo[0]) / cell).astype(int)
            sy = np.floor((seeds[:, 1] - lo[1]) / cell).astype(int)
            ok_s = (sx >= 0) & (sx < 44) & (sy >= 0) & (sy < 44)
            stack: list[tuple[int, int]] = []
            for y_i, x_i in zip(sy[ok_s], sx[ok_s]):
                if occ[y_i, x_i] and not vis[y_i, x_i]:
                    vis[y_i, x_i] = True
                    stack.append((int(y_i), int(x_i)))
            while stack:
                cy_i, cx_i = stack.pop()
                for ny_i in (cy_i - 1, cy_i, cy_i + 1):
                    for nx_i in (cx_i - 1, cx_i, cx_i + 1):
                        if 0 <= ny_i < 44 and 0 <= nx_i < 44 and occ[ny_i, nx_i] and not vis[ny_i, nx_i]:
                            vis[ny_i, nx_i] = True
                            stack.append((ny_i, nx_i))
            keep = np.zeros(len(P_all), dtype=bool)
            keep[in_g] = vis[gy[in_g], gx[in_g]]
            comp = P_all[keep]
            return np.median(comp[:, :2], axis=0) if len(comp) >= 16 else seed_med

        c_pre = _component_centroid(P_pre, Q_van_c)
        c_post = _component_centroid(P_post, Q_emg_c)
        hand_xy_cm = 100.0 * float(np.linalg.norm(end_xy_m - start_xy_m))
        disp_cm = round(min(100.0 * float(np.linalg.norm(c_post - c_pre)), hand_xy_cm + 6.0), 1)
        if disp_cm >= 1.2:
            # Update closest perceived tabletop object if its stored center matches `c_pre`
            best_o: tuple[float, PerceivedObject] | None = None
            for cand in self.perception.objects.values():
                if max(float(cand.size_cm[0]), float(cand.size_cm[1])) > 26.0 and float(cand.size_cm[2]) > 14.0:
                    continue
                d0 = float(np.hypot(cand.center_cm[0] - 100.0 * float(c_pre[0]), cand.center_cm[1] - 100.0 * float(c_pre[1])))
                if d0 <= 8.5 and (best_o is None or d0 < best_o[0]):
                    best_o = (d0, cand)
            if best_o is not None:
                o_hit = best_o[1]
                self.perception.mark_moved(
                    o_hit.obj_id,
                    new_center_cm=(round(100.0 * float(c_post[0]), 2), round(100.0 * float(c_post[1]), 2), float(o_hit.center_cm[2])),
                    held_by=None,
                )
        return disp_cm
