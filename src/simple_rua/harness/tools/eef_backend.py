"""Backend for the release interface: wraps `LiberoBackend` without changing it.

Additions (100% real-robot deployable, zero simulator ground truth):
  - Calibrated overlays (0..1000 border ticks + camera-derived table-frame compass) on all views
  - Enriched proprioceptive `hand:` line (pointing, closing, padA/padB 3D coords, tight joint alerts)
  - `zoom(cam=...)` full-view shorthand + calibrated global-coordinate ticks on crops
  - `locate(cam, x?, y?, points?)` single + batch up to 8 points with pairwise 3D distances & midpoint
  - `check_pose(...)` deterministic calculator + IK/path/joint-margin + observed-depth clearance + 3D->2D preview
  - `move_to(...)` accepts rpy_deg OR (point_dir, close_dir), 180-deg parallel-jaw symmetry opt, explicit path mode
  - `move_by(..., compliant=True)` compliant track-following with honest end-stop DONE receipt
  - `BLOCKED` receipts enriched with resistance direction + observed-depth nearest surface diagnosis
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

from simple_rua.envs.base import downsample_rgb_to_png, encode_rgb_png, rot_angle_deg, rot_from_rpy_deg, rpy_from_rot
from simple_rua.harness.tools.libero_backend import LiberoBackend, camera_notes
from simple_rua.harness.geom.motion import JOINT_PATH_REF_MPS, NEAR_CM, MoveOut
from simple_rua.harness.types import OpeningObservation, ToolReceipt, fmt_num, fmt_xyz

from simple_rua.harness.geom.kinematics_calc import (
    fmt_vec,
    format_eef_hand_line,
    get_arm_limits_rad,
    hand_pads_cm,
    observed_depth_clearance,
    rot_from_vectors,
    select_best_symmetric_pose,
)
from simple_rua.harness.geom.overlay_utils import (
    decorate_image_payload,
    draw_calibrated_overlay,
    render_batch_locate_overlay,
    render_pose_preview,
)


class EEFBaseBackend(LiberoBackend):
    """Transparent EEF + visual calibration + deterministic kinematics backend."""

    default_check_pose_render: bool = True
    clean_overlay: bool = False
    no_overlay: bool = True

    def _T(self) -> np.ndarray:
        T = getattr(self.adapter, "base_to_table_4x4", None)
        return np.eye(4) if T is None else np.asarray(T, dtype=np.float64)

    def _perceived_spheres_table_cm(self) -> list[tuple[int, np.ndarray, float]]:
        """Extract cached perceived object centres (table cm) and approx radius from SAM3/MeasureAPI (zero GT)."""
        T = self._T()
        out: list[tuple[int, np.ndarray, float]] = []
        objs = getattr(self.perception, "objects", None) or {}
        for oid, obj in objs.items():
            c_m = getattr(obj, "center_m", None)
            if c_m is None or len(c_m) != 3:
                continue
            c_t = 100.0 * (T[:3, :3] @ np.asarray(c_m, dtype=np.float64) + T[:3, 3])
            sz = getattr(obj, "size_m", None)
            rad = 50.0 * float(np.max(sz)) if (sz is not None and len(sz) == 3) else 4.0
            out.append((int(oid), c_t, max(1.5, min(18.0, rad))))
        return out

    def hand_lines(self, first_arm: str | None = None) -> list[str]:
        with self.adapter.forbid_sim_ground_truth():
            arms = list(self.profile.arms)
            a0 = self.motion.arm(first_arm)
            if a0 in arms:
                arms.remove(a0)
                arms.insert(0, a0)
            out: list[str] = []
            for a in arms:
                p = self.adapter.get_proprio(a)
                xyz, R, w = self.motion.hand(a)
                limits = get_arm_limits_rad(self.adapter, a)
                label = a if self.profile.is_bimanual else ""
                out.append(
                    format_eef_hand_line(
                        label, xyz, R, w, self.profile.opening_tag,
                        self.motion.held_rec.get(a, "none"),
                        joints_rad=p.joints_rad, limits_rad=limits,
                    )
                )
            return out

    def _decorate_opening_images(self, images: list[Any], frames: dict[str, Any]) -> list[Any]:
        if self.no_overlay:
            return list(images)
        T = self._T()
        tcp, _, _ = self.motion.hand()
        out = []
        cam_order = list(self.profile.cameras)
        for idx, im in enumerate(images):
            # First len(cameras) images are full views in profile.cameras order; subsequent are SoM perceive views
            if idx < len(cam_order):
                cam = cam_order[idx]
                fr = frames.get(cam)
                if fr is not None:
                    out.append(
                        decorate_image_payload(
                            im, fr, T, cam_label=cam,
                            tcp_table_cm=tcp, draw_tcp=("wrist" not in cam.lower()),
                            draw_compass=True, draw_grid=(not self.clean_overlay), outer_ruler=self.clean_overlay,
                        )
                    )
                    continue
            # SoM image: match cam name from tag or default primary_camera
            cam_guess = self.profile.primary_camera
            for c in cam_order:
                if c in (im.tag or ""):
                    cam_guess = c
                    break
            fr = frames.get(cam_guess)
            if fr is not None:
                out.append(
                    decorate_image_payload(
                        im, fr, T, cam_label=f"{cam_guess} labelled",
                        draw_compass=True, draw_grid=(not self.clean_overlay), outer_ruler=self.clean_overlay,
                    )
                )
            else:
                out.append(im)
        return out

    def _last_frames(self) -> dict[str, Any]:
        lf = getattr(self.adapter, "last_frames", {})
        return dict(lf() if callable(lf) else lf)

    def reset(self, task: str, seed: int, *, step_budget: int | None = None) -> OpeningObservation:
        obs = super().reset(task, seed, step_budget=step_budget)
        with self.adapter.forbid_sim_ground_truth():
            frames = self._last_frames()
            obs.images = self._decorate_opening_images(list(obs.images), frames)
            obs.hand_lines = "\n".join(self.hand_lines())
        return obs

    # ------------------------------------------------------------------------------------------- perception tools
    def perceive(self, target: str | None = None, cam: str | None = None) -> ToolReceipt:
        rc = super().perceive(target=target, cam=cam)
        if rc.images and not self.no_overlay:
            with self.adapter.forbid_sim_ground_truth():
                frames = self._last_frames()
                T = self._T()
                tcp, _, _ = self.motion.hand()
                new_imgs = []
                for im in rc.images:
                    cam_name = cam or self.profile.primary_camera
                    for c in self.profile.cameras:
                        if c in (im.tag or ""):
                            cam_name = c
                            break
                    fr = frames.get(cam_name)
                    if fr is not None:
                        new_imgs.append(
                            decorate_image_payload(
                                im, fr, T, cam_label=f"{cam_name} labelled",
                                tcp_table_cm=tcp, draw_tcp=("wrist" not in cam_name.lower()),
                                draw_compass=True, draw_grid=(not self.clean_overlay), outer_ruler=self.clean_overlay,
                            )
                        )
                    else:
                        new_imgs.append(im)
                rc.images = new_imgs
        return rc

    def zoom(self, id: int | None = None, box: Sequence[float] | None = None, cam: str | None = None) -> ToolReceipt:
        with self.adapter.forbid_sim_ground_truth():
            T = self._T()
            # zoom(cam="wrist") or zoom(cam="agentview") with neither id nor box returns full calibrated view
            if id is None and box is None and cam is not None:
                frames = self.adapter.observe_cameras([cam])
                fr = frames.get(cam)
                if fr is None:
                    return self._rc("zoom", "NOT_FOUND", f"camera '{cam}' returned no frame")
                base_im = downsample_rgb_to_png(fr.rgb_native, max_side=self.profile.model_view_max_side, tag=f"zoom_{cam}_full")
                if self.no_overlay:
                    im = base_im
                else:
                    tcp, _, _ = self.motion.hand()
                    im = decorate_image_payload(
                        base_im, fr, T, crop_norm_1000=[0, 0, 1000, 1000], cam_label=f"{cam} full",
                        tcp_table_cm=tcp, draw_tcp=("wrist" not in cam.lower()),
                        draw_compass=True, draw_grid=(not self.clean_overlay), outer_ruler=self.clean_overlay,
                    )
                return self._rc("zoom", "DONE", f"full view of {cam}, crop box [0, 0, 1000, 1000] of 0..1000",
                                images=[im], info={"observed": {"cam": cam, "box_norm_1000": [0, 0, 1000, 1000]}})

            rc = super().zoom(id=id, box=box, cam=cam)
            if rc.code == "DONE" and rc.images and not self.no_overlay:
                obs = (rc.info or {}).get("observed") or {}
                cam_name = str(obs.get("cam") or cam or self.profile.primary_camera)
                crop_b = obs.get("box_norm_1000")
                frames = self._last_frames()
                fr = frames.get(cam_name)
                if fr is not None:
                    rc.images = [
                        decorate_image_payload(
                            im, fr, T, crop_norm_1000=crop_b,
                            cam_label=f"{cam_name} zoom" + (f" #{id}" if id is not None else ""),
                            draw_compass=(not self.clean_overlay),
                            draw_grid=(not self.clean_overlay),
                            outer_ruler=self.clean_overlay,
                        )
                        for im in rc.images
                    ]
            return rc

    def locate(
        self,
        cam: str,
        x: float | None = None,
        y: float | None = None,
        points: Sequence[float] | None = None,
    ) -> ToolReceipt:
        from simple_rua.harness.geom.measure_api import format_locate

        with self.adapter.forbid_sim_ground_truth():
            T = self._T()
            if points is None:
                # Single-point locate: reuse frozen MeasureAPI.locate + calibrated overlay
                out = self.mapi.locate(cam, float(x), float(y))
                rows = [format_locate(out)] if out.code == "DONE" else []
                frames = self._last_frames()
                fr = frames.get(cam)
                imgs = list(out.images)
                if fr is not None and not self.no_overlay:
                    imgs = [
                        render_batch_locate_overlay(
                            fr, T, [(float(x), float(y), out.code == "DONE")],
                            max_side=self.profile.model_view_max_side, tag=f"locate_{cam}",
                            clean_overlay=self.clean_overlay,
                        )
                    ]
                return self._rc("locate", out.code, out.summary, rows=rows, images=imgs,
                                info={"method": out.method, "latency_ms": round(out.latency_ms, 1)})

            # Batch points: [x1, y1, x2, y2, ...]
            pairs = [(float(points[2 * i]), float(points[2 * i + 1])) for i in range(len(points) // 2)]
            rows: list[str] = []
            pts_3d: list[tuple[int, np.ndarray]] = []
            mark_list: list[tuple[float, float, bool]] = []
            n_hit = 0
            for idx, (px, py) in enumerate(pairs, start=1):
                out = self.mapi.locate(cam, px, py)
                if out.code == "DONE" and out.point.known:
                    n_hit += 1
                    mark_list.append((px, py, True))
                    row = format_locate(out)
                    rows.append(f"P{idx} ({int(round(px))}, {int(round(py))}): {row}")
                    pts_3d.append((idx, np.asarray(out.point.value, dtype=np.float64)))
                else:
                    mark_list.append((px, py, False))
                    rows.append(f"P{idx} ({int(round(px))}, {int(round(py))}): unobserved ({out.summary})")

            # Deterministic pairwise distances + midpoint when >= 2 hits
            if len(pts_3d) >= 2:
                segs = []
                for i in range(len(pts_3d) - 1):
                    i1, p1 = pts_3d[i]
                    i2, p2 = pts_3d[i + 1]
                    d = float(np.linalg.norm(p2 - p1))
                    mid = 0.5 * (p1 + p2)
                    segs.append(f"dist(P{i1},P{i2})={d:.1f} cm midpoint={fmt_xyz(mid, 1)}")
                if len(pts_3d) >= 3:
                    span_d = float(np.linalg.norm(pts_3d[-1][1] - pts_3d[0][1]))
                    mean_p = np.mean([p for _, p in pts_3d], axis=0)
                    segs.append(f"dist(P{pts_3d[0][0]},P{pts_3d[-1][0]})={span_d:.1f} cm mean={fmt_xyz(mean_p, 1)}")
                rows.append("geometry: " + " | ".join(segs))

            frames = self._last_frames()
            fr = frames.get(cam)
            imgs = (
                [render_batch_locate_overlay(
                    fr, T, mark_list, max_side=self.profile.model_view_max_side,
                    tag=f"locate_{cam}_batch", clean_overlay=self.clean_overlay, no_border=self.no_overlay,
                )]
                if fr is not None
                else []
            )
            code = "DONE" if n_hit > 0 else "NOT_FOUND"
            summary = f"{n_hit} of {len(pairs)} points located in {cam}"
            return self._rc("locate", code, summary, rows=rows, images=imgs, info={"n_points": len(pairs), "n_hit": n_hit})

    # ------------------------------------------------------------------------------------------- check_pose calculator
    def check_pose(
        self,
        xyz_cm: Sequence[float],
        rpy_deg: Sequence[float] | None = None,
        point_dir: Sequence[float] | None = None,
        close_dir: Sequence[float] | None = None,
        opening_cm: float | None = None,
        path: str = "auto",
        symmetric: bool = True,
        render: bool | None = None,
        arm: str | None = None,
    ) -> ToolReceipt:
        do_render = self.default_check_pose_render if render is None else bool(render)
        with self.adapter.forbid_sim_ground_truth():
            a = self.motion.arm(arm)
            _, R_cur, w_cur = self.motion.hand(a)
            tgt = np.asarray(xyz_cm, dtype=np.float64).reshape(3)
            open_w = float(w_cur if opening_cm is None else max(0.0, min(self.profile.gripper_aperture_cm, float(opening_cm))))

            if rpy_deg is not None:
                R_req = rot_from_rpy_deg(*[float(v) for v in rpy_deg])
            elif point_dir is not None or close_dir is not None:
                R_req, err = rot_from_vectors(point_dir, close_dir, R_cur)
                if err is not None or R_req is None:
                    return self._rc("check_pose", "BAD_ARGS", err or "invalid orientation vectors")
            else:
                R_req = R_cur.copy()

            ev = select_best_symmetric_pose(
                self.motion, tgt, R_req, a, allow_flip=bool(symmetric), path_mode=str(path or "auto"),
            )
            R_best = ev.R
            r, p, y = ev.rpy_deg
            pad_a, pad_b = hand_pads_cm(tgt, R_best, open_w)
            pointing = R_best[:, 0]
            closing = R_best[:, 1]

            # Fresh frames for observed-depth clearance & visual projection preview
            frames = self.adapter.observe_cameras(self.profile.cameras)
            T = self._T()
            clr = observed_depth_clearance(
                self.adapter, T, tgt, R_best, open_w, arm=a,
                joints_rad=ev.joints, frames=frames, perceived_spheres=self._perceived_spheres_table_cm(),
            )

            rows: list[str] = [
                f"pose: xyz_cm={fmt_xyz(tgt, 1)} rpy_deg=({int(round(r))}, {int(round(p))}, {int(round(y))})"
                + (" (180-deg jaw flip selected for better reach/margin)" if ev.flipped else ""),
                f"frame: pointing={fmt_vec(pointing, 2)} closing={fmt_vec(closing, 2)} "
                f"pads=[A:{fmt_xyz(pad_a, 1)}, B:{fmt_xyz(pad_b, 1)}] at opening={open_w:.1f} cm",
            ]

            if ev.line_reachable:
                lm = f"{ev.line_min_margin_deg:.0f} deg" if ev.line_min_margin_deg is not None else "n/a"
                rows.append(
                    f"kinematics: straight_line=reachable (min joint margin {lm}, end min margin {ev.end_min_margin_deg:.0f} deg at J{ev.end_worst_joint}, turn {ev.turn_deg:.0f} deg)"
                )
            elif ev.end_reachable:
                rows.append(
                    f"kinematics: straight_line=blocked ({ev.why}); joint_path=reachable "
                    f"(end min joint margin {ev.end_min_margin_deg:.0f} deg at J{ev.end_worst_joint}, turn {ev.turn_deg:.0f} deg)"
                )
            else:
                rf = self.motion.reach_facts(tgt, R_best, a)
                rows.append(f"kinematics: unreachable ({ev.why}); {rf}")

            if ev.end_tight:
                rows.append("tight_joints_at_goal: " + ", ".join(f"J{j}({m:.0f} deg)" for j, m in ev.end_tight))

            rows.append(f"observed_clearance: {clr.summary}")

            imgs = []
            if do_render:
                # Primary overview camera (full view + zoomed crop around planned TCP)
                fr_main = frames.get(self.profile.primary_camera)
                if fr_main is not None:
                    im_zoom = render_pose_preview(
                        fr_main, T, tgt, R_best, open_w,
                        max_side=self.profile.model_view_max_side, tag="check_pose_main_zoom", crop_around_tcp=True,
                        clean_overlay=self.clean_overlay,
                    )
                    if im_zoom is not None:
                        imgs.append(im_zoom)
                    else:
                        im_full = render_pose_preview(
                            fr_main, T, tgt, R_best, open_w,
                            max_side=self.profile.model_view_max_side, tag="check_pose_main", crop_around_tcp=False,
                            clean_overlay=self.clean_overlay,
                        )
                        if im_full is not None:
                            imgs.append(im_full)
                # Wrist camera preview if planned TCP lies inside wrist view
                wcam = self.profile.wrist_cam_for(a)
                if wcam and wcam in frames:
                    im_w = render_pose_preview(
                        frames[wcam], T, tgt, R_best, open_w,
                        max_side=self.profile.model_view_max_side, tag="check_pose_wrist", crop_around_tcp=False,
                        clean_overlay=self.clean_overlay,
                    )
                    if im_w is not None:
                        imgs.append(im_w)

            status_txt = (
                "straight-line reachable" if ev.line_reachable
                else ("curved joint-path reachable only" if ev.end_reachable else "out of reach")
            )
            summary = f"{status_txt} at {fmt_xyz(tgt, 1)} rpy ({int(round(r))}, {int(round(p))}, {int(round(y))})"
            return self._rc(
                "check_pose", "DONE", summary, rows=rows, images=imgs,
                info={
                    "line_reachable": ev.line_reachable,
                    "end_reachable": ev.end_reachable,
                    "flipped": ev.flipped,
                    "rpy_deg": [round(v, 1) for v in ev.rpy_deg],
                    "clearance": clr.summary,
                },
            )

    # ------------------------------------------------------------------------------------------- BLOCKED diagnosis
    def _blocked_diag(self, goal_table_cm: Sequence[float] | None, arm: str) -> str:
        """Pure proprioception + observed RGB-D diagnosis appended to BLOCKED receipts (zero sim GT)."""
        parts: list[str] = []
        xyz_end, R_end, w_end = self.motion.hand(arm)
        if goal_table_cm is not None:
            diff = np.asarray(goal_table_cm, dtype=np.float64).reshape(3) - xyz_end
            dn = float(np.linalg.norm(diff))
            if dn > 0.3:
                u = diff / dn
                parts.append(f"resisted moving toward {fmt_vec(u, 2)} ({dn:.1f} cm short)")
        try:
            frames = self.adapter.observe_cameras(self.profile.cameras)
            p = self.adapter.get_proprio(arm)
            clr = observed_depth_clearance(
                self.adapter, self._T(), xyz_end, R_end, w_end, arm=arm,
                joints_rad=p.joints_rad, frames=frames, perceived_spheres=self._perceived_spheres_table_cm(),
            )
            if clr.n_cloud_pts >= 20:
                parts.append(f"nearest observed surface: {clr.summary}")
        except Exception:
            pass
        return ("; " + "; ".join(parts)) if parts else ""

    # ------------------------------------------------------------------------------------------- EEF action tools
    def move_to(
        self,
        xyz_cm: Sequence[float],
        rpy_deg: Sequence[float] | None = None,
        point_dir: Sequence[float] | None = None,
        close_dir: Sequence[float] | None = None,
        path: str = "auto",
        symmetric: bool | None = None,
        arm: str | None = None,
    ) -> ToolReceipt:
        steps0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            a = self.motion.arm(arm)
            self._sync_held()
            start, R0, w0 = self.motion.hand(a)
            # A parallel-jaw gripper is 180-deg symmetric ONLY when empty & open; never invert a held object.
            open_min_cm = float(getattr(self.profile, "open_gripper_min_mm", 65.0)) / 10.0
            is_empty_open = (self.motion.held_rec.get(a, "none") == "none") and (float(w0) >= open_min_cm * 0.85)
            tgt = np.asarray(xyz_cm, dtype=np.float64).reshape(3)
            pmode = str(path or "auto").lower()

            chosen_extra: list[str] = []
            if rpy_deg is not None:
                R_req = rot_from_rpy_deg(*[float(v) for v in rpy_deg])
                allow_flip = bool(symmetric) if symmetric is not None else False
            elif point_dir is not None or close_dir is not None:
                R_req, err = rot_from_vectors(point_dir, close_dir, R0)
                if err is not None or R_req is None:
                    return self._act("move_to", MoveOut("BAD_ARGS", err or "invalid vectors"), a, steps0)
                allow_flip = is_empty_open if symmetric is None else bool(symmetric)
            else:
                R_req = R0.copy()
                allow_flip = bool(symmetric) if symmetric is not None else False

            ev = select_best_symmetric_pose(self.motion, tgt, R_req, a, allow_flip=allow_flip, path_mode=pmode)
            R1 = ev.R
            r, p, y = ev.rpy_deg
            if point_dir is not None or close_dir is not None or ev.flipped:
                tag = " (180-deg jaw flip)" if ev.flipped else ""
                chosen_extra.append(f"rpy_deg=({int(round(r))}, {int(round(p))}, {int(round(y))}){tag}")

            if pmode == "line":
                mo = self.motion._run_pose("move_to", tgt, R1, a, straight_only=True)
            elif pmode == "joint":
                if not ev.end_reachable or ev.joints is None:
                    why = f"{fmt_xyz(tgt)} rpy ({int(round(r))}, {int(round(p))}, {int(round(y))}) is out of reach: {self.motion.reach_facts(tgt, R1, a)}; the hand did not move"
                    mo = MoveOut("IK_FAIL", why, info={"path": "none"})
                else:
                    pose_b = self.motion.base_pose(tgt, R1)
                    kw = self.motion._guard_params(start, tgt, a, rot_angle_deg(R0, R1))
                    share = float(min(0.6, kw["speed"] / JOINT_PATH_REF_MPS))
                    res = self.adapter.move_joints_guarded(
                        ev.joints, tuple(float(v) for v in pose_b[:3, 3] * 100.0),
                        arm=a, speed_share=share, guard=kw["guard"],
                        contact_lag_m=kw["contact_lag_m"], slip_below_mm=kw.get("slip_below_mm"),
                    )
                    mo = self.motion._finish("move_to", res, start, R0, tgt, R1, a, {"path": "joint"}, suffix=" along a curved path")
                    chosen_extra.append("path=joint")
            else:
                mo = self.motion._run_pose("move_to", tgt, R1, a, straight_only=False)

            if chosen_extra:
                mo.chosen = chosen_extra + list(mo.chosen)
            if mo.code == "BLOCKED":
                mo.reason = mo.reason + self._blocked_diag(tgt, a)
            return self._act("move_to", mo, a, steps0)

    def move_by(
        self,
        delta_xyz_cm: Sequence[float] | None = None,
        delta_rpy_deg: Sequence[float] | None = None,
        frame: str = "table",
        compliant: bool = False,
        arm: str | None = None,
    ) -> ToolReceipt:
        steps0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            a = self.motion.arm(arm) if arm != "both" else "both"
            if compliant and a != "both":
                p0, R0, _ = self.motion.hand(a)
                out = self.dragger.drag(delta_xyz_cm, delta_rpy_deg, frame=frame, arm=a)
                p1, R1, _ = self.motion.hand(a)
                moved_cm = float(np.linalg.norm(p1 - p0))
                turned_deg = float(rot_angle_deg(R0, R1))
                code = out.code
                reason = out.reason
                # Compliant motion stopping after substantial travel reports factual travel + resistance
                if code == "BLOCKED" and (moved_cm >= 3.0 or turned_deg >= 10.0):
                    code = "DONE"
                    reason = f"{reason} (compliant travel stopped at resistance after {moved_cm:.1f} cm / {turned_deg:.0f} deg; end-stop or contact)"
                elif code == "BLOCKED":
                    reason = reason + self._blocked_diag(None, a)
                mo = MoveOut(code, reason, info=dict(out.info or {}))
                return self._act("move_by", mo, a, steps0)

            # Standard rigid move_by (including bimanual 'both' via super())
            if a == "both":
                return super().move_by(delta_xyz_cm=delta_xyz_cm, delta_rpy_deg=delta_rpy_deg, frame=frame, arm=arm)
            p0, R0, _ = self.motion.hand(a)
            d = np.asarray(delta_xyz_cm if delta_xyz_cm is not None else (0, 0, 0), dtype=np.float64)
            goal = (p0 + R0 @ d) if (frame or "table") == "hand" else (p0 + d)
            mo = self.motion.move_by(delta_xyz_cm, delta_rpy_deg, frame=frame, arm=a)
            if mo.code == "BLOCKED":
                mo.reason = mo.reason + self._blocked_diag(goal, a)
            return self._act("move_by", mo, a, steps0)

    def home(self, arm: str | None = None) -> ToolReceipt:
        steps0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            if arm == "both":
                return super().home(arm=arm)
            a = self.motion.arm(arm)
            mo = self.motion.home(a)
            if mo.code == "BLOCKED":
                mo.reason = mo.reason + self._blocked_diag(None, a)
            return self._act("home", mo, a, steps0)

    def _act(self, tool: str, mo: MoveOut, arm: str | None, steps_before: int) -> ToolReceipt:
        self._sync_held()
        hl = self.hand_lines(arm)
        done = mo.code == "STEP_BUDGET"
        return ToolReceipt(
            tool=tool, code=mo.code, reason=mo.reason, chosen=list(mo.chosen), hand_lines=hl,
            steps_used=max(0, self.steps_used - steps_before), steps_left=self.steps_left,
            done=done, info=dict(mo.info or {}),
        )


class EEFBackend(EEFBaseBackend):
    """Release backend, v1.0 frozen (no_overlay=True, 9 minimal EEF tools)."""
    no_overlay: bool = True
