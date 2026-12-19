"""Close-up re-measure and held-object checks for grasp / place (contract note 10, measured_keys extends /
between_fingers).  Called through `MeasureAPI.closeup` / `MeasureAPI.held_check`.

Mode R: the wrist camera has RGB only.  The close-up uses
  - the wrist mask of the target (SAM3 box prompt at the projection of the target's fresh agentview points), and
  - the 2D shift that best aligns the projected agentview silhouette with that mask: a lateral correction in the
    wrist image plane (wrist pose from forward kinematics, ~mm-level at 10-30 cm), while the position along the wrist
    ray stays the agentview depth estimate.
Per-axis sigma = along-ray sigma (agentview) and lateral sigma (wrist pixel + wrist extrinsic + silhouette mismatch).
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from simple_rua.envs.base import encode_rgb_png
from simple_rua.perception.depth_clean import clean_frame, pixel_ray, project
from simple_rua.harness.geom import measure_ops as mo
from simple_rua.harness.geom.measure_api import OBSERVED, UNOBSERVED, Closeup, HeldCheck, Num, Vec, Views, _xyz

SIL_SIGMA_M = 0.003  # silhouette mismatch (agentview mask bleed vs wrist mask), lateral
SHIFT_MAX_PX = 96


def _base_from_table_cm(api: Any, p_cm: Sequence[float]) -> np.ndarray:
    T = api._T()
    q = np.asarray(p_cm, dtype=np.float64) / 100.0
    return np.linalg.inv(T[:3, :3]) @ (q - T[:3, 3])


def _raster(uv: np.ndarray, h: int, w: int, r: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    ui = np.round(uv[:, 0]).astype(int)
    vi = np.round(uv[:, 1]).astype(int)
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    m[vi[ok], ui[ok]] = 1
    if r > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return m.astype(bool)


def _best_shift(sil: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> tuple[int, int, float]:
    """Integer (dx, dy) maximising IoU(shift(sil), mask) inside `valid` (coarse /4 then +-4 px fine)."""
    def iou_at(a: np.ndarray, b: np.ndarray, v: np.ndarray, dx: int, dy: int) -> float:
        h, w = a.shape
        sh = np.zeros_like(a)
        ys0, ys1 = max(0, dy), min(h, h + dy)
        xs0, xs1 = max(0, dx), min(w, w + dx)
        sh[ys0:ys1, xs0:xs1] = a[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
        sh &= v
        bb = b & v
        inter = float((sh & bb).sum())
        return inter / max(1.0, float((sh | bb).sum()))

    k = 4
    a4 = cv2.resize(sil.astype(np.uint8), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_NEAREST).astype(bool)
    b4 = cv2.resize(mask.astype(np.uint8), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_NEAREST).astype(bool)
    v4 = cv2.resize(valid.astype(np.uint8), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_NEAREST).astype(bool)
    R = SHIFT_MAX_PX // k
    best = (0, 0, -1.0)
    for dy in range(-R, R + 1, 2):
        for dx in range(-R, R + 1, 2):
            s = iou_at(a4, b4, v4, dx, dy)
            if s > best[2]:
                best = (dx, dy, s)
    cx, cy = best[0], best[1]
    for dy in range(cy - 2, cy + 3):
        for dx in range(cx - 2, cx + 3):
            s = iou_at(a4, b4, v4, dx, dy)
            if s > best[2]:
                best = (dx, dy, s)
    fx, fy = best[0] * k, best[1] * k
    bestf = (fx, fy, iou_at(sil, mask, valid, fx, fy))
    for dy in range(fy - 4, fy + 5, 2):
        for dx in range(fx - 4, fx + 5, 2):
            s = iou_at(sil, mask, valid, dx, dy)
            if s > bestf[2]:
                bestf = (dx, dy, s)
    return bestf


def _crop_img(fw: Any, mask: np.ndarray | None, uv_prior: np.ndarray | None, tag: str) -> Any:
    rgb = np.ascontiguousarray(fw.rgb_native, dtype=np.uint8).copy()
    if mask is not None and mask.any():
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, (255, 255, 0), 3)
    if uv_prior is not None and len(uv_prior):
        c = np.median(uv_prior, axis=0)
        cv2.drawMarker(rgb, (int(c[0]), int(c[1])), (255, 40, 40), cv2.MARKER_CROSS, 28, 3)
    small = cv2.resize(rgb, (384, int(384 * rgb.shape[0] / rgb.shape[1])), interpolation=cv2.INTER_AREA)
    return encode_rgb_png(small, tag=tag)


def closeup(api: Any, *, id: int | None, part: str | None, xyz_cm: Sequence[float] | None, wrist_cam: str,
            prior: Vec | None, snap: Any | None, held_id: int | None) -> Closeup:
    t0 = time.perf_counter()
    core = api.core
    prim = api.primary
    if id is not None:
        target = f"#{int(id)}" + (f".{part}" if part else "")
    elif xyz_cm is not None:
        target = f"point {_xyz(xyz_cm)}"
    else:
        return Closeup("?", UNOBSERVED, "no target given")
    if wrist_cam not in api.adapter.profile.cameras:
        return Closeup(target, UNOBSERVED, f"unknown camera {wrist_cam}")
    if snap is None or wrist_cam not in snap.frames or prim not in snap.frames or snap.step != int(api.adapter.steps_used):
        snap = core.snapshot(cams=[prim, wrist_cam])
    fw = snap.frames[wrist_cam]
    cw = snap.caps[wrist_cam]
    h, w = np.asarray(fw.rgb_native).shape[:2]

    # ---- prior geometry (base metres) from fresh agentview frames
    P = None
    box_corners = None
    c_prior = None
    sig_prior = None
    part_kind = None
    if id is not None and part:
        pf = api.find_part(int(id), part, snap=snap)
        if pf.status != "found":
            return Closeup(target, UNOBSERVED, f"not re-found in fresh frames: {pf.reason}")
        part_kind = pf.kind
        c_prior = _base_from_table_cm(api, pf.centre.value)
        sig_prior = np.asarray(pf.centre.sigma) / 100.0
        if pf.kind == "handle":
            hd = pf.detail
            L = (hd.length.value or 10.0) / 100.0
            if hd.bar == "upright":
                ax = np.array([0.0, 0.0, 1.0])
            else:
                a = math.radians(hd.heading_deg.value or 0.0) if hd.heading_deg.known else 0.0
                ax = np.array([math.cos(a), math.sin(a), 0.0])
            t = np.linspace(-L / 2, L / 2, 40)
            P = c_prior + np.outer(t, ax)
    elif id is not None:
        found, _, _ = api._refresh(int(id), snap)
        if not found:
            return Closeup(target, UNOBSERVED, f"not seen in fresh {prim} frames")
        ps, _ = core.object_points(int(id), snap, cams=[c for c in snap.frames if snap.caps[c].has_depth and c != wrist_cam])
        if ps is None or len(ps) < 15:
            return Closeup(target, UNOBSERVED, f"too few valid depth points of {target} in {prim}")
        box = mo.estimate_box(ps)
        if box is None:
            return Closeup(target, UNOBSERVED, f"too few valid depth points of {target} in {prim}")
        P = ps.pts
        c_prior = np.asarray(box.centre)
        sig_prior = np.asarray(box.centre_sig)
        # silhouette for the wrist alignment: the whole estimated box, not only the part the agentview saw
        # (a bowl's near inner wall is hidden from the agentview; its visible points project to a crescent)
        maj = np.array([box.major_xy[0], box.major_xy[1], 0.0])
        mnr = np.array([-maj[1], maj[0], 0.0])
        L, W, H = (float(x) for x in box.extent)
        box_corners = np.array([c_prior + a * L / 2 * maj + b * W / 2 * mnr + cz * H / 2 * np.array([0.0, 0.0, 1.0])
                                for a in (-1, 1) for b in (-1, 1) for cz in (-1, 1)])
    else:
        c_prior = _base_from_table_cm(api, xyz_cm)
        sig_prior = np.zeros(3)
        P = c_prior[None]

    # ---- visibility in the wrist view
    Q = P if P is not None else c_prior[None]
    uv, dep = project(fw, Q)
    front = dep > 0.02
    inb = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if inb.sum() < max(1, 0.2 * len(Q)):
        return Closeup(target, UNOBSERVED, f"outside the {wrist_cam} view", views=Views((prim,)),
                       images=[_crop_img(fw, None, None, f"closeup_{wrist_cam}")])
    rob = clean_frame(fw).robot
    ui, vi = np.round(uv[inb, 0]).astype(int), np.round(uv[inb, 1]).astype(int)
    on_robot = float(rob[vi, ui].mean()) if len(ui) else 1.0
    if on_robot > 0.6:
        return Closeup(target, UNOBSERVED, f"hidden by the hand in the {wrist_cam} view ({on_robot * 100:.0f}% covered)",
                       views=Views((prim,)), images=[_crop_img(fw, None, uv[inb], f"closeup_{wrist_cam}")])
    if held_id is not None and id is not None and int(held_id) != int(id):
        hobj = api.perception.get_object(int(held_id))
        hp = np.asarray(hobj.points_m, dtype=np.float64) if hobj is not None and hobj.points_m is not None else None
        if hp is not None and len(hp):
            huv, hdep = project(fw, hp)
            hsil = _raster(huv[hdep > 0.02], h, w, 6)
            dmed = float(np.median(dep[inb]))
            hid = hsil[vi, ui] & (float(np.median(hdep[hdep > 0.02])) < dmed if (hdep > 0.02).any() else False)
            if hid.mean() > 0.6:
                return Closeup(target, UNOBSERVED, f"hidden by the held object #{held_id} in the {wrist_cam} view",
                               views=Views((prim,)), images=[_crop_img(fw, None, uv[inb], f"closeup_{wrist_cam}")])
    if part_kind in ("surface", "opening") or xyz_cm is not None:
        # nothing to segment: the wrist confirms visibility; the numbers are the fresh agentview measurement
        c_t = api._pt(c_prior)
        s_t = tuple(float(x * 100) for x in sig_prior)
        return Closeup(target, OBSERVED, None, Vec(c_t, s_t), (0.0, 0.0, 0.0), f"{prim} (in {wrist_cam} view; no wrist depth)",
                       views=Views((wrist_cam, prim), (prim,)), images=[_crop_img(fw, None, uv[inb], f"closeup_{wrist_cam}")],
                       latency_ms=1000 * (time.perf_counter() - t0))

    # ---- wrist mask of the target
    # close range spreads the projected agentview points apart: raster each with the local point spacing so the
    # silhouette is solid (a sparse one never overlaps the wrist mask well -> spurious "no mask matches")
    r_px = max(3, int(0.012 * max(h, w)))
    if inb.sum() >= 8:
        from scipy.spatial import cKDTree

        uvi = uv[inb]
        dnn, _ = cKDTree(uvi).query(uvi, k=2)
        r_px = int(np.clip(1.5 * float(np.median(dnn[:, 1])), r_px, 0.08 * max(h, w)))
    sil = _raster(uv[inb], h, w, r_px)
    sil_hull = None
    if box_corners is not None:
        uvc, depc = project(fw, box_corners)
        if (depc > 0.02).all():
            hull = cv2.convexHull(np.round(uvc).astype(np.int32))
            hs = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(hs, hull, 1)
            if hs.any():
                sil_hull = hs.astype(bool)
    ys, xs = np.nonzero(sil)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = 0.25 * max(x1 - x0, y1 - y0) + 12
    box = [max(0, x0 - pad), max(0, y0 - pad), min(w - 1, x1 + pad), min(h - 1, y1 + pad)]
    segs = api.perception.segment_raw(fw, box_px=box, multimask=True, max_masks=3, min_score=0.05)
    valid = ~rob
    best = None
    for sg in segs:
        m = np.asarray(sg["mask"], dtype=bool) & valid
        if m.sum() < 30:
            continue
        dx, dy, iou = _best_shift(sil, m, valid)
        if best is None or iou > best[3]:
            best = (m, dx, dy, iou)
    if best is None or best[3] < 0.25:
        return Closeup(target, UNOBSERVED, f"no mask in the {wrist_cam} view matches {target} near its expected position"
                       + (f" (best overlap {best[3]:.2f})" if best is not None else ""),
                       views=Views((prim,)), images=[_crop_img(fw, None, uv[inb], f"closeup_{wrist_cam}")])
    m, dx, dy, iou = best
    Tw = np.asarray(fw.cam_to_world_4x4, dtype=np.float64)
    if cw.has_depth and cw.depth_source == "sensor":
        wps = core._mask_points(fw, m)
        if wps is not None and len(wps) >= 15:
            wb = mo.estimate_box(wps)
            if wb is not None:
                c_new = np.asarray(wb.centre)
                s_new = np.asarray(wb.centre_sig)
                c_t = api._pt(c_new)
                return Closeup(target, OBSERVED, None, Vec(c_t, tuple(float(x * 100) for x in s_new)),
                               tuple(float(a - b) for a, b in zip(c_t, api._pt(c_prior))), "wrist_depth",
                               views=Views((wrist_cam,), (wrist_cam,)),
                               images=[_crop_img(fw, m, uv[inb], f"closeup_{wrist_cam}")], latency_ms=1000 * (time.perf_counter() - t0))
    # RGB only: lateral correction in the wrist image plane.  The shift aligns the whole estimated box (not only the
    # part the agentview saw: a bowl's visible points project to a crescent and would pull the shift sideways)
    size_m = 0.05
    if sil_hull is not None:
        dx, dy, iou = _best_shift(sil_hull, m, valid)
        size_m = float(np.max(np.ptp(box_corners[:, :2], axis=0)))
    if iou < 0.5:
        return Closeup(target, UNOBSERVED, f"the {wrist_cam} mask does not match the outline of {target} "
                       f"(best overlap {iou:.2f}) and the {wrist_cam} has no depth to settle it",
                       views=Views((prim,)), images=[_crop_img(fw, m, uv[inb], f"closeup_{wrist_cam}")])
    rng = float(np.median(dep[inb]))
    xa, ya, za = Tw[:3, 0], Tw[:3, 1], Tw[:3, 2]
    d3 = rng * (dx / float(fw.fx) * xa - dy / float(fw.fy) * ya)
    c_new = c_prior + d3
    look = -za
    s_px = rng * 2.5 / float(fw.fx)
    s_ext = rng * math.radians(cw.extrinsic_sigma_deg) + cw.extrinsic_sigma_mm / 1000.0
    # outline mismatch: the unmatched share of the outline can move the alignment by up to that share of the size
    s_lat = mo.quad(s_px, s_ext, SIL_SIGMA_M * (1.0 + 2.0 * (1.0 - iou)), 0.5 * (1.0 - iou) * size_m)
    s_along = float(np.sqrt(np.sum((sig_prior * look) ** 2)))
    s_axes = np.sqrt((s_along * look) ** 2 + (s_lat**2) * (1.0 - look**2))
    c_t = api._pt(c_new)
    out = Closeup(target, OBSERVED, None, Vec(c_t, tuple(float(x * 100) for x in s_axes)),
                  tuple(float(a - b) for a, b in zip(c_t, api._pt(c_prior))), "wrist_rgb+agentview",
                  views=Views((wrist_cam, prim), tuple(c for c in (prim,) if snap.caps[c].has_depth)),
                  images=[_crop_img(fw, m, uv[inb], f"closeup_{wrist_cam}")])
    out.latency_ms = 1000 * (time.perf_counter() - t0)
    return out


def held_check(api: Any, id: int | None, *, arm: str, fingertip_xyz_cm: Sequence[float], finger_dir: Sequence[float],
               closing_dir: Sequence[float], wrist_cam: str | None, snap: Any | None = None) -> HeldCheck:
    core = api.core
    prim = api.primary
    cams = [prim] + ([wrist_cam] if wrist_cam else [])
    if snap is None or snap.step != int(api.adapter.steps_used) or any(c not in snap.frames for c in cams):
        snap = core.snapshot(cams=cams)
    tip = _base_from_table_cm(api, fingertip_xyz_cm)
    fdir = np.asarray(finger_dir, dtype=np.float64)
    fdir = fdir / max(np.linalg.norm(fdir), 1e-9)
    fdir = np.linalg.inv(api._T()[:3, :3]) @ fdir
    out = HeldCheck()
    # extends: depth cameras
    if id is not None:
        snap.masks.pop((int(id), prim), None)
        found, _, _ = api._refresh(int(id), snap)
        ps, used = core.object_points(int(id), snap) if found else (None, [])
        if ps is not None and len(ps) >= 15:
            near = np.linalg.norm(ps.pts - tip, axis=1) < 0.30
            if near.sum() >= 15:
                proj = (ps.pts[near] - tip) @ fdir
                e = float(np.percentile(proj, 98))
                s = mo.quad(mo.noise_sigma_spread(ps.subset(near)), mo.extrinsic_sigma_axis(ps), 0.005)
                out.extends = Num(100 * e, 100 * s)
                out.extends_views = api._views(snap, used)
        if not out.extends.known:
            out.reason = f"#{id} not seen with depth near the fingers"
    # between_fingers: first surface along the wrist ray through the fingertip midpoint
    if wrist_cam and wrist_cam in snap.frames:
        fw = snap.frames[wrist_cam]
        uv, dep = project(fw, tip[None])
        h, w = np.asarray(fw.rgb_native).shape[:2]
        if dep[0] <= 0.01 or not (0 <= uv[0, 0] < w and 0 <= uv[0, 1] < h):
            out.between_fingers = UNOBSERVED
            out.reason = (out.reason + "; " if out.reason else "") + "fingertips outside the wrist view"
            return out
        o, dvec = pixel_ray(fw, float(uv[0, 0]), float(uv[0, 1]))
        t_tip = float(np.linalg.norm(tip - o))
        t_hit = None
        used = []
        cw = snap.caps[wrist_cam]
        if cw.has_depth and cw.depth_source == "sensor":
            cd = clean_frame(fw)
            xi, yi = int(uv[0, 0]), int(uv[0, 1])
            win = cd.depth[max(0, yi - 4):yi + 5, max(0, xi - 4):xi + 5]
            win = win[win > 0]
            if len(win):
                look = -np.asarray(fw.cam_to_world_4x4)[:3, 2]
                t_hit = float(np.median(win)) / max(float(dvec @ look), 0.2)
                used = [wrist_cam]
        if t_hit is None:
            cl = core._cloud(snap, prim)
            if cl is not None and len(cl):
                rel = cl.pts - o
                t = rel @ dvec
                perp = np.linalg.norm(rel - np.outer(t, dvec), axis=1)
                near = (t > 0.02) & (perp < np.maximum(0.006, 2.0 * cl.sig))
                if near.sum() >= 3:
                    t_hit = float(np.min(t[near]))
                    used = [wrist_cam, prim]
        if t_hit is None:
            out.between_fingers = UNOBSERVED
            out.reason = (out.reason + "; " if out.reason else "") + "no surface measured along the fingertip ray"
        else:
            gap = t_hit - t_tip
            out.between_fingers = "yes" if abs(gap) <= 0.03 else ("no" if gap > 0.03 else UNOBSERVED)
            out.fingers_views = api._views(snap, used)
    return out
