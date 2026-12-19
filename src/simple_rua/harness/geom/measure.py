"""Measurement core: honest numbers with sigma, view counts and "unknown".

Stable Python API (all lengths cm, angles deg, robot base frame; every value is `Num`/`Vec` with a 1-sigma):

    core = MeasureCore(adapter, perception, config=None)
    snap = core.snapshot(cams=None, burst=None)                -> Snapshot      fresh frames, multi-frame median (M2/M7)
    rows = core.object_table(snap=None, target=None)           -> list[ObjectRow]
    loc  = core.locate(cam, u, v, snap=None)                   -> LocateResult  u, v in 0..1000 image coordinates
    loc2 = core.locate_pair(cam1, u1, v1, cam2, u2, v2)        -> LocateResult  two-ray triangulation
    shp  = core.shape(obj_id, snap=None)                       -> ShapeResult
    top  = core.top(obj_id, snap=None)                         -> TopResult
    opn  = core.opening(obj_id, snap=None)                     -> OpeningResult
    hnd  = core.handles(obj_id, snap=None)                     -> HandlesResult (sorted by height, lowest first)
    jnt  = core.joint(obj_id, before, after, part_cm=None)     -> JointResult   slide/hinge from two snapshots
    rel  = core.relation(a_id, b_id, snap=None)                -> RelationResult (numbers, no booleans)
    row  = core.remeasure(obj_id, since_step=None)             -> ObjectRow     post-action, fresh frames only (M7)
    tbl  = core.table_plane(snap=None)                         -> dict(z: Num, tilt_deg: Num)

Rules the implementation keeps:
  - No simulator truth: only `adapter.observe_cameras` / `capture_burst` frames, `adapter.get_proprio`, profile, and
    SAM3 via `perception.segment_raw`.  Every frame carries `FrameCaps` (sensor_model.py).
  - A `snap=None` call measures on the latest snapshot only if it was taken at the current control step; otherwise
    it takes a fresh one.  `remeasure` always takes a fresh one and refuses frames older than `since_step` (M7).
  - Estimated-depth pixels never enter cm-level numbers (M5); cameras without depth contribute only rays (locate).
  - Coverage below threshold -> status "unknown" + reason; weaker fallbacks are named in `method` (M6).
  - Handles are reported as a list sorted by height, never as "top/middle/bottom" (M8).
  - Placed-object pose: `shape().axis_tilt_deg`, `top().tilt_deg`, `relation().a_tilt_deg` (M9).
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm as _norm

from simple_rua.envs.base import encode_rgb_png
from simple_rua.envs.sensor_model import FrameCaps, capture_burst, frame_caps
from simple_rua.perception.depth_clean import backproject, clean_frame, fuse_median, pixel_ray, project
from simple_rua.harness.geom import measure_ops as mo
from simple_rua.harness.geom.measure_types import (
    UNKNOWN,
    Evidence,
    Handle,
    HandlesResult,
    JointResult,
    LocateResult,
    Num,
    ObjectRow,
    OpeningResult,
    RelationResult,
    ShapeResult,
    TopResult,
    Vec,
)


@dataclass
class MeasureConfig:
    burst_n: int = 5  # renders fused per fixed camera when the scene is static (M2)
    stride: int = 2  # pixel stride when turning masks into points
    min_object_points: int = 40
    min_handle_points: int = 12
    handle_queries: tuple[str, ...] = ("handle",)
    tall_handle_queries: tuple[str, ...] = ("drawer handle",)
    tall_object_m: float = 0.15
    mask_erode_px: int = 2  # M1: erode the SAM3 mask itself before intersecting with valid depth
    joint_patch_m: float = 0.08
    contact_tol_m: float = 0.008
    locate_window_px: int = 4
    max_unknown_ray_m: float = 0.10
    max_unseen_before_table_m: float = 0.10  # table-plane fallback: sigma along the ray grows by half the unseen length


@dataclass
class Snapshot:
    sid: int
    step: int
    frames: dict[str, Any]
    n_frames: dict[str, int]
    caps: dict[str, FrameCaps]
    t_wall: float
    ms: float
    masks: dict[tuple[int, str], np.ndarray] = field(default_factory=dict)  # (obj_id, cam) -> mask
    _table: dict[str, Any] | None = None
    _cloud: dict[str, mo.PointSet] = field(default_factory=dict)


def _evidence(snap: Snapshot, cams: Sequence[str], n_points: int, *, coverage: float | None = None,
              notes: Sequence[str] = ()) -> Evidence:
    cams = tuple(cams)
    return Evidence(
        n_views=len(cams), cams=cams, n_points=int(n_points),
        n_frames={c: int(snap.n_frames.get(c, 1)) for c in cams},
        depth_sources={c: snap.caps[c].depth_source for c in snap.caps},
        snapshot_id=snap.sid, step=snap.step, coverage=coverage, notes=list(notes),
    )


class MeasureCore:
    def __init__(self, adapter: Any, perception: Any, config: MeasureConfig | None = None) -> None:
        self.adapter = adapter
        self.perception = perception
        self.cfg = config or MeasureConfig()
        self._sid = 0
        self.latest: Snapshot | None = None
        self.primary = adapter.profile.primary_camera

    # ------------------------------------------------------------------------------------------- snapshots
    def snapshot(self, cams: Sequence[str] | None = None, *, burst: int | None = None) -> Snapshot:
        t0 = time.perf_counter()
        cams = list(cams) if cams is not None else list(self.adapter.profile.cameras)
        wrist = {c for _, c in self.adapter.profile.wrist_cameras}
        frames: dict[str, Any] = {}
        nf: dict[str, int] = {}
        n_b = self.cfg.burst_n if burst is None else max(1, int(burst))
        for cam in cams:
            if cam not in wrist and n_b > 1:
                # fixed camera, static scene between control steps -> n fresh renders, per-pixel median (M2)
                fr_list = capture_burst(self.adapter, cam, n_b)
                frames[cam] = fuse_median(fr_list)
                nf[cam] = len(fr_list)
            else:
                frames[cam] = self.adapter.observe_cameras([cam])[cam]
                nf[cam] = 1
        self._sid += 1
        snap = Snapshot(sid=self._sid, step=int(self.adapter.steps_used), frames=frames, n_frames=nf,
                        caps={c: frame_caps(f) for c, f in frames.items()}, t_wall=time.time(),
                        ms=1000.0 * (time.perf_counter() - t0))
        self.latest = snap
        return snap

    def _snap(self, snap: Snapshot | None) -> Snapshot:
        if snap is not None:
            return snap
        if self.latest is not None and self.latest.step == int(self.adapter.steps_used):
            return self.latest
        return self.snapshot()

    # ------------------------------------------------------------------------------------------- points
    def _mask_points(self, frame: Any, mask: np.ndarray, *, erode: bool = True) -> mo.PointSet | None:
        cd = clean_frame(frame)
        if not cd.caps.has_depth:
            return None
        m0 = np.asarray(mask, dtype=bool)
        m = m0
        if erode and self.cfg.mask_erode_px > 0:
            k = 2 * self.cfg.mask_erode_px + 1
            me = cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
            if me.sum() >= max(30, 0.35 * m.sum()):
                m = me
        st = self.cfg.stride
        vo = m & cd.valid
        sel = vo[::st, ::st]
        ys, xs = np.nonzero(sel)
        if not len(xs):
            return None
        ys, xs = ys * st, xs * st
        d = cd.depth[ys, xs].astype(np.float64)
        P = backproject(frame, xs, ys, d)
        T = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
        # silhouette band without points: mask erosion + depth dropped / filtered at the object's own edges.  The
        # extents of the point set miss it on every side; estimate_box adds it back (and keeps it as uncertainty).
        band_m = 0.0
        rim = m0 & ~cv2.erode(m0.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if rim.sum() >= 8 and vo.sum() >= 8:
            dist = cv2.distanceTransform((~vo).astype(np.uint8), cv2.DIST_L2, 3)
            band_px = float(np.median(dist[rim]))
            band_m = min(band_px, 8.0) * float(np.median(d)) / float(frame.fx)
        return mo.PointSet(
            pts=P, sig=cd.sigma[ys, xs].astype(np.float64), cam_pos=np.repeat(T[:3, 3][None], len(P), axis=0),
            stride=st, cams=(frame.cam,), ext_deg=cd.caps.extrinsic_sigma_deg, ext_mm=cd.caps.extrinsic_sigma_mm,
            estimated=np.full(len(P), cd.is_estimated), n_fused=cd.caps.n_fused, lowfreq_px=float(cd.caps.depth_lowfreq_px),
            edge_band_m=band_m,
        )

    @staticmethod
    def _merge(sets: Sequence[mo.PointSet]) -> mo.PointSet | None:
        sets = [s for s in sets if s is not None and len(s)]
        if not sets:
            return None
        if len(sets) == 1:
            return sets[0]
        est = np.concatenate([s.estimated if s.estimated is not None else np.zeros(len(s), bool) for s in sets])
        return mo.PointSet(
            pts=np.concatenate([s.pts for s in sets]), sig=np.concatenate([s.sig for s in sets]),
            cam_pos=np.concatenate([s.cam_pos for s in sets]), stride=sets[0].stride,
            cams=tuple(itertools.chain.from_iterable(s.cams for s in sets)), ext_deg=max(s.ext_deg for s in sets),
            ext_mm=max(s.ext_mm for s in sets), estimated=est, n_fused=min(s.n_fused for s in sets),
            lowfreq_px=sets[0].lowfreq_px, edge_band_m=min(s.edge_band_m for s in sets),
        )

    def _clean_object(self, ps: mo.PointSet, table_z: float) -> mo.PointSet | None:
        """Depth-cluster + table-bleed + 3D outlier rejection of one object's points (same rules as perception)."""
        if ps is None or len(ps) < 10:
            return ps
        d = np.linalg.norm(ps.pts - ps.cam_pos, axis=1)
        med = float(np.median(d))
        mad = 1.4826 * float(np.median(np.abs(d - med)))
        keep = np.abs(d - med) <= max(0.06, 4.5 * mad)
        ps = ps.subset(keep)
        if len(ps) < 10:
            return ps
        sg = float(np.median(ps.sig)) if len(ps.sig) else 0.0
        above = ps.pts[:, 2] > table_z + max(0.012, 3.0 * sg)
        if above.mean() >= 0.72 and above.sum() >= 20:
            ps = ps.subset(ps.pts[:, 2] > table_z + max(0.005, 2.0 * sg))
        if len(ps) < 10:
            return ps
        medp = np.median(ps.pts, axis=0)
        dist = np.linalg.norm(ps.pts - medp, axis=1)
        return ps.subset(dist <= max(0.05, float(np.percentile(dist, 96.0)) * 1.30))

    def _object_mask(self, oid: int, snap: Snapshot, cam: str) -> np.ndarray | None:
        key = (int(oid), cam)
        if key in snap.masks:
            return snap.masks[key]
        obj = self.perception.get_object(oid)
        if obj is None:
            return None
        fr = snap.frames.get(cam)
        if fr is None:
            return None
        mask = None
        if cam == self.primary and obj.mask_native is not None and getattr(obj, "_srua_sid", None) == snap.sid:
            mask = np.asarray(obj.mask_native, dtype=bool)
        else:
            # box prompt at the object's last measured position projected into this camera (association, not truth)
            pts = np.asarray(obj.points_m, dtype=np.float64) if obj.points_m is not None else None
            if pts is None or not len(pts):
                return None
            uv, dep = project(fr, pts)
            ok = dep > 0.02
            if ok.sum() < 5:
                return None
            uv = uv[ok]
            h, w = np.asarray(fr.rgb_native).shape[:2]
            x0, y0 = np.percentile(uv, 1, axis=0)
            x1, y1 = np.percentile(uv, 99, axis=0)
            if x1 < 0 or y1 < 0 or x0 > w - 1 or y0 > h - 1:
                return None
            pad = 0.08 * max(x1 - x0, y1 - y0) + 4
            box = [max(0, x0 - pad), max(0, y0 - pad), min(w - 1, x1 + pad), min(h - 1, y1 + pad)]
            segs = self.perception.segment_raw(fr, box_px=box, multimask=True, max_masks=3, min_score=0.05)
            if segs:
                bx_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))

                def _score(s: dict[str, Any]) -> float:
                    m = s["mask"]
                    inside = m[int(box[1]):int(box[3]) + 1, int(box[0]):int(box[2]) + 1].sum() / max(1, m.sum())
                    return float(s["score"]) + inside - abs(1.0 - m.sum() / (0.6 * bx_area)) * 0.2

                mask = np.asarray(max(segs, key=_score)["mask"], dtype=bool)
                # association check: the mask must overlap the projected silhouette of the last measured points
                sil = np.zeros((h, w), dtype=np.uint8)
                ui = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
                vi = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
                inb = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                sil[vi[inb], ui[inb]] = 1
                r = max(3, int(0.02 * max(h, w)))
                sil = cv2.dilate(sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
                inter = float((sil & mask).sum())
                iou = inter / max(1.0, float((sil | mask).sum()))
                if iou < 0.2 and inter / max(1.0, float(mask.sum())) < 0.5:
                    mask = None
        if mask is not None:
            snap.masks[key] = mask
        return mask

    def object_points(self, oid: int, snap: Snapshot | None = None, *, cams: Sequence[str] | None = None,
                      hard: bool = True, exclude_ids: Sequence[int] = ()) -> tuple[mo.PointSet | None, list[str]]:
        snap = self._snap(snap)
        cams = list(cams) if cams is not None else [c for c in snap.frames if snap.caps[c].has_depth]
        tz = self.table_plane(snap)["z_m"]
        sets, used = [], []
        for cam in cams:
            if not snap.caps[cam].has_depth:
                continue
            m = self._object_mask(oid, snap, cam)
            if m is None:
                continue
            for ex in exclude_ids:
                mx = snap.masks.get((int(ex), cam))
                if mx is not None and mx.shape == m.shape:
                    m = m & ~cv2.dilate(mx.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            ps = self._mask_points(snap.frames[cam], m)
            if ps is not None and hard:
                ps = ps.hard()
            ps = self._clean_object(ps, tz) if ps is not None else None
            if ps is not None and len(ps) >= self.cfg.min_object_points // self.cfg.stride:
                sets.append(ps)
                used.append(cam)
        return self._merge(sets), used

    # ------------------------------------------------------------------------------------------- table plane
    def table_plane(self, snap: Snapshot | None = None) -> dict[str, Any]:
        snap = self._snap(snap)
        if snap._table is not None:
            return snap._table
        fr = snap.frames.get(self.primary)
        out = {"z_m": 0.0, "z": Num(None, None), "tilt_deg": Num(None, None, "deg"), "n": 0}
        if fr is not None and snap.caps[self.primary].has_depth:
            cd = clean_frame(fr)
            st = 8
            ys, xs = np.nonzero(cd.valid[::st, ::st])
            if len(xs) > 100:
                ys, xs = ys * st, xs * st
                P = backproject(fr, xs, ys, cd.depth[ys, xs])
                band = P[(P[:, 2] > -0.06) & (P[:, 2] < 0.10)]
                if len(band) > 60:
                    hist, edges = np.histogram(band[:, 2], bins=np.arange(-0.06, 0.104, 0.004))
                    k = int(np.argmax(hist))
                    z0 = 0.5 * (edges[k] + edges[k + 1])
                    sel = band[np.abs(band[:, 2] - z0) < 0.012]
                    pl = mo.ransac_plane(sel, 0.006, iters=150, normal_pred=lambda n: abs(n[2]) > 0.9, min_inl=40)
                    if pl is not None:
                        n = pl.n if pl.n[2] > 0 else -pl.n
                        inl = sel[pl.inliers]
                        zc = float(np.median(inl[:, 2]))
                        tmp = mo.PointSet(inl, np.full(len(inl), float(np.mean(cd.sigma[cd.valid]))), np.repeat(
                            np.asarray(fr.cam_to_world_4x4)[:3, 3][None], len(inl), 0), st, (self.primary,),
                            cd.caps.extrinsic_sigma_deg, cd.caps.extrinsic_sigma_mm)
                        sz = mo.quad(mo.noise_sigma_of_mean(tmp), mo.extrinsic_sigma_axis(tmp), 0.002)
                        out = {"z_m": zc, "z": mo.num_cm(zc, sz),
                               "tilt_deg": Num(math.degrees(math.acos(min(1.0, float(n[2])))), 0.5 + math.degrees(
                                   mo.plane_normal_sigma_rad(inl, pl.rms, len(inl) / 50.0)), "deg"), "n": int(len(inl))}
        snap._table = out
        return out

    # ------------------------------------------------------------------------------------------- object table
    def object_table(self, snap: Snapshot | None = None, *, target: str | None = None) -> list[ObjectRow]:
        t0 = time.perf_counter()
        snap = self._snap(snap)
        fr = snap.frames[self.primary]
        dets = self.perception._detect_scene_objects(fr, target=target)
        matched = self.perception._match_and_update_episode_ids(dets, targeted_query=bool(target))
        rows = []
        for o in matched:
            o._srua_sid = snap.sid  # type: ignore[attr-defined]
            if o.mask_native is not None:
                snap.masks[(int(o.obj_id), self.primary)] = np.asarray(o.mask_native, dtype=bool)
        dt_det = 1000.0 * (time.perf_counter() - t0)
        for o in matched:
            t1 = time.perf_counter()
            row = self._row(o.obj_id, snap)
            row.latency_ms = dt_det / max(1, len(matched)) + 1000.0 * (time.perf_counter() - t1)
            rows.append(row)
        return rows

    def _hidden_below(self, oid: int, snap: Snapshot, ps: mo.PointSet) -> float:
        """Height (m) between the lowest visible point and the table when the primary-camera silhouette's lower edge
        is bounded by a nearer surface (a basket wall, a box in front) over >= 30% of its columns; else 0."""
        m = snap.masks.get((int(oid), self.primary))
        fr = snap.frames.get(self.primary)
        if m is None or fr is None or not m.any():
            return 0.0
        cd = clean_frame(fr)
        if not cd.caps.has_depth:
            return 0.0
        tz = float(self.table_plane(snap)["z_m"])
        z_lo = float(np.percentile(ps.pts[:, 2], 2))
        gap = z_lo - tz
        if gap < 0.015:
            return 0.0
        h, w = m.shape
        cols = np.nonzero(m.any(axis=0))[0]
        if len(cols) < 5:
            return 0.0
        yb = h - 1 - np.argmax(m[::-1, cols], axis=0)  # lowest mask row per column
        yi, yo = yb - 3, yb + 4
        ok = (yi >= 0) & (yo < h)
        cols, yi, yo = cols[ok], yi[ok], yo[ok]
        ok = cd.valid[yi, cols] & cd.valid[yo, cols]
        cols, yi, yo = cols[ok], yi[ok], yo[ok]
        if len(cols) < 5:
            return 0.0
        di = cd.depth[yi, cols].astype(np.float64)
        do = cd.depth[yo, cols].astype(np.float64)
        Po = backproject(fr, cols.astype(np.float64), yo.astype(np.float64), do)
        # the surface just below the silhouette is nearer the camera and is not the table: an occluder
        occ = (do < di - 0.02) & (Po[:, 2] > tz + 0.01)
        if occ.sum() < 0.3 * len(cols):
            return 0.0
        return gap

    def _row(self, oid: int, snap: Snapshot) -> ObjectRow:
        obj = self.perception.get_object(oid)
        ps, used = self.object_points(oid, snap)
        row = ObjectRow(id=int(oid), label=str(obj.label) if obj else "object", score=float(obj.score) if obj else 0.0,
                        box_1000=tuple(obj.box_norm_1000) if obj and obj.box_norm_1000 else None)
        if row.box_1000 is not None:
            b = row.box_1000
            row.edge_clipped = bool(b[0] <= 6 or b[1] <= 6 or b[2] >= 994 or b[3] >= 994)
        if ps is None or len(ps) < self.cfg.min_object_points // self.cfg.stride:
            row.status, row.reason = UNKNOWN, f"too few valid depth points on #{oid} ({0 if ps is None else len(ps)})"
            row.evidence = _evidence(snap, used, 0 if ps is None else len(ps))
            return row
        box = mo.estimate_box(ps)
        if box is None:
            row.status, row.reason = UNKNOWN, "box fit failed"
            return row
        c, cs, e, es = (np.array(box.centre, dtype=float), np.array(box.centre_sig, dtype=float),
                        np.array(box.extent, dtype=float), np.array(box.extent_sig, dtype=float))
        gap = self._hidden_below(oid, snap, ps)
        if gap > 0.0:
            # bottom hidden behind something nearer the camera: the object reaches down somewhere between its lowest
            # visible point and the table -> report the middle of that range with sigma covering both ends
            e[2] += 0.5 * gap
            c[2] -= 0.25 * gap
            es[2] = mo.quad(es[2], 0.25 * gap)
            cs[2] = mo.quad(cs[2], 0.125 * gap)
        row.centre = mo.vec_cm(c, cs)
        row.extent = mo.vec_cm(e, es)
        row.yaw_deg = Num(box.yaw_deg, box.yaw_sig_deg, "deg") if box.yaw_deg is not None else Num(None, None, "deg")
        row.tilt_deg = object_tilt(ps)
        row.evidence = _evidence(snap, used, len(ps))
        if gap > 0.0:
            row.evidence.notes.append(f"bottom hidden by a nearer surface: up to {gap * 100:.1f} cm below the lowest visible point")
        if row.edge_clipped:
            row.visible_note = "touches the image border: extent and centre cover the visible part only"
            row.evidence.notes.append("edge_clipped")
        return row

    # ------------------------------------------------------------------------------------------- shape
    def shape(self, oid: int, snap: Snapshot | None = None) -> ShapeResult:
        t0 = time.perf_counter()
        snap = self._snap(snap)
        ps, used = self.object_points(oid, snap)
        res = ShapeResult(id=int(oid))
        if ps is None or len(ps) < self.cfg.min_object_points // self.cfg.stride:
            res.status, res.reason = UNKNOWN, f"too few valid depth points on #{oid}"
            res.evidence = _evidence(snap, used, 0 if ps is None else len(ps))
            res.latency_ms = 1000.0 * (time.perf_counter() - t0)
            return res
        box = mo.estimate_box(ps)
        res.centre = mo.vec_cm(box.centre, box.centre_sig)
        res.extent = mo.vec_cm(box.extent, box.extent_sig)
        res.yaw_deg = Num(box.yaw_deg, box.yaw_sig_deg, "deg") if box.yaw_deg is not None else Num(None, None, "deg")
        res.lowest_z = mo.num_cm(box.z_lo, box.z_lo_sig)
        pa = mo.principal_axis_3d(ps)
        if pa is not None:
            res.axis_major = tuple(float(x) for x in pa[0])
            res.axis_tilt_deg = Num(pa[1], pa[2], "deg")
            res.elongation = float(pa[3])
        res.evidence = _evidence(snap, used, len(ps))
        res.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    # ------------------------------------------------------------------------------------------- top
    def top(self, oid: int, snap: Snapshot | None = None) -> TopResult:
        t0 = time.perf_counter()
        snap = self._snap(snap)
        ps, used = self.object_points(oid, snap)
        res = TopResult(id=int(oid))
        if ps is None or len(ps) < self.cfg.min_object_points // self.cfg.stride:
            res.status, res.reason = UNKNOWN, f"too few valid depth points on #{oid}"
            res.evidence = _evidence(snap, used, 0 if ps is None else len(ps))
            return res
        spread = mo.noise_sigma_spread(ps)
        zs = np.sort(ps.pts[:, 2])
        k = max(5, int(0.02 * len(zs)))
        z_top = float(np.median(zs[-k:])) - 1.0 * spread * 0.7
        s_ext = mo.extrinsic_sigma_axis(ps)
        res.z_max = mo.num_cm(z_top, mo.quad(mo.noise_sigma_of_mean(ps, k), spread * 0.5, s_ext, mo.model_sigma("z_max", np.ptp(zs))))
        env, surfs = mo.top_surfaces(ps)
        if not surfs:
            res.status, res.reason = UNKNOWN, "no upward-facing planar patch on the visible upper envelope"
            res.evidence = _evidence(snap, used, len(ps))
            res.latency_ms = 1000.0 * (time.perf_counter() - t0)
            return res
        s = surfs[0]
        n_cell_pts = s["n_cells"] * max(1.0, s["pts_per_cell"])
        sz = mo.quad(mo.noise_sigma_of_mean(ps, n_cell_pts), s_ext, mo.model_sigma("surface_z", 0.0), s["rms"] / math.sqrt(s["n_cells"]))
        st = math.degrees(mo.plane_normal_sigma_rad(_cells_xyz(env, s), max(s["rms"], 0.5 * s["sig_cell"]), s["n_cells"]))
        tilt_sig = mo.quad(st, mo.SIGMA_MODEL["surface_tilt_deg"][1], ps.ext_deg, mo.patch_curvature_tilt_deg(s))
        res.surface_z = mo.num_cm(float(s["c"][2]), sz)
        res.surface_centre = mo.vec_cm(s["c"], (max(sz, 0.005), max(sz, 0.005), sz))
        res.tilt_deg = Num(float(s["tilt_deg"]), tilt_sig, "deg")
        nx, ny = float(s["n"][0]), float(s["n"][1])
        if math.hypot(nx, ny) > 1e-6 and s["tilt_deg"] > 2.0 * tilt_sig:
            res.downhill_yaw_deg = Num(math.degrees(math.atan2(ny, nx)), min(90.0, math.degrees(math.radians(tilt_sig) / max(math.radians(s["tilt_deg"]), 1e-3))), "deg")
        res.surface_extent = Vec((s["extent"][0] * 100, s["extent"][1] * 100, 0.0), (2.0, 2.0, 0.0))
        res.kind_guess = "flat" if s["tilt_deg"] < max(5.0, 2 * tilt_sig) else "sloped"
        res.evidence = _evidence(snap, used, len(ps), coverage=float(s["n_cells"]) / max(1.0, float(np.isfinite(env.z).sum())))
        res.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    # ------------------------------------------------------------------------------------------- opening
    def opening(self, oid: int, snap: Snapshot | None = None) -> OpeningResult:
        t0 = time.perf_counter()
        snap = self._snap(snap)
        ps, used = self.object_points(oid, snap)
        res = OpeningResult(id=int(oid))
        if ps is None or len(ps) < self.cfg.min_object_points // self.cfg.stride:
            res.status, res.reason = UNKNOWN, f"too few valid depth points on #{oid}"
            res.evidence = _evidence(snap, used, 0 if ps is None else len(ps))
            return res
        s_ext = mo.extrinsic_sigma_axis(ps)
        cam_pos = ps.cam_pos[0]
        side = mo.side_cavity(ps, cam_pos)
        pocket = mo.top_pocket(ps)
        cand = []
        if pocket is not None:
            cand.append(("up", pocket["n_known"] * pocket["cell"] ** 2, pocket))
        if side is not None and side.get("opening"):
            cand.append(("side", side["width"] * side["height"], side))
        if not cand:
            res.status = UNKNOWN
            res.reason = ("no opening observed: no enclosed depression on the upper envelope and no cavity behind a "
                          "camera-facing vertical face")
            res.evidence = _evidence(snap, used, len(ps))
            res.latency_ms = 1000.0 * (time.perf_counter() - t0)
            return res
        facing, _, g = max(cand, key=lambda c: c[1])
        res.facing = facing
        spread = mo.noise_sigma_spread(ps)
        if facing == "up":
            sz = max(g["len_major"], g["len_minor"])
            s_size = mo.quad(mo.model_sigma("opening_size", sz), g["cell"], spread)
            s_c = mo.quad(mo.model_sigma("opening_centre", sz), s_ext, 0.5 * g["cell"])
            s_rim = mo.quad(g["sig"], s_ext, mo.model_sigma("surface_z", 0.0))
            depth = g["rim_z"] - g["floor_z"]
            res.centre = mo.vec_cm(g["centre"], (s_c, s_c, s_rim))
            res.normal = (0.0, 0.0, 1.0)
            res.width = mo.num_cm(g["len_major"], s_size)
            res.height = mo.num_cm(g["len_minor"], s_size)
            res.rim_z = mo.num_cm(g["rim_z"], s_rim)
            res.floor_z = mo.num_cm(g["floor_z"], mo.quad(g["sig"], s_ext, mo.model_sigma("opening_depth", depth)))
            res.depth = mo.num_cm(depth, mo.quad(mo.model_sigma("opening_depth", depth), 1.5 * g["sig"]))
            res.depth_is_lower_bound = bool(g["unknown_share"] > 0.15)
            yaw = math.degrees(math.atan2(g["major"][1], g["major"][0]))
            res.axis_yaw_deg = Num((yaw + 90.0) % 180.0 - 90.0, 10.0, "deg")
            cov = 1.0 - g["unknown_share"]
        else:
            sz = max(g["width"], g["height"])
            s_size = mo.quad(mo.model_sigma("opening_size", sz), spread)
            s_c = mo.quad(mo.model_sigma("opening_centre", sz), s_ext)
            res.centre = mo.vec_cm(g["centre"], (s_c, s_c, s_c))
            res.normal = tuple(float(x) for x in g["normal"])
            res.width = mo.num_cm(g["width"], s_size)
            res.height = mo.num_cm(g["height"], s_size)
            res.depth = mo.num_cm(g["depth"], mo.quad(mo.model_sigma("opening_depth", g["depth"]), spread))
            res.depth_is_lower_bound = bool(g["far_share"] < 0.05)
            cov = None
        res.evidence = _evidence(snap, used, len(ps), coverage=cov)
        res.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    # ------------------------------------------------------------------------------------------- handles
    def handles(self, oid: int, snap: Snapshot | None = None) -> HandlesResult:
        t0 = time.perf_counter()
        snap = self._snap(snap)
        res = HandlesResult(id=int(oid))
        fr = snap.frames[self.primary]
        omask = self._object_mask(oid, snap, self.primary)
        ops, used = self.object_points(oid, snap, cams=[self.primary])
        if omask is None or ops is None or len(ops) < 20:
            res.status, res.reason = UNKNOWN, f"object #{oid} not observed with depth in {self.primary}"
            res.evidence = _evidence(snap, used, 0)
            return res
        ys, xs = np.nonzero(omask)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        pad = 0.15 * max(x1 - x0, y1 - y0) + 6
        bx = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        obj_area = float(omask.sum())
        queries = list(self.cfg.handle_queries)
        if float(np.ptp(ops.pts[:, 2])) >= self.cfg.tall_object_m:
            queries += list(self.cfg.tall_handle_queries)
        segs = []
        for q in queries:
            segs.extend(self.perception.segment_raw(fr, text=q, max_masks=16, min_score=0.08))
        # 3D gate: a handle of this object lies on it (object box grown by max(5 cm, 15 %)), never below the table
        o_lo, o_hi = np.percentile(ops.pts, 2, axis=0), np.percentile(ops.pts, 98, axis=0)
        o_mg = np.maximum(0.05, 0.15 * (o_hi - o_lo))
        tz_h = self.table_plane(snap)["z_m"]
        cands = []
        for s in segs:
            m = np.asarray(s["mask"], dtype=bool)
            yy, xx = np.nonzero(m)
            if not len(xx):
                continue
            cx, cy = float(xx.mean()), float(yy.mean())
            if not (bx[0] <= cx <= bx[2] and bx[1] <= cy <= bx[3]):
                continue
            if m.sum() > 0.30 * obj_area:
                continue
            hp = self._mask_points(fr, m, erode=False)
            if hp is None or len(hp) < self.cfg.min_handle_points // max(1, self.cfg.stride):
                hp2 = None
                # thin handles: use full-resolution points
                cd = clean_frame(fr)
                y2, x2 = np.nonzero(m & cd.valid)
                if len(x2) >= self.cfg.min_handle_points:
                    P2 = backproject(fr, x2, y2, cd.depth[y2, x2])
                    T = np.asarray(fr.cam_to_world_4x4)
                    hp2 = mo.PointSet(P2, cd.sigma[y2, x2].astype(np.float64), np.repeat(T[:3, 3][None], len(P2), 0), 1,
                                      (self.primary,), cd.caps.extrinsic_sigma_deg, cd.caps.extrinsic_sigma_mm,
                                      n_fused=cd.caps.n_fused, lowfreq_px=float(cd.caps.depth_lowfreq_px))
                hp = hp2
            if hp is None:
                continue
            d = np.linalg.norm(hp.pts - hp.cam_pos, axis=1)
            med = float(np.median(d))
            mad = 1.4826 * float(np.median(np.abs(d - med)))
            hp = hp.subset(np.abs(d - med) <= max(0.025, 3.5 * mad))
            if len(hp) < 6:
                continue
            P = hp.pts
            lo, hi = np.percentile(P, 10, axis=0), np.percentile(P, 90, axis=0)
            pc = np.median(P, axis=0)
            if np.any(pc < o_lo - o_mg) or np.any(pc > o_hi + o_mg) or pc[2] < tz_h - 0.01:
                continue
            xy = P[:, :2] - pc[:2]
            ev, vec = np.linalg.eigh(np.cov(xy.T)) if len(xy) > 3 else (np.ones(2), np.eye(2))
            maj = vec[:, 1]
            la = (xy @ maj)
            len_xy = float(np.percentile(la, 95) - np.percentile(la, 5)) / 0.9
            len_z = float(hi[2] - lo[2]) / 0.8
            long_len = max(len_xy, len_z)
            if not (0.015 <= long_len <= 0.30):
                continue
            orient = "vertical" if len_z > 1.3 * len_xy else ("hori" "zontal" if len_xy > 1.3 * len_z else "round")
            cands.append({"pc": pc, "ps": hp, "mask": m, "score": float(s["score"]), "len": long_len, "orient": orient,
                          "maj": maj, "len_xy": len_xy, "len_z": len_z})
        res.n_raw_candidates = len(cands)
        # merge duplicates (two SAM3 masks on one bar, "handle" vs "drawer handle")
        cands.sort(key=lambda c: -c["score"])
        merged: list[dict[str, Any]] = []
        for c in cands:
            dup = None
            for k in merged:
                dz = abs(float(c["pc"][2] - k["pc"][2]))
                dxy = float(np.linalg.norm(c["pc"][:2] - k["pc"][:2]))
                sig_z = max(mo.noise_sigma_of_mean(c["ps"]), mo.noise_sigma_of_mean(k["ps"]))
                inter = float((c["mask"] & k["mask"]).sum()) / max(1.0, float(min(c["mask"].sum(), k["mask"].sum())))
                if inter > 0.3 or (dz < max(0.02, 3.0 * sig_z) and dxy < 0.6 * max(c["len"], k["len"]) + 0.01):
                    dup = k
                    break
            if dup is None:
                merged.append(dict(c))
            else:
                dup["ps"] = self._merge([dup["ps"], c["ps"]])
                dup["mask"] = dup["mask"] | c["mask"]
                dup["pc"] = np.median(dup["ps"].pts, axis=0)
        # face behind each handle -> protrusion; sigma
        ops_tree_pts = ops.pts
        out: list[Handle] = []
        for c in merged:
            hp = c["ps"]
            pc = np.median(hp.pts, axis=0)
            s_noise = mo.noise_sigma_of_mean(hp)
            s_ext = mo.extrinsic_sigma_axis(hp)
            s_mod = mo.model_sigma("handle_centre", c["len"])
            sc = (mo.quad(s_noise, s_ext, s_mod),) * 3
            near = ops_tree_pts[(np.linalg.norm(ops_tree_pts[:, :2] - pc[:2], axis=1) < 0.08)
                                & (np.abs(ops_tree_pts[:, 2] - pc[2]) < 0.06)]
            prot = Num(None, None)
            out_dir = None
            if len(near) >= 30:
                pl = mo.ransac_plane(near, max(0.005, 2.5 * hp.mean_sig()), iters=120, normal_pred=lambda n: abs(n[2]) < 0.5,
                                     min_inl=20)
                if pl is not None:
                    dd = float(pl.dist(pc[None])[0])
                    prot = mo.num_cm(abs(dd), mo.quad(2.0 * s_noise, mo.model_sigma("handle_centre", 0.0)))
                    nn = np.asarray(pl.n, dtype=np.float64) * (1.0 if dd >= 0 else -1.0)
                    if abs(dd) < 0.004:  # handle in the face plane: orient toward the camera side
                        nn = np.asarray(pl.n, dtype=np.float64)
                        if float((hp.cam_pos[0] - pc) @ nn) < 0:
                            nn = -nn
                    out_dir = tuple(float(x) for x in nn / max(np.linalg.norm(nn), 1e-9))
            if out_dir is None:
                dxy = pc[:2] - np.median(ops.pts[:, :2], axis=0)
                if np.linalg.norm(dxy) > 1e-3:
                    dxy = dxy / np.linalg.norm(dxy)
                    out_dir = (float(dxy[0]), float(dxy[1]), 0.0)
            thick_m = c["len_z"] if c["orient"] == "hori" "zontal" else (c["len_xy"] if c["orient"] == "vertical" else min(c["len_xy"], c["len_z"]))
            thick_m = float(max(0.003, thick_m - 2.0 * hp.mean_sig()))
            yaw = math.degrees(math.atan2(c["maj"][1], c["maj"][0]))
            out.append(Handle(
                centre=mo.vec_cm(pc, sc), length=mo.num_cm(c["len"], mo.quad(mo.model_sigma("handle_length", c["len"]), 2 * s_noise)),
                orientation=c["orient"], yaw_deg=Num((yaw + 90.0) % 180.0 - 90.0, 15.0, "deg") if c["orient"] == "hori" "zontal" else Num(None, None, "deg"),
                protrusion=prot, score=c["score"], n_points=int(len(hp)),
                thickness=mo.num_cm(thick_m, mo.quad(2.0 * hp.mean_sig(), 0.004)), out_dir=out_dir,
            ))
        out = sort_handles(out)
        res.handles = out
        if len(out) >= 2:
            dzs = [out[i + 1].centre.value[2] - out[i].centre.value[2] for i in range(len(out) - 1)]
            i = int(np.argmin(dzs))
            res.min_separation_z = Num(dzs[i], math.hypot(out[i].centre.sigma[2], out[i + 1].centre.sigma[2]), "cm")
        if not out:
            res.status = UNKNOWN
            res.reason = f"no handle candidate found on #{oid} (detector returned {len(segs)} masks, none passed geometry)"
        res.evidence = _evidence(snap, used, sum(h.n_points for h in out))
        res.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    # ------------------------------------------------------------------------------------------- joint
    def joint(self, oid: int, before: Snapshot, after: Snapshot, *, part_cm: Sequence[float] | None = None,
              after_hints_cm: Sequence[Sequence[float]] = ()) -> JointResult:
        """Rigid motion of the part of `oid` near `part_cm` (a point on the moving part in `before`)."""
        t0 = time.perf_counter()
        res = JointResult(id=int(oid), before_snapshot=before.sid, after_snapshot=after.sid)
        if after.step < before.step or after.sid == before.sid:
            res.status, res.reason = UNKNOWN, "after snapshot is not newer than before"
            return res
        pb, used_b = self.object_points(oid, before, cams=[self.primary])
        pa, used_a = self.object_points(oid, after, cams=[self.primary])
        if pb is None or pa is None or len(pb) < 40 or len(pa) < 40:
            res.status, res.reason = UNKNOWN, "object not observed with depth in both snapshots"
            res.evidence = _evidence(after, used_a, 0)
            return res
        if part_cm is None:
            tol = max(0.01, 3.0 * pb.mean_sig())
            d_ab, _ = cKDTree(pa.pts).query(pb.pts, distance_upper_bound=tol)
            vanished = pb.pts[~np.isfinite(d_ab)]
            if len(vanished) < 20:
                res.status, res.motion = "ok", "none"
                res.translation = Vec((0.0, 0.0, 0.0), (tol * 100,) * 3)
                res.rotation_deg = Num(0.0, 3.0, "deg")
                res.reason = "no surface of the object moved by more than the noise tolerance"
                res.evidence = _evidence(after, used_a, len(pa))
                return res
            part = np.median(vanished, axis=0)
        else:
            part = np.asarray(part_cm, dtype=np.float64) / 100.0
        R_patch = self.cfg.joint_patch_m
        src_k = np.linalg.norm(pb.pts - part, axis=1) < R_patch
        src = pb.pts[src_k]
        dst_k = np.linalg.norm(pa.pts - part, axis=1) < 0.45
        dst = pa.pts[dst_k]
        if len(src) < 25 or len(dst) < 25:
            res.status, res.reason = UNKNOWN, "too few points around the moving part"
            res.evidence = _evidence(after, used_a, len(dst))
            return res
        # initialisations: identity, handle-tracking translations, rotations about a vertical axis through the part
        hints = [np.asarray(h, dtype=np.float64) / 100.0 - part for h in after_hints_cm]
        if not hints:
            try:
                hr = self.handles(oid, after)
                hints = [np.asarray(h.centre.value) / 100.0 - part for h in hr.handles]
            except Exception:  # noqa: BLE001
                hints = []
        trans_inits = [np.zeros(3)] + [t for t in hints if np.linalg.norm(t) < 0.35]
        inits = []
        for t_i in trans_inits:
            for k in range(-6, 7):
                R0 = mo.rot_about(np.array([0.0, 0.0, 1.0]), math.radians(30.0 * k))
                inits.append((R0, part - R0 @ part + t_i))
        best = None
        for R0, t0_ in inits:
            R, t, rms, n_in = mo.icp_rigid(src, dst, R0, t0_, iters=30, trim=0.8, max_d=0.03)
            if n_in < 0.5 * len(src) or not math.isfinite(rms):
                continue
            if best is None or rms < best[2] - 1e-5:
                best = (R, t, rms, n_in)
        if best is None:
            res.status, res.reason = UNKNOWN, "registration of the part failed"
            res.evidence = _evidence(after, used_a, len(dst))
            return res
        R, t, rms, n_in = best
        ax, ang = mo.rotation_axis_angle(R)
        moved_part = R @ part + t
        disp = moved_part - part
        sub = mo.PointSet(src, pb.sig[src_k], pb.cam_pos[src_k], pb.stride, pb.cams, 0.0, 0.0, None, pb.n_fused, pb.lowfreq_px)
        s_noise = math.sqrt(2.0) * mo.noise_sigma_of_mean(sub)
        s_fit = rms / math.sqrt(max(1.0, n_in / 16.0))
        r_patch = float(np.sqrt(np.mean(np.sum((src - src.mean(0)) ** 2, axis=1))))
        ang_sig = mo.quad(math.degrees(mo.quad(s_noise, s_fit) / max(r_patch, 0.01)),
                          mo.model_sigma("joint_angle_deg", math.degrees(ang)))
        res.rotation_deg = Num(math.degrees(ang), ang_sig, "deg")
        res.fit_rms_mm = rms * 1000.0
        res.translation = mo.vec_cm(disp, (mo.quad(s_noise, s_fit, mo.model_sigma("joint_disp", float(np.linalg.norm(disp)))),) * 3)
        if math.degrees(ang) < max(4.0, 2.5 * ang_sig):
            res.motion = "slide" if np.linalg.norm(disp) > max(0.01, 3 * mo.quad(s_noise, s_fit)) else "none"
            dn = float(np.linalg.norm(disp))
            if res.motion == "slide":
                res.direction = tuple(float(x) for x in disp / dn)
            res.displacement = mo.num_cm(dn, mo.quad(s_noise, s_fit, mo.model_sigma("joint_disp", dn)))
        else:
            res.motion = "hinge"
            res.axis = tuple(float(x) for x in ax)
            res.angle_deg = Num(math.degrees(ang), ang_sig, "deg")
            # a point on the axis: least squares (I - R) p = t restricted to the plane perpendicular to the axis
            A = np.eye(3) - R
            p_ax, *_ = np.linalg.lstsq(A, t, rcond=None)
            p_ax = p_ax - ax * float((p_ax - part) @ ax)
            res.axis_point = mo.vec_cm(p_ax, (mo.quad(s_noise, s_fit, 0.01) / max(math.sin(ang / 2.0), 0.05),) * 3)
        res.evidence = _evidence(after, used_a, len(dst), notes=[f"before snapshot {before.sid} step {before.step}"])
        res.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    # ------------------------------------------------------------------------------------------- relation
    def relation(self, a: int, b: int, snap: Snapshot | None = None) -> RelationResult:
        t0 = time.perf_counter()
        snap = self._snap(snap)
        res = RelationResult(a=int(a), b=int(b))
        pa, ua = self.object_points(a, snap)
        pb, ub = self.object_points(b, snap)
        if pa is None or pb is None or len(pa) < 20 or len(pb) < 20:
            res.status, res.reason = UNKNOWN, f"#{a if pa is None or len(pa) < 20 else b} not observed with depth"
            res.evidence = _evidence(snap, sorted(set(ua) | set(ub)), 0)
            return res
        box_a = mo.estimate_box(pa)
        res.a_centre = mo.vec_cm(box_a.centre, box_a.centre_sig)
        sxy = float(np.hypot(box_a.centre_sig[0], box_a.centre_sig[1])) / math.sqrt(2.0)
        # footprint of B
        hull = mo.convex_hull_xy(pb.pts[:, :2])
        inside = mo.points_in_polygon(pa.pts[:, :2], hull)
        n_eff = max(1.0, len(pa) * pa.stride**2 / 64.0)
        f = float(inside.mean())
        s_bd = 0.5 * float(np.mean(mo.points_in_polygon(pa.pts[:, :2], hull, margin=max(0.005, sxy)) ^
                                   mo.points_in_polygon(pa.pts[:, :2], hull, margin=-max(0.005, sxy))))
        res.frac_in_footprint = Num(f, mo.quad(math.sqrt(max(f * (1 - f), 0.01) / n_eff), s_bd, mo.SIGMA_MODEL["frac"][1]), "frac")
        # cavity of B (if B has an opening)
        try:
            op = self.opening(b, snap)
        except Exception:  # noqa: BLE001
            op = None
        if op is not None and op.ok and op.centre.known:
            c = np.asarray(op.centre.value) / 100.0
            if op.facing == "up":
                yaw = math.radians(op.axis_yaw_deg.value or 0.0)
                maj = np.array([math.cos(yaw), math.sin(yaw)])
                mnr = np.array([-maj[1], maj[0]])
                rel = pa.pts[:, :2] - c[:2]
                hw, hh = op.width.value / 200.0, op.height.value / 200.0
                floor = op.floor_z.value / 100.0 if op.floor_z.known else c[2] - (op.depth.value or 0) / 100.0
                inc = (np.abs(rel @ maj) <= hw) & (np.abs(rel @ mnr) <= hh) & (pa.pts[:, 2] <= c[2] + 0.01) & (pa.pts[:, 2] >= floor - 0.02)
            else:
                n = np.asarray(op.normal)
                lat = np.array([-n[1], n[0], 0.0])
                rel = pa.pts - c
                inc = ((rel @ n) <= 0.005) & ((rel @ n) >= -(op.depth.value / 100.0 + 0.02)) & \
                      (np.abs(rel @ lat) <= op.width.value / 200.0) & (np.abs(rel[:, 2]) <= op.height.value / 200.0)
            fc = float(inc.mean())
            res.frac_in_cavity = Num(fc, mo.quad(math.sqrt(max(fc * (1 - fc), 0.01) / n_eff), 2.0 * s_bd, mo.SIGMA_MODEL["frac"][1]), "frac")
        # vertical gap: A's lowest visible point vs B's surface around/under A
        a_hull = mo.convex_hull_xy(pa.pts[:, :2])
        ring = mo.points_in_polygon(pb.pts[:, :2], a_hull, margin=0.03) & ~mo.points_in_polygon(pb.pts[:, :2], a_hull, margin=0.004)
        under = mo.points_in_polygon(pb.pts[:, :2], a_hull, margin=0.0)
        cand = pb.pts[(ring | under) & (pb.pts[:, 2] <= box_a.z_lo + 0.03)]
        b_surf = None
        if len(cand) >= 15:
            zc = np.sort(cand[:, 2])
            top_band = zc[zc >= zc[-1] - max(0.006, 3.0 * pb.mean_sig())]
            b_surf = float(np.median(top_band))
            n_b = len(top_band)
        else:
            _, surfs = mo.top_surfaces(pb)
            for s in surfs:
                if s["c"][2] <= box_a.z_lo + 0.03:
                    nrm, cc = s["n"], s["c"]
                    xy = box_a.centre[:2]
                    b_surf = float(cc[2] - (nrm[0] * (xy[0] - cc[0]) + nrm[1] * (xy[1] - cc[1])) / max(nrm[2], 0.2))
                    n_b = s["n_cells"] * 4
                    break
        if b_surf is not None:
            gap = box_a.z_lo - b_surf
            s_gap = mo.quad(mo.noise_sigma_of_mean(pa, 30), mo.noise_sigma_of_mean(pb, n_b),
                            mo.model_sigma("gap", 0.0), 0.5 * mo.noise_sigma_spread(pa))
            res.vertical_gap = mo.num_cm(gap, s_gap)
            res.b_surface_z = mo.num_cm(b_surf, mo.quad(mo.noise_sigma_of_mean(pb, n_b), mo.extrinsic_sigma_axis(pb)))
            tol = self.cfg.contact_tol_m
            res.contact_likelihood = float(_norm.cdf((tol - gap) / s_gap) - _norm.cdf((-tol - gap) / s_gap))
        # A's tilt (M9): elongated -> principal axis from vertical; else top surface normal
        pa3 = mo.principal_axis_3d(pa)
        if pa3 is not None and pa3[3] >= 1.6:
            res.a_tilt_deg = Num(pa3[1], pa3[2], "deg")
        else:
            _, surfs = mo.top_surfaces(pa)
            if surfs:
                s = surfs[0]
                res.a_tilt_deg = Num(float(s["tilt_deg"]), mo.quad(mo.SIGMA_MODEL["surface_tilt_deg"][1], 3.0, mo.patch_curvature_tilt_deg(s)), "deg")
        res.evidence = _evidence(snap, sorted(set(ua) | set(ub)), len(pa) + len(pb))
        res.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    # ------------------------------------------------------------------------------------------- locate
    def _unseen_ray_len(self, snap: Snapshot, oc: str, o: np.ndarray, dvec: np.ndarray, t_hit: float, sg: float) -> float:
        """Length (m) of the ray o + t dvec, 5 cm < t < t_hit, above the table, that camera `oc` never observed
        (behind its measured surface or where its depth is invalid)."""
        ofr = snap.frames[oc]
        ocd = clean_frame(ofr)
        ts = np.arange(0.05, t_hit, 0.005)
        if not len(ts):
            return 0.0
        Q = o + np.outer(ts, dvec)
        ws = (Q[:, 2] > self.table_plane(snap)["z_m"] + 0.005)
        uv, dep = project(ofr, Q)
        ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inb = (ui >= 0) & (ui < ocd.depth.shape[1]) & (vi >= 0) & (vi < ocd.depth.shape[0])
        obs = np.zeros(len(ts))
        obs[inb] = ocd.depth[vi[inb], ui[inb]]
        hidden = ws & (~inb | (obs <= 0) | (dep > obs + max(0.01, 3.0 * sg)))
        return float(hidden.sum()) * 0.005

    def _cloud(self, snap: Snapshot, cam: str) -> mo.PointSet | None:
        if cam in snap._cloud:
            return snap._cloud[cam]
        fr = snap.frames[cam]
        cd = clean_frame(fr)
        if not cd.caps.has_depth or cd.is_estimated:
            return None
        st = 2
        ys, xs = np.nonzero(cd.valid[::st, ::st])
        ys, xs = ys * st, xs * st
        P = backproject(fr, xs, ys, cd.depth[ys, xs])
        T = np.asarray(fr.cam_to_world_4x4)
        ps = mo.PointSet(P, cd.sigma[ys, xs].astype(np.float64), np.repeat(T[:3, 3][None], len(P), 0), st, (cam,),
                         cd.caps.extrinsic_sigma_deg, cd.caps.extrinsic_sigma_mm, n_fused=cd.caps.n_fused,
                         lowfreq_px=float(cd.caps.depth_lowfreq_px))
        snap._cloud[cam] = ps
        return ps

    def _hit(self, snap: Snapshot, p: np.ndarray, s: float) -> tuple[str, int | None]:
        best = None
        for oid, obj in self.perception.objects.items():
            if obj.points_m is None or not len(obj.points_m):
                continue
            d = float(np.min(np.linalg.norm(np.asarray(obj.points_m, dtype=np.float64) - p, axis=1)))
            if d <= max(0.015, 3.0 * s) and (best is None or d < best[0]):
                best = (d, int(oid))
        if best is not None:
            return f"object #{best[1]}", best[1]
        tz = self.table_plane(snap)["z_m"]
        if abs(float(p[2]) - tz) <= max(0.01, 3.0 * s):
            return "table", None
        return "surface", None

    def _crop(self, frame: Any, x: float, y: float, text: str, tag: str) -> Any:
        rgb = np.ascontiguousarray(frame.rgb_native, dtype=np.uint8)
        h, w = rgb.shape[:2]
        half = 96
        x0, y0 = int(max(0, min(w - 2 * half, round(x) - half))), int(max(0, min(h - 2 * half, round(y) - half)))
        crop = rgb[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
        crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC)
        sx = 256.0 / (2 * half)
        px, py = int(round((x - x0) * sx)), int(round((y - y0) * sx))
        for col, th in (((0, 0, 0), 4), ((255, 40, 40), 2)):
            cv2.circle(crop, (px, py), 12, col, th)
            cv2.line(crop, (px - 20, py), (px - 6, py), col, th)
            cv2.line(crop, (px + 6, py), (px + 20, py), col, th)
            cv2.line(crop, (px, py - 20), (px, py - 6), col, th)
            cv2.line(crop, (px, py + 6), (px, py + 20), col, th)
        cv2.putText(crop, text[:32], (4, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(crop, text[:32], (4, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return encode_rgb_png(crop, tag=tag)

    def locate(self, cam: str, u: float, v: float, snap: Snapshot | None = None, *, crops: bool = True) -> LocateResult:
        t0 = time.perf_counter()
        snap = self._snap(snap)
        res = LocateResult(cam=cam, u=float(u), v=float(v))
        if cam not in snap.frames:
            snap2 = self.snapshot(cams=sorted(set(snap.frames) | {cam}))
            snap = snap2
        fr = snap.frames[cam]
        h, w = np.asarray(fr.depth_native_m).shape
        if not (0.0 <= u <= 1000.0 and 0.0 <= v <= 1000.0):
            res.status, res.reason = UNKNOWN, "u, v must be in 0..1000"
            return res
        x, y = u / 1000.0 * (w - 1), v / 1000.0 * (h - 1)
        cd = clean_frame(fr)
        caps = cd.caps
        point = None
        if caps.has_depth and not cd.is_estimated:
            r = self.cfg.locate_window_px
            xi, yi = int(round(x)), int(round(y))
            ys, xs = np.mgrid[max(0, yi - r):min(h, yi + r + 1), max(0, xi - r):min(w, xi + r + 1)]
            ok = cd.valid[ys, xs]
            if ok.any():
                ys, xs = ys[ok], xs[ok]
                dd = cd.depth[ys, xs].astype(np.float64)
                j = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
                ref = dd[j]
                sg = float(cd.sigma[ys[j], xs[j]])
                cl = np.abs(dd - ref) <= max(0.01, 3.0 * sg)
                dm = float(np.median(dd[cl]))
                n = int(cl.sum())
                o, dvec = pixel_ray(fr, x, y)
                T = np.asarray(fr.cam_to_world_4x4)
                look = -T[:3, 2]
                rng_m = dm / max(float(dvec @ look), 0.2)
                point = o + dvec * rng_m
                tmp = mo.PointSet(point[None], np.array([sg]), o[None], 1, (cam,), caps.extrinsic_sigma_deg,
                                  caps.extrinsic_sigma_mm, n_fused=caps.n_fused, lowfreq_px=float(caps.depth_lowfreq_px))
                s_along = mo.quad(sg * math.sqrt((1 - mo.LF_SHARE) / max(n, 1) + mo.LF_SHARE), mo.model_sigma("locate"))
                s_lat = dm / float(fr.fx) * (1.0 + math.hypot(x - xs[j], y - ys[j]))
                s_ext = mo.extrinsic_sigma_axis(tmp, rng_m)
                sig = np.sqrt((s_along * dvec) ** 2 + s_lat**2 + s_ext**2)
                res.point = mo.vec_cm(point, sig)
                res.range_cm = mo.num_cm(rng_m, s_along)
                res.method = "depth_median" if caps.n_fused > 1 else "depth"
                res.evidence = _evidence(snap, [cam], n)
        if point is None:
            # no usable depth at this pixel in `cam`: intersect the pixel ray with other cameras' geometry
            o, dvec = pixel_ray(fr, x, y)
            others = [c for c in snap.frames if c != cam and snap.caps[c].has_depth]
            got = None
            for oc in others:
                cl = self._cloud(snap, oc)
                if cl is None or not len(cl):
                    continue
                rel = cl.pts - o
                t = rel @ dvec
                perp = np.linalg.norm(rel - np.outer(t, dvec), axis=1)
                lat_tol = np.maximum(0.004, 2.0 * cl.sig + 0.0015)
                near = (t > 0.03) & (perp <= lat_tol)
                if near.sum() < 3:
                    continue
                tn = t[near]
                t_min = float(np.min(tn))
                sg = float(np.median(cl.sig[near]))
                front = tn <= t_min + max(0.015, 3.0 * sg)
                t_hit = float(np.median(tn[front]))
                # occlusion check: how much of the ray before the hit lies in space `oc` never observed
                unknown_len = self._unseen_ray_len(snap, oc, o, dvec, t_hit, sg)
                got = (oc, t_hit, sg, int(front.sum()), unknown_len, cl)
                break
            if got is not None:
                oc, t_hit, sg, n, unknown_len, cl = got
                point = o + dvec * t_hit
                tmp = mo.PointSet(point[None], np.array([sg]), cl.cam_pos[:1], 1, (oc,), cl.ext_deg, cl.ext_mm)
                s_ext = mo.extrinsic_sigma_axis(tmp)
                s_ext_q = mo.extrinsic_sigma_axis(mo.PointSet(point[None], np.array([0.0]), o[None], 1, (cam,),
                                                              caps.extrinsic_sigma_deg, caps.extrinsic_sigma_mm), t_hit)
                s_along = mo.quad(sg, 0.5 * unknown_len, mo.model_sigma("locate"), 0.004)
                s_lat = t_hit / float(fr.fx) * 1.5
                sig = np.sqrt((s_along * dvec) ** 2 + s_lat**2 + s_ext**2 + s_ext_q**2)
                res.point = mo.vec_cm(point, sig)
                res.range_cm = mo.num_cm(t_hit, s_along)
                res.method = "ray_cloud"
                res.evidence = _evidence(snap, [cam, oc], n, notes=[f"{cam} has no depth: ray intersected with {oc} points",
                                                                    f"ray length in space unseen by {oc}: {unknown_len * 100:.1f} cm"])
                if unknown_len > self.cfg.max_unknown_ray_m:
                    res.status = UNKNOWN
                    res.reason = (f"{cam} has no depth and the ray crosses {unknown_len * 100:.0f} cm of space {oc} never "
                                  f"observed before the first {oc} surface; the hit is not determined")
                    res.point = Vec(None, None)
            else:
                tz = self.table_plane(snap)
                t_tab = (tz["z_m"] - o[2]) / dvec[2] if dvec[2] < -0.05 else None
                # the table is the answer only if the other depth cameras saw the space in front of it along the ray;
                # otherwise something they cannot see (a far side, a cavity) may stop the ray first
                unseen = [(oc, self._unseen_ray_len(snap, oc, o, dvec, t_tab, 0.005)) for oc in others] if t_tab else []
                unknown_len = min((u for _, u in unseen), default=float("inf"))
                if tz["z"].known and t_tab is not None and unknown_len > self.cfg.max_unseen_before_table_m:
                    oc0 = min(unseen, key=lambda x: x[1])[0] if unseen else "no other depth camera"
                    res.status = UNKNOWN
                    res.reason = (f"{cam} has no depth here, no {oc0} surface lies on the ray, and the ray crosses "
                                  + (f"{unknown_len * 100:.0f} cm of space {oc0} never observed" if unseen else "unobserved space")
                                  + " before the table; the hit is not determined")
                    res.evidence = _evidence(snap, [cam], 0)
                elif tz["z"].known and t_tab is not None:
                    t_hit = t_tab
                    point = o + dvec * t_hit
                    s_tab = tz["z"].sigma / 100.0
                    s_along = mo.quad(s_tab / max(abs(dvec[2]), 0.1), 0.5 * unknown_len)
                    sig = np.sqrt((s_along * dvec) ** 2 + (t_hit / float(fr.fx) * 1.5) ** 2 + 0.003**2)
                    res.point = mo.vec_cm(point, sig)
                    res.range_cm = mo.num_cm(t_hit, s_along)
                    res.method = "table_plane"
                    res.evidence = _evidence(snap, [cam], 0, notes=["no depth and no other-camera surface on the ray: "
                                                                     "assumed the measured table plane"])
                else:
                    res.status, res.reason = UNKNOWN, f"{cam} has no depth here and no other view constrains the ray"
                    res.evidence = _evidence(snap, [cam], 0)
        if res.point.known:
            p = np.asarray(res.point.value) / 100.0
            s = float(np.linalg.norm(res.point.sigma)) / 100.0 / math.sqrt(3.0)
            res.hit, res.hit_id = self._hit(snap, p, s)
        else:
            res.hit = "unknown"
        if crops:
            txt = f"{res.hit} {res.method}" if res.point.known else "unknown"
            res.crops.append(self._crop(fr, x, y, txt, f"locate_{cam}"))
            if res.point.known and cam != self.primary and self.primary in snap.frames:
                uv, dep = project(snap.frames[self.primary], (np.asarray(res.point.value) / 100.0)[None])
                if dep[0] > 0:
                    res.crops.append(self._crop(snap.frames[self.primary], uv[0, 0], uv[0, 1], f"reproj {res.hit}",
                                                f"locate_reproj_{self.primary}"))
        res.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    def locate_pair(self, cam1: str, u1: float, v1: float, cam2: str, u2: float, v2: float,
                    snap: Snapshot | None = None) -> LocateResult:
        """Triangulate one feature seen at (u1, v1) in cam1 and (u2, v2) in cam2 (closest point of the two rays)."""
        t0 = time.perf_counter()
        snap = self._snap(snap)
        if cam1 not in snap.frames or cam2 not in snap.frames:
            snap = self.snapshot(cams=sorted(set(snap.frames) | {cam1, cam2}))
        res = LocateResult(cam=f"{cam1}+{cam2}", u=float(u1), v=float(v1), method="triangulate")
        rays = []
        for cam, u, v in ((cam1, u1, v1), (cam2, u2, v2)):
            fr = snap.frames[cam]
            h, w = np.asarray(fr.rgb_native).shape[:2]
            rays.append((*pixel_ray(fr, u / 1000.0 * (w - 1), v / 1000.0 * (h - 1)), fr, frame_caps(fr)))
        (o1, d1, f1, c1), (o2, d2, f2, c2) = rays
        wv = o1 - o2
        a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
        dd, e = d1 @ wv, d2 @ wv
        den = a * c - b * b
        if den < 1e-6:
            res.status, res.reason = UNKNOWN, "rays are parallel (no baseline)"
            return res
        s = (b * e - c * dd) / den
        t = (a * e - b * dd) / den
        p1, p2 = o1 + s * d1, o2 + t * d2
        p = 0.5 * (p1 + p2)
        miss = float(np.linalg.norm(p1 - p2))
        ang = math.acos(min(1.0, abs(float(d1 @ d2))))
        s_px = max(s / f1.fx, t / f2.fx) * 2.0
        s_ext = mo.quad(*(mo.extrinsic_sigma_axis(mo.PointSet(p[None], np.zeros(1), o[None], 1, (), cc.extrinsic_sigma_deg,
                                                               cc.extrinsic_sigma_mm), r) for o, cc, r in ((o1, c1, s), (o2, c2, t))))
        s_depth = mo.quad(s_px, s_ext, miss) / max(math.sin(ang), 0.05)
        sig = (mo.quad(s_depth, miss),) * 3
        res.point = mo.vec_cm(p, sig)
        res.range_cm = mo.num_cm(s, s_depth)
        res.evidence = _evidence(snap, [cam1, cam2], 2, notes=[f"ray miss distance {miss * 100:.1f} cm",
                                                               f"ray angle {math.degrees(ang):.1f} deg"])
        if miss > 0.03:
            res.status = UNKNOWN
            res.reason = f"the two rays miss each other by {miss * 100:.1f} cm: the pixels are probably not the same feature"
            res.point = Vec(None, None)
        res.hit, res.hit_id = self._hit(snap, p, sig[0]) if res.point.known else ("unknown", None)
        res.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return res

    # ------------------------------------------------------------------------------------------- post-action
    def remeasure(self, oid: int, *, since_step: int | None = None, burst: int | None = None) -> ObjectRow:
        """Re-measure an object from frames rendered after the action (never from cached or planned values)."""
        t0 = time.perf_counter()
        snap = self.snapshot(burst=burst)
        if since_step is not None and snap.step < int(since_step):
            row = ObjectRow(id=int(oid))
            row.status, row.reason = UNKNOWN, f"no frame newer than step {since_step}"
            return row
        obj = self.perception.get_object(oid)
        if obj is None:
            row = ObjectRow(id=int(oid))
            row.status, row.reason = UNKNOWN, f"#{oid} is not in the object table"
            return row
        fr = snap.frames[self.primary]
        prev_c = np.asarray(obj.center_cm, dtype=np.float64)
        label = obj.label if obj.label != "object" else None
        cands = []
        if label:
            for s in self.perception.segment_raw(fr, text=label, max_masks=8, min_score=0.12):
                ps = self._mask_points(fr, s["mask"])
                ps = self._clean_object(ps, self.table_plane(snap)["z_m"]) if ps is not None else None
                if ps is None or len(ps) < 20:
                    continue
                c = np.median(ps.pts, axis=0) * 100.0
                cands.append((float(np.linalg.norm(c[:2] - prev_c[:2])), s, ps))
        if not cands:
            # unnamed object: box prompt at its last measured position
            m = self._object_mask(oid, snap, self.primary)
            if m is not None:
                ps = self._mask_points(fr, m)
                if ps is not None and len(ps) >= 20:
                    cands.append((0.0, {"mask": m, "score": obj.score}, ps))
        if not cands:
            row = ObjectRow(id=int(oid), label=obj.label, score=obj.score)
            row.status, row.reason = UNKNOWN, f"#{oid} not found in fresh frames (step {snap.step})"
            row.evidence = _evidence(snap, [], 0)
            return row
        dist, s, ps = min(cands, key=lambda c: c[0])
        snap.masks[(int(oid), self.primary)] = np.asarray(s["mask"], dtype=bool)
        obj.mask_native = np.asarray(s["mask"], dtype=bool)
        obj.points_m = ps.pts[:: max(1, len(ps) // 8000)].astype(np.float32)
        obj._srua_sid = snap.sid  # type: ignore[attr-defined]
        row = self._row(oid, snap)
        if row.centre.known:
            obj.center_cm = tuple(round(x, 2) for x in row.centre.value)
        row.evidence.notes.append(f"fresh snapshot {snap.sid} at step {snap.step}; associated by label, "
                                  f"{dist:.1f} cm from the previous measured centre")
        row.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return row


def object_tilt(ps: mo.PointSet) -> Num:
    """M9 tilt: elongated objects -> 3D long axis against the vertical; others -> normal of the highest large top
    patch against the vertical.  Unknown when neither is measurable."""
    pa = mo.principal_axis_3d(ps)
    if pa is not None and pa[3] >= 1.6:
        # a lying long axis needs an elongated footprint too: a partly seen round object (a bowl's rim band and
        # far wall) gives an elongated 3D cloud whose long axis is level although the object is upright
        xy = ps.pts[:, :2] - np.median(ps.pts[:, :2], axis=0)
        ev, evec = np.linalg.eigh(np.cov(xy.T)) if len(xy) > 3 else (np.array([1.0, 1.0]), np.eye(2))
        fp_elong = math.sqrt(max(ev[1], 1e-12) / max(ev[0], 1e-12))
        if pa[1] <= 45.0:
            return Num(pa[1], pa[2], "deg")
        # one view, moderately elongated, long axis lying: the part of a round object one camera sees (a bowl's rim
        # band + far wall) looks exactly like this -> lying or upright cannot be told apart
        if len(set(ps.cams)) == 1 and pa[3] < 2.0:
            return Num(None, None, "deg")
        if fp_elong >= 1.4:
            return Num(pa[1], pa[2], "deg")
    # up axis from the top patch only for low objects (bowl, plate, box): on a tall object a sloped top is not a tilt
    P = ps.pts
    lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
    if (hi[2] - lo[2]) > 0.8 * max(hi[0] - lo[0], hi[1] - lo[1]):
        return Num(None, None, "deg")
    _, surfs = mo.top_surfaces(ps, max_planes=2)
    surfs = [s for s in surfs if s["n_cells"] >= 8]
    if surfs:
        s = max(surfs, key=lambda d: d["n_cells"])
        return Num(float(s["tilt_deg"]), mo.quad(mo.SIGMA_MODEL["surface_tilt_deg"][1], 3.0, ps.ext_deg,
                                                 mo.patch_curvature_tilt_deg(s)), "deg")
    return Num(None, None, "deg")


def sort_handles(hs: list[Handle]) -> list[Handle]:
    """Contract note 14: lowest first; centres within 1 cm in height are ordered from the robot's left (+y) to right."""
    hs = sorted(hs, key=lambda h: h.centre.value[2])
    out: list[Handle] = []
    i = 0
    while i < len(hs):
        j = i + 1
        while j < len(hs) and hs[j].centre.value[2] - hs[j - 1].centre.value[2] < 1.0:
            j += 1
        out.extend(sorted(hs[i:j], key=lambda h: -h.centre.value[1]))
        i = j
    return out


def _cells_xyz(env: mo.Envelope, s: dict[str, Any]) -> np.ndarray:
    known = np.isfinite(env.z)
    ij = np.argwhere(known)
    C = np.column_stack([env.centers(ij), env.z[known]])
    return C[s["cells"]]
