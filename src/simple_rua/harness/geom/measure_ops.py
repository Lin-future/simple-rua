"""Pure geometric estimators of the measurement core (no adapter, no SAM3, no simulator).

Every estimator takes a `PointSet` (points + per-point sigma + provenance) and returns numbers with 1-sigma.
Sigma has three parts, added in quadrature (all in metres internally):
  1. sensor noise of the statistic: per-point axial sigma averaged over the points, with the low-frequency share of
     the variance correlated over `lowfreq_px`-sized patches (`noise_sigma_of_mean`);
  2. extrinsic calibration (systematic, does NOT average down; dropped for relative quantities such as extents,
     displacements and gaps measured in the same camera);
  3. a model / visibility term per measurand (`SIGMA_MODEL`), calibrated on ideal-mode renders (see T2_MEASURE.md);
     it covers what no sensor model knows: one-sided visibility, mask bleed, percentile shrinkage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from simple_rua.harness.geom.measure_types import Num, Vec

LF_SHARE = 0.5  # share of the D435-like axial variance in the low-frequency field
PATCH_PX = 256.0  # independent low-frequency patches ~ (16 px)^2 at 1024^2

# model / visibility sigma terms: (relative to the relevant size, absolute floor in metres).
# Calibrated on ideal-mode renders (calibration split, see T2_MEASURE.md §3); frozen before the held-out audit.
SIGMA_MODEL: dict[str, tuple[float, float]] = {
    "centre_xy": (0.10, 0.006),
    "centre_z": (0.12, 0.004),
    "extent_xy": (0.1428, 0.00816),  # x1.02 calib
    "extent_z": (0.12, 0.006),
    "yaw_deg": (0, 16),  # x4.0 calib  # degrees, scaled by 1/(elongation-1) below
    "axis_tilt_deg": (0, 16),  # x4.0 calib
    "z_max": (0.02, 0.004),
    "surface_z": (0.02, 0.005),
    "surface_tilt_deg": (0, 2.625),  # x1.05 calib
    "opening_size": (0.12, 0.010),
    "opening_centre": (0.08, 0.008),
    "opening_depth": (0.15, 0.010),
    "handle_centre": (0.10, 0.006),
    "handle_length": (0.20, 0.010),
    "joint_disp": (0.06, 0.006),
    "joint_angle_deg": (0.08, 3.0),
    "locate": (0.0, 0.003),
    "gap": (0.0, 0.006),
    "frac": (0.0, 0.08),
}


def model_sigma(key: str, size_m: float = 0.0) -> float:
    a, b = SIGMA_MODEL[key]
    return math.hypot(a * float(size_m), b)


@dataclass
class PointSet:
    pts: np.ndarray  # (N, 3) m
    sig: np.ndarray  # (N,) axial 1-sigma (m)
    cam_pos: np.ndarray  # (N, 3) camera centre of each point's view
    stride: int = 1  # pixel subsampling factor (effective pixel count = N * stride^2)
    cams: tuple[str, ...] = ()
    ext_deg: float = 0.0  # extrinsic sigma of the (worst) contributing camera
    ext_mm: float = 0.0
    estimated: np.ndarray | None = None  # (N,) bool: from estimated depth (soft only, M5)
    n_fused: int = 1
    lowfreq_px: float = 16.0
    edge_band_m: float = 0.0  # width lost at the silhouette (mask erosion + depth dropped at the object's edges), m

    def __len__(self) -> int:
        return int(len(self.pts))

    def hard(self) -> "PointSet":
        """Only sensor-depth points (estimated depth is soft evidence, never used for cm-level numbers)."""
        if self.estimated is None or not self.estimated.any():
            return self
        k = ~self.estimated
        return PointSet(self.pts[k], self.sig[k], self.cam_pos[k], self.stride, self.cams, self.ext_deg, self.ext_mm,
                        None, self.n_fused, self.lowfreq_px, self.edge_band_m)

    def subset(self, keep: np.ndarray) -> "PointSet":
        est = None if self.estimated is None else self.estimated[keep]
        return PointSet(self.pts[keep], self.sig[keep], self.cam_pos[keep], self.stride, self.cams, self.ext_deg,
                        self.ext_mm, est, self.n_fused, self.lowfreq_px, self.edge_band_m)

    @property
    def n_px(self) -> float:
        return float(len(self.pts)) * float(self.stride) ** 2

    def mean_sig(self) -> float:
        return float(np.mean(self.sig)) if len(self.sig) else 0.0

    def mean_range(self) -> float:
        if not len(self.pts):
            return 1.0
        return float(np.mean(np.linalg.norm(self.pts - self.cam_pos, axis=1)))


@dataclass
class Plane:
    n: np.ndarray  # unit normal
    p0: np.ndarray  # point on plane (centroid of inliers)
    inliers: np.ndarray  # bool mask over the fitted set
    rms: float

    def dist(self, P: np.ndarray) -> np.ndarray:
        return (np.asarray(P) - self.p0) @ self.n

    @property
    def tilt_deg(self) -> float:
        return math.degrees(math.acos(min(1.0, abs(float(self.n[2])))))


# ----------------------------------------------------------------------------------------------- sigma helpers
def noise_sigma_of_mean(ps: PointSet, n_pts: float | None = None, sig: float | None = None) -> float:
    """Sensor-noise 1-sigma of an average over `n_pts` points (white share / pixels + lf share / patches)."""
    s = ps.mean_sig() if sig is None else float(sig)
    if s <= 0:
        return 0.0
    n_px = (ps.n_px if n_pts is None else float(n_pts) * ps.stride**2)
    n_px = max(n_px, 1.0)
    n_patch = max(1.0, n_px / (ps.lowfreq_px**2))
    return s * math.sqrt((1.0 - LF_SHARE) / n_px + LF_SHARE / n_patch)


def noise_sigma_spread(ps: PointSet) -> float:
    """Per-point noise that spreads the points of this set relative to each other (lf is common-mode on small sets)."""
    s = ps.mean_sig()
    n_patch = max(1.0, ps.n_px / (ps.lowfreq_px**2))
    return s * math.sqrt((1.0 - LF_SHARE) + LF_SHARE * min(1.0, (n_patch - 1.0) / 4.0))


def extrinsic_sigma_axis(ps: PointSet, rng_m: float | None = None) -> float:
    """Per-axis 1-sigma of a point displaced by the camera's extrinsic error (systematic within the episode)."""
    if ps.ext_deg <= 0 and ps.ext_mm <= 0:
        return 0.0
    r = ps.mean_range() if rng_m is None else float(rng_m)
    t = ps.ext_mm / 1000.0
    rt = r * math.radians(ps.ext_deg)
    return math.sqrt(t * t / 3.0 + rt * rt * 2.0 / 9.0) * 1.15


def quad(*xs: float) -> float:
    return float(math.sqrt(sum(float(x) ** 2 for x in xs)))


def cm(x_m: float | None) -> float | None:
    return None if x_m is None else float(x_m) * 100.0


def vec_cm(v_m: Sequence[float], s_m: Sequence[float]) -> Vec:
    return Vec(tuple(float(x) * 100.0 for x in v_m), tuple(float(x) * 100.0 for x in s_m), "cm")


def num_cm(v_m: float, s_m: float) -> Num:
    return Num(float(v_m) * 100.0, float(s_m) * 100.0, "cm")


def wrap180(a: float) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


def axis_diff_deg(a: float, b: float, period: float = 180.0) -> float:
    d = abs((float(a) - float(b)) % period)
    return min(d, period - d)


# ----------------------------------------------------------------------------------------------- planes
def fit_plane_lsq(P: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    P = np.asarray(P, dtype=np.float64)
    if w is None:
        c = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    else:
        w = np.asarray(w, dtype=np.float64)
        c = (P * w[:, None]).sum(0) / w.sum()
        _, _, vt = np.linalg.svd((P - c) * np.sqrt(w)[:, None], full_matrices=False)
    n = vt[-1]
    return n / np.linalg.norm(n), c


def ransac_plane(P: np.ndarray, tau: float, *, iters: int = 200, seed: int = 0, normal_pred: Any = None,
                 min_inl: int = 10) -> Plane | None:
    P = np.asarray(P, dtype=np.float64)
    if len(P) < max(3, min_inl):
        return None
    rng = np.random.default_rng(seed)
    best_cnt, best = 0, None
    for _ in range(iters):
        idx = rng.choice(len(P), 3, replace=False)
        a, b, c = P[idx]
        nv = np.cross(b - a, c - a)
        nn = float(np.linalg.norm(nv))
        if nn < 1e-9:
            continue
        nv /= nn
        if normal_pred is not None and not normal_pred(nv):
            continue
        cnt = int(np.count_nonzero(np.abs((P - a) @ nv) <= tau))
        if cnt > best_cnt:
            best_cnt, best = cnt, (nv, a)
    if best is None or best_cnt < min_inl:
        return None
    nv, a = best
    inl = np.abs((P - a) @ nv) <= tau
    n, c = fit_plane_lsq(P[inl])
    inl = np.abs((P - c) @ n) <= tau
    if inl.sum() < min_inl:
        return None
    n, c = fit_plane_lsq(P[inl])
    if normal_pred is not None and not normal_pred(n):
        n = nv
    r = (P[inl] - c) @ n
    return Plane(n=n, p0=c, inliers=inl, rms=float(np.sqrt(np.mean(r * r))))


def plane_normal_sigma_rad(pl_pts: np.ndarray, rms: float, n_eff: float) -> float:
    """1-sigma of a plane normal from in-plane spread and residual rms."""
    if len(pl_pts) < 3:
        return math.radians(30.0)
    c = pl_pts.mean(0)
    ev = np.linalg.eigvalsh(np.cov((pl_pts - c).T))
    spread = math.sqrt(max(float(ev[-2]), 1e-8))  # second-largest extent (std) in the plane
    return float(rms / max(spread * math.sqrt(max(n_eff, 1.0)), 1e-6))


# ----------------------------------------------------------------------------------------------- object box
@dataclass
class BoxEst:
    centre: np.ndarray
    centre_sig: np.ndarray
    extent: np.ndarray  # (major, minor, z)
    extent_sig: np.ndarray
    yaw_deg: float | None
    yaw_sig_deg: float | None
    major_xy: np.ndarray
    z_lo: float
    z_lo_sig: float


def view_dir_xy(ps: PointSet) -> np.ndarray:
    v = np.mean(ps.pts - ps.cam_pos, axis=0)[:2]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.array([1.0, 0.0])


def estimate_box(ps: PointSet, *, n_view_axes: int = 1) -> BoxEst | None:
    """Gravity-aligned box of a visible point set: centre, (major, minor, height) extents, yaw; with sigma."""
    P = ps.pts
    if len(P) < 20:
        return None
    xy = P[:, :2]
    mid = np.median(xy, axis=0)
    cov = np.cov((xy - mid).T) if len(xy) > 3 else np.eye(2) * 1e-6
    ev, vecs = np.linalg.eigh(cov)
    major, minor = vecs[:, 1], vecs[:, 0]
    if major[0] < 0:
        major = -major
    minor = np.array([-major[1], major[0]])
    pa = (xy - mid) @ major
    pb = (xy - mid) @ minor
    a_lo, a_hi = np.percentile(pa, [2.0, 98.0])
    b_lo, b_hi = np.percentile(pb, [2.0, 98.0])
    z_lo, z_hi = np.percentile(P[:, 2], [1.0, 99.0])
    spread = noise_sigma_spread(ps)
    corr_xy = 2.0 * 1.2 * spread * 0.7
    corr_z = 2.0 * 1.5 * spread * 0.7
    band = float(ps.edge_band_m)
    L = max((a_hi - a_lo) / 0.96 - corr_xy + 2.0 * band, 0.004)
    W = max((b_hi - b_lo) / 0.96 - corr_xy + 2.0 * band, 0.004)
    H = max((z_hi - z_lo) - corr_z + band, 0.003)
    z_lo_c = z_lo + 1.5 * spread * 0.7
    z_hi_c = z_hi - 1.5 * spread * 0.7
    c_xy = mid + major * 0.5 * (a_lo + a_hi) + minor * 0.5 * (b_lo + b_hi)
    c = np.array([c_xy[0], c_xy[1], 0.5 * (z_lo_c + z_hi_c)])
    # sigma
    s_noise = noise_sigma_of_mean(ps)
    s_ext = extrinsic_sigma_axis(ps)
    size_xy = max(L, W)
    # one-sided visibility: the centre along the level view direction is the least constrained
    vd = view_dir_xy(ps)
    s_model_xy = model_sigma("centre_xy", size_xy)
    s_along = quad(s_model_xy, 0.5 * model_sigma("centre_xy", size_xy))
    sx = quad(s_noise, s_ext, math.hypot(s_along * vd[0], s_model_xy * vd[1]))
    sy = quad(s_noise, s_ext, math.hypot(s_along * vd[1], s_model_xy * vd[0]))
    sz = quad(s_noise, s_ext, model_sigma("centre_z", H))
    s_ext_noise = quad(0.8 * spread, band)
    sL = quad(s_ext_noise, model_sigma("extent_xy", L))
    sW = quad(s_ext_noise, model_sigma("extent_xy", W))
    sH = quad(s_ext_noise, model_sigma("extent_z", H))
    # one-sided view: when the short level side points along the line of sight and the top face does not span
    # it, the far half is unseen (a bottle shows a half cylinder): the short extent may be up to L - W larger
    if L > W and abs(float(minor @ vd)) > 0.7:
        topk = P[:, 2] >= z_hi - 0.01
        cov = float(np.ptp(pb[topk])) / max(b_hi - b_lo, 1e-4) if topk.sum() >= 10 else 0.0
        if cov < 0.8:
            sW = quad(sW, 0.5 * (L - W))
    elong = L / max(W, 1e-4)
    if elong >= 1.15:
        yaw = math.degrees(math.atan2(major[1], major[0]))
        yaw = (yaw + 90.0) % 180.0 - 90.0
        # PCA axis uncertainty grows as the footprint becomes round
        yaw_sig = quad(SIGMA_MODEL["yaw_deg"][1] / max(elong - 1.0, 0.05) * 0.25, math.degrees(spread / max(L, 0.01)))
        yaw_sig = min(yaw_sig, 90.0)
    else:
        yaw, yaw_sig = None, None
    return BoxEst(c, np.array([sx, sy, sz]), np.array([L, W, H]), np.array([sL, sW, sH]), yaw, yaw_sig, major,
                  float(z_lo_c), quad(s_noise, s_ext, 0.5 * spread, model_sigma("centre_z", 0.0)))


def principal_axis_3d(ps: PointSet) -> tuple[np.ndarray, float, float, float] | None:
    """(unit major axis in +z hemisphere, tilt from vertical deg, tilt sigma deg, elongation)."""
    P = ps.pts
    if len(P) < 30:
        return None
    c = np.median(P, axis=0)
    ev, vec = np.linalg.eigh(np.cov((P - c).T))
    ax = vec[:, 2]
    if ax[2] < 0:
        ax = -ax
    l1 = math.sqrt(max(ev[2], 1e-10))
    l2 = math.sqrt(max(ev[1], 1e-10))
    elong = l1 / l2
    tilt = math.degrees(math.acos(min(1.0, abs(float(ax[2])))))
    spread = noise_sigma_spread(ps)
    sig = quad(SIGMA_MODEL["axis_tilt_deg"][1] / max(elong - 1.0, 0.05) * 0.5,
               math.degrees(math.atan2(spread, max(2.0 * l1, 0.01))))
    return ax, tilt, min(sig, 90.0), elong


# ----------------------------------------------------------------------------------------------- upper envelope
@dataclass
class Envelope:
    lo: np.ndarray  # xy of cell (0,0) corner
    cell: float
    z: np.ndarray  # (nx, ny) envelope height, nan = unobserved
    count: np.ndarray  # (nx, ny) points per cell
    sig: np.ndarray  # (nx, ny) mean per-point sigma in the cell

    def centers(self, ij: np.ndarray) -> np.ndarray:
        return self.lo + (np.asarray(ij, dtype=np.float64) + 0.5) * self.cell


def upper_envelope(ps: PointSet, cell: float = 0.01, *, min_count: int = 3, pad: int = 1) -> Envelope | None:
    P = ps.pts
    if len(P) < 20:
        return None
    lo = P[:, :2].min(0) - pad * cell
    idx = np.floor((P[:, :2] - lo) / cell).astype(np.int64)
    shp = idx.max(0) + 1 + pad
    if shp[0] * shp[1] > 400 * 400:
        return None
    key = idx[:, 0] * shp[1] + idx[:, 1]
    order = np.argsort(key, kind="stable")
    ks = key[order]
    zs = P[order, 2]
    ss = ps.sig[order]
    Z = np.full(int(shp[0] * shp[1]), np.nan)
    C = np.zeros(int(shp[0] * shp[1]), dtype=np.int64)
    S = np.zeros(int(shp[0] * shp[1]))
    uniq, start, cnt = np.unique(ks, return_index=True, return_counts=True)
    for u, s0, n in zip(uniq, start, cnt):
        C[u] = n
        if n < min_count:
            continue
        z = zs[s0:s0 + n]
        sg = float(np.mean(ss[s0:s0 + n]))
        band = max(0.005, 3.0 * sg)
        zt = z[z >= z.max() - band]
        Z[u] = float(np.median(zt))
        S[u] = sg
    return Envelope(lo=lo, cell=cell, z=Z.reshape(shp), count=C.reshape(shp), sig=S.reshape(shp))


def fill_depressions(z: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Water-level filling of a height grid (morphological reconstruction by erosion, from the border inward)."""
    h = np.where(known, z, np.nan)
    hmax = np.nanmax(h) if np.isfinite(h).any() else 0.0
    f = np.where(known, z, -np.inf)
    marker = np.full(z.shape, hmax + 1.0)
    border = np.zeros(z.shape, dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    # unknown cells outside the object: treat as "outside" (spill), i.e. border-connected unknown region
    outside_unknown = ~known
    lab, n = ndimage.label(outside_unknown)
    touching = set(np.unique(lab[border & outside_unknown]).tolist()) - {0}
    spill = np.isin(lab, list(touching)) if touching else np.zeros_like(known)
    marker[border | spill] = np.where(known, z, -np.inf)[border | spill]
    fz = np.where(np.isfinite(f), f, -np.inf)
    for _ in range(4 * max(z.shape)):
        er = ndimage.grey_erosion(marker, size=(3, 3), mode="nearest")
        new = np.maximum(er, fz)
        new[border | spill] = marker[border | spill]
        if np.array_equal(new, marker):
            break
        marker = new
    return marker


# ----------------------------------------------------------------------------------------------- top surface
def top_surfaces(ps: PointSet, *, cell: float = 0.01, max_planes: int = 4, min_count: int = 3) -> tuple[Envelope | None, list[dict[str, Any]]]:
    """Upward-facing planar patches of the upper envelope (sequential RANSAC), highest first."""
    env = upper_envelope(ps, cell, min_count=min_count)
    if env is None:
        return None, []
    known = np.isfinite(env.z)
    ij = np.argwhere(known)
    if len(ij) < 6:
        return env, []
    C = np.column_stack([env.centers(ij), env.z[known]])
    sg = env.sig[known]
    tau = max(0.006, 2.5 * float(np.median(sg)) if len(sg) else 0.006)
    remaining = np.ones(len(C), dtype=bool)
    out: list[dict[str, Any]] = []
    for k in range(max_planes):
        idx = np.nonzero(remaining)[0]
        if len(idx) < 6:
            break
        pl = ransac_plane(C[idx], tau, iters=250, seed=k, normal_pred=lambda n: abs(n[2]) >= 0.5, min_inl=6)
        if pl is None:
            break
        inl_idx = idx[pl.inliers]
        # keep the largest connected component of the inlier cells
        grid = np.zeros(env.z.shape, dtype=bool)
        grid[ij[inl_idx, 0], ij[inl_idx, 1]] = True
        lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
        if n > 1:
            sizes = ndimage.sum(grid, lab, range(1, n + 1))
            keep_lab = int(np.argmax(sizes)) + 1
            sel = lab[ij[inl_idx, 0], ij[inl_idx, 1]] == keep_lab
            inl_idx = inl_idx[sel]
        if len(inl_idx) < 6:
            remaining[idx[pl.inliers]] = False
            continue
        n_vec, c = fit_plane_lsq(C[inl_idx])
        if n_vec[2] < 0:
            n_vec = -n_vec
        r = (C[inl_idx] - c) @ n_vec
        rms = float(np.sqrt(np.mean(r * r)))
        # tilt of each half of the patch (split across its downhill direction, or its long axis when level): a curved
        # region (a bowl's floor running into its wall) fits one plane within the noise but its halves disagree
        halves = None
        Ci = C[inl_idx]
        dvec = n_vec[:2] if math.hypot(n_vec[0], n_vec[1]) > 0.05 else None
        if dvec is None and len(Ci) > 2:
            dvec = np.linalg.eigh(np.cov((Ci[:, :2] - Ci[:, :2].mean(0)).T))[1][:, 1]
        if dvec is not None and len(Ci) >= 8:
            u = (Ci[:, :2] - Ci[:, :2].mean(0)) @ (dvec / max(np.linalg.norm(dvec), 1e-9))
            lo_h, hi_h = Ci[u <= np.median(u)], Ci[u > np.median(u)]
            if len(lo_h) >= 4 and len(hi_h) >= 4:
                ta = []
                for Hh in (lo_h, hi_h):
                    nh, _ = fit_plane_lsq(Hh)
                    ta.append(math.degrees(math.acos(min(1.0, abs(float(nh[2]))))))
                halves = (ta[0], ta[1])
        cells_xy = C[inl_idx, :2]
        mid = cells_xy.mean(0)
        ev, vec = np.linalg.eigh(np.cov((cells_xy - mid).T)) if len(cells_xy) > 2 else (np.ones(2), np.eye(2))
        maj = vec[:, 1]
        pa = (cells_xy - mid) @ maj
        pb = (cells_xy - mid) @ np.array([-maj[1], maj[0]])
        out.append({
            "n": n_vec, "c": c, "rms": rms, "cells": inl_idx, "n_cells": int(len(inl_idx)),
            "pts_per_cell": float(np.mean(env.count[ij[inl_idx, 0], ij[inl_idx, 1]])),
            "tilt_deg": math.degrees(math.acos(min(1.0, float(n_vec[2])))),
            "extent": (float(np.ptp(pa)) + cell, float(np.ptp(pb)) + cell),
            "major": maj, "sig_cell": float(np.mean(sg[inl_idx])), "cell": cell, "halves_tilt": halves,
        })
        remaining[inl_idx] = False
        remaining[idx[pl.inliers]] = False
    out.sort(key=lambda d: -float(d["c"][2]))
    return env, out


def patch_curvature_tilt_deg(s: dict[str, Any]) -> float:
    """Tilt spread of a patch that is not flat (a bowl's inner wall fits a plane within the RANSAC band): the plane-fit
    residual beyond the depth noise, over the patch's short side, as an angle.  ~0 for a flat patch.  An arc of
    angle D across width E leaves rms ~ E*D/18; the term is D/3 (so that 2 sigma spans most of the arc)."""
    # residual expected from a flat patch: depth noise, and the envelope's cell quantisation on a sloped plane
    quant = 0.35 * float(s.get("cell", 0.01)) * math.tan(math.radians(min(float(s["tilt_deg"]), 80.0)))
    noise = math.hypot(0.7 * float(s.get("sig_cell", 0.0)), quant)
    excess = math.sqrt(max(0.0, float(s["rms"]) ** 2 - noise * noise))
    e = max(min(float(s["extent"][0]), float(s["extent"][1])), 0.02)
    t_rms = math.degrees(min(18.0 * excess / e, math.pi / 2)) / 3.0
    h = s.get("halves_tilt")
    t_split = 0.5 * abs(h[0] - h[1]) if h is not None else 0.0
    return max(t_rms, t_split)


def top_unseen(ps: PointSet, *, cell: float = 0.01, min_count: int = 3) -> tuple[float, int]:
    """(share of the footprint's cells with a measured top, number of unmeasured cells enclosed by measured ones).
    A depression can hide in the unmeasured cells (a bowl's near inner wall and floor, seen from one side)."""
    env = upper_envelope(ps, cell, min_count=min_count)
    if env is None:
        return 0.0, 0
    known = np.isfinite(env.z)
    if not known.any():
        return 0.0, 0
    lab_u, _ = ndimage.label(~known)
    border = set(np.unique(np.concatenate([lab_u[0], lab_u[-1], lab_u[:, 0], lab_u[:, -1]])).tolist()) - {0}
    enclosed = ~known & ~np.isin(lab_u, list(border))
    filled = known | enclosed
    # footprint = filled region plus its row-wise / column-wise spans (cheap convex-ish closure)
    rows = np.zeros_like(filled)
    for i in range(filled.shape[0]):
        j = np.nonzero(filled[i])[0]
        if len(j):
            rows[i, j.min():j.max() + 1] = True
    cols = np.zeros_like(filled)
    for j in range(filled.shape[1]):
        i = np.nonzero(filled[:, j])[0]
        if len(i):
            cols[i.min():i.max() + 1, j] = True
    foot = rows & cols
    return float(known.sum()) / max(1.0, float(foot.sum())), int((foot & ~known).sum())


# ----------------------------------------------------------------------------------------------- openings
def top_pocket(ps: PointSet, *, cell: float = 0.01, min_cells: int = 6, min_count: int = 3) -> dict[str, Any] | None:
    """Largest enclosed depression of the upper envelope (bowl, basket, open drawer seen from above)."""
    env = upper_envelope(ps, cell, min_count=min_count)
    if env is None:
        return None
    known = np.isfinite(env.z)
    if known.sum() < 12:
        return None
    filled = fill_depressions(env.z, known)
    sg = float(np.nanmedian(np.where(known, env.sig, np.nan))) if known.any() else 0.0
    thr = max(0.012, 4.0 * sg)
    depth = np.where(known, filled - env.z, 0.0)
    pocket = known & (depth > thr) & np.isfinite(filled)
    # unknown cells enclosed by the pocket (occluded floor) belong to it as well
    enclosed_unknown = ~known & np.isfinite(filled) & (filled < np.nanmax(np.where(known, env.z, np.nan)) + 1.0)
    lab_u, _ = ndimage.label(~known)
    border_labels = set(np.unique(np.concatenate([lab_u[0], lab_u[-1], lab_u[:, 0], lab_u[:, -1]])).tolist()) - {0}
    inner_unknown = ~known & ~np.isin(lab_u, list(border_labels))
    region = pocket | inner_unknown
    lab, n = ndimage.label(region, structure=np.ones((3, 3)))
    if n == 0:
        return None
    sizes = ndimage.sum(pocket, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    comp = lab == k
    comp_known = comp & known
    if comp_known.sum() < min_cells:
        return None
    ij = np.argwhere(comp)
    xy = env.centers(ij)
    rim = float(np.median(filled[comp_known]))
    floor_cells = env.z[comp_known]
    floor = float(np.percentile(floor_cells, 10))
    mid = xy.mean(0)
    ev, vec = np.linalg.eigh(np.cov((xy - mid).T)) if len(xy) > 2 else (np.ones(2), np.eye(2))
    maj = vec[:, 1]
    mnr = np.array([-maj[1], maj[0]])
    pa = (xy - mid) @ maj
    pb = (xy - mid) @ mnr
    a_lo, a_hi = float(pa.min()), float(pa.max())
    b_lo, b_hi = float(pb.min()), float(pb.max())
    centre_xy = mid + maj * 0.5 * (a_lo + a_hi) + mnr * 0.5 * (b_lo + b_hi)
    unknown_share = float((comp & ~known).sum()) / float(comp.sum())
    return {
        "centre": np.array([centre_xy[0], centre_xy[1], rim]), "rim_z": rim, "floor_z": floor,
        "len_major": a_hi - a_lo + cell, "len_minor": b_hi - b_lo + cell, "major": maj,
        "n_cells": int(comp.sum()), "n_known": int(comp_known.sum()), "unknown_share": unknown_share, "sig": sg,
        "cell": cell,
    }


def side_cavity(ps: PointSet, cam_pos: np.ndarray) -> dict[str, Any] | None:
    """Opening in a vertical face seen by the camera: points well behind the dominant camera-facing vertical plane."""
    P = ps.pts
    if len(P) < 80:
        return None
    sg = float(np.median(ps.sig)) if len(ps.sig) else 0.0
    tau = max(0.006, 2.5 * sg)
    sub = P[:: max(1, len(P) // 6000)]
    best = None
    remaining = np.ones(len(sub), dtype=bool)
    for k in range(3):
        idx = np.nonzero(remaining)[0]
        if len(idx) < 50:
            break
        pl = ransac_plane(sub[idx], tau, iters=300, seed=11 + k, normal_pred=lambda n: abs(n[2]) < 0.35, min_inl=40)
        if pl is None:
            break
        n = pl.n.copy()
        n[2] = 0.0
        n /= max(np.linalg.norm(n), 1e-9)
        if float((cam_pos - pl.p0) @ n) < 0:
            n = -n
        cnt = int(pl.inliers.sum())
        cand = Plane(n=n, p0=pl.p0, inliers=pl.inliers, rms=pl.rms)
        # prefer the plane with the most points BEHIND it inside its own extent (an opening), then the largest
        d_all = (P - cand.p0) @ cand.n
        lat = np.array([-n[1], n[0], 0.0])
        face = sub[idx][pl.inliers]
        u_face = (face - cand.p0) @ lat
        z_face = face[:, 2]
        u_lo, u_hi = np.percentile(u_face, [2, 98])
        z_lo, z_hi = np.percentile(z_face, [2, 98])
        u_all = (P - cand.p0) @ lat
        behind = (d_all < -max(0.02, 4.0 * sg)) & (u_all > u_lo) & (u_all < u_hi) & (P[:, 2] > z_lo) & (P[:, 2] < z_hi)
        score = int(behind.sum())
        if best is None or score > best[0]:
            best = (score, cand, behind, (u_lo, u_hi, z_lo, z_hi), lat, cnt)
        remaining[idx[pl.inliers]] = False
    if best is None:
        return None
    score, pl, behind, (u_lo, u_hi, z_lo, z_hi), lat, cnt = best
    if score < max(40, 0.03 * len(P)) or (z_hi - z_lo) < 0.05 or (u_hi - u_lo) < 0.05:
        return {"plane": pl, "n_behind": score, "opening": False}
    Q = P[behind]
    uq = (Q - pl.p0) @ lat
    a, b = np.percentile(uq, [2, 98])
    zl, zh = np.percentile(Q[:, 2], [2, 98])
    dq = -((Q - pl.p0) @ pl.n)
    d95 = float(np.percentile(dq, 95))
    far_share = float(np.mean(dq > 0.85 * d95))
    centre = pl.p0 + lat * 0.5 * (a + b)
    centre = np.array([centre[0], centre[1], 0.5 * (zl + zh)])
    if float(b - a) < 0.04 or float(zh - zl) < 0.03:
        return {"plane": pl, "n_behind": score, "opening": False}
    return {
        "plane": pl, "n_behind": score, "opening": True, "centre": centre, "width": float(b - a), "height": float(zh - zl),
        "depth": d95, "far_share": far_share, "normal": pl.n, "lat": lat, "face_u": (u_lo, u_hi), "face_z": (z_lo, z_hi),
    }


def side_openings(ps: PointSet, *, min_w: float = 0.06, min_h: float = 0.05) -> list[dict[str, Any]]:
    """Openings in vertical faces, found from where the camera rays ENTER the object's box.

    A visible point on a solid box lies on the box surface: its ray travels ~0 inside the box.  A point whose ray
    travels more than max(3 cm, 5 sigma) inside the box was seen THROUGH a hole in the face where the ray entered.
    Box axes: the dominant vertical plane of the object (else PCA).  Kept per entry face when: >= max(50, 4 %) such
    points, hole >= min_w x min_h on the face, and a ceiling: object material above >= 60 % of the ray midpoints
    (a cavity, not the open space in front of a set-back face).  Returns [{centre, normal, lat, width, height,
    depth, far_share, n_in}], depth = 95th pct of the inward distance of the seen-through points; far_share = 0
    when those farthest points are not a wall (z-span < 3 cm, e.g. the far end of the floor): depth is then only a
    lower bound."""
    P = ps.pts
    if len(P) < 120:
        return []
    C = ps.cam_pos
    sg = float(np.median(ps.sig)) if len(ps.sig) else 0.0
    sub = P[:: max(1, len(P) // 5000)]
    pl = ransac_plane(sub, max(0.006, 2.5 * sg), iters=250, seed=5, normal_pred=lambda n: abs(n[2]) < 0.35, min_inl=40)
    if pl is not None:
        a = np.array([pl.n[0], pl.n[1], 0.0])
    else:
        xy = P[:, :2] - np.median(P[:, :2], axis=0)
        ev, vec = np.linalg.eigh(np.cov(xy.T))
        a = np.array([vec[0, 1], vec[1, 1], 0.0])
    a /= max(np.linalg.norm(a), 1e-9)
    b = np.array([-a[1], a[0], 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    Rl = np.stack([a, b, ez])  # rows: local axes
    o = np.median(P, axis=0)
    L = (P - o) @ Rl.T
    Lc = (C - o) @ Rl.T
    lo = np.array([np.percentile(L[:, 0], 2), np.percentile(L[:, 1], 2), np.percentile(L[:, 2], 1)])
    hi = np.array([np.percentile(L[:, 0], 98), np.percentile(L[:, 1], 98), np.percentile(L[:, 2], 99)])
    D = L - Lc
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo[None] - Lc) / D
        t2 = (hi[None] - Lc) / D
    tmin = np.where(np.isfinite(t1), np.minimum(t1, t2), -np.inf)
    t_enter = tmin.max(axis=1)
    face_ax = tmin.argmax(axis=1)
    face_sign = np.where(D[np.arange(len(D)), face_ax] > 0, -1, 1)  # ray moving +axis enters through the low face (-1)
    rng_ = np.linalg.norm(D, axis=1)
    travel = (1.0 - np.clip(t_enter, 0.0, 1.0)) * rng_
    m = max(0.03, 5.0 * sg)
    inner = (travel > m) & (t_enter > 0.0) & (t_enter < 1.0)
    out: list[dict[str, Any]] = []
    tree = cKDTree(P[:, :2])
    for ax in (0, 1):
        for sgn in (-1, 1):
            sel = inner & (face_ax == ax) & (face_sign == sgn)
            n_in = int(sel.sum())
            if n_in < max(50, 0.04 * len(P)):
                continue
            E = Lc[sel] + t_enter[sel][:, None] * D[sel]  # entry points (local)
            Pin = L[sel]
            mid = 0.5 * (E + Pin)
            mid_w = mid @ Rl + o
            hits = tree.query_ball_point(mid_w[:, :2], r=0.015)
            ceil = np.array([bool(len(h)) and float(P[h, 2].max()) > float(z) + 0.01 for h, z in zip(hits, mid_w[:, 2])])
            if ceil.mean() < 0.6:
                continue
            uax = 1 - ax
            u_lo, u_hi = np.percentile(E[:, uax], [2, 98])
            z_lo, z_hi = np.percentile(E[:, 2], [2, 98])
            u_pad, z_pad = 0.02 * (u_hi - u_lo), 0.02 * (z_hi - z_lo)
            u_lo, u_hi, z_lo, z_hi = u_lo - u_pad, u_hi + u_pad, z_lo - z_pad, z_hi + z_pad
            if (u_hi - u_lo) < min_w or (z_hi - z_lo) < min_h:
                continue
            if float(np.percentile((hi[ax] if sgn > 0 else lo[ax]) * sgn - Pin[:, ax] * sgn, 95)) < 0.05:
                continue  # shallower than 5 cm: a recess (e.g. behind a door handle), not a cavity
            face_c = hi[ax] if sgn > 0 else lo[ax]
            inward = (face_c - Pin[:, ax]) * sgn
            d95 = float(np.percentile(inward, 95))
            far = Pin[inward > 0.85 * d95]
            wall = len(far) >= 10 and float(np.ptp(np.percentile(far[:, 2], [5, 95]))) >= 0.03
            cl = np.zeros(3)
            cl[ax] = face_c
            cl[uax] = 0.5 * (u_lo + u_hi)
            cl[2] = 0.5 * (z_lo + z_hi)
            n_out = sgn * Rl[ax]
            out.append({"centre": cl @ Rl + o, "normal": n_out, "lat": Rl[uax], "width": float(u_hi - u_lo),
                        "height": float(z_hi - z_lo), "depth": d95,
                        "far_share": float(np.mean(inward > 0.85 * d95)) if wall else 0.0,
                        "n_in": n_in, "ceiling": float(ceil.mean())})
    return out


# ----------------------------------------------------------------------------------------------- rigid registration
def icp_rigid(src: np.ndarray, dst: np.ndarray, R0: np.ndarray, t0: np.ndarray, *, iters: int = 40,
              trim: float = 0.8, max_d: float = 0.05) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Trimmed point-to-point ICP src -> dst. Returns (R, t, rms_m, n_inliers)."""
    tree = cKDTree(dst)
    R, t = R0.copy(), t0.copy()
    rms, n_in = float("inf"), 0
    for it in range(iters):
        S = src @ R.T + t
        d, j = tree.query(S, distance_upper_bound=max_d)
        ok = np.isfinite(d)
        if ok.sum() < 10:
            return R, t, float("inf"), int(ok.sum())
        dd = d[ok]
        cut = np.quantile(dd, trim)
        sel = np.nonzero(ok)[0][dd <= cut]
        A = src[sel]
        B = dst[j[sel]]
        ca, cb = A.mean(0), B.mean(0)
        H = (A - ca).T @ (B - cb)
        U, _, Vt = np.linalg.svd(H)
        Dm = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        Rn = Vt.T @ Dm @ U.T
        tn = cb - Rn @ ca
        new_rms = float(np.sqrt(np.mean(np.sum((A @ Rn.T + tn - B) ** 2, axis=1))))
        conv = abs(rms - new_rms) < 1e-6
        R, t, rms, n_in = Rn, tn, new_rms, len(sel)
        if conv:
            break
        max_d = max(0.01, min(max_d, 4.0 * rms + 0.004))
    return R, t, rms, n_in


def rot_about(axis: np.ndarray, ang_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang_rad) * K + (1 - math.cos(ang_rad)) * (K @ K)


def rotation_axis_angle(R: np.ndarray) -> tuple[np.ndarray, float]:
    ang = math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0)))
    if ang < 1e-6:
        return np.array([0.0, 0.0, 1.0]), 0.0
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(ax))
    if n < 1e-9:  # ~180 deg
        w, v = np.linalg.eigh((R + np.eye(3)) / 2.0)
        ax = v[:, -1]
    else:
        ax = ax / n
    return ax, ang


# ----------------------------------------------------------------------------------------------- footprints
def convex_hull_xy(xy: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull

    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 3:
        return xy
    try:
        h = ConvexHull(xy)
        return xy[h.vertices]
    except Exception:  # noqa: BLE001
        return xy


def points_in_polygon(xy: np.ndarray, poly: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Inside test for a convex polygon (CCW from ConvexHull), with an outward (margin>0) or inward offset."""
    xy = np.asarray(xy, dtype=np.float64)
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 3:
        return np.zeros(len(xy), dtype=bool)
    inside = np.ones(len(xy), dtype=bool)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        nrm = np.array([e[1], -e[0]]) / max(np.linalg.norm(e), 1e-12)  # outward for CCW
        inside &= ((xy - a) @ nrm) <= margin
    return inside
