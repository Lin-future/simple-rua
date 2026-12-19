"""Depth cleaning shared by perception and the measurement core.

`clean_frame(frame)` returns, once per frame (cached on the frame object):
  - `valid`   : pixels whose depth can be used for geometry: finite, in range, not robot (fk-render mask dilated by
                a margin that grows with the extrinsic misalignment), not a flying / depth-discontinuity pixel (M3),
                not an isolated speckle.
  - `sigma`   : per-pixel axial 1-sigma (metres) from the frame's capability flags, sigma(z) = a + b z^2.
  - `caps`    : the frame's `FrameCaps`.

M3, edge-aware flying-pixel filter: a pixel is dropped when it touches an adjacent-pixel depth jump larger than
`max(jump_min_m, k_jump * sigma(z))`.  A flying pixel sits at fraction t of a depth gap G, so one of its two adjacent
differences is >= G/2; real discontinuities are dropped with a 1-px band on each side (the boundary is the least
reliable place anyway).  Smooth slopes (table at a grazing angle) have small adjacent differences and survive.

M2, multi-frame median: `fuse_median(frames)` builds one frame from n renders of a static scene: per-pixel median
over the frames where that pixel is valid (needs >= ceil(n/2) valid samples).  The fused frame's caps carry
`n_fused` and a reduced sigma that keeps the static (fixed-pattern) share of the variance un-reduced:
sigma_fused^2 = sigma^2 * (s + (1 - s) * (pi/2) / n),  s = caps.depth_static_frac.

Estimated depth (M5): frames with `depth_source == "estimated"` are cleaned the same way but flagged; the measurement
core uses their points only as soft evidence (coverage / soft obstacles), never for cm-level offsets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

import cv2
import numpy as np

from simple_rua.envs.sensor_model import FrameCaps, frame_caps, tag_frame

DEPTH_NEAR_M = 0.02
DEPTH_FAR_M = 5.0
JUMP_MIN_M = 0.008
K_JUMP = 4.0
ROBOT_MARGIN_BASE_PX = 3
CLEAN_ATTR = "_srua_clean"


@dataclass
class CleanDepth:
    valid: np.ndarray  # (H, W) bool
    depth: np.ndarray  # (H, W) float32, 0 where invalid
    sigma: np.ndarray  # (H, W) float32 axial 1-sigma (m), 0 where invalid
    caps: FrameCaps
    robot: np.ndarray  # (H, W) bool, dilated robot mask actually excluded
    n_flying: int
    n_speckle: int
    robot_margin_px: int

    @property
    def is_estimated(self) -> bool:
        return self.caps.depth_source == "estimated"


def robot_margin_px(frame: Any, caps: FrameCaps, z_typ_m: float = 1.0) -> int:
    """Robot-mask dilation that covers the fk-render misalignment caused by the extrinsic error."""
    shift = float(frame.fx) * (math.radians(caps.extrinsic_sigma_deg) + caps.extrinsic_sigma_mm / 1000.0 / max(z_typ_m, 0.2))
    return int(ROBOT_MARGIN_BASE_PX + math.ceil(1.3 * shift))


def jump_threshold_m(sigma_m: np.ndarray, *, n_fused: int = 1) -> np.ndarray:
    return np.maximum(JUMP_MIN_M, K_JUMP * sigma_m)


def clean_frame(frame: Any, *, force: bool = False) -> CleanDepth:
    cached = getattr(frame, CLEAN_ATTR, None)
    if cached is not None and not force:
        return cached
    caps = frame_caps(frame)
    d = np.asarray(frame.depth_native_m, dtype=np.float32)
    h, w = d.shape
    valid = np.isfinite(d) & (d > DEPTH_NEAR_M) & (d < DEPTH_FAR_M)
    robot = np.zeros((h, w), dtype=bool)
    margin = robot_margin_px(frame, caps)
    if frame.robot_mask_native is not None:
        rm = np.asarray(frame.robot_mask_native, dtype=bool)
        if rm.shape == d.shape and rm.any():
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
            robot = cv2.dilate(rm.astype(np.uint8), k).astype(bool)
    dz = np.where(valid, d, 0.0).astype(np.float32)
    sigma = np.where(valid, caps.sigma_z(dz), 0.0).astype(np.float32)
    thr = jump_threshold_m(sigma).astype(np.float32)

    # adjacent-pixel jumps between two valid pixels
    jump = np.zeros((h, w), dtype=bool)
    both_x = valid[:, 1:] & valid[:, :-1]
    dx = np.abs(dz[:, 1:] - dz[:, :-1])
    tx = np.maximum(thr[:, 1:], thr[:, :-1])
    jx = both_x & (dx > tx)
    jump[:, 1:] |= jx
    jump[:, :-1] |= jx
    both_y = valid[1:, :] & valid[:-1, :]
    dy = np.abs(dz[1:, :] - dz[:-1, :])
    ty = np.maximum(thr[1:, :], thr[:-1, :])
    jy = both_y & (dy > ty)
    jump[1:, :] |= jy
    jump[:-1, :] |= jy
    flying = cv2.dilate(jump.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & valid

    # isolated speckles: fewer than 3 valid 8-neighbours (dark-surface dropout leaves salt-and-pepper islands)
    nb = cv2.filter2D(valid.astype(np.uint8), cv2.CV_16S, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - valid.astype(np.int16)
    speckle = valid & (nb < 3)
    keep = valid & ~flying & ~speckle & ~robot
    out = CleanDepth(
        valid=keep,
        depth=np.where(keep, dz, 0.0).astype(np.float32),
        sigma=np.where(keep, sigma, 0.0).astype(np.float32),
        caps=caps,
        robot=robot,
        n_flying=int(flying.sum()),
        n_speckle=int(speckle.sum()),
        robot_margin_px=margin,
    )
    try:
        object.__setattr__(frame, CLEAN_ATTR, out)
    except Exception:  # noqa: BLE001
        pass
    return out


def fused_sigma_factor(caps: FrameCaps, n: int) -> float:
    s = float(caps.depth_static_frac)
    return math.sqrt(s + (1.0 - s) * (math.pi / 2.0) / max(1, n)) if n > 1 else 1.0


def fuse_median(frames: Sequence[Any]) -> Any:
    """Per-pixel median of n renders of a static scene (M2).  Returns a new CameraFrame with fused caps."""
    frames = list(frames)
    if len(frames) == 1:
        return frames[0]
    base = frames[-1]
    caps = frame_caps(base)
    if caps.depth_source == "none":
        return base
    stack = np.stack([np.asarray(f.depth_native_m, dtype=np.float32) for f in frames], axis=0)
    ok = np.isfinite(stack) & (stack > DEPTH_NEAR_M) & (stack < DEPTH_FAR_M)
    n_ok = ok.sum(axis=0)
    st = np.where(ok, stack, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(st, axis=0)
    need = int(math.ceil(len(frames) / 2.0))
    fused = np.where((n_ok >= need) & np.isfinite(med), med, 0.0).astype(np.float32)
    fac = fused_sigma_factor(caps, len(frames))
    new_caps = replace(caps, depth_sigma_a_m=caps.depth_sigma_a_m * fac, depth_sigma_b_per_m=caps.depth_sigma_b_per_m * fac,
                       n_fused=len(frames))
    # the robot mask: union over the burst (the arm is static, but be conservative)
    rm = None
    if base.robot_mask_native is not None:
        rm = np.zeros_like(np.asarray(base.robot_mask_native, dtype=bool))
        for f in frames:
            if f.robot_mask_native is not None:
                rm |= np.asarray(f.robot_mask_native, dtype=bool)
    new = replace(base, depth_native_m=fused, robot_mask_native=rm)
    tag_frame(new, new_caps)
    return new


def backproject(frame: Any, xs: np.ndarray, ys: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Pixels + optical depth -> robot-frame metres (MuJoCo/OpenGL camera convention, like perception.engine)."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    local = np.stack([(xs - frame.cx) / frame.fx * d, -(ys - frame.cy) / frame.fy * d, -d], axis=-1)
    T = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
    return local @ T[:3, :3].T + T[:3, 3]


def project(frame: Any, pts_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P = np.asarray(pts_m, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
    loc = (P - T[:3, 3]) @ T[:3, :3]
    dep = -loc[:, 2]
    sd = np.where(np.abs(dep) > 1e-9, dep, 1e-9)
    u = frame.cx + frame.fx * loc[:, 0] / sd
    v = frame.cy - frame.fy * loc[:, 1] / sd
    return np.stack([u, v], axis=1), dep


def pixel_ray(frame: Any, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """(origin, unit direction) in robot frame of the ray through native pixel (x, y)."""
    T = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
    loc = np.array([(x - frame.cx) / frame.fx, -(y - frame.cy) / frame.fy, -1.0])
    dvec = T[:3, :3] @ loc
    return T[:3, 3].copy(), dvec / np.linalg.norm(dvec)
