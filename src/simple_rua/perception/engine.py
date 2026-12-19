"""Layer 2 Perception Engine (`PerceptionEngine`).

Key guarantees:
  - Runs SAM3 (`http://...` client, plus `sam3_url="mock://geom"` strictly for unit tests) directly on
    **native `1024x1024` RGB + `1024x1024` Depth**.
  - Back-projects clean 3D object point clouds (filtering `robot_mask_native` and table plane bleed) to
    compute `center_cm`, `size_cm`, `yaw_deg`, `tilt_deg`, `support_z_m`, and `box_norm_1000`.
  - Labels come strictly from visual query phrases + SAM3 confidence (e.g. `mug (0.82)`), NEVER from
    simulator `body_name`. Supports `anonymous_labels: bool = False` for R0 paired comparisons.
  - Deterministic episode-shuffled IDs derived from `(task, seed)` (shuffled in BOTH training and evaluation)
    that remain **stable across all subsequent `perceive` and `hover_look` calls** in the episode.
  - `zoom` crops the cached **native `1024x1024` frame** directly at 0 steps with zero simulator re-render.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image

from simple_rua.envs.base import EnvAdapter, downsample_rgb_to_png, encode_rgb_png, pose_from_xyz_rpy
from simple_rua.harness.types import CameraFrame, ImagePayload, OpeningObservation, PerceivedObject, ToolReceipt
from simple_rua.envs.sensor_model import frame_caps
from simple_rua.perception.depth_clean import clean_frame
from simple_rua.perception.som import deepest_interior_point, render_som_image

WORKSPACE_BOUNDS_M: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
    (0.15, 1.12),
    (-0.70, 0.70),
    (-0.05, 0.75),
)

_STOP_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "it",
        "its",
        "both",
        "then",
        "them",
        "on",
        "in",
        "into",
        "of",
        "to",
        "from",
        "with",
        "next",
        "between",
        "at",
        "top",
        "bottom",
        "left",
        "right",
        "front",
        "back",
        "middle",
        "center",
        "centre",
        "layer",
        "table",
        "and",
        "is",
        "are",
        "inside",
        "onto",
        "near",
        "under",
        "over",
        "side",
        "up",
        "down",
    }
)
_VERB_WORDS = frozenset(
    {"pick", "place", "put", "turn", "close", "open", "push", "pull", "move", "take", "grab", "set", "stack", "slide"}
)
_COLOR_WORDS = (
    "yellow",
    "white",
    "black",
    "red",
    "blue",
    "green",
    "brown",
    "grey",
    "gray",
    "orange",
    "pink",
    "purple",
    "silver",
    "wooden",
    "cream",
)


def extract_visual_phrases(instruction: str) -> list[str]:
    """Extract candidate visual noun phrases from natural-language task `instruction` (pure text, zero GT)."""
    t = re.sub(r"[^a-z0-9 ]", " ", str(instruction or "").lower())
    color_pat = "|".join(_COLOR_WORDS)
    t = re.sub(rf"\b({color_pat}) and ({color_pat})\b", r"\1_and_\2", t)
    clauses = re.split(
        r"\b(?:put|place|pick up|pick|turn on|turn off|turn|close|open|push|pull|on|in|into|of|from|"
        r"next to|between|and|it|then|onto|inside)\b",
        t,
    )
    phrases: list[str] = []
    for cl in clauses:
        words = [w for w in cl.split() if w not in _STOP_WORDS and w not in _VERB_WORDS]
        if not words:
            continue
        last = words[-1]
        if last.endswith("s") and not last.endswith("ss") and len(last) > 3 and last not in ("cookies", "glasses"):
            words[-1] = last[:-1]
        phrase = " ".join(words).replace("_and_", " and ").strip()
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    return phrases


def phrase_variants(phrase: str) -> list[str]:
    """Generate progressive head-noun fallbacks (`'akita black bowl'` -> `['akita black bowl', 'black bowl', 'bowl']`)."""
    words = phrase.split()
    out = [phrase]
    if " and " not in phrase:
        for k in range(1, len(words)):
            sub = " ".join(words[k:])
            if sub and sub not in out:
                out.append(sub)
    return out


@dataclass
class _RawSeg:
    mask: np.ndarray  # (H, W) bool
    score: float
    box_px: tuple[int, int, int, int]
    area: int


class _Sam3HttpClient:
    """Thread-safe HTTP client for `services/sam3_server.py` (`trust_env=False`, SHA-256 frame upload cache)."""

    def __init__(self, url: str, timeout_s: float = 30.0, remember: int = 256) -> None:
        self.url = str(url).rstrip("/")
        self._http = httpx.Client(base_url=self.url, timeout=float(timeout_s), trust_env=False)
        self._known: OrderedDict[str, None] = OrderedDict()
        self._remember = max(16, int(remember))
        self._lock = threading.Lock()

    @staticmethod
    def compute_image_id(rgb: np.ndarray) -> str:
        h, w = rgb.shape[:2]
        digest = hashlib.sha256(b"%dx%d:" % (h, w))
        digest.update(memoryview(np.ascontiguousarray(rgb)).cast("B"))
        return digest.hexdigest()

    def health(self) -> dict[str, Any]:
        resp = self._http.get("/health")
        resp.raise_for_status()
        return dict(resp.json())

    def _has_cached(self, key: str) -> bool:
        with self._lock:
            if key in self._known:
                self._known.move_to_end(key)
                return True
            return False

    def _mark_cached(self, key: str) -> None:
        with self._lock:
            self._known[key] = None
            while len(self._known) > self._remember:
                self._known.popitem(last=False)

    def _forget(self, key: str) -> None:
        with self._lock:
            self._known.pop(key, None)

    def _upload(self, rgb: np.ndarray, key: str) -> None:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        body = {
            "rgb_b64": base64.b64encode(memoryview(arr).cast("B")).decode("ascii"),
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
        }
        resp = self._http.post("/image", json=body)
        if resp.status_code == 503:
            time.sleep(0.5)
            resp = self._http.post("/image", json=body)
        if resp.status_code != 200:
            raise RuntimeError(f"SAM3 /image upload failed ({resp.status_code}): {resp.text[:240]}")
        data = resp.json()
        if data.get("image_id") != key:
            raise RuntimeError(f"SAM3 image_id mismatch: got {data.get('image_id')!r}, expected {key!r}")
        self._mark_cached(key)

    def segment(
        self,
        rgb: np.ndarray,
        *,
        text: str | None = None,
        points_px: Sequence[tuple[float, float]] | None = None,
        point_labels: Sequence[int] | None = None,
        box_px: Sequence[float] | None = None,
        multimask: bool | None = None,
        max_masks: int = 8,
        min_score: float = 0.0,
    ) -> list[_RawSeg]:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        key = self.compute_image_id(arr)
        if not self._has_cached(key):
            self._upload(arr, key)

        body: dict[str, Any] = {
            "image_id": key,
            "max_masks": int(max_masks),
            "min_score": float(min_score),
        }
        if text is not None:
            body["text"] = str(text).strip()
        else:
            if points_px is not None:
                pts_clamped = [
                    [float(np.clip(p[0], 0.0, w - 1.0)), float(np.clip(p[1], 0.0, h - 1.0))]
                    for p in points_px
                ]
                body["points"] = pts_clamped
                body["labels"] = [int(v) for v in point_labels] if point_labels is not None else [1] * len(pts_clamped)
            if box_px is not None:
                b = [float(v) for v in box_px]
                x0 = max(0.0, min(w - 2.0, min(b[0], b[2])))
                y0 = max(0.0, min(h - 2.0, min(b[1], b[3])))
                x1 = max(x0 + 1.0, min(w - 1.0, max(b[0], b[2])))
                y1 = max(y0 + 1.0, min(h - 1.0, max(b[1], b[3])))
                body["box"] = [x0, y0, x1, y1]
            if multimask is not None:
                body["multimask"] = bool(multimask)

        resp = self._http.post("/segment", json=body)
        if resp.status_code == 404:
            self._forget(key)
            self._upload(arr, key)
            resp = self._http.post("/segment", json=body)
        elif resp.status_code == 503:
            time.sleep(0.5)
            resp = self._http.post("/segment", json=body)
        if resp.status_code != 200:
            raise RuntimeError(f"SAM3 /segment failed ({resp.status_code}): {resp.text[:240]}")

        data = resp.json()
        out: list[_RawSeg] = []
        for m in data.get("masks") or []:
            with Image.open(io.BytesIO(base64.b64decode(m["png_b64"]))) as im:
                mask = np.asarray(im.convert("L")) > 0
            if mask.shape != (h, w):
                continue
            bx = tuple(int(v) for v in m["box"])
            out.append(
                _RawSeg(
                    mask=mask,
                    score=float(m["score"]),
                    box_px=(bx[0], bx[1], bx[2], bx[3]),
                    area=int(m.get("area", mask.sum())),
                )
            )
        return out

    def close(self) -> None:
        self._http.close()


# ---------------------------------------------------------------------------
# Pure 3D RGB-D Geometry Helpers on Native 1024x1024 CameraFrames
# ---------------------------------------------------------------------------


def backproject_pixels(frame: CameraFrame, xs: np.ndarray, ys: np.ndarray, depths_m: np.ndarray) -> np.ndarray:
    """Back-project pixel coordinates `(xs, ys)` and optical-axis `depths_m` into robot world frame (meters)."""
    local = np.stack(
        [
            (xs - frame.cx) / frame.fx * depths_m,
            -(ys - frame.cy) / frame.fy * depths_m,
            -depths_m,
        ],
        axis=1,
    )
    pose = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
    return local @ pose[:3, :3].T + pose[:3, 3]


def project_world_points(frame: CameraFrame, points_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project `(N, 3)` world points (meters) into `frame` pixel coordinates `(N, 2)` and depths `(N,)`."""
    pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 3)
    pose = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
    local = (pts - pose[:3, 3]) @ pose[:3, :3]
    depth = -local[:, 2]
    safe_d = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    px = frame.fx * local[:, 0] / safe_d + frame.cx
    py = -frame.fy * local[:, 1] / safe_d + frame.cy
    return np.stack([px, py], axis=1), depth


def _valid_non_robot_mask(frame: CameraFrame) -> np.ndarray:
    """v2: cleaned validity (range, fk-render robot mask + misalignment margin, M3 flying-pixel / speckle filter)."""
    return clean_frame(frame).valid


def _in_workspace(pts_m: np.ndarray) -> np.ndarray:
    (x0, x1), (y0, y1), (z0, z1) = WORKSPACE_BOUNDS_M
    return (
        (pts_m[:, 0] >= x0)
        & (pts_m[:, 0] <= x1)
        & (pts_m[:, 1] >= y0)
        & (pts_m[:, 1] <= y1)
        & (pts_m[:, 2] >= z0)
        & (pts_m[:, 2] <= z1)
    )


def estimate_table_plane_z_m(frame: CameraFrame, stride: int = 8) -> float:
    """Estimate dominant level workspace table plane height `z` (meters) from `frame`."""
    valid = _valid_non_robot_mask(frame)[::stride, ::stride]
    ys_s, xs_s = np.nonzero(valid)
    if len(xs_s) < 60:
        return 0.0
    xs = xs_s.astype(np.float64) * stride
    ys = ys_s.astype(np.float64) * stride
    d = np.asarray(frame.depth_native_m, dtype=np.float64)[ys_s * stride, xs_s * stride]
    pts = backproject_pixels(frame, xs, ys, d)
    ws = pts[_in_workspace(pts)]
    band = ws[(ws[:, 2] >= -0.04) & (ws[:, 2] <= 0.08)]
    if len(band) < 40:
        return float(np.percentile(ws[:, 2], 15)) if len(ws) >= 20 else 0.0
    # 4mm histogram mode over [-4 cm, +8 cm] isolates the table surface cleanly
    edges = np.arange(-0.04, 0.085, 0.004)
    hist, edges = np.histogram(band[:, 2], bins=edges)
    best_k = int(np.argmax(hist))
    lo, hi = edges[max(0, best_k - 1)], edges[min(len(edges) - 1, best_k + 2)]
    in_peak = band[(band[:, 2] >= lo) & (band[:, 2] <= hi), 2]
    return float(np.median(in_peak)) if len(in_peak) else float(np.median(band[:, 2]))


def _estimate_support_z_m(frame: CameraFrame, mask: np.ndarray, obj_low_z: float, table_z_m: float) -> float:
    """Estimate local support height directly beneath `mask` from surrounding ring pixels."""
    m_u8 = mask.astype(np.uint8)
    near = cv2.dilate(m_u8, np.ones((7, 7), np.uint8)).astype(bool)
    far = cv2.dilate(m_u8, np.ones((23, 23), np.uint8)).astype(bool)
    ring = far & ~near & _valid_non_robot_mask(frame)
    ys, xs = np.nonzero(ring)
    if len(xs) >= 40:
        if len(xs) > 4000:
            step = max(1, len(xs) // 4000)
            xs, ys = xs[::step], ys[::step]
        d = np.asarray(frame.depth_native_m, dtype=np.float64)[ys, xs]
        r_pts = backproject_pixels(frame, xs.astype(np.float64), ys.astype(np.float64), d)
        z = r_pts[:, 2]
        z = z[np.isfinite(z) & (z <= obj_low_z + 0.015) & (z >= obj_low_z - 0.30)]
        if len(z) >= 30:
            edges = np.arange(float(z.min()) - 0.004, float(z.max()) + 0.008, 0.004)
            if len(edges) >= 2:
                hist, edges = np.histogram(z, bins=edges)
                sm = hist + np.r_[hist[1:], 0] + np.r_[0, hist[:-1]]
                good = np.nonzero(sm >= max(25, 0.15 * float(sm.max())))[0]
                if len(good):
                    k = int(good[-1])
                    lo, hi = edges[max(0, k - 1)], edges[min(len(edges) - 1, k + 2)]
                    band = z[(z >= lo) & (z <= hi)]
                    if len(band):
                        return round(float(np.median(band)), 4)
    return round(float(min(obj_low_z, max(table_z_m, -0.04))), 4)


def _compute_surface_tilt_deg(pts_m: np.ndarray, size_cm: tuple[float, float, float]) -> float:
    """Estimate support surface tilt in degrees from level (`0` = level, `~31` on sloped wine rack).

    Uses a 1.5 cm XY upper-envelope grid + RANSAC plane fit so vertical side walls of boxes/cabinets
    never masquerade as tilted support surfaces, while genuinely sloped cradles (`>15 deg`) are measured accurately.
    """
    if len(pts_m) < 60:
        return 0.0
    max_span_cm = max(size_cm[0], size_cm[1])
    if max_span_cm >= 13.5:
        # Crop outer 8% XY border to ignore vertical side walls / outer legs
        x_lo, x_hi = np.percentile(pts_m[:, 0], [8.0, 92.0])
        y_lo, y_hi = np.percentile(pts_m[:, 1], [8.0, 92.0])
        inner = pts_m[
            (pts_m[:, 0] >= x_lo)
            & (pts_m[:, 0] <= x_hi)
            & (pts_m[:, 1] >= y_lo)
            & (pts_m[:, 1] <= y_hi)
        ]
        if len(inner) >= 50:
            cell = 0.015  # 1.5 cm grid
            gx = np.floor((inner[:, 0] - x_lo) / cell).astype(np.int32)
            gy = np.floor((inner[:, 1] - y_lo) / cell).astype(np.int32)
            keys = gx * 4096 + gy
            order = np.argsort(keys)
            keys_s = keys[order]
            inner_s = inner[order]
            uniq, idx_start, counts = np.unique(keys_s, return_index=True, return_counts=True)
            env_pts: list[np.ndarray] = []
            for start, cnt in zip(idx_start, counts):
                if cnt < 2:
                    continue
                chunk = inner_s[start : start + cnt]
                z_top = float(np.percentile(chunk[:, 2], 85.0))
                env_pts.append(np.array([float(chunk[:, 0].mean()), float(chunk[:, 1].mean()), z_top]))
            if len(env_pts) >= 9:
                E = np.asarray(env_pts, dtype=np.float64)
                rng = np.random.default_rng(0)
                n_e = len(E)
                idx_a = rng.integers(0, n_e, 180)
                idx_b = rng.integers(0, n_e, 180)
                idx_c = rng.integers(0, n_e, 180)
                normals = np.cross(E[idx_b] - E[idx_a], E[idx_c] - E[idx_a])
                norms = np.linalg.norm(normals, axis=1)
                valid_n = norms > 1e-7
                if np.any(valid_n):
                    normals = normals[valid_n] / norms[valid_n, None]
                    origins = E[idx_a][valid_n]
                    normals = np.where(normals[:, 2:3] < 0, -normals, normals)
                    # Reject vertical wall planes (must be <= 60 deg from level: nz >= 0.5)
                    plausible = normals[:, 2] >= 0.50
                    if np.any(plausible):
                        normals = normals[plausible]
                        origins = origins[plausible]
                        dists = np.abs(E @ normals.T - np.sum(origins * normals, axis=1))
                        inliers = dists <= 0.012
                        counts_in = np.count_nonzero(inliers, axis=0)
                        best_j = int(np.argmax(counts_in))
                        if counts_in[best_j] >= max(7, int(0.45 * n_e)):
                            inl_pts = E[inliers[:, best_j]]
                            mid = inl_pts.mean(axis=0)
                            _, _, vt = np.linalg.svd(inl_pts - mid, full_matrices=False)
                            n_ref = vt[2]
                            if n_ref[2] < 0:
                                n_ref = -n_ref
                            if n_ref[2] >= 0.50:
                                tilt = math.degrees(math.acos(min(1.0, float(n_ref[2]))))
                                return round(tilt if tilt >= 3.0 else 0.0, 1)
        return 0.0

    # Small tall object: check if its 3D major axis is noticeably tilted from vertical
    if size_cm[2] > 1.4 * max(size_cm[0], size_cm[1], 1.0):
        centered = pts_m - np.median(pts_m, axis=0)
        cov = np.cov(centered.T)
        vals, vecs = np.linalg.eigh(cov)
        v_maj = vecs[:, int(np.argmax(vals))]
        tilt = math.degrees(math.acos(min(1.0, abs(float(v_maj[2])))))
        if 4.0 <= tilt <= 55.0:
            return round(tilt, 1)
    return 0.0


def _yaw_closing_along_minor(minor_xy: np.ndarray, length_m: float, width_m: float) -> float:
    """Top-down grasp yaw in (-90, 90] deg closing across `minor_xy` (`0` for round footprints)."""
    if width_m <= 1e-6 or (length_m / width_m) < 1.15:
        return 0.0
    yaw = math.degrees(math.atan2(-float(minor_xy[0]), float(minor_xy[1])))
    while yaw <= -90.0:
        yaw += 180.0
    while yaw > 90.0:
        yaw -= 180.0
    return round(yaw, 1)


def measure_mask_3d(
    frame: CameraFrame,
    mask: np.ndarray,
    *,
    label: str,
    score: float,
    table_z_m: float,
    min_points: int = 35,
) -> PerceivedObject | None:
    """Back-project a native `(H, W)` mask on `frame` into a clean `PerceivedObject` (or `None` if invalid)."""
    m_bool = np.asarray(mask, dtype=bool)
    h, w = m_bool.shape
    area = int(m_bool.sum())
    if area < min_points or area > int(0.75 * h * w):
        return None

    valid_nr = _valid_non_robot_mask(frame)
    # Reject masks that sit predominantly on the robot arm
    if frame.robot_mask_native is not None:
        robot_overlap = int(np.count_nonzero(m_bool & np.asarray(frame.robot_mask_native, dtype=bool)))
        if robot_overlap > 0.55 * area and score < 0.65:
            return None

    # M1 (v2): erode the SAM3 mask ITSELF (2 px at 1024^2, strips mask-boundary bleed), THEN intersect with valid
    # depth.  v1 intersected first and eroded the intersection, so i.i.d. dark-surface dropout holes grew until a
    # whole dark face vanished (measured in a sensor study).  Silhouette depth jumps are handled by
    # the M3 flying-pixel filter inside `valid_nr`, not by erosion.
    eroded_mask = cv2.erode(m_bool.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    base_m = eroded_mask if int(eroded_mask.sum()) >= max(min_points, int(0.35 * area)) else m_bool
    use_m = base_m & valid_nr

    ys, xs = np.nonzero(use_m)
    if len(xs) < min_points:
        return None

    d = np.asarray(frame.depth_native_m, dtype=np.float64)[ys, xs]
    mid_d = float(np.median(d))
    mad_d = 1.4826 * float(np.median(np.abs(d - mid_d)))
    # Allow wider depth spread for large fixtures (cabinets/microwaves/racks) while rejecting background wall jumps
    keep_d = np.abs(d - mid_d) <= max(0.06, 4.5 * mad_d)
    if int(keep_d.sum()) < min_points:
        return None

    pts = backproject_pixels(frame, xs[keep_d].astype(np.float64), ys[keep_d].astype(np.float64), d[keep_d])
    ws = _in_workspace(pts)
    if float(ws.mean()) < 0.55:
        return None
    pts = pts[ws]
    if len(pts) < min_points:
        return None

    # Trim stray table-floor shadow pixels if the object clearly stands above table_z_m
    above_table = pts[:, 2] > (table_z_m + 0.012)
    if float(above_table.mean()) >= 0.72 and int(above_table.sum()) >= min_points:
        pts = pts[pts[:, 2] > (table_z_m + 0.005)]

    # Reject isolated 3D spatial outliers
    med_xyz = np.median(pts, axis=0)
    dist_3d = np.linalg.norm(pts - med_xyz, axis=1)
    pts = pts[dist_3d <= max(0.05, float(np.percentile(dist_3d, 96.0)) * 1.30)]
    if len(pts) < min_points:
        return None

    # Downsample stored points_m to <= 8000 points (deterministic stride) to keep memory compact and fast
    pts_store = pts[:: max(1, len(pts) // 8000)].astype(np.float32)

    z_lo, z_hi = np.percentile(pts[:, 2], [3.0, 97.0])
    xy = pts[:, :2]
    mid_xy = np.median(xy, axis=0)
    cov_xy = np.cov((xy - mid_xy).T) if len(xy) > 3 else np.eye(2) * 1e-6
    _, vecs = np.linalg.eigh(cov_xy)
    major, minor = vecs[:, 1], vecs[:, 0]
    proj_a = (xy - mid_xy) @ major
    proj_b = (xy - mid_xy) @ minor
    a_lo, a_hi = np.percentile(proj_a, [3.0, 97.0])
    b_lo, b_hi = np.percentile(proj_b, [3.0, 97.0])

    center_xy = mid_xy + major * (a_lo + a_hi) * 0.5 + minor * (b_lo + b_hi) * 0.5
    center_z = (float(z_lo) + float(z_hi)) * 0.5
    len_m = max(float(a_hi - a_lo), 0.004)
    wid_m = max(float(b_hi - b_lo), 0.004)
    hgt_m = max(float(z_hi - z_lo), 0.003)

    # Reject giant flat table-surface false masks (> 55 cm across and < 1.5 cm high)
    if max(len_m, wid_m) > 0.55 and hgt_m < 0.015:
        return None

    size_cm = (round(len_m * 100.0, 2), round(wid_m * 100.0, 2), round(hgt_m * 100.0, 2))
    center_cm = (round(float(center_xy[0]) * 100.0, 2), round(float(center_xy[1]) * 100.0, 2), round(center_z * 100.0, 2))
    yaw_deg = _yaw_closing_along_minor(minor, len_m, wid_m)
    tilt_deg = _compute_surface_tilt_deg(pts, size_cm)
    support_z_m = _estimate_support_z_m(frame, m_bool, float(z_lo), table_z_m)

    ys_m, xs_m = np.nonzero(m_bool)
    bx_norm = (
        max(0, min(1000, int(round(float(xs_m.min()) * 1000.0 / max(1, w - 1))))),
        max(0, min(1000, int(round(float(ys_m.min()) * 1000.0 / max(1, h - 1))))),
        max(0, min(1000, int(round(float(xs_m.max()) * 1000.0 / max(1, w - 1))))),
        max(0, min(1000, int(round(float(ys_m.max()) * 1000.0 / max(1, h - 1))))),
    )

    return PerceivedObject(
        obj_id=0,  # Assigned by episode-stable ID tracker
        label=str(label),
        score=round(float(score), 3),
        center_cm=center_cm,
        size_cm=size_cm,
        yaw_deg=yaw_deg,
        tilt_deg=tilt_deg,
        cam=frame.cam,
        box_norm_1000=bx_norm,
        points_m=pts_store,
        support_z_m=support_z_m,
        mask_native=m_bool,
    )


class PerceptionEngine:
    """Layer 2 SAM3 + 1024x1024 RGB-D perception with deterministic shuffled episode-stable IDs."""

    def __init__(
        self,
        adapter: EnvAdapter,
        *,
        sam3_url: str = "http://127.0.0.1:19833",
        anonymous_labels: bool = False,
        timeout_s: float = 30.0,
    ) -> None:
        self.adapter = adapter
        self._sam3_url = str(sam3_url).strip()
        self.anonymous_labels = bool(anonymous_labels)
        self._mock_mode = self._sam3_url == "mock://geom"
        self._sam: _Sam3HttpClient | None = (
            None if self._mock_mode else _Sam3HttpClient(self._sam3_url, timeout_s=timeout_s)
        )

        # Episode state
        self._task: str = ""
        self._seed: int = 0
        self._instruction: str = ""
        self._rng: np.random.Generator = np.random.default_rng(0)
        self._spare_ids: list[int] = []
        self._used_ids: set[int] = set()
        self._objects: dict[int, PerceivedObject] = {}
        self._meta: dict[int, dict[str, Any]] = {}
        self._last_objects: list[PerceivedObject] = []
        self._last_table_text: str = ""
        self._T_tcp_to_wrist: dict[str, np.ndarray] = {}

    @property
    def objects(self) -> dict[int, PerceivedObject]:
        return dict(self._objects)

    @property
    def last_objects(self) -> list[PerceivedObject]:
        return list(self._last_objects)

    @property
    def last_table_text(self) -> str:
        return self._last_table_text

    def get_object(self, obj_id: int) -> PerceivedObject | None:
        return self._objects.get(int(obj_id))

    def mark_moved(
        self,
        obj_id: int,
        new_center_cm: tuple[float, float, float] | None = None,
        *,
        held_by: str | None = None,
    ) -> None:
        """Notify perception that `GeometryCore` picked or placed `obj_id` so ID tracking follows its motion."""
        oid = int(obj_id)
        if oid not in self._objects:
            return
        meta = self._meta.setdefault(oid, {})
        meta["moved"] = True
        meta["held_by"] = held_by
        if new_center_cm is not None:
            c = (float(new_center_cm[0]), float(new_center_cm[1]), float(new_center_cm[2]))
            meta["moved_to_cm"] = c
            self._objects[oid].center_cm = (round(c[0], 2), round(c[1], 2), round(c[2], 2))

    # ------------------------------------------------------------------
    # Episode Reset & Deterministic Shuffled ID Initialization
    # ------------------------------------------------------------------

    def _init_episode_id_rng(self, task: str, seed: int) -> None:
        # the salt string is part of the released behaviour: changing it reshuffles every object id
        digest = hashlib.sha256(f"{task}:{int(seed)}:h5_v1_shuffled_ids".encode("utf-8")).digest()
        seed_u64 = int.from_bytes(digest[:8], "little", signed=False)
        self._rng = np.random.default_rng(seed_u64)
        self._objects.clear()
        self._meta.clear()
        self._used_ids.clear()
        self._spare_ids.clear()
        self._last_objects = []
        self._last_table_text = ""

    def _allocate_fresh_id(self) -> int:
        while self._spare_ids:
            cand = int(self._spare_ids.pop(0))
            if cand not in self._used_ids:
                self._used_ids.add(cand)
                return cand
        start = max(self._used_ids, default=0) + 1
        batch = [int(x) for x in self._rng.permutation(np.arange(start, start + 32))]
        self._spare_ids.extend(batch[1:])
        chosen = batch[0]
        self._used_ids.add(chosen)
        return chosen

    def _calibrate_wrist_mounts(self, frames: Mapping[str, CameraFrame]) -> None:
        """Cache rigid `T_tcp_to_wrist_cam` per arm from observable proprioception + camera extrinsics."""
        for arm_name, wrist_cam in self.adapter.profile.wrist_cameras:
            if wrist_cam in frames:
                try:
                    prop = self.adapter.get_proprio(arm_name)
                    tcp_4x4 = np.asarray(prop.tcp_4x4_m, dtype=np.float64)
                    cam_4x4 = np.asarray(frames[wrist_cam].cam_to_world_4x4, dtype=np.float64)
                    self._T_tcp_to_wrist[arm_name] = np.linalg.inv(tcp_4x4) @ cam_4x4
                except Exception:  # noqa: BLE001
                    pass

    def reset(
        self,
        task: str,
        seed: int,
        instruction: str,
        *,
        frames: Mapping[str, CameraFrame] | None = None,
    ) -> OpeningObservation:
        """Initialize deterministic shuffled IDs and run the opening `1024x1024` automatic `perceive`."""
        self._task = str(task)
        self._seed = int(seed)
        self._instruction = str(instruction or "").strip()
        self._init_episode_id_rng(self._task, self._seed)

        cam_frames = dict(frames) if frames is not None else self.adapter.observe_cameras()
        self._calibrate_wrist_mounts(cam_frames)

        primary_cam = self.adapter.profile.primary_camera
        primary_frame = cam_frames[primary_cam]
        detected = self._detect_scene_objects(primary_frame, target=None)

        # Canonical spatial sort before permutation guarantees 100% deterministic replay for (task, seed)
        detected.sort(
            key=lambda o: (
                round(o.center_cm[0], 1),
                round(o.center_cm[1], 1),
                round(o.center_cm[2], 1),
                o.label,
            )
        )
        n_init = len(detected)
        if n_init > 0:
            init_perm = [int(x) for x in self._rng.permutation(np.arange(1, n_init + 1))]
        else:
            init_perm = []
        # Pre-populate shuffled spare pool for objects discovered later in the episode
        spare_perm = [int(x) for x in self._rng.permutation(np.arange(n_init + 1, n_init + 49))]
        self._spare_ids = spare_perm

        for obj, oid in zip(detected, init_perm):
            obj.obj_id = oid
            self._used_ids.add(oid)
            self._objects[oid] = obj
            self._meta[oid] = {
                "moved": False,
                "moved_to_cm": None,
                "held_by": None,
                "orig_label": obj.label,
                "orig_score": obj.score,
            }

        ordered = sorted(detected, key=lambda o: o.obj_id)
        self._last_objects = ordered
        self._last_table_text = (
            "\n".join(o.format_line(anonymous=self.anonymous_labels) for o in ordered)
            if ordered
            else "(no objects detected)"
        )

        # Opening images:
        # 1) one 512px full view per camera in profile.cameras
        # 2) the 512px SoM-labelled perceive image
        view_images = self.adapter.encode_model_views(self.adapter.profile.cameras, frames=cam_frames)
        som_image = render_som_image(
            primary_frame.rgb_native,
            ordered,
            cam=primary_cam,
            max_side=self.adapter.profile.model_view_max_side,
            tag=f"perceive_{primary_cam}",
        )

        return OpeningObservation(
            task=self._task,
            instruction=self._instruction,
            seed=self._seed,
            init_state=self.adapter.init_state,
            step_budget=self.adapter.step_budget,
            steps_left=self.adapter.steps_left,
            perceive_table_text=self._last_table_text,
            objects=list(ordered),
            images=[*view_images, som_image],
        )

    # ------------------------------------------------------------------
    # Raw Segmentation Helper (Zero Episode ID Mutation — for GeometryCore)
    # ------------------------------------------------------------------

    def segment_raw(
        self,
        frame: CameraFrame,
        *,
        text: str | None = None,
        points_px: Sequence[tuple[float, float]] | None = None,
        point_labels: Sequence[int] | None = None,
        box_px: Sequence[float] | None = None,
        multimask: bool | None = None,
        max_masks: int = 8,
        min_score: float = 0.12,
    ) -> list[dict[str, Any]]:
        """Run SAM3 (or unit-test mock) on `frame` without modifying episode object IDs."""
        lbl = str(text).strip() if text is not None else "object"
        if self._mock_mode:
            return self._segment_mock_geom(
                frame,
                label=lbl,
                points_px=points_px,
                box_px=box_px,
                max_masks=max_masks,
            )
        assert self._sam is not None
        segs = self._sam.segment(
            frame.rgb_native,
            text=text,
            points_px=points_px,
            point_labels=point_labels,
            box_px=box_px,
            multimask=multimask,
            max_masks=max_masks,
            min_score=min_score,
        )
        return [
            {
                "mask": s.mask,
                "score": float(s.score),
                "box_px": s.box_px,
                "area": int(s.area),
                "label": lbl,
            }
            for s in segs
            if float(s.score) >= float(min_score) and int(s.area) >= 20
        ]

    def _segment_mock_geom(
        self,
        frame: CameraFrame,
        *,
        label: str,
        points_px: Sequence[tuple[float, float]] | None = None,
        box_px: Sequence[float] | None = None,
        max_masks: int = 8,
    ) -> list[dict[str, Any]]:
        """Unit-test-only depth-connected-component mock (`sam3_url == 'mock://geom'`). Zero body_name GT."""
        if not self._mock_mode:
            raise RuntimeError("Mock segmentation is strictly restricted to sam3_url='mock://geom'")
        table_z = estimate_table_plane_z_m(frame)
        valid = _valid_non_robot_mask(frame)
        h, w = valid.shape
        ys, xs = np.nonzero(valid)
        if len(xs) == 0:
            return []
        d = np.asarray(frame.depth_native_m, dtype=np.float64)[ys, xs]
        pts = backproject_pixels(frame, xs.astype(np.float64), ys.astype(np.float64), d)
        fg_keep = _in_workspace(pts) & (pts[:, 2] > table_z + 0.016)
        fg = np.zeros((h, w), dtype=np.uint8)
        fg[ys[fg_keep], xs[fg_keep]] = 1
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        num_labels, labels_im, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        out: list[dict[str, Any]] = []
        for comp_id in sorted(range(1, num_labels), key=lambda k: -int(stats[k, cv2.CC_STAT_AREA])):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < 80:
                continue
            m = labels_im == comp_id
            x0 = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y0 = int(stats[comp_id, cv2.CC_STAT_TOP])
            x1 = x0 + int(stats[comp_id, cv2.CC_STAT_WIDTH]) - 1
            y1 = y0 + int(stats[comp_id, cv2.CC_STAT_HEIGHT]) - 1
            if points_px:
                px, py = int(round(points_px[0][0])), int(round(points_px[0][1]))
                if not (0 <= px < w and 0 <= py < h and m[py, px]):
                    continue
            if box_px is not None:
                bx0, by0, bx1, by1 = [int(round(v)) for v in box_px]
                if int(m[max(0, by0) : min(h, by1), max(0, bx0) : min(w, bx1)].sum()) < int(0.3 * area):
                    continue
            out.append(
                {
                    "mask": m,
                    "score": 0.75,
                    "box_px": (x0, y0, x1, y1),
                    "area": area,
                    "label": label,
                }
            )
            if len(out) >= max_masks:
                break
        return out

    # ------------------------------------------------------------------
    # Multi-Query Detection + Depth-Foreground Discovery + Stable ID Matching
    # ------------------------------------------------------------------

    @staticmethod
    def _mask_overlap_ratio(a: np.ndarray, b: np.ndarray) -> float:
        inter = float(np.count_nonzero(a & b))
        if inter == 0.0:
            return 0.0
        denom = float(min(int(a.sum()), int(b.sum())))
        return inter / max(1.0, denom)

    def _detect_scene_objects(self, frame: CameraFrame, *, target: str | None = None) -> list[PerceivedObject]:
        """Run text-prompted SAM3 + 3D depth-foreground discovery on `1024x1024` `frame`."""
        table_z = estimate_table_plane_z_m(frame)
        explicit = target is not None and str(target).strip() != ""
        phrases = [str(target).strip()] if explicit else extract_visual_phrases(self._instruction)
        min_sc = 0.14 if explicit else 0.16

        raw_candidates: list[PerceivedObject] = []
        if self._mock_mode:
            lbl = phrases[0] if explicit and phrases else "object"
            for seg in self._segment_mock_geom(frame, label=lbl, max_masks=12):
                obj = measure_mask_3d(frame, seg["mask"], label=lbl, score=seg["score"], table_z_m=table_z)
                if obj is not None:
                    raw_candidates.append(obj)
            return self._deduplicate_objects(raw_candidates)

        for ph in phrases:
            best_var_hits: list[PerceivedObject] = []
            best_var_top: float = -1.0
            for var in phrase_variants(ph):
                segs = self.segment_raw(frame, text=var, max_masks=8, min_score=min_sc)
                var_hits: list[PerceivedObject] = []
                for seg in segs:
                    obj = measure_mask_3d(
                        frame,
                        seg["mask"],
                        label=var,
                        score=seg["score"],
                        table_z_m=table_z,
                    )
                    if obj is not None:
                        var_hits.append(obj)
                if var_hits:
                    top_sc = max(float(h.score) for h in var_hits)
                    if top_sc > best_var_top:
                        best_var_top = top_sc
                        best_var_hits = var_hits
                    if top_sc >= 0.35:
                        break
            raw_candidates.extend(best_var_hits)

        # Demote weak secondary detections and low-confidence small-object guesses in unprompted perception
        best_by_label: dict[str, tuple[float, float]] = {}
        for c in raw_candidates:
            fp = max(c.size_cm[0], c.size_cm[1])
            prev_best = best_by_label.get(c.label)
            if prev_best is None or c.score > prev_best[0]:
                best_by_label[c.label] = (c.score, fp)

        deduped = self._deduplicate_objects(raw_candidates)
        if not explicit:
            for c in deduped:
                b_sc, b_fp = best_by_label.get(c.label, (0.0, 1.0))
                fp_ratio = max(c.size_cm[0], c.size_cm[1], 0.1) / max(b_fp, 0.1)
                is_large_fixture = max(c.size_cm[0], c.size_cm[1], c.size_cm[2]) >= 18.0
                if not is_large_fixture and c.score < 0.38:
                    c.label = "object"
                elif c.score < 0.45 and (c.score < 0.55 * b_sc or not (0.40 <= fp_ratio <= 2.50)):
                    c.label = "object"

            # Discover any unprompted 3D foreground objects standing above table_z (e.g. unnamed items / obstacles)
            extra = self._discover_unmatched_depth_objects(frame, deduped, table_z_m=table_z)
            deduped = self._deduplicate_objects([*deduped, *extra])

        return deduped

    def _deduplicate_objects(self, cands: Sequence[PerceivedObject]) -> list[PerceivedObject]:
        """NMS over 2D mask overlap and 3D coincident centroids (keeping distinct stacked objects separate!)."""
        ordered = sorted(cands, key=lambda o: (-float(o.score), -float(o.size_cm[0] * o.size_cm[1])))
        kept: list[PerceivedObject] = []
        for c in ordered:
            duplicate = False
            for k in kept:
                if c.mask_native is not None and k.mask_native is not None and c.cam == k.cam:
                    if self._mask_overlap_ratio(c.mask_native, k.mask_native) > 0.62:
                        duplicate = True
                        break
                d_xy = math.hypot(c.center_cm[0] - k.center_cm[0], c.center_cm[1] - k.center_cm[1])
                d_z = abs(c.center_cm[2] - k.center_cm[2])
                fp_c = max(c.size_cm[0], c.size_cm[1])
                fp_k = max(k.size_cm[0], k.size_cm[1])
                h_ratio = max(c.size_cm[2], 0.5) / max(k.size_cm[2], 0.5)
                if d_xy < 2.5 and d_z < 2.0 and 0.65 <= (fp_c / max(fp_k, 0.5)) <= 1.55 and 0.65 <= h_ratio <= 1.55:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(c)
        return kept

    def _discover_unmatched_depth_objects(
        self,
        frame: CameraFrame,
        named: Sequence[PerceivedObject],
        *,
        table_z_m: float,
        max_extra: int = 10,
    ) -> list[PerceivedObject]:
        """Find salient 3D workspace objects missed by text prompts and refine their masks via SAM3 point prompt."""
        valid = _valid_non_robot_mask(frame)
        h, w = valid.shape
        scale_area = max(1.0, (h * w) / float(512 * 512))
        min_blob_px = int(round(110 * scale_area))  # ~440 px at 1024x1024 (catches flat butter/plates >= 3x3 cm)

        # Subsample 2x for fast foreground connected components, then upsample
        sub = 2
        valid_s = valid[::sub, ::sub]
        ys_s, xs_s = np.nonzero(valid_s)
        if len(xs_s) < 100:
            return []
        d_s = np.asarray(frame.depth_native_m, dtype=np.float64)[ys_s * sub, xs_s * sub]
        pts_s = backproject_pixels(
            frame,
            (xs_s * sub).astype(np.float64),
            (ys_s * sub).astype(np.float64),
            d_s,
        )
        # v2: foreground threshold scales with the depth sigma (white-noise speckle must not seed fake objects)
        sig_s = frame_caps(frame).sigma_z(d_s)
        fg_s_keep = _in_workspace(pts_s) & (pts_s[:, 2] > table_z_m + np.maximum(0.009, 3.0 * sig_s))
        fg_s = np.zeros(valid_s.shape, dtype=np.uint8)
        fg_s[ys_s[fg_s_keep], xs_s[fg_s_keep]] = 1
        fg = cv2.resize(fg_s, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        for r in named:
            if r.mask_native is not None and r.mask_native.shape == (h, w):
                fg &= ~(cv2.dilate(r.mask_native.astype(np.uint8), dilate_k) > 0)

        fg_u8 = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8))
        num_cc, labels_cc, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
        discovered: list[PerceivedObject] = []

        for cid in sorted(range(1, num_cc), key=lambda k: -int(stats[k, cv2.CC_STAT_AREA])):
            if len(discovered) >= max_extra:
                break
            if int(stats[cid, cv2.CC_STAT_AREA]) < min_blob_px:
                break
            blob = cv2.dilate((labels_cc == cid).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            # Try SAM3 point prompt at deepest interior pixel for crisp instance contour
            mask_use = blob
            sc_use = 0.50
            if not self._mock_mode:
                ix, iy = deepest_interior_point(blob)
                try:
                    segs = self.segment_raw(
                        frame,
                        points_px=[(float(ix), float(iy))],
                        multimask=True,
                        max_masks=3,
                        min_score=0.10,
                    )
                    # Pick best mask containing (ix, iy) that doesn't swallow the whole table
                    valid_segs = [
                        s
                        for s in segs
                        if s["mask"][iy, ix] and (min_blob_px // 2) <= s["area"] <= int(0.40 * h * w)
                    ]
                    if valid_segs:
                        best_s = max(valid_segs, key=lambda s: float(s["score"]))
                        # Ensure it doesn't heavily duplicate an existing named mask
                        if not any(
                            r.mask_native is not None and self._mask_overlap_ratio(best_s["mask"], r.mask_native) > 0.60
                            for r in [*named, *discovered]
                        ):
                            mask_use = best_s["mask"]
                            sc_use = round(float(best_s["score"]), 3)
                except Exception:  # noqa: BLE001
                    pass

            obj = measure_mask_3d(frame, mask_use, label="object", score=sc_use, table_z_m=table_z_m)
            if obj is not None and max(obj.size_cm[0], obj.size_cm[1]) >= 2.8:
                discovered.append(obj)
        return discovered

    def _match_and_update_episode_ids(
        self,
        detections: list[PerceivedObject],
        *,
        targeted_query: bool = False,
    ) -> list[PerceivedObject]:
        """Match `detections` against `self._objects` by 3D spatial centroid + size, keeping IDs stable."""
        if not detections:
            return []

        claimed_ids: set[int] = set()
        # Sort highest-confidence detections first for deterministic greedy assignment
        ordered_dets = sorted(
            detections,
            key=lambda d: (-float(d.score), round(d.center_cm[0], 1), round(d.center_cm[1], 1)),
        )

        # Look up current TCP per arm in case an object is currently held
        arm_tcps_cm: dict[str, tuple[float, float, float]] = {}
        for a in self.adapter.profile.arms:
            try:
                arm_tcps_cm[a] = self.adapter.get_proprio(a).tcp_xyz_cm
            except Exception:  # noqa: BLE001
                pass

        for det in ordered_dets:
            best_match: tuple[float, int] | None = None
            det_fp = max(det.size_cm[0], det.size_cm[1])
            det_h = det.size_cm[2]

            for oid, prev in self._objects.items():
                if oid in claimed_ids:
                    continue
                meta = self._meta.get(oid) or {}
                prev_fp = max(prev.size_cm[0], prev.size_cm[1])
                prev_h = prev.size_cm[2]
                fp_ratio = max(det_fp, 0.2) / max(prev_fp, 0.2)
                h_ratio = max(det_h, 0.2) / max(prev_h, 0.2)
                h_diff_cm = abs(det_h - prev_h)

                if meta.get("moved"):
                    held_arm = meta.get("held_by")
                    if held_arm and held_arm in arm_tcps_cm:
                        ref_cm = arm_tcps_cm[held_arm]
                    else:
                        ref_cm = meta.get("moved_to_cm") or prev.center_cm
                    dist_xy = math.hypot(det.center_cm[0] - ref_cm[0], det.center_cm[1] - ref_cm[1])
                    gate_cm = max(8.5, 0.60 * max(det_fp, prev_fp))
                    size_ok = (0.55 <= fp_ratio <= 1.82) and (h_diff_cm <= 1.2 or 0.55 <= h_ratio <= 1.82)
                    label_compat = (
                        det.label == prev.label
                        or det.label == "object"
                        or prev.label == "object"
                        or (det.label in prev.label or prev.label in det.label)
                    )
                    if dist_xy <= gate_cm and size_ok and label_compat:
                        score_d = 0.6 * dist_xy
                        if best_match is None or score_d < best_match[0]:
                            best_match = (score_d, oid)
                    continue

                # Unmoved object matching: spatial 3D centroid + footprint/height consistency
                dist_xy = math.hypot(det.center_cm[0] - prev.center_cm[0], det.center_cm[1] - prev.center_cm[1])
                dist_z = abs(det.center_cm[2] - prev.center_cm[2])
                dist_3d = math.hypot(dist_xy, dist_z)
                det_top_z = det.center_cm[2] + 0.5 * det_h
                prev_top_z = prev.center_cm[2] + 0.5 * prev_h
                top_z_diff = abs(det_top_z - prev_top_z)
                top_cap_match = (
                    ((det_h < 0.60 * prev_h and prev_h >= 2.5) or (prev_h < 0.60 * det_h and det_h >= 2.5))
                    and dist_xy <= 4.0
                    and top_z_diff <= 2.2
                    and (0.55 <= fp_ratio <= 1.75)
                )
                is_fixture = max(det_fp, prev_fp) > 20.0

                same_or_generic_lbl = (
                    det.label == prev.label
                    or det.label == "object"
                    or prev.label == "object"
                    or (det.label in prev.label or prev.label in det.label)
                )
                if same_or_generic_lbl:
                    max_xy = max(6.0, 0.30 * max(det_fp, prev_fp)) if is_fixture else 5.5
                    max_z = max(7.0, 0.40 * max(det_h, prev_h)) if is_fixture else 5.0
                    fp_ok = (0.38 <= fp_ratio <= 2.65) if is_fixture else (0.52 <= fp_ratio <= 1.92)
                    h_ok = h_diff_cm <= 1.5 or ((0.45 <= h_ratio <= 2.20) if is_fixture else (0.52 <= h_ratio <= 1.92))
                    if (dist_xy <= max_xy and dist_z <= max_z and fp_ok and h_ok) or top_cap_match:
                        cand_d = math.hypot(dist_xy, top_z_diff) if top_cap_match else dist_3d
                        if best_match is None or cand_d < best_match[0]:
                            best_match = (cand_d, oid)
                else:
                    # Different phrase (e.g. targeted perceive('bowl') vs stored 'black bowl'):
                    # match if 3D centroid & height/footprint (or top-down cap) clearly identify the same physical object
                    if (
                        dist_xy <= 3.8
                        and dist_z <= 3.2
                        and (0.68 <= fp_ratio <= 1.48)
                        and (h_diff_cm <= 0.8 or 0.65 <= h_ratio <= 1.55)
                    ) or (top_cap_match and dist_xy <= 3.2):
                        cand_d = math.hypot(dist_xy, top_z_diff) if top_cap_match else dist_3d
                        if best_match is None or cand_d < best_match[0]:
                            best_match = (cand_d, oid)

            if best_match is not None:
                oid = best_match[1]
                prev = self._objects[oid]
                det.obj_id = oid
                meta = self._meta.setdefault(oid, {})
                # When a top-down view (e.g. wrist hover_look) only sees the flat lid of an unmoved upright object,
                # preserve its known vertical height, support plane, and 3D body points while updating XY center.
                if (
                    not meta.get("moved")
                    and det.size_cm[2] < 0.60 * prev.size_cm[2]
                    and prev.size_cm[2] >= 2.5
                    and abs((det.center_cm[2] + 0.5 * det.size_cm[2]) - (prev.center_cm[2] + 0.5 * prev.size_cm[2])) <= 2.2
                ):
                    dx_m = (det.center_cm[0] - prev.center_cm[0]) / 100.0
                    dy_m = (det.center_cm[1] - prev.center_cm[1]) / 100.0
                    bot_z = prev.center_cm[2] - 0.5 * prev.size_cm[2]
                    top_z = max(det.center_cm[2] + 0.5 * det.size_cm[2], prev.center_cm[2] + 0.5 * prev.size_cm[2])
                    det.center_cm = (det.center_cm[0], det.center_cm[1], round(0.5 * (bot_z + top_z), 2))
                    det.size_cm = (det.size_cm[0], det.size_cm[1], round(max(0.4, top_z - bot_z), 2))
                    if prev.support_z_m is not None:
                        det.support_z_m = prev.support_z_m
                    if prev.points_m is not None and len(prev.points_m) > 0:
                        shifted_prev = np.asarray(prev.points_m, dtype=np.float32).copy()
                        shifted_prev[:, 0] += float(dx_m)
                        shifted_prev[:, 1] += float(dy_m)
                        if det.points_m is not None and len(det.points_m) > 0:
                            merged = np.concatenate([np.asarray(det.points_m, dtype=np.float32), shifted_prev], axis=0)
                            det.points_m = merged[:: max(1, len(merged) // 8000)]
                        else:
                            det.points_m = shifted_prev
                    det.mask_native = None
                # Preserve specific high-confidence label when re-detected as generic 'object' or broader query
                if det.label == "object" and prev.label != "object":
                    det.label = prev.label
                    det.score = max(det.score, prev.score)
                elif targeted_query and prev.label != "object" and prev.score >= det.score:
                    det.label = prev.label
                    det.score = prev.score
                self._objects[oid] = det
                if not meta.get("held_by"):
                    meta["moved"] = False
                    meta["moved_to_cm"] = None
                claimed_ids.add(oid)
            else:
                new_id = self._allocate_fresh_id()
                det.obj_id = new_id
                self._objects[new_id] = det
                self._meta[new_id] = {
                    "moved": False,
                    "moved_to_cm": None,
                    "held_by": None,
                    "orig_label": det.label,
                    "orig_score": det.score,
                }
                claimed_ids.add(new_id)

        return sorted(detections, key=lambda o: o.obj_id)

    # ------------------------------------------------------------------
    # Public Contract v1 Tools: `perceive`, `zoom`, `hover_look`
    # ------------------------------------------------------------------

    def _resolve_cam_or_error(self, cam: str | None, tool_name: str) -> tuple[str | None, ToolReceipt | None]:
        if cam is None or str(cam).strip() == "":
            return self.adapter.profile.primary_camera, None
        c = str(cam).strip().lower()
        aliases = {"main": self.adapter.profile.primary_camera}
        c = aliases.get(c, c)
        if c not in self.adapter.profile.cameras:
            return None, ToolReceipt(
                ok=False,
                tool=tool_name,
                code="BAD_ARGS",
                reason=f"unknown camera {cam!r}; valid cameras: {list(self.adapter.profile.cameras)}",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )
        return c, None

    def perceive(self, target: str | None = None, cam: str | None = None) -> ToolReceipt:
        """0-step Contract v1 `perceive(target?, cam?)` on native `1024x1024` RGB-D + `512x512` SoM output."""
        cam_name, err_rc = self._resolve_cam_or_error(cam, "perceive")
        if err_rc is not None:
            return err_rc
        assert cam_name is not None

        if target is not None and not isinstance(target, str):
            return ToolReceipt(
                ok=False,
                tool="perceive",
                code="BAD_ARGS",
                reason=f"target must be a string description, got {type(target).__name__}",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        frame = self.adapter.observe_cameras([cam_name])[cam_name]
        explicit = target is not None and target.strip() != ""
        raw_dets = self._detect_scene_objects(frame, target=target.strip() if explicit else None)
        matched = self._match_and_update_episode_ids(raw_dets, targeted_query=explicit)

        som_img = render_som_image(
            frame.rgb_native,
            matched,
            cam=cam_name,
            max_side=self.adapter.profile.model_view_max_side,
            tag=f"perceive_{cam_name}",
        )

        if not matched:
            other_known = [
                f"#{o.obj_id} ({'object' if self.anonymous_labels else o.label})"
                for o in sorted(self._objects.values(), key=lambda x: x.obj_id)
            ]
            found_note = f"; previously seen objects: {', '.join(other_known)}" if other_known else ""
            why = (
                f"no object matching {target!r} detected in {cam_name}{found_note}"
                if explicit
                else f"no objects detected in {cam_name}"
            )
            return ToolReceipt(
                ok=False,
                tool="perceive",
                code="NO_TARGET",
                reason=why,
                observed={"cam": cam_name, "count": 0},
                steps_used=0,
                steps_left=self.adapter.steps_left,
                images=[som_img],
            )

        table_lines = [o.format_line(anonymous=self.anonymous_labels) for o in matched]
        table_text = "\n".join(table_lines)
        self._last_objects = list(matched)
        self._last_table_text = table_text

        return ToolReceipt(
            ok=True,
            tool="perceive",
            code="OK",
            reason=f"detected {len(matched)} object(s) in {cam_name}:\n{table_text}",
            observed={
                "cam": cam_name,
                "count": len(matched),
                "ids": [int(o.obj_id) for o in matched],
            },
            steps_used=0,
            steps_left=self.adapter.steps_left,
            images=[som_img],
        )

    def zoom(
        self,
        *,
        id: int | None = None,
        box: list[float] | None = None,
        cam: str | None = None,
    ) -> ToolReceipt:
        """0-step Contract v1 `zoom(id?, box?, cam?)`: crops cached native `1024x1024` frame with 0 re-renders."""
        has_id = id is not None
        has_box = box is not None
        if has_id == has_box:
            return ToolReceipt(
                ok=False,
                tool="zoom",
                code="BAD_ARGS",
                reason="provide exactly one of id or box in zoom (not both and not neither)",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        if has_box:
            if cam is None or str(cam).strip() == "":
                return ToolReceipt(
                    ok=False,
                    tool="zoom",
                    code="BAD_ARGS",
                    reason="cam is required when box is provided in zoom",
                    steps_used=0,
                    steps_left=self.adapter.steps_left,
                )
            cam_name, err_rc = self._resolve_cam_or_error(cam, "zoom")
            if err_rc is not None:
                return err_rc
            assert cam_name is not None

            if not isinstance(box, (list, tuple)) or len(box) != 4:
                return ToolReceipt(
                    ok=False,
                    tool="zoom",
                    code="BAD_ARGS",
                    reason="box must be [x0, y0, x1, y1] in 0..1000",
                    steps_used=0,
                    steps_left=self.adapter.steps_left,
                )
            try:
                vals = [float(v) for v in box]
            except (TypeError, ValueError):
                return ToolReceipt(
                    ok=False,
                    tool="zoom",
                    code="BAD_ARGS",
                    reason=f"box coordinates must be numbers in 0..1000, got {box!r}",
                    steps_used=0,
                    steps_left=self.adapter.steps_left,
                )
            if not all(math.isfinite(v) and 0.0 <= v <= 1000.0 for v in vals):
                return ToolReceipt(
                    ok=False,
                    tool="zoom",
                    code="BAD_ARGS",
                    reason=f"box coordinates must be within 0..1000, got {vals}",
                    steps_used=0,
                    steps_left=self.adapter.steps_left,
                )
            nx0, ny0, nx1, ny1 = vals
            if nx1 <= nx0 or ny1 <= ny0:
                return ToolReceipt(
                    ok=False,
                    tool="zoom",
                    code="BAD_ARGS",
                    reason=f"box must satisfy x1 > x0 and y1 > y0, got {vals}",
                    steps_used=0,
                    steps_left=self.adapter.steps_left,
                )

            frame = self._cached_native_frame(cam_name)
            nat_h, nat_w = frame.rgb_native.shape[:2]
            px0 = nx0 * (nat_w - 1) / 1000.0
            py0 = ny0 * (nat_h - 1) / 1000.0
            px1 = nx1 * (nat_w - 1) / 1000.0
            py1 = ny1 * (nat_h - 1) / 1000.0
            ix0, iy0, ix1, iy1 = self._padded_crop_bounds(px0, py0, px1, py1, nat_w, nat_h, expand=1.05, min_px=96)
            crop = self._finalize_native_crop(frame.rgb_native[iy0:iy1, ix0:ix1])
            payload = encode_rgb_png(crop, tag=f"zoom_{cam_name}")
            norm_used = [
                int(round(ix0 * 1000.0 / max(1, nat_w - 1))),
                int(round(iy0 * 1000.0 / max(1, nat_h - 1))),
                int(round(ix1 * 1000.0 / max(1, nat_w - 1))),
                int(round(iy1 * 1000.0 / max(1, nat_h - 1))),
            ]
            return ToolReceipt(
                ok=True,
                tool="zoom",
                code="OK",
                reason=f"cropped {cam_name} box {norm_used} from native {nat_w}x{nat_h} frame ({payload.width}x{payload.height} px)",
                observed={"cam": cam_name, "box_norm_1000": norm_used, "crop_px": [payload.width, payload.height]},
                steps_used=0,
                steps_left=self.adapter.steps_left,
                images=[payload],
            )

        # Zoom by object ID
        try:
            oid = int(id)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return ToolReceipt(
                ok=False,
                tool="zoom",
                code="BAD_ARGS",
                reason=f"id must be an integer object id, got {id!r}",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        obj = self.get_object(oid)
        if obj is None:
            known = sorted(self._objects.keys())
            return ToolReceipt(
                ok=False,
                tool="zoom",
                code="NO_TARGET",
                reason=f"object #{oid} not found; known ids: {known}",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        if cam is not None and str(cam).strip() != "":
            cam_name, err_rc = self._resolve_cam_or_error(cam, "zoom")
            if err_rc is not None:
                return err_rc
            assert cam_name is not None
        else:
            cam_name = obj.cam if obj.cam in self.adapter.profile.cameras else self.adapter.profile.primary_camera

        frame = self._cached_native_frame(cam_name)
        nat_h, nat_w = frame.rgb_native.shape[:2]

        bounds_px: tuple[float, float, float, float] | None = None
        if obj.cam == cam_name and obj.mask_native is not None and obj.mask_native.shape == (nat_h, nat_w) and obj.mask_native.any():
            ys, xs = np.nonzero(obj.mask_native)
            bounds_px = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        elif obj.points_m is not None and len(obj.points_m) > 0:
            px, dep = project_world_points(frame, obj.points_m)
            in_fov = (dep > 0.02) & (px[:, 0] >= 0) & (px[:, 0] < nat_w) & (px[:, 1] >= 0) & (px[:, 1] < nat_h)
            if np.any(in_fov):
                bounds_px = (
                    float(px[in_fov, 0].min()),
                    float(px[in_fov, 1].min()),
                    float(px[in_fov, 0].max()),
                    float(px[in_fov, 1].max()),
                )
        if bounds_px is None:
            # Try projecting object 3D center
            c_m = np.array([[obj.center_cm[0] / 100.0, obj.center_cm[1] / 100.0, obj.center_cm[2] / 100.0]])
            px, dep = project_world_points(frame, c_m)
            if dep[0] > 0.02 and 0 <= px[0, 0] < nat_w and 0 <= px[0, 1] < nat_h:
                half = max(48.0, max(obj.size_cm[0], obj.size_cm[1]) * 0.01 * frame.fx / max(dep[0], 0.15))
                bounds_px = (px[0, 0] - half, px[0, 1] - half, px[0, 0] + half, px[0, 1] + half)
            else:
                return ToolReceipt(
                    ok=False,
                    tool="zoom",
                    code="NO_TARGET",
                    reason=f"object #{oid} is outside {cam_name}'s field of view",
                    steps_used=0,
                    steps_left=self.adapter.steps_left,
                )

        ix0, iy0, ix1, iy1 = self._padded_crop_bounds(
            bounds_px[0], bounds_px[1], bounds_px[2], bounds_px[3], nat_w, nat_h, expand=1.6, min_px=128
        )
        crop = self._finalize_native_crop(frame.rgb_native[iy0:iy1, ix0:ix1])
        payload = encode_rgb_png(crop, tag=f"zoom_id{oid}_{cam_name}")
        norm_used = [
            int(round(ix0 * 1000.0 / max(1, nat_w - 1))),
            int(round(iy0 * 1000.0 / max(1, nat_h - 1))),
            int(round(ix1 * 1000.0 / max(1, nat_w - 1))),
            int(round(iy1 * 1000.0 / max(1, nat_h - 1))),
        ]
        return ToolReceipt(
            ok=True,
            tool="zoom",
            code="OK",
            reason=f"cropped #{oid} in {cam_name} from native {nat_w}x{nat_h} frame ({payload.width}x{payload.height} px)",
            observed={"id": oid, "cam": cam_name, "box_norm_1000": norm_used, "crop_px": [payload.width, payload.height]},
            steps_used=0,
            steps_left=self.adapter.steps_left,
            images=[payload],
        )

    def _cached_native_frame(self, cam_name: str) -> CameraFrame:
        """Return cached native `1024x1024` frame at the current step (0 simulator re-renders!)."""
        cached = self.adapter.last_frames.get(cam_name)
        if cached is not None:
            return cached
        return self.adapter.observe_cameras([cam_name])[cam_name]

    @staticmethod
    def _padded_crop_bounds(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        w: int,
        h: int,
        *,
        expand: float = 1.4,
        min_px: int = 128,
    ) -> tuple[int, int, int, int]:
        cx = (x0 + x1) * 0.5
        cy = (y0 + y1) * 0.5
        bw = max(float(min_px), (x1 - x0) * expand)
        bh = max(float(min_px), (y1 - y0) * expand)
        side = min(float(min(w, h)), max(bw, bh))
        ix0 = int(round(cx - side * 0.5))
        iy0 = int(round(cy - side * 0.5))
        ix0 = max(0, min(w - int(round(side)), ix0))
        iy0 = max(0, min(h - int(round(side)), iy0))
        ix1 = min(w, ix0 + max(16, int(round(side))))
        iy1 = min(h, iy0 + max(16, int(round(side))))
        return ix0, iy0, ix1, iy1

    def _finalize_native_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Keep 1:1 native 1024 pixels up to `model_view_max_side` (512px); downsample only oversize full-frame boxes."""
        max_s = int(self.adapter.profile.model_view_max_side)
        ch, cw = crop_rgb.shape[:2]
        if max(ch, cw) > max_s:
            scale = float(max_s) / float(max(ch, cw))
            nw = max(1, int(round(cw * scale)))
            nh = max(1, int(round(ch * scale)))
            return cv2.resize(crop_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(crop_rgb, dtype=np.uint8)

    def hover_look(
        self,
        *,
        id: int,
        height_cm: float = 15.0,
        arm: str | None = None,
    ) -> ToolReceipt:
        """Move wrist camera `height_cm` above `#id`, refresh local 1024 RGB-D 3D measurements, and return close-up."""
        try:
            oid = int(id)
        except (TypeError, ValueError):
            return ToolReceipt(
                ok=False,
                tool="hover_look",
                code="BAD_ARGS",
                reason=f"id must be an integer object id, got {id!r}",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        try:
            h_cm = float(height_cm)
        except (TypeError, ValueError):
            return ToolReceipt(
                ok=False,
                tool="hover_look",
                code="BAD_ARGS",
                reason=f"height_cm must be a positive number, got {height_cm!r}",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )
        if not math.isfinite(h_cm) or h_cm <= 2.0 or h_cm > 55.0:
            return ToolReceipt(
                ok=False,
                tool="hover_look",
                code="BAD_ARGS",
                reason=f"height_cm must be between 2 and 55 cm, got {h_cm}",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        arm_name = arm or self.adapter.profile.default_arm
        if arm_name not in self.adapter.profile.arms:
            return ToolReceipt(
                ok=False,
                tool="hover_look",
                code="BAD_ARGS",
                reason=f"invalid arm {arm!r}; valid arms: {list(self.adapter.profile.arms)}",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        obj = self.get_object(oid)
        if obj is None:
            known = sorted(self._objects.keys())
            return ToolReceipt(
                ok=False,
                tool="hover_look",
                code="NO_TARGET",
                reason=f"object #{oid} not found; known ids: {known}",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        wrist_cam = self.adapter.profile.wrist_cam_for(arm_name)
        if wrist_cam is None:
            return ToolReceipt(
                ok=False,
                tool="hover_look",
                code="BAD_ARGS",
                reason=f"arm {arm_name!r} has no wrist camera configured",
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        if arm_name not in self._T_tcp_to_wrist:
            self._calibrate_wrist_mounts(self.adapter.observe_cameras([wrist_cam]))

        goal_4x4 = self._plan_hover_tcp_pose(obj, h_cm, arm_name)
        if goal_4x4 is None:
            prop = self.adapter.get_proprio(arm_name)
            return ToolReceipt(
                ok=False,
                tool="hover_look",
                code="IK_FAIL",
                reason=f"cannot reach a wrist-camera hover pose above #{oid} at {obj.center_cm} cm",
                observed={"gripper_mm": prop.gripper_width_mm},
                steps_used=0,
                steps_left=self.adapter.steps_left,
            )

        move_res = self.adapter.move_ee_guarded(
            goal_4x4,
            arm=arm_name,
            settle_tol_m=0.008,
            settle_steps=4,
            allow_home_retry=True,
        )

        # Observe fresh 1024x1024 wrist + primary frames at the new arm pose
        post_frames = self.adapter.observe_cameras(self.adapter.profile.cameras)
        wrist_frame = post_frames[wrist_cam]

        # Refresh local 3D measurements from close-up wrist RGB-D without losing ID stability
        query_lbl = None if obj.label == "object" else obj.label
        wrist_dets = self._detect_scene_objects(wrist_frame, target=query_lbl)
        if query_lbl is not None:
            extra_wrist = self._detect_scene_objects(wrist_frame, target=None)
            wrist_dets = self._deduplicate_objects([*wrist_dets, *extra_wrist])
        refreshed = self._match_and_update_episode_ids(wrist_dets, targeted_query=False)

        wrist_img = downsample_rgb_to_png(
            wrist_frame.rgb_native,
            max_side=self.adapter.profile.model_view_max_side,
            tag=f"hover_look_{wrist_cam}",
        )

        target_goal_cm = [round(float(v) * 100.0, 1) for v in goal_4x4[:3, 3]]
        delta_cm = [
            round(move_res.end_xyz_cm[k] - target_goal_cm[k], 1)
            for k in range(3)
        ]
        held_ids = [k for k, m in self._meta.items() if m.get("held_by") == arm_name]
        obs_dict: dict[str, Any] = {
            "hand_vs_target_cm": delta_cm,
            "gripper_mm": round(move_res.gripper_width_mm, 1),
            "held": held_ids[0] if held_ids else "none",
        }

        if not move_res.ok and move_res.pos_err_cm > 4.0:
            return ToolReceipt(
                ok=False,
                tool="hover_look",
                code=move_res.code,
                reason=move_res.reason,
                observed=obs_dict,
                steps_used=move_res.steps_used,
                steps_left=self.adapter.steps_left,
                images=[wrist_img],
            )

        updated_target = self.get_object(oid)
        lines_show = refreshed if refreshed else ([updated_target] if updated_target is not None else [])
        refreshed_str = (
            "\n".join(o.format_line(anonymous=self.anonymous_labels) for o in lines_show)
            if lines_show
            else "(no objects segmented in close-up wrist view; see image)"
        )
        return ToolReceipt(
            ok=True,
            tool="hover_look",
            code="OK",
            reason=f"wrist camera hovering above #{oid}; refreshed local measurements:\n{refreshed_str}",
            observed=obs_dict,
            steps_used=move_res.steps_used,
            steps_left=self.adapter.steps_left,
            images=[wrist_img],
        )

    def _plan_hover_tcp_pose(self, obj: PerceivedObject, height_cm: float, arm_name: str) -> np.ndarray | None:
        """Compute reachable TCP pose placing the wrist camera's optical axis onto `obj` from `height_cm` above."""
        cx_m, cy_m, cz_m = (v / 100.0 for v in obj.center_cm)
        top_z_m = cz_m + 0.5 * (obj.size_cm[2] / 100.0)
        is_large = max(obj.size_cm[0], obj.size_cm[1]) > 22.0
        eff_h_m = max(height_cm / 100.0, 0.24 if is_large else 0.10)
        z_lo_m = self.adapter.profile.z_bounds_cm[0] / 100.0 + 0.08
        z_hi_m = self.adapter.profile.z_bounds_cm[1] / 100.0 - 0.01

        t_mount = self._T_tcp_to_wrist.get(arm_name)
        candidates: list[np.ndarray] = []

        # Candidate pitches/yaws: straight down first, then tilted slightly outward for far/edge objects
        bearing_deg = math.degrees(math.atan2(cy_m, max(0.10, cx_m)))
        for dh_m in (0.0, 0.05, -0.03):
            want_cam_z = float(np.clip(top_z_m + eff_h_m + dh_m, max(z_lo_m, 0.20), z_hi_m))
            for pitch_deg, yaw_deg in (
                (90.0, 0.0),
                (90.0, bearing_deg),
                (76.0, bearing_deg),
                (70.0, bearing_deg),
            ):
                base_pose = pose_from_xyz_rpy([cx_m * 100.0, cy_m * 100.0, want_cam_z * 100.0], [0.0, pitch_deg, yaw_deg])
                r_tcp = base_pose[:3, :3]
                if t_mount is not None:
                    cam_off = r_tcp @ t_mount[:3, 3]
                    cam_look = -(r_tcp @ t_mount[:3, 2])
                    if cam_look[2] < -0.25:
                        # Ray from cam_pos = tcp_pos + cam_off along cam_look hits z = cz_m
                        tcp_z = float(np.clip(want_cam_z - cam_off[2], z_lo_m, z_hi_m))
                        cam_z = tcp_z + cam_off[2]
                        t_ray = (cz_m - cam_z) / cam_look[2]
                        if t_ray > 0.02:
                            tcp_x = cx_m - (cam_off[0] + t_ray * cam_look[0])
                            tcp_y = cy_m - (cam_off[1] + t_ray * cam_look[1])
                            cand = base_pose.copy()
                            cand[:3, 3] = [tcp_x, tcp_y, tcp_z]
                            candidates.append(cand)
                            continue
                # Fallback if mount unknown
                cand = base_pose.copy()
                cand[:3, 3] = [cx_m - 0.045, cy_m, want_cam_z]
                candidates.append(cand)

        for cand in candidates:
            ik = self.adapter.reach_check(cand, arm=arm_name)
            if not ik.get("ok"):
                ik = self.adapter.reach_check(cand, arm=arm_name, from_home=True)
            if ik.get("ok"):
                return cand
        return None

    def close(self) -> None:
        if self._sam is not None:
            self._sam.close()
            self._sam = None
