"""Set-of-Mark (SoM v2) overlay renderer for `perceive` (`512x512` model views from `1024x1024` native frames).

Downsamples the native RGB frame (`1024x1024` -> `512x512`) and native masks BEFORE rendering
the 22px bold pill badges and 2px contours so digit labels stay razor-sharp at VLM input resolution.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simple_rua.envs.base import encode_rgb_png
from simple_rua.harness.types import ImagePayload, PerceivedObject

PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 60, 60),    # red
    (0, 220, 255),    # cyan
    (255, 210, 0),    # yellow
    (50, 235, 90),    # green
    (255, 110, 230),  # magenta
    (255, 145, 0),    # orange
    (120, 160, 255),  # sky blue
    (190, 110, 255),  # purple
    (0, 255, 190),    # mint
    (255, 90, 140),   # pink
    (180, 255, 60),   # lime
    (255, 255, 255),  # white
)

_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
)

_FONT_CACHE: dict[int, Any] = {}


def _get_font(size: int = 20) -> Any:
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    for fp in _FONT_CANDIDATES:
        if Path(fp).is_file():
            try:
                fnt = ImageFont.truetype(fp, size)
                _FONT_CACHE[size] = fnt
                return fnt
            except Exception:  # noqa: BLE001
                pass
    try:
        fnt = ImageFont.load_default(size=size)
    except TypeError:
        fnt = ImageFont.load_default()
    _FONT_CACHE[size] = fnt
    return fnt


def deepest_interior_point(mask: np.ndarray) -> tuple[int, int]:
    """Return `(x, y)` pixel at the maximum L2 distance-transform interior of boolean `mask`."""
    m_u8 = np.asarray(mask, dtype=np.uint8)
    if not m_u8.any():
        return (m_u8.shape[1] // 2, m_u8.shape[0] // 2)
    dist = cv2.distanceTransform(np.pad(m_u8, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(x), int(y)


def _place_badges_non_overlapping(
    marks: list[dict[str, Any]],
    h: int,
    w: int,
    min_dist: int = 30,
) -> list[tuple[int, int]]:
    placed: list[tuple[int, int]] = []
    order = sorted(range(len(marks)), key=lambda i: int(marks[i]["mask"].sum()))
    res: list[tuple[int, int] | None] = [None] * len(marks)
    offsets = (
        (0, -28),
        (0, 28),
        (-28, 0),
        (28, 0),
        (-24, -24),
        (24, -24),
        (-24, 24),
        (24, 24),
        (0, -42),
        (0, 42),
        (-42, 0),
        (42, 0),
    )
    for idx in order:
        mk = marks[idx]
        x0, y0 = mk["label_xy"]
        best = (int(np.clip(x0, 18, w - 18)), int(np.clip(y0, 18, h - 18)))
        if any(np.hypot(best[0] - px, best[1] - py) < min_dist for px, py in placed):
            best_score = -1e9
            for dx, dy in offsets:
                cx = int(np.clip(x0 + dx, 18, w - 18))
                cy = int(np.clip(y0 + dy, 18, h - 18))
                md = min((np.hypot(cx - px, cy - py) for px, py in placed), default=999.0)
                in_m = 1.0 if mk["mask"][cy, cx] else 0.0
                sc = min(md, min_dist * 1.5) + 15.0 * in_m
                if sc > best_score:
                    best_score = sc
                    best = (cx, cy)
        placed.append(best)
        res[idx] = best
    return [p for p in res if p is not None]


def render_som_image(
    rgb_native: np.ndarray,
    objects: Sequence[PerceivedObject],
    *,
    cam: str = "agentview",
    max_side: int = 512,
    tag: str = "perceive_som",
) -> ImagePayload:
    """Downsample `rgb_native` (`1024x1024` -> `512x512`) and overlay crisp SoM v2 badges for `objects`."""
    arr = np.ascontiguousarray(rgb_native, dtype=np.uint8)
    nat_h, nat_w = int(arr.shape[0]), int(arr.shape[1])
    long_side = max(nat_h, nat_w)
    if max_side > 0 and long_side > max_side:
        scale = float(max_side) / float(long_side)
        out_w = max(1, int(round(nat_w * scale)))
        out_h = max(1, int(round(nat_h * scale)))
        canvas_u8 = cv2.resize(arr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    else:
        out_w, out_h = nat_w, nat_h
        canvas_u8 = arr.copy()

    marks: list[dict[str, Any]] = []
    for obj in sorted(objects, key=lambda o: int(o.obj_id)):
        if obj.cam != cam or obj.mask_native is None:
            continue
        m_nat = np.asarray(obj.mask_native, dtype=np.uint8)
        if m_nat.shape != (nat_h, nat_w):
            continue
        if (out_h, out_w) != (nat_h, nat_w):
            m_small = cv2.resize(m_nat, (out_w, out_h), interpolation=cv2.INTER_NEAREST) > 0
        else:
            m_small = m_nat > 0
        if int(m_small.sum()) < 10:
            continue
        marks.append(
            {
                "id": int(obj.obj_id),
                "mask": m_small,
                "label_xy": deepest_interior_point(m_small),
            }
        )

    if not marks:
        return encode_rgb_png(canvas_u8, tag=tag)

    canvas_f = canvas_u8.astype(np.float32)
    for mk in marks:
        col_arr = np.array(PALETTE[(int(mk["id"]) - 1) % len(PALETTE)], dtype=np.float32)
        m = mk["mask"]
        canvas_f[m] = 0.86 * canvas_f[m] + 0.14 * col_arr
    rendered = np.clip(canvas_f, 0, 255).astype(np.uint8)

    for mk in marks:
        col = PALETTE[(int(mk["id"]) - 1) % len(PALETTE)]
        contours, _ = cv2.findContours(mk["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rendered, contours, -1, col, 2)

    pil_img = Image.fromarray(rendered)
    draw = ImageDraw.Draw(pil_img)
    font = _get_font(20)
    badge_positions = _place_badges_non_overlapping(marks, out_h, out_w, min_dist=30)

    for mk, (bx, by) in zip(marks, badge_positions):
        col = PALETTE[(int(mk["id"]) - 1) % len(PALETTE)]
        txt = str(int(mk["id"]))
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = 6, 4
        rx0 = bx - tw // 2 - pad_x
        ry0 = by - th // 2 - pad_y
        rx1 = bx + (tw - tw // 2) + pad_x
        ry1 = by + (th - th // 2) + pad_y
        if rx1 - rx0 < 24:
            extra = (24 - (rx1 - rx0)) // 2
            rx0 -= extra
            rx1 += extra
        ix, iy = mk["label_xy"]
        if np.hypot(bx - ix, by - iy) > 16:
            draw.line([(ix, iy), (bx, by)], fill=col, width=2)
        draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=5, fill=(10, 10, 10), outline=col, width=2)
        tx = (rx0 + rx1 - tw) // 2 - bbox[0]
        ty = (ry0 + ry1 - th) // 2 - bbox[1]
        draw.text((tx, ty), txt, fill=(255, 255, 255), font=font)

    return encode_rgb_png(np.asarray(pil_img, dtype=np.uint8), tag=tag)
