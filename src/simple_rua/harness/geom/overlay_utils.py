"""Calibrated visual overlays & 3D->2D projection rendering for the end-effector tools.

Strictly uses observable camera intrinsics/extrinsics (`CameraFrame`), `base_to_table_4x4`,
and robot proprioception / candidate EEF poses. Zero simulator ground truth.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simple_rua.envs.base import encode_rgb_png
from simple_rua.harness.geom.pose_math import project_points
from simple_rua.harness.types import CameraFrame, ImagePayload
from simple_rua.perception.som import _get_font


def _table_to_base_m(pts_table_cm: np.ndarray, T_base_to_table: np.ndarray) -> np.ndarray:
    P = np.asarray(pts_table_cm, dtype=np.float64).reshape(-1, 3) / 100.0
    Ti = np.linalg.inv(np.asarray(T_base_to_table, dtype=np.float64))
    return P @ Ti[:3, :3].T + Ti[:3, 3]


def _project_table_cm(
    frame: CameraFrame,
    T_base_to_table: np.ndarray,
    pts_table_cm: Sequence[Sequence[float]] | np.ndarray,
    out_w: int,
    out_h: int,
    crop_norm_1000: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project table-frame cm points `(N, 3)` into `(uv_out (N, 2), depth_m (N,))` of rendered image."""
    pts_b = _table_to_base_m(np.asarray(pts_table_cm, dtype=np.float64), T_base_to_table)
    uv_nat, dep = project_points(frame, pts_b)
    nat_h, nat_w = int(frame.rgb_native.shape[0]), int(frame.rgb_native.shape[1])
    norm_u = uv_nat[:, 0] / max(1.0, float(nat_w)) * 1000.0
    norm_v = uv_nat[:, 1] / max(1.0, float(nat_h)) * 1000.0
    if crop_norm_1000 is not None and len(crop_norm_1000) == 4:
        x0, y0, x1, y1 = [float(v) for v in crop_norm_1000]
        u = (norm_u - x0) / max(1e-6, x1 - x0) * float(out_w)
        v = (norm_v - y0) / max(1e-6, y1 - y0) * float(out_h)
    else:
        u = norm_u / 1000.0 * float(out_w)
        v = norm_v / 1000.0 * float(out_h)
    return np.stack([u, v], axis=1), dep


def _draw_text_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    *,
    font: Any,
    fg: tuple[int, int, int] = (255, 255, 255),
    bg: tuple[int, int, int] = (15, 15, 18),
    outline: tuple[int, int, int] | None = None,
    pad: int = 3,
    img_w: int = 512,
    img_h: int = 512,
) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x = int(round(xy[0]))
    y = int(round(xy[1]))
    x = max(pad + 1, min(img_w - tw - pad - 2, x))
    y = max(pad + 1, min(img_h - th - pad - 2, y))
    rect = [x - pad, y - pad, x + tw + pad, y + th + pad]
    draw.rounded_rectangle(rect, radius=3, fill=bg, outline=outline, width=1 if outline else 0)
    draw.text((x - bb[0], y - bb[1]), text, fill=fg, font=font)


def draw_calibrated_overlay(
    rgb_u8: np.ndarray,
    frame: CameraFrame,
    T_base_to_table: np.ndarray,
    *,
    crop_norm_1000: Sequence[float] | None = None,
    cam_label: str | None = None,
    tcp_table_cm: Sequence[float] | None = None,
    hand_R_table: np.ndarray | None = None,
    hand_opening_cm: float | None = None,
    draw_tcp: bool = False,
    draw_compass: bool = True,
    draw_grid: bool = True,
    outer_ruler: bool = False,
) -> np.ndarray:
    """Overlay crisp 0..1000 border ticks + optional camera-derived table-frame compass (+ optional TCP crosshair).

    When `outer_ruler=True`, ticks and numbers are placed in dedicated outer dark strips
    outside the RGB image so 100% of RGB pixels remain unoccluded (critical for fine OCR/labels on zooms).
    """
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])

    x0, y0, x1, y1 = (
        [float(v) for v in crop_norm_1000]
        if (crop_norm_1000 is not None and len(crop_norm_1000) == 4)
        else [0.0, 0.0, 1000.0, 1000.0]
    )
    span_x = max(1.0, x1 - x0)
    span_y = max(1.0, y1 - y0)
    step_x = 100.0 if span_x >= 450 else (50.0 if span_x >= 180 else 25.0)
    step_y = 100.0 if span_y >= 450 else (50.0 if span_y >= 180 else 25.0)

    if outer_ruler:
        pad_t, pad_l = 18, 28
        canvas = np.full((h + pad_t, w + pad_l, 3), 16, dtype=np.uint8)
        canvas[pad_t : pad_t + h, pad_l : pad_l + w] = arr
        pil = Image.fromarray(canvas)
        draw = ImageDraw.Draw(pil, "RGBA")
        f_small = _get_font(10)
        f_med = _get_font(11)
        # Subtle divider lines between ruler strips and RGB frame
        draw.line([(pad_l - 1, pad_t - 1), (pad_l + w, pad_t - 1)], fill=(90, 95, 110, 220), width=1)
        draw.line([(pad_l - 1, pad_t - 1), (pad_l - 1, pad_t + h)], fill=(90, 95, 110, 220), width=1)

        # Top outer ruler ticks (global 0..1000 x)
        gx = math.ceil(x0 / step_x) * step_x
        while gx <= x1 - 1e-6:
            px = pad_l + int(round((gx - x0) / span_x * w))
            if pad_l + 6 <= px <= pad_l + w - 6:
                draw.line([(px, pad_t - 5), (px, pad_t - 1)], fill=(235, 235, 240, 240), width=1)
                if draw_grid:
                    draw.line([(px, pad_t), (px, pad_t + h)], fill=(255, 255, 255, 18), width=1)
                show_num = (int(round(gx)) % int(round(step_x * (2 if step_x == 100 else 1))) == 0) or span_x < 450
                if show_num and pad_l + 14 <= px <= pad_l + w - 14:
                    lbl = f"{int(round(gx))}"
                    bb = draw.textbbox((0, 0), lbl, font=f_small)
                    tw = bb[2] - bb[0]
                    draw.text((px - tw // 2 - bb[0], 2 - bb[1]), lbl, fill=(225, 230, 240, 245), font=f_small)
            gx += step_x

        # Left outer ruler ticks (global 0..1000 y)
        gy = math.ceil(y0 / step_y) * step_y
        while gy <= y1 - 1e-6:
            py = pad_t + int(round((gy - y0) / span_y * h))
            if pad_t + 6 <= py <= pad_t + h - 6:
                draw.line([(pad_l - 5, py), (pad_l - 1, py)], fill=(235, 235, 240, 240), width=1)
                if draw_grid:
                    draw.line([(pad_l, py), (pad_l + w, py)], fill=(255, 255, 255, 18), width=1)
                show_num = (int(round(gy)) % int(round(step_y * (2 if step_y == 100 else 1))) == 0) or span_y < 450
                if show_num and pad_t + 8 <= py <= pad_t + h - 8:
                    lbl = f"{int(round(gy))}"
                    bb = draw.textbbox((0, 0), lbl, font=f_small)
                    tw, th = bb[2] - bb[0], bb[3] - bb[1]
                    draw.text((pad_l - 7 - tw - bb[0], py - th // 2 - bb[1]), lbl, fill=(225, 230, 240, 245), font=f_small)
            gy += step_y

        # Optional compact compass on FULL views only (never on tight crops)
        if draw_compass:
            c2w = np.asarray(T_base_to_table, dtype=np.float64) @ np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
            cam_right = c2w[:3, 0]
            cam_down = -c2w[:3, 1]
            t_cam = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)[:3, 3]
            if float(np.linalg.norm(t_cam)) > 0.35 and "wrist" not in frame.cam.lower():
                to_ws = np.array([0.45, 0.0, 0.08]) - t_cam
                if float(to_ws @ np.asarray(frame.cam_to_world_4x4)[:3, 2]) > 0.10:
                    cam_down = c2w[:3, 1]
            cx, cy = pad_l + w - 34, pad_t + 34
            rad = 17.0
            draw.rounded_rectangle([cx - 31, cy - 30, cx + 31, cy + 30], radius=5, fill=(10, 12, 16, 165),
                                   outline=(170, 175, 185, 130), width=1)
            for name, vec, col in (
                ("+x", np.array([1.0, 0.0, 0.0]), (255, 95, 95, 255)),
                ("+y", np.array([0.0, 1.0, 0.0]), (85, 240, 120, 255)),
                ("+z", np.array([0.0, 0.0, 1.0]), (100, 190, 255, 255)),
            ):
                du, dv = float(vec @ cam_right), float(vec @ cam_down)
                mag = math.hypot(du, dv)
                if mag < 0.12:
                    continue
                scale = rad * min(1.0, max(0.50, mag)) / mag
                ex, ey = cx + du * scale, cy + dv * scale
                draw.line([(cx, cy), (ex, ey)], fill=col, width=2)
                draw.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=col)
                tx = max(cx - 24, min(cx + 24, cx + du * (scale + 8.0 / mag)))
                ty = max(cy - 23, min(cy + 23, cy + dv * (scale + 8.0 / mag)))
                bb = draw.textbbox((0, 0), name, font=f_small)
                draw.text((tx - (bb[2] - bb[0]) / 2 - bb[0], ty - (bb[3] - bb[1]) / 2 - bb[1]), name, fill=col, font=f_small)

        # Optional subtle current-TCP marker (offset by pad_l, pad_t)
        if draw_tcp and tcp_table_cm is not None:
            uv, dep = _project_table_cm(frame, T_base_to_table, [tcp_table_cm], w, h, crop_norm_1000)
            if dep[0] > 0.04 and 4 <= uv[0, 0] <= w - 4 and 4 <= uv[0, 1] <= h - 4:
                u, v = pad_l + float(uv[0, 0]), pad_t + float(uv[0, 1])
                draw.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(0, 240, 255, 235), width=2)
                draw.line([(u - 8, v), (u + 8, v)], fill=(0, 240, 255, 235), width=1)
                draw.line([(u, v - 8), (u, v + 8)], fill=(0, 240, 255, 235), width=1)

        return np.asarray(pil.convert("RGB"), dtype=np.uint8)

    pil = Image.fromarray(arr)
    draw = ImageDraw.Draw(pil, "RGBA")
    f_small = _get_font(11)
    f_med = _get_font(12)

    # Top edge ticks (global 0..1000 x)
    gx = math.ceil(x0 / step_x) * step_x
    while gx <= x1 - 1e-6:
        px = int(round((gx - x0) / span_x * w))
        if 24 <= px <= w - 85:
            draw.line([(px, 0), (px, 8)], fill=(255, 255, 255, 210), width=1)
            if draw_grid:
                draw.line([(px, 8), (px, h)], fill=(255, 255, 255, 24), width=1)
            if int(round(gx)) % int(round(step_x * (2 if step_x == 100 else 1))) == 0 or span_x < 450:
                lbl = f"{int(round(gx))}"
                bb = draw.textbbox((0, 0), lbl, font=f_small)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                draw.rectangle([px - tw // 2 - 2, 9, px + tw // 2 + 2, 11 + th], fill=(0, 0, 0, 150))
                draw.text((px - tw // 2 - bb[0], 10 - bb[1]), lbl, fill=(240, 240, 240, 235), font=f_small)
        gx += step_x

    # Left edge ticks (global 0..1000 y)
    gy = math.ceil(y0 / step_y) * step_y
    while gy <= y1 - 1e-6:
        py = int(round((gy - y0) / span_y * h))
        if 24 <= py <= h - 18:
            draw.line([(0, py), (8, py)], fill=(255, 255, 255, 210), width=1)
            if draw_grid:
                draw.line([(8, py), (w, py)], fill=(255, 255, 255, 24), width=1)
            if int(round(gy)) % int(round(step_y * (2 if step_y == 100 else 1))) == 0 or span_y < 450:
                lbl = f"{int(round(gy))}"
                bb = draw.textbbox((0, 0), lbl, font=f_small)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                draw.rectangle([9, py - th // 2 - 1, 13 + tw, py + th // 2 + 2], fill=(0, 0, 0, 150))
                draw.text((11 - bb[0], py - th // 2 - bb[1]), lbl, fill=(240, 240, 240, 235), font=f_small)
        gy += step_y

    # Top-right compact table-frame compass derived purely from cam_to_world_4x4
    if draw_compass:
        c2w = np.asarray(T_base_to_table, dtype=np.float64) @ np.asarray(frame.cam_to_world_4x4, dtype=np.float64)
        cam_right = c2w[:3, 0]
        cam_down = -c2w[:3, 1]  # MuJoCo/OpenGL +y is up -> image down is -y_cam
        # Check OpenCV convention fallback
        t_cam = np.asarray(frame.cam_to_world_4x4, dtype=np.float64)[:3, 3]
        if float(np.linalg.norm(t_cam)) > 0.35 and "wrist" not in frame.cam.lower():
            to_ws = np.array([0.45, 0.0, 0.08]) - t_cam
            if float(to_ws @ np.asarray(frame.cam_to_world_4x4)[:3, 2]) > 0.10:
                cam_down = c2w[:3, 1]

        cx, cy = w - 48, 46
        rad = 22.0
        draw.rounded_rectangle([cx - 44, cy - 42, cx + 44, cy + 42], radius=6, fill=(10, 12, 16, 180),
                               outline=(180, 180, 190, 140), width=1)
        axes = [
            ("+x", np.array([1.0, 0.0, 0.0]), (255, 95, 95, 255)),
            ("+y", np.array([0.0, 1.0, 0.0]), (85, 240, 120, 255)),
            ("+z", np.array([0.0, 0.0, 1.0]), (100, 190, 255, 255)),
        ]
        for name, vec, col in axes:
            du = float(vec @ cam_right)
            dv = float(vec @ cam_down)
            mag = math.hypot(du, dv)
            if mag < 0.12:
                continue
            scale = rad * min(1.0, max(0.50, mag)) / mag
            ex = cx + du * scale
            ey = cy + dv * scale
            draw.line([(cx, cy), (ex, ey)], fill=col, width=2)
            draw.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=col)
            tx = max(cx - 34, min(cx + 34, cx + du * (scale + 9.0 / mag)))
            ty = max(cy - 34, min(cy + 34, cy + dv * (scale + 9.0 / mag)))
            bb = draw.textbbox((0, 0), name, font=f_small)
            draw.text((tx - (bb[2] - bb[0]) / 2 - bb[0], ty - (bb[3] - bb[1]) / 2 - bb[1]), name, fill=col, font=f_small)

    # Bottom-left tiny camera tag
    tag_txt = cam_label or frame.cam
    _draw_text_pill(draw, (10, h - 22), tag_txt, font=f_med, fg=(240, 245, 255), bg=(10, 12, 16),
                    outline=(120, 140, 165), pad=3, img_w=w, img_h=h)

    # Optional subtle current-TCP marker
    if draw_tcp and tcp_table_cm is not None:
        uv, dep = _project_table_cm(frame, T_base_to_table, [tcp_table_cm], w, h, crop_norm_1000)
        if dep[0] > 0.04 and 4 <= uv[0, 0] <= w - 4 and 4 <= uv[0, 1] <= h - 4:
            u, v = float(uv[0, 0]), float(uv[0, 1])
            draw.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(0, 240, 255, 235), width=2)
            draw.line([(u - 8, v), (u + 8, v)], fill=(0, 240, 255, 235), width=1)
            draw.line([(u, v - 8), (u, v + 8)], fill=(0, 240, 255, 235), width=1)

    return np.asarray(pil.convert("RGB"), dtype=np.uint8)


def decorate_image_payload(
    im: ImagePayload,
    frame: CameraFrame,
    T_base_to_table: np.ndarray,
    *,
    crop_norm_1000: Sequence[float] | None = None,
    cam_label: str | None = None,
    tcp_table_cm: Sequence[float] | None = None,
    draw_tcp: bool = False,
    draw_compass: bool = True,
    draw_grid: bool = True,
    outer_ruler: bool = False,
) -> ImagePayload:
    """Decode an existing PNG ImagePayload, add calibrated border ticks + optional compass, re-encode."""
    buf = np.frombuffer(im.png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return im
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = draw_calibrated_overlay(
        rgb, frame, T_base_to_table, crop_norm_1000=crop_norm_1000, cam_label=cam_label,
        tcp_table_cm=tcp_table_cm, draw_tcp=draw_tcp,
        draw_compass=draw_compass, draw_grid=draw_grid, outer_ruler=outer_ruler,
    )
    return encode_rgb_png(out, tag=im.tag)


def render_pose_preview(
    frame: CameraFrame,
    T_base_to_table: np.ndarray,
    tcp_table_cm: Sequence[float],
    R_table: np.ndarray,
    opening_cm: float,
    *,
    max_side: int = 512,
    tag: str = "check_pose",
    crop_around_tcp: bool = False,
    clean_overlay: bool = False,
) -> ImagePayload | None:
    """Project a candidate EEF pose (TCP + finger pads A/B + approach arrow) onto `frame`."""
    arr = np.ascontiguousarray(frame.rgb_native, dtype=np.uint8)
    nat_h, nat_w = int(arr.shape[0]), int(arr.shape[1])

    tcp = np.asarray(tcp_table_cm, dtype=np.float64).reshape(3)
    R = np.asarray(R_table, dtype=np.float64).reshape(3, 3)
    pointing = R[:, 0]
    closing = R[:, 1]
    half_w = max(0.5, float(opening_cm) * 0.5)

    pad_a = tcp + half_w * closing
    pad_b = tcp - half_w * closing
    # Finger jaw segments: from 4.0 cm back toward wrist to 0.9 cm past TCP along pointing
    pad_a_back = pad_a - 4.0 * pointing
    pad_a_tip = pad_a + 0.9 * pointing
    pad_b_back = pad_b - 4.0 * pointing
    pad_b_tip = pad_b + 0.9 * pointing
    approach_start = tcp - 7.5 * pointing

    pts_3d = np.stack([tcp, pad_a, pad_b, pad_a_back, pad_a_tip, pad_b_back, pad_b_tip, approach_start], axis=0)
    uv_full, dep = _project_table_cm(frame, T_base_to_table, pts_3d, nat_w, nat_h)
    # Require TCP to be in front of camera and roughly inside the image
    if dep[0] < 0.03 or not (-0.08 * nat_w <= uv_full[0, 0] <= 1.08 * nat_w and -0.08 * nat_h <= uv_full[0, 1] <= 1.08 * nat_h):
        return None

    crop_norm = None
    if crop_around_tcp:
        cx_n = uv_full[0, 0] / nat_w * 1000.0
        cy_n = uv_full[0, 1] / nat_h * 1000.0
        half_n = 220.0
        x0 = max(0.0, min(1000.0 - 2 * half_n, cx_n - half_n))
        y0 = max(0.0, min(1000.0 - 2 * half_n, cy_n - half_n))
        x1 = min(1000.0, x0 + 2 * half_n)
        y1 = min(1000.0, y0 + 2 * half_n)
        crop_norm = [round(x0), round(y0), round(x1), round(y1)]
        px0, py0 = int(round(x0 / 1000.0 * nat_w)), int(round(y0 / 1000.0 * nat_h))
        px1, py1 = int(round(x1 / 1000.0 * nat_w)), int(round(y1 / 1000.0 * nat_h))
        sub = arr[py0:py1, px0:px1]
        canvas = cv2.resize(sub, (max_side, max_side), interpolation=cv2.INTER_AREA)
    else:
        scale = float(max_side) / float(max(nat_h, nat_w))
        out_w, out_h = max(1, int(round(nat_w * scale))), max(1, int(round(nat_h * scale)))
        canvas = cv2.resize(arr, (out_w, out_h), interpolation=cv2.INTER_AREA)

    out_h, out_w = canvas.shape[:2]
    uv, dep = _project_table_cm(frame, T_base_to_table, pts_3d, out_w, out_h, crop_norm)

    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil, "RGBA")
    f_lbl = _get_font(13)

    # 1. Approach arrow (orange): approach_start -> tcp
    if dep[7] > 0.02 and dep[0] > 0.02:
        p0, p1 = (float(uv[7, 0]), float(uv[7, 1])), (float(uv[0, 0]), float(uv[0, 1]))
        draw.line([p0, p1], fill=(255, 145, 0, 240), width=3)
        vx, vy = p1[0] - p0[0], p1[1] - p0[1]
        vn = math.hypot(vx, vy)
        if vn > 4.0:
            ux, uy = vx / vn, vy / vn
            lx, ly = p1[0] - 10 * ux - 5 * uy, p1[1] - 10 * uy + 5 * ux
            rx, ry = p1[0] - 10 * ux + 5 * uy, p1[1] - 10 * uy - 5 * ux
            draw.polygon([p1, (lx, ly), (rx, ry)], fill=(255, 145, 0, 240))

    # 2. Finger-closing bar (padA <-> padB) & finger jaw blades
    if dep[1] > 0.02 and dep[2] > 0.02:
        pa, pb = (float(uv[1, 0]), float(uv[1, 1])), (float(uv[2, 0]), float(uv[2, 1]))
        draw.line([pa, pb], fill=(0, 245, 255, 210), width=2)
    if dep[3] > 0.02 and dep[4] > 0.02:
        draw.line([(float(uv[3, 0]), float(uv[3, 1])), (float(uv[4, 0]), float(uv[4, 1]))],
                  fill=(255, 230, 0, 245), width=4)
    if dep[5] > 0.02 and dep[6] > 0.02:
        draw.line([(float(uv[5, 0]), float(uv[5, 1])), (float(uv[6, 0]), float(uv[6, 1]))],
                  fill=(50, 255, 120, 245), width=4)

    # 3. Pad dots + crisp A / B labels
    for idx, ch, col in ((1, "A", (255, 230, 0)), (2, "B", (50, 255, 120))):
        if dep[idx] > 0.02:
            u, v = float(uv[idx, 0]), float(uv[idx, 1])
            draw.ellipse([u - 5, v - 5, u + 5, v + 5], fill=(*col, 245), outline=(10, 10, 10, 255), width=2)
            _draw_text_pill(draw, (u + 7, v - 12), ch, font=f_lbl, fg=col, bg=(10, 10, 14), outline=col,
                            pad=2, img_w=out_w, img_h=out_h)

    # 4. Planned TCP crosshair (cyan)
    u0, v0 = float(uv[0, 0]), float(uv[0, 1])
    draw.ellipse([u0 - 6, v0 - 6, u0 + 6, v0 + 6], outline=(0, 245, 255, 255), width=2)
    draw.line([(u0 - 10, v0), (u0 + 10, v0)], fill=(0, 245, 255, 255), width=2)
    draw.line([(u0, v0 - 10), (u0, v0 + 10)], fill=(0, 245, 255, 255), width=2)

    out_rgb = draw_calibrated_overlay(
        np.asarray(pil.convert("RGB"), dtype=np.uint8),
        frame,
        T_base_to_table,
        crop_norm_1000=crop_norm,
        cam_label=f"{frame.cam} pose preview" + (" (zoom)" if crop_around_tcp else ""),
        draw_compass=(not clean_overlay),
        draw_grid=(not clean_overlay),
        outer_ruler=clean_overlay,
    )
    return encode_rgb_png(out_rgb, tag=tag)


def render_batch_locate_overlay(
    frame: CameraFrame,
    T_base_to_table: np.ndarray,
    points_norm_1000: Sequence[tuple[float, float, bool]],
    *,
    max_side: int = 512,
    tag: str = "locate_batch",
    clean_overlay: bool = False,
    no_border: bool = False,
) -> ImagePayload:
    """Render one calibrated confirmation image marking P1..Pk crosshairs."""
    arr = np.ascontiguousarray(frame.rgb_native, dtype=np.uint8)
    nat_h, nat_w = int(arr.shape[0]), int(arr.shape[1])
    xs = [p[0] for p in points_norm_1000]
    ys = [p[1] for p in points_norm_1000]
    # Tight crop around queried points with generous margin if localized, else full view
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    if span < 550.0:
        pad = max(140.0, span * 0.35)
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        half = min(500.0, max(180.0, 0.5 * span + pad))
        x0 = max(0.0, min(1000.0 - 2 * half, cx - half))
        y0 = max(0.0, min(1000.0 - 2 * half, cy - half))
        crop_norm = [round(x0), round(y0), round(min(1000.0, x0 + 2 * half)), round(min(1000.0, y0 + 2 * half))]
        px0, py0 = int(round(crop_norm[0] / 1000.0 * nat_w)), int(round(crop_norm[1] / 1000.0 * nat_h))
        px1, py1 = int(round(crop_norm[2] / 1000.0 * nat_w)), int(round(crop_norm[3] / 1000.0 * nat_h))
        canvas = cv2.resize(arr[py0:py1, px0:px1], (max_side, max_side), interpolation=cv2.INTER_AREA)
    else:
        crop_norm = [0.0, 0.0, 1000.0, 1000.0]
        scale = float(max_side) / float(max(nat_h, nat_w))
        canvas = cv2.resize(arr, (int(round(nat_w * scale)), int(round(nat_h * scale))), interpolation=cv2.INTER_AREA)

    out_h, out_w = canvas.shape[:2]
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil, "RGBA")
    f_lbl = _get_font(13)
    colors = [
        (0, 240, 255), (255, 215, 0), (50, 250, 110), (255, 100, 220),
        (255, 140, 0), (140, 175, 255), (255, 70, 70), (200, 140, 255),
    ]
    x0, y0, x1, y1 = crop_norm
    for idx, (nx, ny, hit_ok) in enumerate(points_norm_1000, start=1):
        u = (nx - x0) / max(1e-6, x1 - x0) * out_w
        v = (ny - y0) / max(1e-6, y1 - y0) * out_h
        col = colors[(idx - 1) % len(colors)] if hit_ok else (255, 60, 60)
        draw.line([(u - 10, v), (u + 10, v)], fill=(*col, 255), width=2)
        draw.line([(u, v - 10), (u, v + 10)], fill=(*col, 255), width=2)
        draw.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(*col, 255), width=2)
        lbl = f"P{idx}" if hit_ok else f"P{idx}?"
        _draw_text_pill(draw, (u + 8, v - 12), lbl, font=f_lbl, fg=col, bg=(10, 10, 14), outline=col,
                        pad=2, img_w=out_w, img_h=out_h)

    rgb_marked = np.asarray(pil.convert("RGB"), dtype=np.uint8)
    if no_border:
        return encode_rgb_png(rgb_marked, tag=tag)
    out_rgb = draw_calibrated_overlay(
        rgb_marked,
        frame,
        T_base_to_table,
        crop_norm_1000=crop_norm,
        cam_label=f"{frame.cam} locate",
        draw_compass=(not clean_overlay),
        draw_grid=(not clean_overlay),
        outer_ruler=clean_overlay,
    )
    return encode_rgb_png(out_rgb, tag=tag)
