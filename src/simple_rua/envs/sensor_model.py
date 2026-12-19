"""Realistic sensor degradation, installed as a wrapper around an adapter's observe path.

This module is the adapter-layer half of the sensor contract:
it turns the simulator's perfect render into what a real rig would deliver, and tags every frame with the
capability flags the measurement core reads (`frame_caps(frame)`).  Nothing here edits `libero_adapter.py`:
`install_sensor_model(adapter, mode)` wraps the *instance's* `_observe_inprocess`, `_observe_socket` and `reset`
(per instance, not per class).

Modes (profile option `sensor_mode`):

| mode     | agentview depth                     | agentview extrinsic error | wrist depth | wrist extrinsic |
|----------|-------------------------------------|---------------------------|-------------|-----------------|
| ideal    | rendered (perfect)                  | none                      | rendered    | none            |
| R        | D435-like (`D435_LIKE`)             | 0.25 deg / 2.5 mm         | none        | none            |
| stress   | D435-like, sigma x2, dropout x1.5   | 0.5 deg / 5 mm            | none        | none            |

Noise model (from our earlier sensor study's `sensor_noise.py`, an engineering approximation, NOT a calibrated sensor model):
axial sigma(z) = a + b z^2 (half the variance in a 1/16-res low-frequency field, half white), depth-edge dropout and
flying pixels, dark/bright-surface dropout, 1 mm quantisation, invalid = 0.0.  One deliberate change: half of the
low-frequency field is **static per (episode, camera)** (fixed-pattern stereo error), the other half is redrawn every
render.  The per-frame marginal distribution is identical to the earlier D435_LIKE model; the change only matters for multi-frame
fusion, which must not be credited with averaging away fixed-pattern error (the measurement core's sigma model knows
this through `FrameCaps.depth_static_frac`).

Seeding: every render draws fresh noise keyed by (mode, replicate, task, seed, camera, per-camera frame index), so a
run is reproducible and independent of which other cameras were requested.  The static field is keyed by
(mode, replicate, task, seed, camera).  The extrinsic error E (reported c2w = true c2w @ E, random axis/direction,
fixed magnitude) is keyed by (mode, replicate, task, seed, camera) and constant within an episode.

Robot mask (`robot_mask_source = "fk_render"`): the adapter's mask is a segmentation render restricted to the
robot's own geoms (`sim.robot_geoms`), i.e. the robot rendered from its joint state; no object segmentation truth is
used anywhere.  A real fk-render is drawn with the *reported* (miscalibrated) camera pose, so in modes with
extrinsic error the mask is re-projected through E^-1 (using the rendered depth of the robot pixels) to land where
the fk-render would put it: misaligned from the robot in the image by the calibration error, as on a real rig.

Gripper width (`gripper_width_source = "measured"`): LIBERO reads finger joints.  RoboDojo profiles will declare
`commanded_estimate`; nothing here changes the value, the flag only travels with the frame.

Public API:
    install_sensor_model(adapter, mode, *, replicate=0, log_path=None) -> SensorModelState
    frame_caps(frame) -> FrameCaps               (defaults to ideal caps for an untagged frame)
    capture_burst(adapter, cam, n) -> list[CameraFrame]   (n fresh renders of the current, static sim state)
    get_mode(name) -> SensorMode ; SENSOR_MODES
"""

from __future__ import annotations

import json
import math
import time
import types
import zlib
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

INV_SQRT2 = 1.0 / math.sqrt(2.0)
CAPS_ATTR = "sensor_caps"


# ----------------------------------------------------------------------------------------------- depth noise model
@dataclass(frozen=True)
class DepthModel:
    name: str
    sigma0_m: float  # sigma(z) = sigma0 + sigma2 * z^2
    sigma2_per_m: float
    lowfreq_downsample: int = 16
    quant_m: float = 0.001
    edge_window_px: int = 5
    edge_range_m: float = 0.03
    p_edge_drop: float = 0.6
    p_flying_of_kept_edges: float = 0.3
    dark_lum: float = 30.0
    p_dark_drop: float = 0.35
    bright_lum: float = 245.0
    p_bright_drop: float = 0.2
    min_z_m: float = 0.0
    far_z_m: float = 0.0
    p_far_drop: float = 0.0
    lf_frac: float = 0.5  # share of axial variance in the low-frequency field
    lf_static_frac: float = 0.5  # share of the low-frequency variance that is static per (episode, camera)

    def scaled(self, sigma_mult: float, drop_mult: float, name: str) -> "DepthModel":
        return replace(
            self,
            name=name,
            sigma0_m=self.sigma0_m * sigma_mult,
            sigma2_per_m=self.sigma2_per_m * sigma_mult,
            p_edge_drop=min(1.0, self.p_edge_drop * drop_mult),
            p_dark_drop=min(1.0, self.p_dark_drop * drop_mult),
            p_bright_drop=min(1.0, self.p_bright_drop * drop_mult),
            p_far_drop=min(1.0, self.p_far_drop * drop_mult),
        )

    @property
    def static_var_frac(self) -> float:
        """Share of the total axial variance that does not change between renders of a static scene."""
        return float(self.lf_frac * self.lf_static_frac)


D435_LIKE = DepthModel(name="d435_like", sigma0_m=0.0008, sigma2_per_m=0.0028, quant_m=0.001)
D435_LIKE_X2 = D435_LIKE.scaled(2.0, 1.5, "d435_like_sigma2x_drop1.5x")
D405_LIKE = DepthModel(name="d405_like", sigma0_m=0.0003, sigma2_per_m=0.002, quant_m=0.0001, min_z_m=0.07, far_z_m=0.6,
                       p_far_drop=0.3)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    f = np.asarray(rgb, dtype=np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _lowfreq_field(rng: np.random.Generator, h: int, w: int, ds: int) -> np.ndarray:
    small = rng.standard_normal((max(2, -(-h // ds)), max(2, -(-w // ds))), dtype=np.float32)
    lf = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    s = float(lf.std())
    if s > 1e-6:
        lf *= 1.0 / s
    return lf


def degrade_depth(depth_m: np.ndarray, rgb: np.ndarray, model: DepthModel, rng: np.random.Generator,
                  static_lf: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Degraded float32 depth (0.0 = invalid) + per-rule pixel fractions.  `static_lf` = unit-std static field."""
    z = np.ascontiguousarray(depth_m, dtype=np.float32)
    h, w = z.shape
    in_valid = np.isfinite(z) & (z > 0.0)
    z_safe = np.where(in_valid, z, 0.0).astype(np.float32)
    sigma = (model.sigma0_m + model.sigma2_per_m * z_safe * z_safe).astype(np.float32)
    ds = max(1, int(model.lowfreq_downsample))
    lf_dyn = _lowfreq_field(rng, h, w, ds)
    if static_lf is not None and model.lf_static_frac > 0.0:
        lf = math.sqrt(model.lf_static_frac) * static_lf + math.sqrt(1.0 - model.lf_static_frac) * lf_dyn
    else:
        lf = lf_dyn
    white = rng.standard_normal((h, w), dtype=np.float32)
    zn = z_safe + sigma * (math.sqrt(model.lf_frac) * lf + math.sqrt(1.0 - model.lf_frac) * white)

    k = np.ones((model.edge_window_px, model.edge_window_px), np.uint8)
    zmax = cv2.dilate(z_safe, k)
    zmin = cv2.erode(z_safe, k)
    zrange = zmax - zmin
    edge = in_valid & (zrange > model.edge_range_m)
    u_edge = rng.random((h, w), dtype=np.float32)
    drop = edge & (u_edge < model.p_edge_drop)
    p_fly_abs = (1.0 - model.p_edge_drop) * model.p_flying_of_kept_edges
    fly = edge & (u_edge >= model.p_edge_drop) & (u_edge < model.p_edge_drop + p_fly_abs)
    n_fly = int(fly.sum())
    if n_fly:
        t = rng.random(n_fly, dtype=np.float32)
        zn[fly] = zmin[fly] + t * zrange[fly]

    lum = _luminance(rgb)
    u_lum = rng.random((h, w), dtype=np.float32)
    dark = (lum < model.dark_lum) & (u_lum < model.p_dark_drop)
    bright = (lum > model.bright_lum) & (u_lum < model.p_bright_drop)
    drop |= dark | bright
    if model.min_z_m > 0.0:
        drop |= z_safe < model.min_z_m
    if model.far_z_m > 0.0 and model.p_far_drop > 0.0:
        drop |= (z_safe > model.far_z_m) & (rng.random((h, w), dtype=np.float32) < model.p_far_drop)
    q = float(model.quant_m)
    if q > 0.0:
        zn = np.round(zn / q) * q
    zn = zn.astype(np.float32)
    bad = drop | (~in_valid) | ~(zn > 0.0)
    zn[bad] = 0.0
    n = float(h * w)
    return np.ascontiguousarray(zn), {
        "edge": float(edge.sum()) / n,
        "flying": n_fly / n,
        "dark_drop": float(dark.sum()) / n,
        "bright_drop": float(bright.sum()) / n,
        "valid_out": float((zn > 0).sum()) / n,
    }


# ----------------------------------------------------------------------------------------------- modes and caps
@dataclass(frozen=True)
class CameraSensorSpec:
    depth: str = "sensor"  # "sensor" | "none" | "estimated"
    model: DepthModel | None = None  # None with depth="sensor" = perfect rendered depth
    extrinsic_deg: float = 0.0
    extrinsic_mm: float = 0.0


@dataclass(frozen=True)
class SensorMode:
    name: str
    cams: tuple[tuple[str, CameraSensorSpec], ...]
    robot_mask_source: str = "fk_render"
    gripper_width_source: str = "measured"

    def spec(self, cam: str) -> CameraSensorSpec:
        for c, s in self.cams:
            if c == cam:
                return s
        return CameraSensorSpec()


SENSOR_MODES: dict[str, SensorMode] = {
    "ideal": SensorMode("ideal", (("agentview", CameraSensorSpec()), ("wrist", CameraSensorSpec()))),
    "R": SensorMode(
        "R",
        (
            ("agentview", CameraSensorSpec("sensor", D435_LIKE, 0.25, 2.5)),
            ("wrist", CameraSensorSpec("none")),
        ),
    ),
    "stress": SensorMode(
        "stress",
        (
            ("agentview", CameraSensorSpec("sensor", D435_LIKE_X2, 0.5, 5.0)),
            ("wrist", CameraSensorSpec("none")),
        ),
    ),
}
_MODE_ID = {"ideal": 0, "R": 1, "stress": 2}


def get_mode(mode: str | SensorMode) -> SensorMode:
    if isinstance(mode, SensorMode):
        return mode
    if mode not in SENSOR_MODES:
        raise ValueError(f"unknown sensor_mode {mode!r}; valid: {sorted(SENSOR_MODES)}")
    return SENSOR_MODES[mode]


@dataclass(frozen=True)
class FrameCaps:
    """Capability flags delivered with every frame (spec §5.1).  sigma_z(z) = a + b z^2 (metres)."""

    cam: str
    mode: str = "ideal"
    depth_source: str = "sensor"  # sensor | estimated | none
    depth_sigma_a_m: float = 0.0
    depth_sigma_b_per_m: float = 0.0
    depth_static_frac: float = 0.0  # share of axial variance that is static across renders
    depth_lowfreq_px: int = 16  # correlation length of the low-frequency field at native res
    extrinsic_sigma_deg: float = 0.0
    extrinsic_sigma_mm: float = 0.0
    robot_mask_source: str = "fk_render"
    gripper_width_source: str = "measured"
    frame_seq: int = 0  # per-camera render counter in the episode
    step: int = -1  # control step the frame was rendered at
    n_fused: int = 1  # >1 for a multi-frame median built by the measurement core
    estimated_sigma_m: float = 0.0  # per-pixel sigma of an estimated-depth map (0 = n/a)

    def sigma_z(self, z_m: Any) -> Any:
        z = np.asarray(z_m, dtype=np.float64)
        return self.depth_sigma_a_m + self.depth_sigma_b_per_m * z * z

    @property
    def has_depth(self) -> bool:
        return self.depth_source != "none"

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def frame_caps(frame: Any) -> FrameCaps:
    """Caps of a frame; an untagged frame (no sensor model installed) is reported as ideal sensor depth."""
    c = getattr(frame, CAPS_ATTR, None)
    if isinstance(c, FrameCaps):
        return c
    d = np.asarray(getattr(frame, "depth_native_m", np.zeros((1, 1))))
    has = bool(np.any(np.isfinite(d) & (d > 0)))
    return FrameCaps(cam=str(getattr(frame, "cam", "?")), depth_source="sensor" if has else "none")


def tag_frame(frame: Any, caps: FrameCaps) -> Any:
    object.__setattr__(frame, CAPS_ATTR, caps)
    return frame


# ----------------------------------------------------------------------------------------------- extrinsic error
def _key(*parts: Any) -> list[int]:
    out: list[int] = []
    for p in parts:
        if isinstance(p, str):
            out.append(zlib.crc32(p.encode()) & 0xFFFFFFFF)
        else:
            out.append(int(p) & 0xFFFFFFFF)
    return out


def extrinsic_error(mode: str, replicate: int, task: str, seed: int, cam: str, rot_deg: float, trans_mm: float) -> np.ndarray:
    """Rigid error E in the camera frame (reported c2w = true c2w @ E): random axis/direction, fixed magnitude."""
    rng = np.random.default_rng(np.random.SeedSequence(_key("extr", mode, replicate, task, seed, cam)))
    ax = rng.standard_normal(3)
    ax /= np.linalg.norm(ax)
    dr = rng.standard_normal(3)
    dr /= np.linalg.norm(dr)
    th = math.radians(float(rot_deg))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    E = np.eye(4)
    E[:3, :3] = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)
    E[:3, 3] = (float(trans_mm) / 1000.0) * dr
    return E


def _gl_local_from_pixels(frame: Any, xs: np.ndarray, ys: np.ndarray, d: np.ndarray) -> np.ndarray:
    """MuJoCo/OpenGL camera-frame points (camera looks along -z, +y up) of pixels with optical depth d."""
    return np.stack([(xs - frame.cx) / frame.fx * d, -(ys - frame.cy) / frame.fy * d, -d], axis=1)


def warp_robot_mask(frame: Any, mask: np.ndarray, depth_true: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Where an fk-render drawn with the reported pose (true @ E) puts the robot pixels: project E^-1 p_c."""
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return m.copy()
    d = np.asarray(depth_true, dtype=np.float64)[ys, xs]
    ok = np.isfinite(d) & (d > 0)
    ys, xs, d = ys[ok], xs[ok], d[ok]
    pc = _gl_local_from_pixels(frame, xs.astype(np.float64), ys.astype(np.float64), d)
    Ei = np.linalg.inv(E)
    q = pc @ Ei[:3, :3].T + Ei[:3, 3]
    dep = -q[:, 2]
    good = dep > 1e-4
    u = frame.cx + frame.fx * q[good, 0] / dep[good]
    v = frame.cy - frame.fy * q[good, 1] / dep[good]
    h, w = m.shape
    ui = np.round(u).astype(np.int64)
    vi = np.round(v).astype(np.int64)
    inb = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out = np.zeros_like(m)
    out[vi[inb], ui[inb]] = True
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    return out


# ----------------------------------------------------------------------------------------------- the wrapper
@dataclass
class SensorModelState:
    mode: SensorMode
    replicate: int = 0
    task: str = ""
    seed: int = 0
    cam_seq: dict[str, int] = field(default_factory=dict)
    static_lf: dict[str, np.ndarray] = field(default_factory=dict)
    extr: dict[str, np.ndarray] = field(default_factory=dict)
    n_frames: int = 0
    ms_total: float = 0.0
    log_path: str | None = None
    last_stats: dict[str, dict[str, float]] = field(default_factory=dict)

    def begin_episode(self, task: str, seed: int) -> None:
        self.task, self.seed = str(task).strip(), int(seed)
        self.cam_seq = {}
        self.static_lf = {}
        self.extr = {}

    def extrinsic_E(self, cam: str) -> np.ndarray | None:
        sp = self.mode.spec(cam)
        if sp.extrinsic_deg <= 0 and sp.extrinsic_mm <= 0:
            return None
        if cam not in self.extr:
            self.extr[cam] = extrinsic_error(self.mode.name, self.replicate, self.task, self.seed, cam, sp.extrinsic_deg,
                                             sp.extrinsic_mm)
        return self.extr[cam]

    def caps_for(self, cam: str, seq: int, step: int) -> FrameCaps:
        sp = self.mode.spec(cam)
        a = b = sfrac = 0.0
        if sp.depth == "sensor" and sp.model is not None:
            a, b, sfrac = sp.model.sigma0_m, sp.model.sigma2_per_m, sp.model.static_var_frac
        return FrameCaps(
            cam=cam, mode=self.mode.name, depth_source=sp.depth, depth_sigma_a_m=a, depth_sigma_b_per_m=b,
            depth_static_frac=sfrac, depth_lowfreq_px=int(sp.model.lowfreq_downsample) if sp.model else 16,
            extrinsic_sigma_deg=sp.extrinsic_deg, extrinsic_sigma_mm=sp.extrinsic_mm,
            robot_mask_source=self.mode.robot_mask_source, gripper_width_source=self.mode.gripper_width_source,
            frame_seq=seq, step=step,
        )

    def degrade(self, frame: Any, step: int) -> Any:
        t0 = time.perf_counter()
        cam = str(frame.cam)
        sp = self.mode.spec(cam)
        seq = self.cam_seq.get(cam, 0)
        self.cam_seq[cam] = seq + 1
        caps = self.caps_for(cam, seq, step)
        d_true = np.asarray(frame.depth_native_m, dtype=np.float32)
        kw: dict[str, Any] = {}
        stats: dict[str, float] = {}
        if sp.depth == "none":
            kw["depth_native_m"] = np.zeros_like(d_true, dtype=np.float32)
        elif sp.depth == "sensor" and sp.model is not None:
            if cam not in self.static_lf:
                rs = np.random.default_rng(np.random.SeedSequence(_key("static", self.mode.name, self.replicate, self.task, self.seed, cam)))
                self.static_lf[cam] = _lowfreq_field(rs, d_true.shape[0], d_true.shape[1], int(sp.model.lowfreq_downsample))
            rng = np.random.default_rng(np.random.SeedSequence(_key("frame", self.mode.name, self.replicate, self.task, self.seed, cam, seq)))
            dn, stats = degrade_depth(d_true, frame.rgb_native, sp.model, rng, self.static_lf[cam])
            kw["depth_native_m"] = dn
        elif sp.depth == "estimated":
            raise NotImplementedError("estimated depth needs an estimator client; use install_sensor_model(..., estimator=...)")
        E = self.extrinsic_E(cam)
        if E is not None:
            kw["cam_to_world_4x4"] = np.asarray(frame.cam_to_world_4x4, dtype=np.float64) @ E
            if frame.robot_mask_native is not None:
                kw["robot_mask_native"] = warp_robot_mask(frame, frame.robot_mask_native, d_true, E)
        new = replace(frame, **kw)
        tag_frame(new, caps)
        dt = 1000.0 * (time.perf_counter() - t0)
        self.n_frames += 1
        self.ms_total += dt
        stats["ms"] = round(dt, 1)
        self.last_stats[cam] = stats
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"mode": self.mode.name, "rep": self.replicate, "task": self.task, "seed": self.seed,
                                    "cam": cam, "seq": seq, "step": step, **{k: round(float(v), 5) for k, v in stats.items()}}) + "\n")
        return new


def install_sensor_model(adapter: Any, mode: str | SensorMode, *, replicate: int = 0, log_path: str | None = None,
                         estimator: Any = None) -> SensorModelState:
    """Wrap `adapter`'s observe path (this instance only) so every new render is degraded per `mode`.

    `estimator(av_frame, wr_frame) -> (depth, sigma_px_m)` is accepted for a camera whose spec says
    depth="estimated" (e.g. a DA3 two-view depth client); its frames are tagged depth_source="estimated".
    Idempotent for the same mode; refuses a second, different mode on the same adapter.
    """
    m = get_mode(mode)
    cur = getattr(adapter, "_srua_sensor_state", None)
    if cur is not None:
        if cur.mode.name != m.name or cur.replicate != int(replicate):
            raise RuntimeError(f"sensor model already installed ({cur.mode.name}, rep {cur.replicate}); refusing {m.name}")
        return cur
    st = SensorModelState(mode=m, replicate=int(replicate), log_path=log_path)
    if estimator is not None:
        st.estimator = estimator  # type: ignore[attr-defined]
    cls = type(adapter)
    orig_inproc = cls._observe_inprocess
    orig_sock = cls._observe_socket
    orig_reset = cls.reset

    def _wrap(orig: Any) -> Any:
        def observe(self: Any, req_cams: list[str]) -> dict[str, Any]:
            out = orig(self, req_cams)
            step = int(getattr(self, "_steps_used", -1))
            for cam in list(out.keys()):
                fr = out[cam]
                if isinstance(getattr(fr, CAPS_ATTR, None), FrameCaps):
                    continue  # cached frame, already degraded
                new = st.degrade(fr, step)
                out[cam] = new
                if self._last_frames.get(cam) is fr:
                    self._last_frames[cam] = new
            return out

        return observe

    def reset(self: Any, task: str, seed: int, *a: Any, **k: Any) -> Any:
        st.begin_episode(task, seed)
        return orig_reset(self, task, seed, *a, **k)

    adapter._observe_inprocess = types.MethodType(_wrap(orig_inproc), adapter)
    adapter._observe_socket = types.MethodType(_wrap(orig_sock), adapter)
    adapter.reset = types.MethodType(reset, adapter)
    adapter._srua_sensor_state = st
    if getattr(adapter, "_task", ""):
        st.begin_episode(adapter._task, getattr(adapter, "_seed", 0))
    return st


def sensor_state(adapter: Any) -> SensorModelState | None:
    return getattr(adapter, "_srua_sensor_state", None)


def capture_burst(adapter: Any, cam: str, n: int) -> list[Any]:
    """`n` fresh renders of `cam` at the current (static) sim state, each with its own noise draw.

    The adapter's frame cache is bypassed for `cam` only; afterwards it holds the last burst frame.  This is the
    adapter-level equivalent of grabbing n consecutive frames from a static scene on a real rig.  Without a sensor
    model the renders are identical (perfect depth) and n=1 is returned.
    """
    n = max(1, int(n))
    if sensor_state(adapter) is None or sensor_state(adapter).mode.spec(cam).model is None:
        return [adapter.observe_cameras([cam])[cam]]
    frames: list[Any] = []
    for _ in range(n):
        adapter._last_frames.pop(cam, None)
        if getattr(adapter, "_sock_client", None) is not None:
            fr = adapter._observe_socket([cam])[cam]
        else:
            fr = adapter._observe_inprocess([cam])[cam]
        frames.append(fr)
    return frames
