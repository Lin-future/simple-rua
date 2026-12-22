"""Measurement API: the interface the tool server calls.  Contract: the tool contract in harness/contract/
(the contract JSON, tools perceive / locate / measure, receipt.measured_keys,
receipt.row_formats, notes_for_implementers 4, 5, 7, 9, 10, 12, 14).

STATUS: interface frozen 2026-12-03 (signatures + return dataclasses + format_* helpers); all methods implemented
(geometry in `geom/measure.py` MeasureCore, close-up / held checks in `measure_closeup.py`).  Field names and
format_* output are what the model reads: changing them changes the released behaviour.

Conventions (all public numbers):
  - Frame: the TABLE frame of the contract: +x away from the robot, +y to the robot's left, +z up, z = 0 on the table
    surface.  MeasureAPI measures the table height itself (`table_frame()`), or takes the adapter's transform via
    `set_table_frame(base_to_table_4x4)`.  Internally everything is computed in the robot base frame.
  - Units: cm and degrees.  Headings are on the table yaw scale: 0 = +x, 90 = +y, counter-clockwise from above.
    Direction headings (a face, a downhill direction) are in [0, 360); axis headings (a long axis, a level bar) are
    in [-90, 90) because an axis has no sign.
  - Every value is `Num` / `Vec` (value + 1-sigma, see measure_types).  A printed "±s" after a 3-vector is the
    LARGEST per-axis 1-sigma of that vector (so each coordinate is within ±2s about 95% of the time, M10 audit).
  - Every result carries `views` (the cameras whose fresh frames saw the thing).  Anything below coverage is
    `status="unobserved"` (or NOT_FOUND for the model-facing tools) with a reason; no value from an older frame is
    ever substituted (contract note 9).
  - No simulator truth enters any of these calls: only adapter frames (sensor-model wrapped), proprioception and SAM3.
  - Image coordinates are 0..1000 per image axis from the top-left corner.

Part names (contract note 14): handles h1.. lowest first (ties, i.e. |dz| < 1 cm, from the robot's left to right =
+y to -y); surfaces s1.. and openings o1.. highest first.  A later measure of the same kind on the same id renames from
scratch and the result says so (`renamed=True`, the server prints it).  `find_part` re-finds a stored part near its
stored position in fresh frames; if it is not there the answer is NOT_FOUND, never the nearest other part.

Who calls what:
  perceive / locate / measure          -> the model-facing tools of the same name (server formats rows with format_*)
  part_names / find_part               -> BAD_ARGS validation of part / to_part, and execution of grasp / place
  object_state                         -> "last measurement before the action" (for `moved`)
  closeup                              -> the close-up re-measure step inside grasp / place (wrist RGB + agentview depth)
  measure_after / held_check / still   -> the `measured:` / `unobserved:` lines of grasp / place receipts
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from simple_rua.harness.geom.measure_types import Num, Vec

What = Literal["shape", "handles", "surfaces", "openings", "relation"]
WHATS: tuple[str, ...] = ("shape", "handles", "surfaces", "openings", "relation")
ToolCode = Literal["DONE", "NOT_FOUND", "BAD_ARGS"]
OBSERVED, UNOBSERVED = "observed", "unobserved"


# =============================================================================================== small types
@dataclass
class Views:
    """Cameras whose fresh frames saw the thing (segmented and associated), and which of them gave depth."""

    cams: tuple[str, ...] = ()
    depth_cams: tuple[str, ...] = ()  # subset with sensor depth used for the numbers
    n_frames: dict[str, int] = field(default_factory=dict)  # per camera; >1 = multi-frame median (fixed cameras)

    @property
    def n(self) -> int:
        return len(self.cams)

    def short(self) -> str:
        """'2 views' / '1 view' (row formats)."""
        return f"{self.n} view{'s' if self.n != 1 else ''}"

    def long(self) -> str:
        """'(2 views: agentview, wrist)' (measured entries)."""
        return f"({self.short()}: {', '.join(self.cams)})" if self.cams else "(0 views)"


@dataclass
class TableFrame:
    """Base -> table transform.  z = 0 on the measured table surface."""

    base_to_table_4x4: np.ndarray
    table_z_base: Num  # measured table height in the robot base frame (cm), with sigma
    tilt_deg: Num  # measured table tilt
    source: str = "measured"  # measured | adapter


@dataclass
class Unobserved:
    """One 'unobserved' entry: what could not be measured and why (hidden by the hand, outside every view, ...)."""

    what: str  # e.g. "#7", "#4.s1", "close-up of #7"
    why: str

    def text(self) -> str:
        return f"{self.what} ({self.why})"


# =============================================================================================== perceive
@dataclass
class PerceiveRow:
    """receipt.row_formats.perceive_row.  size = (along the long axis, across it, vertical)."""

    id: int
    label: str
    score: float
    centre: Vec  # table frame cm; unknown if no camera with depth saw it
    size: Vec  # (long, wide, high) cm
    yaw_deg: Num  # heading of the long axis, [-90, 90); unknown -> printed 'none' (no long axis in the footprint)
    tilt_deg: Num  # long axis (or up axis) against the vertical
    views: Views
    depth_pct: float | None = None  # share of the object's pixels with valid sensor depth (printed when < 95%)
    edge_clipped: bool = False  # touches an image border: centre/size cover the visible part only
    in_hand: str | None = None  # arm name when the tool server records it as held (filled by the caller via `held`)
    new: bool = False  # issued in this call
    box_1000: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)  # per camera, for the labelled image
    status: str = OBSERVED
    reason: str | None = None


@dataclass
class PerceiveOut:
    code: ToolCode
    summary: str  # text after "perceive -> CODE: "
    rows: list[PerceiveRow]
    images: list[Any] = field(default_factory=list)  # ImagePayload: labelled image(s)
    latency_ms: float = 0.0


# =============================================================================================== locate
@dataclass
class LocateOut:
    """receipt.row_formats.locate."""

    code: ToolCode
    summary: str
    cam: str
    x: float
    y: float
    point: Vec  # table frame cm
    on_id: int | None = None  # object under the pixel (a new id when it was not in the table)
    on_label: str = ""
    on_score: float = 0.0
    new_id: bool = False
    on_table: bool = False  # the point is on the table surface (no object)
    faces: str = ""  # "up" | "down" | "heading H deg"
    normal: tuple[float, float, float] | None = None
    method: str = ""  # depth | depth_median | ray_cloud | triangulate | table_plane (sigma grows in that order)
    views: Views = field(default_factory=Views)
    images: list[Any] = field(default_factory=list)  # crop with the point marked (+ reprojection crop)
    latency_ms: float = 0.0


# =============================================================================================== measure parts
@dataclass
class ShapeOut:
    """receipt.row_formats.measure_shape."""

    id: int
    box: Vec  # (long, wide, high) cm
    heading_deg: Num  # long axis heading in the table, [-90, 90)
    tilt_deg: Num  # long axis against the vertical
    hollow: bool | None  # None = unobserved
    open_toward: str | None = None  # "up" | "heading H deg" (hollow only)
    rim_cm: Num = field(default_factory=lambda: Num(None, None))  # wall thickness at the rim (hollow only)
    narrowest_above_cm: Num = field(default_factory=lambda: Num(None, None))  # min level width of the top band
    narrowest_side_cm: Num = field(default_factory=lambda: Num(None, None))  # min level width of the mid slab
    views: Views = field(default_factory=Views)


@dataclass
class HandlePart:
    """receipt.row_formats.measure_handles (one row)."""

    name: str  # h1, h2, .. lowest first
    centre: Vec
    length: Num  # long size of the bar
    thickness: Num
    bar: str  # "level" | "upright"
    heading_deg: Num  # level bars: heading of the bar axis, [-90, 90)
    sticks_out: tuple[float, float, float] | None  # unit vector from the face behind it toward the bar
    views: Views = field(default_factory=Views)


@dataclass
class SurfacePart:
    """receipt.row_formats.measure_surfaces (one row)."""

    name: str  # s1, s2, .. highest first
    centre: Vec
    size_a: Num  # larger in-plane size
    size_b: Num
    tilt_deg: Num
    downhill_heading_deg: Num  # [0, 360); unknown when the tilt is not significant (printed 'level')
    normal: tuple[float, float, float] | None = None
    views: Views = field(default_factory=Views)


@dataclass
class OpeningPart:
    """receipt.row_formats.measure_openings (one row)."""

    name: str  # o1, o2, .. highest first
    centre: Vec  # centre of the opening plane
    width: Num  # larger in-plane size (side openings: level size)
    height: Num  # smaller in-plane size (side openings: vertical size)
    faces: str  # "up" | "heading H deg"
    normal: tuple[float, float, float] | None = None  # outward unit normal
    depth: Num = field(default_factory=lambda: Num(None, None))  # unknown -> 'depth=unobserved'
    depth_lower_bound: Num = field(default_factory=lambda: Num(None, None))  # when the floor / back wall is not seen
    views: Views = field(default_factory=Views)


@dataclass
class RelationOut:
    """receipt.row_formats.measure_relation: this object (id) against ref.  Numbers only, no verdicts."""

    id: int
    ref: int
    offset: Vec  # centre(id) - centre(ref), (dx, dy, dz) cm
    over_part: str | None = None  # the surface of ref under id, e.g. "s1"
    gap: Num = field(default_factory=lambda: Num(None, None))  # lowest seen point of id above that surface
    overlap_pct: float | None = None  # share of id's footprint over that surface
    in_part: str | None = None  # the opening of ref id is in or at, e.g. "o1"
    inside_pct: float | None = None  # share of id's visible points within the volume behind the opening
    inside_n: int = 0  # number of id's points used
    depth_in: Num = field(default_factory=lambda: Num(None, None))  # centre past the opening plane
    opening_depth: Num = field(default_factory=lambda: Num(None, None))  # D
    tilt_deg: Num = field(default_factory=lambda: Num(None, None, "deg"))  # id's tilt (for measured entries)
    views: Views = field(default_factory=Views)


@dataclass
class MeasureOut:
    """Result of measure(id, what, ref).  Exactly one of shape / parts / relation is filled when code == DONE."""

    code: ToolCode
    summary: str
    id: int
    what: str
    shape: ShapeOut | None = None
    handles: list[HandlePart] = field(default_factory=list)
    surfaces: list[SurfacePart] = field(default_factory=list)
    openings: list[OpeningPart] = field(default_factory=list)
    relation: RelationOut | None = None
    renamed: bool = False  # a previous measure of this kind on this id was replaced (names restart at 1)
    unobserved: list[Unobserved] = field(default_factory=list)
    images: list[Any] = field(default_factory=list)  # marked image(s) with part names drawn
    latency_ms: float = 0.0


# =============================================================================================== action support
@dataclass
class PartFind:
    """find_part: a stored part re-found in fresh frames near its stored position (contract note 14)."""

    id: int
    part: str
    status: Literal["found", "not_found"]
    centre: Vec = field(default_factory=lambda: Vec(None, None))
    moved_cm: float | None = None  # distance from the stored position
    kind: str = ""  # handle | surface | opening
    detail: HandlePart | SurfacePart | OpeningPart | None = None  # the fresh measurement of that part
    reason: str | None = None  # NOT_FOUND reason: what was found instead and where
    views: Views = field(default_factory=Views)


@dataclass
class ObjectState:
    """Centre/tilt/yaw of one object from one fresh snapshot (the reference for `moved`)."""

    id: int
    centre: Vec
    tilt_deg: Num
    yaw_deg: Num
    size: Vec
    step: int
    snapshot_id: int
    views: Views = field(default_factory=Views)
    status: str = OBSERVED
    reason: str | None = None


@dataclass
class Closeup:
    """Close-up re-measure of a target from the wrist camera (RGB) + already measured geometry (contract note 10).

    method: wrist_depth            (the wrist camera has depth)
            wrist_rgb+agentview    (wrist mask -> lateral position; along the wrist ray from agentview depth points)
            triangulate            (wrist mask centroid ray x agentview mask centroid ray)
    status 'unobserved' with reason: hidden by the held object / the hand, outside the wrist view, no mask.
    """

    target: str  # "#7", "#1.h2", "point (x, y, z)"
    status: str  # observed | unobserved
    reason: str | None = None
    centre: Vec = field(default_factory=lambda: Vec(None, None))
    shift_cm: tuple[float, float, float] | None = None  # close-up centre minus the prior centre
    method: str = ""
    size: Vec = field(default_factory=lambda: Vec(None, None))  # (long, wide, high) where measurable
    views: Views = field(default_factory=Views)
    images: list[Any] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class VsEntry:
    """measured_keys after 'vs #id | #id.part | point'."""

    target: str  # "#7" | "#7.s1" | "#7.o1" | "point (x, y, z)"
    offset_xy: tuple[float, float] | None = None  # centre(object) - centre(target) along table x, y (cm)
    half_size_xy: tuple[float, float] | None = None  # (ax, ay) half-size of the target
    gap: Num = field(default_factory=lambda: Num(None, None))
    overlap_pct: float | None = None
    inside_pct: float | None = None
    inside_n: int = 0
    depth_in: Num = field(default_factory=lambda: Num(None, None))
    opening_depth: Num = field(default_factory=lambda: Num(None, None))
    views: Views = field(default_factory=Views)


@dataclass
class MeasuredEntry:
    """One object's 'measured:' entry of a grasp / place receipt (receipt.measured_keys).  Fresh frames only."""

    id: int
    status: str = OBSERVED  # unobserved -> goes to the 'unobserved:' line with `reason`
    reason: str | None = None
    centre: Vec = field(default_factory=lambda: Vec(None, None))
    moved: tuple[float, float, float] | None = None  # centre - before.centre
    tilt_deg: Num = field(default_factory=lambda: Num(None, None, "deg"))
    yaw_deg: Num = field(default_factory=lambda: Num(None, None, "deg"))
    still: tuple[float, float] | None = None  # (displacement cm, seconds between the two fresh frames)
    vs: VsEntry | None = None
    extends: Num = field(default_factory=lambda: Num(None, None))
    between_fingers: str | None = None  # yes | no | unobserved
    views: Views = field(default_factory=Views)
    extra_views: dict[str, Views] = field(default_factory=dict)  # per key group when they differ (extends, fingers)
    snapshot_id: int = -1
    step: int = -1


@dataclass
class HeldCheck:
    extends: Num = field(default_factory=lambda: Num(None, None))
    extends_views: Views = field(default_factory=Views)
    between_fingers: str = UNOBSERVED  # yes | no | unobserved
    fingers_views: Views = field(default_factory=Views)
    reason: str | None = None


# =============================================================================================== API
class MeasureAPI:
    """Measurement API over one adapter (sensor-model wrapped, see adapter/sensor_model.install_sensor_model) and one
    PerceptionEngine (SAM3).  One instance per episode stream; call `reset()` after the adapter's reset.

    Internally: `self.core` (geom/measure.MeasureCore) does the geometry in the robot base frame (metres); this class
    re-associates objects in fresh frames, names parts, converts to the table frame and fills the contract types."""

    PART_TOL_CM = 3.0  # find_part: max(PART_TOL_CM, 3 sigma) around the stored position
    TIE_CM = 1.0

    def __init__(self, adapter: Any, perception: Any, *, config: Any | None = None) -> None:
        from simple_rua.harness.geom.measure import MeasureConfig, MeasureCore

        self.adapter = adapter
        self.perception = perception
        self.config = config or MeasureConfig()
        self.core = MeasureCore(adapter, perception, self.config)
        self.primary = adapter.profile.primary_camera
        self._frame: TableFrame | None = None
        self._parts: dict[int, dict[str, list[dict[str, Any]]]] = {}
        self._extra_ids: set[int] = set()
        self._app: dict[int, np.ndarray] = {}  # colour signature of each object's last primary-camera mask
        self._seen_fr: dict[int, Any] = {}  # primary frame each object was last seen in (for the "was already there" test)

    # ------------------------------------------------------------------------------------------- episode / frame
    def reset(self, *, frames: Mapping[str, Any] | None = None) -> None:
        """Forget parts, snapshots and the table frame (call after adapter.reset and perception.reset)."""
        self.core.latest = None
        self._frame = None
        self._parts.clear()
        self._extra_ids.clear()
        self._app.clear()
        self._seen_fr.clear()

    def issued_ids(self) -> set[int]:
        """Every object id handed to the model this episode (perceive rows and locate-created ids).  measure/closeup
        accept exactly these; anything else is BAD_ARGS."""
        objs = getattr(self.perception, "_objects", {}) or {}
        return {int(k) for k in objs.keys()} | {int(k) for k in self._extra_ids}

    def table_frame(self) -> TableFrame:
        """Measured table plane (agentview depth, fresh frames) -> base->table transform (z shift; tilt reported)."""
        if self._frame is not None:
            return self._frame
        T_ad = getattr(self.adapter, "base_to_table_4x4", None)
        if T_ad is not None:
            T = np.asarray(T_ad, dtype=np.float64)
            self._frame = TableFrame(T, Num(-100.0 * float(T[2, 3]), 0.0), Num(0.0, 0.0, "deg"), "adapter")
            return self._frame
        tp = self.core.table_plane(self.core._snap(None))
        T = np.eye(4)
        if tp["z"].known:
            T[2, 3] = -float(tp["z_m"])
            self._frame = TableFrame(T, tp["z"], tp["tilt_deg"], "measured")
        else:
            self._frame = TableFrame(T, Num(None, None), Num(None, None, "deg"), "unmeasured")
        return self._frame

    def set_table_frame(self, base_to_table_4x4: np.ndarray) -> None:
        """Use the adapter's transform instead of the measured one."""
        T = np.asarray(base_to_table_4x4, dtype=np.float64)
        self._frame = TableFrame(T, Num(-100.0 * float(T[2, 3]), 0.0), Num(0.0, 0.0, "deg"), "adapter")

    def snapshot(self, cams: Sequence[str] | None = None, *, burst: int | None = None) -> Any:
        """Fresh frames of `cams` (default: all) at the current step; fixed cameras: median of `burst` renders."""
        return self.core.snapshot(cams, burst=burst)

    # ------------------------------------------------------------------------------------------- frame helpers
    def _T(self) -> np.ndarray:
        return self.table_frame().base_to_table_4x4

    def _z_extra_cm(self) -> float:
        fr = self.table_frame()
        return float(fr.table_z_base.sigma or 0.0) if fr.source == "measured" else 0.0

    def _pt(self, p_m: Sequence[float]) -> tuple[float, float, float]:
        """base-frame metres -> table-frame cm."""
        T = self._T()
        q = T[:3, :3] @ np.asarray(p_m, dtype=np.float64) + T[:3, 3]
        return (float(q[0] * 100), float(q[1] * 100), float(q[2] * 100))

    def _vec(self, v: Vec, *, absolute: bool = True) -> Vec:
        """base-frame cm Vec -> table-frame cm Vec (absolute positions get the table-height sigma on z)."""
        if not v.known:
            return Vec(None, None)
        T = self._T()
        q = T[:3, :3] @ (np.asarray(v.value) / 100.0) + (T[:3, 3] if absolute else 0.0)
        sg = list(v.sigma)
        if absolute:
            sg[2] = math.hypot(sg[2], self._z_extra_cm())
        return Vec(tuple(float(x * 100) for x in q), tuple(float(x) for x in sg))

    def _dir(self, d: Sequence[float] | None) -> tuple[float, float, float] | None:
        if d is None:
            return None
        q = self._T()[:3, :3] @ np.asarray(d, dtype=np.float64)
        return tuple(float(x) for x in q)

    def _zc(self, z_cm_base: Num) -> Num:
        if not z_cm_base.known:
            return z_cm_base
        T = self._T()
        return Num(float(z_cm_base.value + 100 * T[2, 3]), math.hypot(z_cm_base.sigma, self._z_extra_cm()), "cm")

    def _views(self, snap: Any, cams: Sequence[str]) -> Views:
        cams = tuple(dict.fromkeys(cams))
        return Views(cams=cams, depth_cams=tuple(c for c in cams if snap.caps[c].has_depth and snap.caps[c].depth_source == "sensor"),
                     n_frames={c: int(snap.n_frames.get(c, 1)) for c in cams})

    def _issued(self) -> set[int]:
        return {int(k) for k in self.perception.objects} | self._extra_ids

    # ------------------------------------------------------------------------------------------- association
    def _fresh(self, snap: Any | None = None, cams: Sequence[str] | None = None) -> Any:
        if snap is not None:
            return snap
        if self.core.latest is not None and self.core.latest.step == int(self.adapter.steps_used) and (
                cams is None or all(c in self.core.latest.frames for c in cams)):
            return self.core.latest
        return self.core.snapshot(cams)

    def _remember(self, oid: int, fr: Any, mask: Any) -> None:
        sig = appearance(fr, mask)
        if sig is not None:
            self._app[int(oid)] = sig
        self._seen_fr[int(oid)] = (fr, np.asarray(mask, dtype=bool))  # where it stood before any later move

    def _refresh(self, oid: int, snap: Any, *, near_m: Mapping[str, Any] | None = None) -> tuple[bool, float | None, str]:
        """Make sure `oid` has a primary-camera mask in `snap`.  Returns (found, distance from previous centre, how).

        Candidate masks: (a) box prompt at the projection of its last measured points; (b) with `near_m` (where the
        last action put it: {"xy": (x, y) m base frame, "z_lo", "z_hi"}), a box prompt there; (c) if neither passes, fresh
        detections (detector label when specific, else every detection).  A candidate is kept only when its points look
        like the object (height and footprint within x0.5..x2.2 of the last measurement, colour signature >= 0.5 for
        box prompts, >= 0.6 for detections) and it is not another known object still standing at its stored position
        with a colour at least as similar.  Among the kept candidates the best colour match near the expected spot
        (near_m, else the last position) wins.  None kept -> not found: callers return unobserved."""
        from simple_rua.perception.depth_clean import project
        from simple_rua.harness.geom import measure_ops as mo

        key = (int(oid), self.primary)
        if key in snap.masks:
            return True, 0.0, "mask"
        obj = self.perception.get_object(oid)
        if obj is None:
            return False, None, "unknown id"
        fr = snap.frames.get(self.primary)
        if fr is None:
            return False, None, f"no {self.primary} frame"
        prev_c = np.asarray(obj.center_cm, dtype=np.float64)
        prev_s = np.asarray(obj.size_cm, dtype=np.float64)
        tz = self.core.table_plane(snap)["z_m"]
        my_sig = self._app.get(int(oid))
        others = []
        for k, osig in self._app.items():
            o2 = self.perception.get_object(k)
            if k != int(oid) and o2 is not None:
                others.append((np.asarray(o2.center_cm, dtype=np.float64), float(max(o2.size_cm[0], o2.size_cm[1])), osig))

        ref_fr, ref_m = self._seen_fr.get(int(oid), (None, None))
        if ref_fr is not None and (ref_fr is fr or np.asarray(ref_fr.rgb_native).shape != np.asarray(fr.rgb_native).shape
                                   or ref_m.shape != np.asarray(fr.rgb_native).shape[:2]
                                   or not np.allclose(np.asarray(ref_fr.cam_to_world_4x4), np.asarray(fr.cam_to_world_4x4), atol=1e-3)):
            ref_fr = None

        def _was_there(mask: Any) -> bool:
            """Outside the object's own old mask, the candidate region looks the same as in the frame the object was
            last seen in: whatever it is, it stood there before, so it is not this object arriving (identical twins,
            parts of fixtures).  Undecided (False) when most of the candidate lies on the old mask."""
            if ref_fr is None:
                return False
            m = np.asarray(mask, dtype=bool)
            mo_ = m & ~ref_m
            if mo_.sum() < max(30, 0.5 * m.sum()):
                return False
            a = np.asarray(fr.rgb_native, dtype=np.int16)[mo_]
            b = np.asarray(ref_fr.rgb_native, dtype=np.int16)[mo_]
            return float((np.abs(a - b).max(axis=1) < 20).mean()) >= 0.7

        def _judge(ps: Any, mask: Any, min_sim: float) -> tuple[bool, float, np.ndarray]:
            c = np.median(ps.pts, axis=0) * 100.0
            bx = mo.estimate_box(ps)
            if bx is None:
                return False, 0.0, c
            sz = np.asarray(bx.extent) * 100.0
            hi = float(np.percentile(ps.pts[:, 2], 98) - tz) * 100.0
            # lower bound on height above the table (it may stand in a container: only its top shows), upper bound
            # on its own vertical extent (it may have been lifted)
            if prev_s[2] >= 2.0 and (max(hi, sz[2]) < 0.5 * prev_s[2] or sz[2] > 2.2 * prev_s[2]):
                return False, 0.0, c
            fp_prev, fp_now = float(max(prev_s[0], prev_s[1])), float(max(sz[0], sz[1]))
            if fp_prev >= 2.0 and not (0.5 <= fp_now / fp_prev <= 1.7):
                return False, 0.0, c
            gm_prev, gm_now = math.sqrt(max(prev_s[0] * prev_s[1], 1e-6)), math.sqrt(max(sz[0] * sz[1], 1e-6))
            if gm_prev >= 2.0 and not (0.5 <= gm_now / gm_prev <= 1.8):
                return False, 0.0, c
            if float(np.linalg.norm(c[:2] - prev_c[:2])) > max(3.0, 0.5 * fp_prev) and _was_there(mask):
                return False, 0.0, c
            sg = appearance(fr, mask)
            sim = 1.0
            if my_sig is not None:
                sim = float(np.sum(np.sqrt(my_sig * sg))) if sg is not None else 0.0
                if sim < min_sim:
                    return False, sim, c
            if sg is not None:
                for c2, f2, osig in others:
                    if float(np.linalg.norm(c2 - c)) < max(3.0, 0.35 * f2) and float(np.sum(np.sqrt(osig * sg))) >= max(0.6, sim - 0.05):
                        return False, sim, c
            return True, sim, c

        def _dist(c: np.ndarray) -> float:
            if near_m is not None:
                xy = np.asarray(near_m["xy"], dtype=np.float64) * 100.0
                return float(np.linalg.norm(c[:2] - xy))
            return float(np.linalg.norm(c - prev_c))

        def _box_segs(box: Sequence[float]) -> list[np.ndarray]:
            """Every mask SAM3 offers for the box (the object may be the smaller thing inside a container)."""
            segs = self.perception.segment_raw(fr, box_px=list(box), multimask=True, max_masks=3, min_score=0.05)
            return [np.asarray(s_["mask"], dtype=bool) for s_ in segs or []]

        cands: list[tuple[float, np.ndarray, Any, str, float]] = []

        dbg = bool(__import__("os").environ.get("SIMPLE_RUA_REFRESH_DEBUG"))

        def _try(mask: Any, how: str, min_sim: float) -> None:
            if mask is None:
                return
            ps = self.core._mask_points(fr, mask)
            ps = self.core._clean_object(ps, tz) if ps is not None else None
            if ps is None or len(ps) < 20:
                return
            ok, sim, c = _judge(ps, mask, min_sim)
            if dbg:
                bx_ = mo.estimate_box(ps)
                print(f"[refresh #{oid}] {how}: ok={ok} sim={sim:.2f} c={np.round(c, 1)} size={np.round(bx_.extent * 100, 1) if bx_ else None} "
                      f"prev_c={np.round(prev_c, 1)} prev_s={np.round(prev_s, 1)} d={_dist(c):.1f}", flush=True)
            if ok:
                d = _dist(c)
                cands.append((d - 100.0 * sim, np.asarray(mask, dtype=bool), ps, how, float(np.linalg.norm(c - prev_c))))

        m = self.core._object_mask(oid, snap, self.primary)
        snap.masks.pop(key, None)
        _try(m, "box", 0.6)
        if not cands and obj.points_m is not None and len(obj.points_m):
            # the best-scored mask of the box prompt may be the object merged with what it stands on / next to:
            # try the other masks SAM3 offers for the same box
            uv, dep = project(fr, np.asarray(obj.points_m, dtype=np.float64))
            uv = uv[dep > 0.02]
            if len(uv) >= 5:
                h, w = np.asarray(fr.rgb_native).shape[:2]
                x0, y0 = np.percentile(uv, 1, axis=0)
                x1, y1 = np.percentile(uv, 99, axis=0)
                pad = 0.08 * max(x1 - x0, y1 - y0) + 4
                bx0 = [max(0.0, x0 - pad), max(0.0, y0 - pad), min(w - 1.0, x1 + pad), min(h - 1.0, y1 + pad)]
                if bx0[2] - bx0[0] > 4 and bx0[3] - bx0[1] > 4:
                    for mk in _box_segs(bx0):
                        _try(mk, "box", 0.6)
        if near_m is not None:
            h, w = np.asarray(fr.rgb_native).shape[:2]
            half = 0.5 * float(max(prev_s[0], prev_s[1], 4.0)) / 100.0 + 0.02
            x0, y0 = near_m["xy"]
            zl, zh = float(near_m["z_lo"]), float(near_m["z_hi"])
            corners = np.array([[x0 + sx * half, y0 + sy * half, z] for sx in (-1, 1) for sy in (-1, 1) for z in (zl, zh)])
            uv, dep = project(fr, corners)
            if (dep > 0.02).all():
                bx = [max(0.0, uv[:, 0].min()), max(0.0, uv[:, 1].min()), min(w - 1.0, uv[:, 0].max()), min(h - 1.0, uv[:, 1].max())]
                if bx[2] - bx[0] > 4 and bx[3] - bx[1] > 4:
                    for mk in _box_segs(bx):
                        _try(mk, "near", 0.6)
        if not cands:
            label = obj.label if obj.label and obj.label != "object" else None
            if label:
                segs = list(self.perception.segment_raw(fr, text=label, max_masks=8, min_score=0.12))
            else:
                segs = [{"mask": np.asarray(d.mask_native, dtype=bool), "score": float(d.score)}
                        for d in self.perception._detect_scene_objects(fr, target=None) if d.mask_native is not None]
            for sg in segs:
                _try(sg["mask"], "label" if label else "appearance", 0.6)
        if not cands:
            return False, None, "no mask that matches its size and colour"
        _, mask, ps, how, dist = min(cands, key=lambda c: c[0])
        snap.masks[key] = mask
        obj.mask_native = mask
        obj.points_m = ps.pts[:: max(1, len(ps) // 8000)].astype(np.float32)
        obj._srua_sid = snap.sid  # type: ignore[attr-defined]
        if how != "box" or my_sig is None:
            self._remember(oid, fr, mask)
        return True, dist, how

    def _rgb_view(self, oid: int, snap: Any, cam: str) -> bool:
        """An RGB-only camera 'sees' the object when SAM3 finds a mask that matches its projected silhouette."""
        if (int(oid), cam) in snap.masks:
            return True
        return self.core._object_mask(oid, snap, cam) is not None

    def _object_views(self, oid: int, snap: Any, used_depth: Sequence[str]) -> Views:
        cams = list(used_depth)
        for cam in snap.frames:
            if cam in cams:
                continue
            if not snap.caps[cam].has_depth and self._rgb_view(oid, snap, cam):
                cams.append(cam)
        return self._views(snap, cams)

    # ------------------------------------------------------------------------------------------- model-facing
    def perceive(self, target: str | None = None, cam: str | None = None, *,
                 held: Mapping[int, str] | None = None) -> PerceiveOut:
        """Detect objects in fresh frames of every camera (or only `cam`), associate across cameras, return rows.

        held: {object id: arm name} from the tool server, printed as 'in {arm} hand'.  NOT_FOUND when `target` matches
        nothing (summary lists what was found).  With cam = an RGB-only camera the rows are the known objects that
        camera sees (association by projected silhouette); their numbers come from the depth cameras' fresh frames."""
        import time as _t

        from simple_rua.perception.som import render_som_image

        t0 = _t.perf_counter()
        cams_all = list(self.adapter.profile.cameras)
        if cam is not None and cam not in cams_all:
            return PerceiveOut("BAD_ARGS", f"cam must be one of {', '.join(cams_all)}", [])
        held = dict(held or {})
        snap = self.core.snapshot(cams_all if cam is None else sorted({cam, self.primary}))
        det_cam = cam if cam is not None and snap.caps[cam].has_depth else self.primary
        fr = snap.frames[det_cam]
        tgt = target.strip() if isinstance(target, str) and target.strip() else None
        dets = self.perception._detect_scene_objects(fr, target=tgt)
        matched = self.perception._match_and_update_episode_ids(dets, targeted_query=bool(tgt))
        for o in matched:
            o._srua_sid = snap.sid  # type: ignore[attr-defined]
            if o.mask_native is not None and det_cam == self.primary:
                snap.masks[(int(o.obj_id), self.primary)] = np.asarray(o.mask_native, dtype=bool)
                self._remember(int(o.obj_id), fr, o.mask_native)
        ids = [int(o.obj_id) for o in matched]
        if cam is not None and cam != det_cam:
            ids = [i for i in ids if self._rgb_view(i, snap, cam)]
        rows: list[PerceiveRow] = []
        for oid in ids:
            rows.append(self._perceive_row(oid, snap, held, restrict=cam))
        som = render_som_image(np.asarray(snap.frames[det_cam].rgb_native), [o for o in matched if int(o.obj_id) in ids],
                               cam=det_cam, max_side=self.adapter.profile.model_view_max_side, tag=f"perceive_{det_cam}")
        where = ", ".join(cams_all if cam is None else [cam])
        if not rows:
            known = ", ".join(f"#{o.obj_id} {o.label}" for o in sorted(self.perception.objects.values(), key=lambda o: o.obj_id))
            why = (f"nothing matching {tgt!r} in {where}" if tgt else f"no objects detected in {where}") + (
                f"; known ids: {known}" if known else "")
            return PerceiveOut("NOT_FOUND", why, [], [som], 1000 * (_t.perf_counter() - t0))
        summ = f"{len(rows)} object{'s' if len(rows) != 1 else ''}" + (f" matching {tgt!r}" if tgt else "") + f" in {where}"
        return PerceiveOut("DONE", summ, rows, [som], 1000 * (_t.perf_counter() - t0))

    def _perceive_row(self, oid: int, snap: Any, held: Mapping[int, str], restrict: str | None = None) -> PerceiveRow:
        from simple_rua.perception.depth_clean import clean_frame

        obj = self.perception.get_object(oid)
        r = self.core._row(oid, snap)
        views = self._object_views(oid, snap, r.evidence.cams if r.ok else [])
        m = snap.masks.get((int(oid), self.primary))
        depth_pct = None
        if m is not None and snap.caps[self.primary].has_depth and m.sum() > 0:
            depth_pct = 100.0 * float((m & clean_frame(snap.frames[self.primary]).valid).sum()) / float(m.sum())
        return PerceiveRow(
            id=int(oid), label=str(obj.label), score=float(obj.score),
            centre=self._vec(r.centre) if r.ok else Vec(None, None),
            size=r.extent if r.ok else Vec(None, None),
            yaw_deg=r.yaw_deg if r.ok else Num(None, None, "deg"),
            tilt_deg=r.tilt_deg if r.ok else Num(None, None, "deg"),
            views=views, depth_pct=depth_pct, edge_clipped=bool(r.edge_clipped), in_hand=held.get(int(oid)),
            box_1000={self.primary: tuple(obj.box_norm_1000)} if obj.box_norm_1000 else {},
            status=OBSERVED if r.ok else UNOBSERVED, reason=r.reason,
        )

    def locate(self, cam: str, x: float, y: float) -> LocateOut:
        """3D point under image position (x, y) 0..1000 of `cam`, with sigma, the object there (new id if not in the
        table), which way the surface faces, and a marked crop.  A camera without depth: the pixel ray is intersected
        with other cameras' measured geometry (method ray_cloud) or the table plane (method table_plane); method
        says which.  NOT_FOUND when nothing constrains the ray."""
        import time as _t

        t0 = _t.perf_counter()
        cams_all = list(self.adapter.profile.cameras)
        if cam not in cams_all:
            return LocateOut("BAD_ARGS", f"cam must be one of {', '.join(cams_all)}", cam, x, y, Vec(None, None))
        if not (0.0 <= float(x) <= 1000.0 and 0.0 <= float(y) <= 1000.0):
            return LocateOut("BAD_ARGS", "x and y must be within 0..1000", cam, x, y, Vec(None, None))
        snap = self._fresh(None, cams_all)
        lr = self.core.locate(cam, float(x), float(y), snap, crops=True)
        out = LocateOut("DONE", "", cam, float(x), float(y), Vec(None, None), method=lr.method, images=list(lr.crops))
        if not lr.ok or not lr.point.known:
            out.code = "NOT_FOUND"
            out.summary = f"no 3D point at ({x:.0f}, {y:.0f}) in {cam}: {lr.reason or 'no valid depth'}"
            out.latency_ms = 1000 * (_t.perf_counter() - t0)
            return out
        p_m = np.asarray(lr.point.value) / 100.0
        out.point = self._vec(lr.point)
        out.views = self._views(snap, lr.evidence.cams)
        n = self._normal_at(snap, cam, float(x), float(y), p_m, lr.method, lr.evidence.cams)
        out.normal = self._dir(n) if n is not None else None
        out.faces = faces_text(out.normal) if out.normal is not None else "unobserved"
        if lr.hit_id is not None:
            obj = self.perception.get_object(lr.hit_id)
            out.on_id, out.on_label, out.on_score = int(lr.hit_id), str(obj.label), float(obj.score)
        elif lr.hit == "table":
            out.on_table = True
        else:
            nid = self._new_object_at(snap, cam, float(x), float(y), p_m)
            if nid is not None:
                obj = self.perception.get_object(nid)
                out.on_id, out.on_label, out.on_score, out.new_id = nid, str(obj.label), float(obj.score), True
        out.summary = f"{cam} ({x:.0f}, {y:.0f}) by {out.method}"
        out.latency_ms = 1000 * (_t.perf_counter() - t0)
        return out

    def _normal_at(self, snap: Any, cam: str, x: float, y: float, p_m: np.ndarray, method: str,
                   cams: Sequence[str]) -> np.ndarray | None:
        from simple_rua.perception.depth_clean import backproject, clean_frame
        from simple_rua.harness.geom import measure_ops as mo

        if method == "table_plane":
            return np.array([0.0, 0.0, 1.0])
        if method.startswith("depth"):
            fr = snap.frames[cam]
            cd = clean_frame(fr)
            h, w = cd.depth.shape
            xi, yi = int(round(x / 1000.0 * (w - 1))), int(round(y / 1000.0 * (h - 1)))
            r = 9
            ys, xs = np.mgrid[max(0, yi - r):min(h, yi + r + 1), max(0, xi - r):min(w, xi + r + 1)]
            ok = cd.valid[ys, xs]
            if ok.sum() < 12:
                return None
            P = backproject(fr, xs[ok], ys[ok], cd.depth[ys[ok], xs[ok]])
            P = P[np.linalg.norm(P - p_m, axis=1) < 0.025]
            origin = np.asarray(fr.cam_to_world_4x4)[:3, 3]
        else:
            oc = [c for c in cams if c != cam]
            cl = self.core._cloud(snap, oc[0]) if oc else None
            if cl is None:
                return None
            P = cl.pts[np.linalg.norm(cl.pts - p_m, axis=1) < 0.02]
            origin = np.asarray(snap.frames[cam].cam_to_world_4x4)[:3, 3]
        if len(P) < 12:
            return None
        n, _c = mo.fit_plane_lsq(P)
        if float((origin - p_m) @ n) < 0:
            n = -n
        return n / max(np.linalg.norm(n), 1e-9)

    def _new_object_at(self, snap: Any, cam: str, x: float, y: float, p_m: np.ndarray) -> int | None:
        """Segment the thing under the pixel and register it with a fresh id (label 'object')."""
        from simple_rua.harness.types import PerceivedObject
        from simple_rua.perception.depth_clean import project
        from simple_rua.harness.geom import measure_ops as mo

        fr = snap.frames[cam]
        h, w = np.asarray(fr.rgb_native).shape[:2]
        px, py = x / 1000.0 * (w - 1), y / 1000.0 * (h - 1)
        segs = self.perception.segment_raw(fr, points_px=[(px, py)], point_labels=[1], multimask=True, max_masks=3, min_score=0.05)
        segs = [s for s in segs if s["mask"][int(round(py)), int(round(px))] and s["mask"].sum() < 0.25 * h * w]
        if not segs:
            return None
        sg = min(segs, key=lambda s: int(s["mask"].sum()))
        m = np.asarray(sg["mask"], dtype=bool)
        if snap.caps[cam].has_depth:
            ps = self.core._mask_points(fr, m)
        else:
            cl = self.core._cloud(snap, self.primary)
            if cl is None:
                return None
            uv, dep = project(fr, cl.pts)
            ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            inb = (dep > 0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            sel = np.zeros(len(cl), dtype=bool)
            sel[inb] = m[vi[inb], ui[inb]]
            sel &= np.linalg.norm(cl.pts - p_m, axis=1) < 0.15
            ps = cl.subset(sel) if sel.sum() >= 10 else None
        if ps is None or len(ps) < 10:
            return None
        box = mo.estimate_box(ps)
        if box is None:
            return None
        nid = int(self.perception._allocate_fresh_id())
        ys, xs = np.nonzero(m)
        bn = (int(xs.min() / (w - 1) * 1000), int(ys.min() / (h - 1) * 1000), int(xs.max() / (w - 1) * 1000), int(ys.max() / (h - 1) * 1000))
        obj = PerceivedObject(obj_id=nid, label="object", score=float(sg["score"]),
                              center_cm=tuple(round(float(c) * 100, 2) for c in box.centre),
                              size_cm=tuple(round(float(c) * 100, 2) for c in box.extent), yaw_deg=float(box.yaw_deg or 0.0),
                              cam=cam, box_norm_1000=bn, points_m=ps.pts.astype(np.float32),
                              mask_native=m if cam == self.primary else None)
        self.perception._objects[nid] = obj
        self._extra_ids.add(nid)
        if cam == self.primary:
            snap.masks[(nid, self.primary)] = m
            obj._srua_sid = snap.sid  # type: ignore[attr-defined]
            self._remember(nid, snap.frames[cam], m)
        else:
            snap.masks[(nid, cam)] = m
        return nid

    # ------------------------------------------------------------------------------------------- measure
    def measure(self, id: int, what: str, ref: int | None = None) -> MeasureOut:
        """measure(id, what=shape|handles|surfaces|openings|relation, ref).  BAD_ARGS for an unknown what, a ref with
        what != relation, a missing ref with relation, or an id never issued.  handles / surfaces / openings register
        part names for later grasp / place."""
        import time as _t

        t0 = _t.perf_counter()
        issued = self._issued()
        known = ", ".join(f"#{i}" for i in sorted(issued)) or "none"
        oid = int(id)
        if what not in WHATS:
            return MeasureOut("BAD_ARGS", f"what must be one of {', '.join(WHATS)}", oid, str(what))
        if oid not in issued:
            return MeasureOut("BAD_ARGS", f"id #{oid} was never issued; known ids: {known}", oid, what)
        if what == "relation" and ref is None:
            return MeasureOut("BAD_ARGS", "relation needs ref (the other object's id)", oid, what)
        if what != "relation" and ref is not None:
            return MeasureOut("BAD_ARGS", f"ref is only accepted with what=relation, not with what={what}", oid, what)
        if ref is not None and (int(ref) not in issued or int(ref) == oid):
            return MeasureOut("BAD_ARGS", f"ref must be another issued id; known ids: {known}", oid, what)
        snap = self._fresh(None)
        found, _, _ = self._refresh(oid, snap)
        if not found:
            return MeasureOut("NOT_FOUND", f"#{oid} is not seen in fresh frames of {', '.join(snap.frames)}", oid, what,
                              latency_ms=1000 * (_t.perf_counter() - t0))
        out = MeasureOut("DONE", "", oid, what)
        if what == "shape":
            sh = self._shape(oid, snap)
            if sh is None:
                out.code, out.summary = "NOT_FOUND", f"#{oid} has too few valid depth points in fresh frames"
            else:
                out.shape, out.summary = sh, f"shape of #{oid}"
        elif what in ("handles", "surfaces", "openings"):
            kind = what[:-1]
            parts, why = self._parts_fresh(oid, kind, snap)
            out.renamed = bool(self._parts.get(oid, {}).get(kind))
            self._register(oid, kind, parts)
            if what == "handles":
                out.handles = [p["detail"] for p in parts]
            elif what == "surfaces":
                out.surfaces = [p["detail"] for p in parts]
            else:
                out.openings = [p["detail"] for p in parts]
            n = len(parts)
            out.summary = (f"{n} {what if n != 1 else kind} on #{oid}" if n else f"no {what} found on #{oid} ({why})")
            if out.renamed:
                out.summary += f"; earlier {what} names of #{oid} are replaced"
            out.images = self._part_image(oid, snap, parts)
        else:
            rel = self._relation(oid, int(ref), snap)
            if rel is None:
                out.code, out.summary = "NOT_FOUND", f"#{oid} or #{ref} has too few valid depth points in fresh frames"
            else:
                out.relation, out.summary = rel, f"#{oid} against #{ref}"
        out.latency_ms = 1000 * (_t.perf_counter() - t0)
        return out

    # --- shape
    def _shape(self, oid: int, snap: Any) -> ShapeOut | None:
        from simple_rua.harness.geom import measure_ops as mo
        from simple_rua.harness.geom.measure import object_tilt

        ps, used = self.core.object_points(oid, snap)
        if ps is None or len(ps) < self.config.min_object_points // self.config.stride:
            return None
        box = mo.estimate_box(ps)
        if box is None:
            return None
        ext = mo.vec_cm(box.extent, box.extent_sig)
        tilt = object_tilt(ps)
        pk = mo.top_pocket(ps)
        sides = mo.side_openings(ps)
        sc = max(sides, key=lambda o: o["n_in"]) if sides else None
        hollow, toward, rim = None, None, Num(None, None)
        if pk is not None and (pk["rim_z"] - pk["floor_z"]) >= max(0.015, 3 * pk["sig"]) and pk["len_minor"] >= 0.03:
            hollow, toward = True, "up"
            wall = 0.5 * (float(box.extent[1]) - float(pk["len_minor"]))
            rim = mo.num_cm(max(0.002, wall), mo.quad(pk["cell"], 0.5 * float(box.extent_sig[1]), 0.004))
        elif sc is not None:
            hollow, toward = True, faces_text(self._dir(sc["normal"]))
            rim = Num(None, None)
        else:
            # "solid" only when the top was seen all over; a pocket can hide where it was not (the black bowl in R:
            # its near inner wall and floor are out of sight from the one fixed camera) -> not observed
            cov, n_unseen = mo.top_unseen(ps)
            hollow = False if (cov >= 0.85 and n_unseen < 4) else None
        P = ps.pts
        zl, zh = float(np.percentile(P[:, 2], 2)), float(np.percentile(P[:, 2], 98))
        spread = mo.noise_sigma_spread(ps)
        top = P[P[:, 2] >= zh - 0.03]
        mid = P[(P[:, 2] >= zl + 0.25 * (zh - zl)) & (P[:, 2] <= zl + 0.75 * (zh - zl))]
        w1 = _min_width_xy(top[:, :2]) if len(top) >= 10 else None
        w2 = _min_width_xy(mid[:, :2]) if len(mid) >= 10 else None
        s_w = mo.quad(2.0 * spread, mo.model_sigma("extent_xy", float(box.extent[1])))
        # the middle slab is a side wall: one view never sees all around it (a bottle's mid slab is a half ring)
        s_w2 = mo.quad(s_w, 0.5 * max(0.0, float(box.extent[0]) - w2)) if w2 is not None else s_w
        return ShapeOut(
            id=int(oid), box=ext,
            heading_deg=Num(box.yaw_deg, box.yaw_sig_deg, "deg") if box.yaw_deg is not None else Num(None, None, "deg"),
            tilt_deg=tilt, hollow=hollow, open_toward=toward, rim_cm=rim,
            narrowest_above_cm=mo.num_cm(w1, s_w) if w1 is not None else Num(None, None),
            narrowest_side_cm=mo.num_cm(w2, s_w2) if w2 is not None else Num(None, None),
            views=self._object_views(oid, snap, used),
        )

    # --- parts (fresh, unnamed) -> list of {"kind", "centre_m", "sig_m", "detail", "z"}
    def _parts_fresh(self, oid: int, kind: str, snap: Any) -> tuple[list[dict[str, Any]], str]:
        if kind == "handle":
            return self._handles_fresh(oid, snap)
        if kind == "surface":
            return self._surfaces_fresh(oid, snap)
        return self._openings_fresh(oid, snap)

    def _handles_fresh(self, oid: int, snap: Any) -> tuple[list[dict[str, Any]], str]:
        hr = self.core.handles(oid, snap)
        if not hr.ok:
            return [], hr.reason or "no handle candidates"
        views = self._views(snap, hr.evidence.cams or [self.primary])
        out = []
        for h in hr.handles:  # already sorted: lowest first, ties left to right
            c_m = np.asarray(h.centre.value) / 100.0
            hp = HandlePart(
                name="", centre=self._vec(h.centre), length=h.length, thickness=h.thickness,
                bar="upright" if h.orientation == "vertical" else "level", heading_deg=h.yaw_deg,
                sticks_out=self._dir(h.out_dir), views=views)
            out.append({"kind": "handle", "centre_m": c_m, "sig_m": float(max(h.centre.sigma)) / 100.0, "detail": hp})
        return out, f"{hr.n_raw_candidates} candidate masks"

    def _surfaces_fresh(self, oid: int, snap: Any) -> tuple[list[dict[str, Any]], str]:
        from simple_rua.harness.geom import measure_ops as mo
        from simple_rua.harness.geom.measure import _cells_xyz

        ps, used = self.core.object_points(oid, snap)
        if ps is None or len(ps) < self.config.min_object_points // self.config.stride:
            return [], "too few valid depth points"
        env, surfs = mo.top_surfaces(ps, max_planes=4)
        views = self._views(snap, used)
        s_ext = mo.extrinsic_sigma_axis(ps)
        out = []
        tz = self.core.table_plane(snap)["z_m"]
        for s in surfs:
            if s["n_cells"] < 8 or min(s["extent"]) < 0.03:
                continue
            if float(s["c"][2]) <= tz + max(0.006, 2.0 * s["sig_cell"]) and s["tilt_deg"] < 10.0:
                continue  # the table seen through mask bleed, not a surface of this object
            n_pts = s["n_cells"] * max(1.0, s["pts_per_cell"])
            sz = mo.quad(mo.noise_sigma_of_mean(ps, n_pts), s_ext, mo.model_sigma("surface_z", 0.0), s["rms"] / math.sqrt(s["n_cells"]))
            st = math.degrees(mo.plane_normal_sigma_rad(_cells_xyz(env, s), max(s["rms"], 0.5 * s["sig_cell"]), s["n_cells"]))
            tsig = mo.quad(st, mo.SIGMA_MODEL["surface_tilt_deg"][1], ps.ext_deg, mo.patch_curvature_tilt_deg(s))
            sxy = mo.quad(0.25 * min(s["extent"]), s_ext, 0.005)
            centre = mo.vec_cm(s["c"], (sxy, sxy, sz))
            nx, ny = float(s["n"][0]), float(s["n"][1])
            down = Num(None, None, "deg")
            if math.hypot(nx, ny) > 1e-6 and s["tilt_deg"] > 2.0 * tsig:  # contract: "level" when tilt is within 2 sigma of 0
                d = self._dir((nx, ny, 0.0))
                down = Num(math.degrees(math.atan2(d[1], d[0])) % 360.0,
                           min(180.0, math.degrees(math.radians(tsig) / max(math.radians(s["tilt_deg"]), 1e-3))), "deg")
            sp = SurfacePart(name="", centre=self._vec(centre), size_a=mo.num_cm(s["extent"][0], mo.quad(0.02, 0.1 * s["extent"][0])),
                             size_b=mo.num_cm(s["extent"][1], mo.quad(0.02, 0.1 * s["extent"][1])),
                             tilt_deg=Num(float(s["tilt_deg"]), tsig, "deg"), downhill_heading_deg=down,
                             normal=self._dir(s["n"]), views=views)
            cells = _cells_xyz(env, s)
            out.append({"kind": "surface", "centre_m": np.asarray(s["c"], dtype=np.float64), "sig_m": max(sxy, sz), "detail": sp,
                        "plane": (np.asarray(s["n"], dtype=np.float64), np.asarray(s["c"], dtype=np.float64)),
                        "cells_xy": cells[:, :2], "cell": float(env.cell), "z_sig_m": sz})
        out.sort(key=lambda d: -float(d["centre_m"][2]))
        return out, ("no upward-facing planar area" if not out else "")

    def _openings_fresh(self, oid: int, snap: Any) -> tuple[list[dict[str, Any]], str]:
        from simple_rua.harness.geom import measure_ops as mo

        ps, used = self.core.object_points(oid, snap)
        if ps is None or len(ps) < self.config.min_object_points // self.config.stride:
            return [], "too few valid depth points"
        views = self._views(snap, used)
        s_ext = mo.extrinsic_sigma_axis(ps)
        spread = mo.noise_sigma_spread(ps)
        out = []
        g = mo.top_pocket(ps)
        if g is not None and (g["rim_z"] - g["floor_z"]) >= max(0.012, 3 * g["sig"]) and g["len_minor"] >= 0.03:
            sz = max(g["len_major"], g["len_minor"])
            s_size = mo.quad(mo.model_sigma("opening_size", sz), g["cell"], spread)
            s_c = mo.quad(mo.model_sigma("opening_centre", sz), s_ext, 0.5 * g["cell"])
            s_rim = mo.quad(g["sig"], s_ext, mo.model_sigma("surface_z", 0.0))
            depth = g["rim_z"] - g["floor_z"]
            lower = bool(g["unknown_share"] > 0.15)
            dN = mo.num_cm(depth, mo.quad(mo.model_sigma("opening_depth", depth), 1.5 * g["sig"]))
            op = OpeningPart(name="", centre=self._vec(mo.vec_cm(g["centre"], (s_c, s_c, s_rim))),
                             width=mo.num_cm(g["len_major"], s_size), height=mo.num_cm(g["len_minor"], s_size), faces="up",
                             normal=self._dir((0.0, 0.0, 1.0)), depth=Num(None, None) if lower else dN,
                             depth_lower_bound=dN if lower else Num(None, None), views=views)
            out.append({"kind": "opening", "centre_m": np.asarray(g["centre"], dtype=np.float64), "sig_m": max(s_c, s_rim), "detail": op,
                        "geom": {"facing": "up", "centre": np.asarray(g["centre"]), "major": np.asarray(g["major"]),
                                 "w": g["len_major"], "h": g["len_minor"], "floor": g["floor_z"], "depth": depth}})
        for sc in mo.side_openings(ps):
            sz = max(sc["width"], sc["height"])
            s_size = mo.quad(mo.model_sigma("opening_size", sz), spread)
            s_c = mo.quad(mo.model_sigma("opening_centre", sz), s_ext)
            dN = mo.num_cm(sc["depth"], mo.quad(mo.model_sigma("opening_depth", sc["depth"]), spread))
            nrm = self._dir(sc["normal"])
            # the farthest thing seen through the hole bounds the depth from below unless it is a wall
            # (>= 5 % of the seen-through points near the 95th percentile)
            lower = bool(sc["far_share"] < 0.05)
            op = OpeningPart(name="", centre=self._vec(mo.vec_cm(sc["centre"], (s_c, s_c, s_c))),
                             width=mo.num_cm(sc["width"], s_size), height=mo.num_cm(sc["height"], s_size), faces=faces_text(nrm),
                             normal=nrm, depth=Num(None, None) if lower else dN, depth_lower_bound=dN if lower else Num(None, None),
                             views=views)
            out.append({"kind": "opening", "centre_m": np.asarray(sc["centre"], dtype=np.float64), "sig_m": s_c, "detail": op,
                        "geom": {"facing": "side", "centre": np.asarray(sc["centre"]), "normal": np.asarray(sc["normal"]),
                                 "lat": np.asarray(sc["lat"]), "w": sc["width"], "h": sc["height"], "depth": sc["depth"]}})
        out.sort(key=lambda d: -float(d["centre_m"][2]))
        return out, ("no enclosed depression seen from above and no cavity seen through a side face" if not out else "")

    def _register(self, oid: int, kind: str, parts: list[dict[str, Any]]) -> None:
        prefix = {"handle": "h", "surface": "s", "opening": "o"}[kind]
        for k, p in enumerate(parts, start=1):
            p["name"] = f"{prefix}{k}"
            p["detail"].name = p["name"]
        self._parts.setdefault(int(oid), {})[kind] = parts

    def _part_image(self, oid: int, snap: Any, parts: list[dict[str, Any]]) -> list[Any]:
        import cv2

        from simple_rua.envs.base import downsample_rgb_to_png
        from simple_rua.perception.depth_clean import project

        fr = snap.frames[self.primary]
        rgb = np.ascontiguousarray(fr.rgb_native, dtype=np.uint8).copy()
        m = snap.masks.get((int(oid), self.primary))
        if m is not None:
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, (255, 255, 0), 2)
        for p in parts:
            uv, dep = project(fr, p["centre_m"][None])
            if dep[0] <= 0:
                continue
            u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
            cv2.circle(rgb, (u, v), 9, (0, 0, 0), 4)
            cv2.circle(rgb, (u, v), 9, (255, 60, 60), 2)
            txt = p["name"]
            cv2.putText(rgb, txt, (u + 12, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(rgb, txt, (u + 12, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        return [downsample_rgb_to_png(rgb, max_side=self.adapter.profile.model_view_max_side, tag=f"measure_{oid}")]

    # --- relation
    def _named_or_fresh(self, ref: int, kind: str, snap: Any) -> list[dict[str, Any]]:
        """Fresh parts of `ref`, carrying stored names when they match a stored part (never renames stored parts);
        registers names only when `ref` has none of that kind yet."""
        fresh, _ = self._parts_fresh(ref, kind, snap)
        stored = self._parts.get(int(ref), {}).get(kind)
        if not stored:
            self._register(ref, kind, fresh)
            return fresh
        used = set()
        for p in fresh:
            best = None
            for q in stored:
                d = float(np.linalg.norm(p["centre_m"] - q["centre_m"]))
                tol = max(self.PART_TOL_CM / 100.0, 3.0 * math.hypot(p["sig_m"], q["sig_m"]))
                if d <= tol and q["name"] not in used and (best is None or d < best[0]):
                    best = (d, q["name"])
            if best is not None:
                used.add(best[1])
                p["name"] = best[1]
                p["detail"].name = best[1]
            else:
                p["name"] = None
        return [p for p in fresh if p.get("name")]

    def _relation(self, oid: int, ref: int, snap: Any) -> RelationOut | None:
        from simple_rua.harness.geom import measure_ops as mo

        self._refresh(ref, snap)
        pa, ua = self.core.object_points(oid, snap, exclude_ids=(ref,))
        pb, ub = self.core.object_points(ref, snap, exclude_ids=(oid,))
        if pa is None or pb is None or len(pa) < 15 or len(pb) < 15:
            return None
        ba, bb = mo.estimate_box(pa), mo.estimate_box(pb)
        if ba is None or bb is None:
            return None
        off = np.asarray(ba.centre) - np.asarray(bb.centre)
        s_off = tuple(math.hypot(float(a), float(b)) for a, b in zip(ba.centre_sig, bb.centre_sig))
        rel = RelationOut(id=int(oid), ref=int(ref), offset=self._vec(mo.vec_cm(off, s_off), absolute=False),
                          views=self._views(snap, list(ua) + [c for c in ub if c not in ua]))
        rel.tilt_deg = self._tilt(pa)
        z_lo = float(np.percentile(pa.pts[:, 2], 2))
        s_lo = mo.quad(mo.noise_sigma_of_mean(pa, 30), 0.5 * mo.noise_sigma_spread(pa))
        # surface of ref under id
        best = None
        cands = []
        for s in self._named_or_fresh(ref, "surface", snap):
            n, c = s["plane"]
            xy = np.asarray(ba.centre[:2])
            z_at = float(c[2] - (n[0] * (xy[0] - c[0]) + n[1] * (xy[1] - c[1])) / max(n[2], 0.2))
            if z_at > z_lo + 0.02:
                continue
            ov = _overlap(pa.pts[:, :2], s["cells_xy"], s["cell"])
            if ov <= 0.0:
                continue
            cands.append(((round(ov, 2), z_at), s, z_at, ov))
        if cands:
            best = max(cands, key=lambda c_: c_[0])
            # a ring (basket rim, tray edge) has a lower surface of ref inside it under id: that one is under id
            hull = mo.convex_hull_xy(np.asarray(best[1]["cells_xy"], dtype=np.float64)) if len(best[1]["cells_xy"]) >= 3 else None
            if hull is not None:
                inner = [c_ for c_ in cands if c_[2] < best[2] - 0.01 and c_[3] >= 0.5 * best[3]
                         and float(np.mean(mo.points_in_polygon(np.asarray(c_[1]["cells_xy"], dtype=np.float64), hull,
                                                                margin=0.5 * best[1]["cell"]))) >= 0.8]
                if inner:
                    best = max(inner, key=lambda c_: c_[0])
        if best is not None:
            _, s, z_at, ov = best
            gap = z_lo - z_at
            rel.over_part = s["name"]
            rel.gap = mo.num_cm(gap, mo.quad(s_lo, s["z_sig_m"], mo.model_sigma("gap", 0.0)))
            rel.overlap_pct = 100.0 * ov
        # opening of ref that id is in or at
        bo = None
        for o in self._named_or_fresh(ref, "opening", snap):
            ins, din, n_pts = _inside(pa.pts, np.asarray(ba.centre), o["geom"])
            if ins <= 0.0 and din < -0.03:
                continue
            if bo is None or ins > bo[1]:
                bo = (o, ins, din, n_pts)
        if bo is not None:
            o, ins, din, n_pts = bo
            det: OpeningPart = o["detail"]
            rel.in_part = o["name"]
            rel.inside_pct = 100.0 * ins
            rel.inside_n = int(n_pts)
            s_c = float(max(ba.centre_sig))
            rel.depth_in = mo.num_cm(din, mo.quad(s_c, o["sig_m"]))
            rel.opening_depth = det.depth if det.depth.known else Num(None, None)
        return rel

    def _tilt(self, ps: Any) -> Num:
        from simple_rua.harness.geom.measure import object_tilt

        return object_tilt(ps)

    # ------------------------------------------------------------------------------------------- parts
    def part_names(self, id: int) -> list[str]:
        """Part names measure returned for `id` in this episode (for BAD_ARGS validation of part / to_part)."""
        d = self._parts.get(int(id), {})
        return [p["name"] for k in ("handle", "surface", "opening") for p in d.get(k, [])]

    def find_part(self, id: int, part: str, *, snap: Any | None = None) -> PartFind:
        """Re-find a stored part in fresh frames near its stored position (tolerance max(3 cm, 3 sigma)).
        NOT_FOUND (status='not_found') when not there; reason lists what was found."""
        oid = int(id)
        kinds = {"h": "handle", "s": "surface", "o": "opening"}
        kind = kinds.get(part[:1]) if part else None
        stored = next((p for p in self._parts.get(oid, {}).get(kind or "", []) if p["name"] == part), None)
        if stored is None:
            return PartFind(oid, part, "not_found", reason=f"#{oid} has no part {part!r}; known: {', '.join(self.part_names(oid)) or 'none'}")
        snap = self._fresh(snap)
        found, _, _ = self._refresh(oid, snap)
        if not found:
            return PartFind(oid, part, "not_found", kind=kind, reason=f"#{oid} is not seen in fresh frames")
        fresh, why = self._parts_fresh(oid, kind, snap)
        best = None
        for p in fresh:
            d = float(np.linalg.norm(p["centre_m"] - stored["centre_m"]))
            tol = max(self.PART_TOL_CM / 100.0, 3.0 * math.hypot(p["sig_m"], stored["sig_m"]))
            if d <= tol and (best is None or d < best[0]):
                best = (d, p)
        sc = self._pt(stored["centre_m"])
        if best is None:
            lst = "; ".join(f"a {kind} at {_xyz(self._pt(p['centre_m']))}" for p in fresh) or f"no {kind} ({why})"
            return PartFind(oid, part, "not_found", kind=kind,
                            reason=f"nothing within {self.PART_TOL_CM:.0f} cm of the stored {part} at {_xyz(sc)}; found: {lst}")
        d, p = best
        p["detail"].name = part
        return PartFind(oid, part, "found", centre=p["detail"].centre, moved_cm=100.0 * d, kind=kind, detail=p["detail"],
                        views=p["detail"].views)

    # ------------------------------------------------------------------------------------------- grasp / place support
    def object_state(self, id: int, *, snap: Any | None = None) -> ObjectState:
        """Centre / tilt / yaw / size of `id` in fresh frames (planning reference; also `before` for `moved`)."""
        snap = self._fresh(snap)
        oid = int(id)
        found, _, _ = self._refresh(oid, snap)
        if not found:
            return ObjectState(oid, Vec(None, None), Num(None, None, "deg"), Num(None, None, "deg"), Vec(None, None),
                               snap.step, snap.sid, status=UNOBSERVED, reason="not found in fresh frames")
        r = self.core._row(oid, snap)
        if not r.ok:
            return ObjectState(oid, Vec(None, None), Num(None, None, "deg"), Num(None, None, "deg"), Vec(None, None),
                               snap.step, snap.sid, status=UNOBSERVED, reason=r.reason)
        obj = self.perception.get_object(oid)
        if obj is not None:
            obj.center_cm = tuple(round(x, 2) for x in r.centre.value)
        return ObjectState(oid, self._vec(r.centre), r.tilt_deg, r.yaw_deg, r.extent, snap.step, snap.sid,
                           views=self._views(snap, r.evidence.cams))

    def closeup(self, *, id: int | None = None, part: str | None = None, xyz_cm: Sequence[float] | None = None,
                wrist_cam: str, prior: Vec | None = None, snap: Any | None = None, held_id: int | None = None) -> Closeup:
        """Close-up re-measure from the wrist camera at the current hand pose (frames rendered now).

        Mode R (wrist RGB only): segment the target in the wrist image (box prompt at the prior projected into the
        wrist view), then (a) lateral position from the wrist mask (2D shift that best aligns the projected agentview
        silhouette with the wrist mask) and (b) position along the wrist ray from agentview depth.  With wrist depth
        the wrist points are used directly (method wrist_depth).  status='unobserved' with the reason when the target
        is outside the wrist view, covered by the hand (fk-render robot mask) or the held object, or no matching mask
        is found near the prior."""
        from simple_rua.harness.geom.measure_closeup import closeup as _closeup

        t0 = time.perf_counter()
        out = _closeup(self, id=id, part=part, xyz_cm=xyz_cm, wrist_cam=wrist_cam, prior=prior, snap=snap, held_id=held_id)
        if not out.latency_ms:
            out.latency_ms = 1000.0 * (time.perf_counter() - t0)
        return out

    def measure_after(self, id: int, *, since_step: int, before: ObjectState | None = None,
                      vs_id: int | None = None, vs_part: str | None = None, vs_xyz_cm: Sequence[float] | None = None,
                      still_snaps: tuple[Any, Any] | None = None, snap: Any | None = None) -> MeasuredEntry:
        """The 'measured:' entry for `id` after an action, from frames rendered at step >= since_step only (M7).

        vs_id / vs_part / vs_xyz_cm (the place target) also tell where the object should now be: used only to choose
        among candidate masks (with size + colour gates), never as a measurement.  Pass them after place/drop so the
        object is re-found at its new spot; without them it is re-found near its last measured position or by its
        detector label / colour.  Not re-found -> status 'unobserved' with the reason."""
        from simple_rua.harness.geom import measure_ops as mo

        oid = int(id)
        if snap is None or snap.step < int(since_step):
            snap = self.core.snapshot()
        if snap.step < int(since_step):
            return MeasuredEntry(oid, UNOBSERVED, f"no frame newer than step {since_step}")
        snap.masks.pop((oid, self.primary), None)
        obj0 = self.perception.get_object(oid)
        size_before = np.asarray(obj0.size_cm, dtype=np.float64) if obj0 is not None and obj0.size_cm is not None else None
        found, _, _ = self._refresh(oid, snap, near_m=self._expected_at(oid, vs_id, vs_part, vs_xyz_cm))
        cams = ", ".join(snap.frames)
        if not found:
            return MeasuredEntry(oid, UNOBSERVED, f"not seen in fresh frames of {cams}", snapshot_id=snap.sid, step=snap.step)
        r = self.core._row(oid, snap)
        if not r.ok:
            return MeasuredEntry(oid, UNOBSERVED, r.reason or "no valid depth", snapshot_id=snap.sid, step=snap.step)
        r = self._hidden_bottom(r, size_before)
        obj = self.perception.get_object(oid)
        if obj is not None:
            obj.center_cm = tuple(round(x, 2) for x in r.centre.value)
        e = MeasuredEntry(oid, OBSERVED, centre=self._vec(r.centre), tilt_deg=r.tilt_deg, yaw_deg=r.yaw_deg,
                          views=self._object_views(oid, snap, r.evidence.cams), snapshot_id=snap.sid, step=snap.step)
        if before is not None and before.centre.known:
            e.moved = tuple(float(a - b) for a, b in zip(e.centre.value, before.centre.value))
        if still_snaps is not None:
            d, dt = self.still(oid, *still_snaps)
            if d.known:
                e.still = (float(d.value), float(dt))
        if vs_id is not None:
            e.vs = self._vs(oid, int(vs_id), vs_part, snap)
        elif vs_xyz_cm is not None:
            ps, _ = self.core.object_points(oid, snap)
            q = np.asarray(vs_xyz_cm, dtype=np.float64)
            c = np.asarray(e.centre.value)
            v = VsEntry(target=f"point {_xyz(q)}", offset_xy=(float(c[0] - q[0]), float(c[1] - q[1])))
            if ps is not None and len(ps) >= 15:
                z_lo = self._pt((0, 0, float(np.percentile(ps.pts[:, 2], 2))))[2]
                v.gap = Num(z_lo - float(q[2]), 100 * mo.quad(mo.noise_sigma_of_mean(ps, 30), 0.5 * mo.noise_sigma_spread(ps)) + self._z_extra_cm())
            v.views = e.views
            e.vs = v
        return e

    @staticmethod
    def _hidden_bottom(r: Any, size_before: np.ndarray | None) -> Any:
        """Only the top of the object shows (it stands in a basket, a drawer, behind a rim): the visible part is much
        shorter than the object measured before while its footprint is unchanged.  Its centre is then the visible top
        minus half the earlier height (rigid, same pose), with sigma covering 15% of that height; otherwise the
        centre of the visible part would sit too high by half the hidden part."""
        if size_before is None or not r.extent.known or not r.centre.known or size_before[2] < 3.0:
            return r
        L, W, Hv = (float(x) for x in r.extent.value)
        h0 = float(size_before[2])
        gm = math.sqrt(max(L * W, 1e-6)) / math.sqrt(max(float(size_before[0] * size_before[1]), 1e-6))
        if Hv >= 0.7 * h0 or not (0.7 <= gm <= 1.4) or (r.tilt_deg.known and r.tilt_deg.value > 20.0):
            return r
        c = list(r.centre.value)
        sg = list(r.centre.sigma)
        top = c[2] + 0.5 * Hv
        c[2] = top - 0.5 * h0
        sg[2] = float(math.sqrt(sg[2] ** 2 + (0.5 * float(r.extent.sigma[2])) ** 2 + (0.15 * h0) ** 2))
        r.centre = Vec(tuple(c), tuple(sg))
        return r

    def _expected_at(self, oid: int, vs_id: int | None, vs_part: str | None, vs_xyz_cm: Sequence[float] | None) -> dict[str, Any] | None:
        """Where the action was meant to put `oid` (base frame, metres): the place target point, the stored part, or the
        target object's last centre.  Used only to choose among candidate masks, never as a measurement."""
        obj = self.perception.get_object(oid)
        h = float(obj.size_cm[2]) / 100.0 if obj is not None else 0.08
        T = self._T()
        if vs_xyz_cm is not None:
            q = np.linalg.solve(T[:3, :3], np.asarray(vs_xyz_cm, dtype=np.float64) / 100.0 - T[:3, 3])
            return {"xy": (float(q[0]), float(q[1])), "z_lo": float(q[2]) - 0.03, "z_hi": float(q[2]) + h + 0.03}
        if vs_id is None:
            return None
        ref = self.perception.get_object(int(vs_id))
        if vs_part:
            for kind_parts in self._parts.get(int(vs_id), {}).values():
                for p in kind_parts:
                    if p["name"] == vs_part:
                        c = np.asarray(p["centre_m"], dtype=np.float64)
                        return {"xy": (float(c[0]), float(c[1])), "z_lo": float(c[2]) - 0.15, "z_hi": float(c[2]) + h + 0.03}
        if ref is None:
            return None
        c = np.asarray(ref.center_cm, dtype=np.float64) / 100.0
        rh = float(ref.size_cm[2]) / 100.0
        return {"xy": (float(c[0]), float(c[1])), "z_lo": float(c[2]) - rh / 2 - 0.01, "z_hi": float(c[2]) + rh / 2 + h + 0.03}

    def _vs(self, oid: int, ref: int, ref_part: str | None, snap: Any) -> VsEntry:
        from simple_rua.harness.geom import measure_ops as mo

        rel = self._relation(oid, ref, snap)
        tgt = f"#{ref}" + (f".{ref_part}" if ref_part else "")
        v = VsEntry(target=tgt)
        if rel is None:
            return v
        v.views = rel.views
        pb, _ = self.core.object_points(ref, snap, exclude_ids=(oid,))
        pa, _ = self.core.object_points(oid, snap, exclude_ids=(ref,))
        if pb is None or pa is None:
            return v
        ca = mo.estimate_box(pa).centre
        if ref_part:
            pf = self.find_part(ref, ref_part, snap=snap)
            if pf.status != "found":
                v.target += " (part not re-found)"
                return v
            ct = np.asarray(pf.centre.value)
            if isinstance(pf.detail, OpeningPart):
                hx = hy = None
                o = pf.detail
                if o.faces == "up":
                    hx, hy = o.width.value / 2.0, o.height.value / 2.0
            else:
                hx, hy = (pf.detail.size_a.value / 2.0, pf.detail.size_b.value / 2.0) if isinstance(pf.detail, SurfacePart) else (None, None)
            ca_t = np.asarray(self._pt(ca))
            v.offset_xy = (float(ca_t[0] - ct[0]), float(ca_t[1] - ct[1]))
            v.half_size_xy = (float(hx), float(hy)) if hx is not None else None
            if ref_part.startswith("s") and rel.over_part == ref_part:
                v.gap, v.overlap_pct = rel.gap, rel.overlap_pct
            if ref_part.startswith("o") and rel.in_part == ref_part:
                v.inside_pct, v.inside_n, v.depth_in, v.opening_depth = rel.inside_pct, rel.inside_n, rel.depth_in, rel.opening_depth
            return v
        bb = mo.estimate_box(pb)
        lo, hi = np.percentile(pb.pts[:, :2], 2, axis=0), np.percentile(pb.pts[:, :2], 98, axis=0)
        v.offset_xy = (float(rel.offset.value[0]), float(rel.offset.value[1]))
        v.half_size_xy = (float(50.0 * (hi[0] - lo[0])), float(50.0 * (hi[1] - lo[1])))
        v.gap, v.overlap_pct = rel.gap, rel.overlap_pct
        if rel.in_part is not None:
            v.inside_pct, v.inside_n, v.depth_in, v.opening_depth = rel.inside_pct, rel.inside_n, rel.depth_in, rel.opening_depth
        return v

    def still(self, id: int, snap_a: Any, snap_b: Any) -> tuple[Num, float]:
        """Displacement of `id` between two fresh snapshots and the time between them (s)."""
        oid = int(id)
        cs = []
        for sn in (snap_a, snap_b):
            ok, _, _ = self._refresh(oid, sn)
            r = self.core._row(oid, sn) if ok else None
            if r is None or not r.ok:
                return Num(None, None), 0.0
            cs.append(r.centre)
        d = float(np.linalg.norm(np.asarray(cs[1].value) - np.asarray(cs[0].value)))
        # same camera, same pose: the extrinsic part cancels; noise of two centre estimates
        s = math.sqrt(2.0) * 0.5 * float(min(max(cs[0].sigma), max(cs[1].sigma)))
        dt = float(snap_b.step - snap_a.step) * float(getattr(self.adapter, "control_dt_s", 0.05))
        return Num(d, s), max(0.0, dt)

    def held_check(self, id: int | None, *, arm: str, fingertip_xyz_cm: Sequence[float], finger_dir: Sequence[float],
                   closing_dir: Sequence[float], wrist_cam: str | None, snap: Any | None = None) -> HeldCheck:
        """extends (how far the held object reaches past the fingertips along the fingers, from depth cameras) and
        between_fingers (wrist camera: something in the gap between the fingertips).  Pose args from proprioception
        (table frame, cm / unit vectors)."""
        from simple_rua.harness.geom.measure_closeup import held_check as _held_check

        return _held_check(self, id, arm=arm, fingertip_xyz_cm=fingertip_xyz_cm, finger_dir=finger_dir,
                           closing_dir=closing_dir, wrist_cam=wrist_cam, snap=snap)


def _min_width_xy(xy: np.ndarray) -> float | None:
    """Minimum width of a 2D point set over all directions (rotating calipers on the hull, 2-98 percentile)."""
    if len(xy) < 5:
        return None
    best = None
    for a in np.radians(np.arange(0.0, 180.0, 5.0)):
        d = xy @ np.array([math.cos(a), math.sin(a)])
        w = float(np.percentile(d, 98) - np.percentile(d, 2))
        best = w if best is None else min(best, w)
    return best


def _overlap(xy: np.ndarray, cells_xy: np.ndarray, cell: float) -> float:
    """Share of points whose xy falls within the surface region: the convex hull of its visible cells (the part of
    the surface hidden under the object itself is inside that hull), grown by half a cell."""
    if not len(xy) or len(cells_xy) < 3:
        return 0.0
    from simple_rua.harness.geom import measure_ops as mo

    hull = mo.convex_hull_xy(np.asarray(cells_xy, dtype=np.float64))
    return float(np.mean(mo.points_in_polygon(np.asarray(xy, dtype=np.float64), hull, margin=0.5 * cell)))


def _inside(P: np.ndarray, centre: np.ndarray, g: dict[str, Any]) -> tuple[float, float, int]:
    """(share of points in the volume behind the opening, centre depth past the opening plane, n points)."""
    if g["facing"] == "up":
        maj = np.asarray(g["major"], dtype=np.float64)
        mnr = np.array([-maj[1], maj[0]])
        rel = P[:, :2] - g["centre"][:2]
        rim = float(g["centre"][2])
        inc = (np.abs(rel @ maj) <= g["w"] / 2) & (np.abs(rel @ mnr) <= g["h"] / 2) & (P[:, 2] <= rim + 0.01) & (P[:, 2] >= g["floor"] - 0.02)
        din = rim - float(centre[2])
    else:
        n, lat = np.asarray(g["normal"]), np.asarray(g["lat"])
        rel = P - g["centre"]
        dn = rel @ n
        inc = (dn <= 0.005) & (dn >= -(g["depth"] + 0.02)) & (np.abs(rel @ lat) <= g["w"] / 2) & (np.abs(rel[:, 2]) <= g["h"] / 2)
        din = -float((centre - g["centre"]) @ n)
    return float(inc.mean()) if len(P) else 0.0, float(din), int(len(P))


# =============================================================================================== format helpers
def _f1(x: float) -> str:
    v = round(float(x), 1)
    return f"{0.0 if v == 0 else v:.1f}"


def _deg(x: float) -> str:
    v = int(round(float(x)))
    return f"{0 if v == 0 else v}"


def _xyz(v: Sequence[float]) -> str:
    return f"({_f1(v[0])}, {_f1(v[1])}, {_f1(v[2])})"


def _s_vec(vec: Vec) -> str:
    return _f1(max(vec.sigma)) if vec.sigma else "?"


def heading_dir(deg: float) -> float:
    """Direction heading in [0, 360)."""
    return float(deg) % 360.0


def heading_axis(deg: float) -> float:
    """Axis heading in [-90, 90)."""
    return (float(deg) + 90.0) % 180.0 - 90.0


def appearance(fr: Any, mask: Any) -> np.ndarray | None:
    """Colour signature of a masked region: 72 hue/sat/value bins + 4 grey bins, L1-normalised (eroded mask)."""
    import cv2

    m = np.asarray(mask, dtype=bool)
    me = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if me.sum() >= 50:
        m = me
    if m.sum() < 30:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(np.asarray(fr.rgb_native)[..., :3]), cv2.COLOR_RGB2HSV)[m].astype(np.int32)
    h, sa, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    grey = sa < 40
    b = np.where(grey, 72 + np.minimum(v // 64, 3), (np.minimum(h * 8 // 180, 7)) * 9 + np.minimum(sa // 86, 2) * 3 + np.minimum(v // 86, 2))
    hist = np.bincount(b, minlength=76).astype(np.float64)
    return hist / max(1.0, hist.sum())


def faces_text(normal: Sequence[float] | None, *, up_cos: float = math.cos(math.radians(30.0))) -> str:
    """'up' | 'down' | 'heading H deg' from an outward unit normal (table frame)."""
    if normal is None:
        return "unobserved"
    n = np.asarray(normal, dtype=np.float64)
    if n[2] >= up_cos:
        return "up"
    if n[2] <= -up_cos:
        return "down"
    return f"heading {_deg(heading_dir(math.degrees(math.atan2(n[1], n[0]))))} deg"


def format_perceive_row(r: PerceiveRow) -> str:
    """#{id}: {label} ({score}) | centre=({x}, {y}, {z}) ±{s} cm | size=({sx}, {sy}, {sz}) cm | yaw={deg} |
    tilt={deg} | {n} views[ | depth {p}%][ | edge_clipped][ | in {arm} hand]"""
    parts = [f"#{r.id}: {r.label} ({r.score:.2f})"]
    if r.centre.known:
        parts.append(f"centre={_xyz(r.centre.value)} ±{_s_vec(r.centre)} cm")
    else:
        parts.append("centre=unobserved")
    parts.append(f"size={_xyz(r.size.value)} cm" if r.size.known else "size=unobserved")
    parts.append(f"yaw={_deg(heading_axis(r.yaw_deg.value))}" if r.yaw_deg.known else "yaw=none")
    parts.append(f"tilt={_deg(r.tilt_deg.value)}" if r.tilt_deg.known else "tilt=unobserved")
    parts.append(r.views.short())
    if r.depth_pct is not None and r.depth_pct < 95.0:
        parts.append(f"depth {int(round(r.depth_pct))}%")
    if r.edge_clipped:
        parts.append("edge_clipped")
    if r.in_hand:
        parts.append(f"in {r.in_hand} hand")
    return " | ".join(parts)


def format_locate(o: LocateOut) -> str:
    """point=({x}, {y}, {z}) ±{s} cm | on #{id} {label} ({score})[, new id] | surface faces {..} | {n} views"""
    if not o.point.known:
        return f"point=unobserved | {o.views.short()}"
    if o.on_id is not None:
        on = f"on #{o.on_id} {o.on_label} ({o.on_score:.2f})" + (", new id" if o.new_id else "")
    else:
        on = "on the table" if o.on_table else "on unidentified surface"
    return f"point={_xyz(o.point.value)} ±{_s_vec(o.point)} cm | {on} | surface faces {o.faces or 'unobserved'} | {o.views.short()}"


def format_measure_shape(s: ShapeOut) -> str:
    """#{id}: box=({long}, {wide}, {high}) ±{s} cm | long axis: heading {deg}, tilt {deg} |
    {solid|hollow, open toward ..., rim {r} cm} | narrowest width for the fingers: from above {w1} cm, from the side
    {w2} cm | {n} views"""
    box = f"box={_xyz(s.box.value)} ±{_s_vec(s.box)} cm" if s.box.known else "box=unobserved"
    ax = (f"long axis: heading {_deg(heading_axis(s.heading_deg.value)) if s.heading_deg.known else 'none'}, "
          f"tilt {_deg(s.tilt_deg.value) if s.tilt_deg.known else 'unobserved'}")
    if s.hollow is None:
        hol = "solid or hollow: unobserved"
    elif s.hollow:
        hol = f"hollow, open toward {s.open_toward or 'unobserved'}, rim {_f1(s.rim_cm.value) if s.rim_cm.known else 'unobserved'} cm"
    else:
        hol = "solid"
    w1 = _f1(s.narrowest_above_cm.value) if s.narrowest_above_cm.known else "unobserved"
    w2 = _f1(s.narrowest_side_cm.value) if s.narrowest_side_cm.known else "unobserved"
    return (f"#{s.id}: {box} | {ax} | {hol} | narrowest width for the fingers: from above {w1} cm, "
            f"from the side {w2} cm | {s.views.short()}")


def format_measure_handles(id: int, parts: Sequence[HandlePart]) -> list[str]:
    """#{id}.h{k}: centre=({x}, {y}, {z}) ±{s} cm | size={long} x {thick} cm | bar {level, heading H deg|upright} |
    sticks out toward ({dx}, {dy}, {dz}) | {n} views"""
    out = []
    for h in parts:
        bar = (f"level, heading {_deg(heading_axis(h.heading_deg.value))} deg" if h.bar == "level" and h.heading_deg.known
               else ("level" if h.bar == "level" else "upright"))
        so = f"({h.sticks_out[0]:.2f}, {h.sticks_out[1]:.2f}, {h.sticks_out[2]:.2f})" if h.sticks_out is not None else "unobserved"
        size = f"{_f1(h.length.value)} x {_f1(h.thickness.value)} cm" if h.length.known and h.thickness.known else "unobserved"
        out.append(f"#{id}.{h.name}: centre={_xyz(h.centre.value)} ±{_s_vec(h.centre)} cm | size={size} | bar {bar} | "
                   f"sticks out toward {so} | {h.views.short()}")
    return out


def format_measure_surfaces(id: int, parts: Sequence[SurfacePart]) -> list[str]:
    """#{id}.s{k}: centre=({x}, {y}, {z}) ±{s} cm | size={a} x {b} cm | tilt={deg} ±{s} deg, downhill toward heading
    {H} deg | {n} views.   A tilt that is not significant prints ', level' instead of the downhill clause."""
    out = []
    for s in parts:
        tilt = f"tilt={_deg(s.tilt_deg.value)} ±{_deg(max(1.0, s.tilt_deg.sigma))} deg"
        down = (f", downhill toward heading {_deg(heading_dir(s.downhill_heading_deg.value))} deg" if s.downhill_heading_deg.known
                else ", level")
        out.append(f"#{id}.{s.name}: centre={_xyz(s.centre.value)} ±{_s_vec(s.centre)} cm | size={_f1(s.size_a.value)} x "
                   f"{_f1(s.size_b.value)} cm | {tilt}{down} | {s.views.short()}")
    return out


def format_measure_openings(id: int, parts: Sequence[OpeningPart]) -> list[str]:
    """#{id}.o{k}: centre=({x}, {y}, {z}) ±{s} cm | size={w} x {h} cm | faces {up|heading H deg} | depth={d} ±{s} cm,
    or depth=unobserved | {n} views"""
    out = []
    for o in parts:
        dep = f"depth={_f1(o.depth.value)} ±{_f1(o.depth.sigma)} cm" if o.depth.known else "depth=unobserved"
        out.append(f"#{id}.{o.name}: centre={_xyz(o.centre.value)} ±{_s_vec(o.centre)} cm | size={_f1(o.width.value)} x "
                   f"{_f1(o.height.value)} cm | faces {o.faces} | {dep} | {o.views.short()}")
    return out


def format_measure_relation(r: RelationOut) -> str:
    """#{id} vs #{ref}: offset=({dx}, {dy}, {dz}) ±{s} cm[ | over #{ref}.s{k}: gap={g} ±{s} cm, overlap={p}%]
    [ | in #{ref}.o{k}: inside={p}% of {n} pts, depth_in={d} ±{s} cm of {D}] | {n} views"""
    s = f"#{r.id} vs #{r.ref}: " + (f"offset={_xyz(r.offset.value)} ±{_s_vec(r.offset)} cm" if r.offset.known else "offset=unobserved")
    if r.over_part is not None:
        g = f"gap={_f1(r.gap.value)} ±{_f1(r.gap.sigma)} cm" if r.gap.known else "gap=unobserved"
        ov = f"overlap={int(round(r.overlap_pct))}%" if r.overlap_pct is not None else "overlap=unobserved"
        s += f" | over #{r.ref}.{r.over_part}: {g}, {ov}"
    if r.in_part is not None:
        ins = f"inside={int(round(r.inside_pct))}% of {r.inside_n} pts" if r.inside_pct is not None else "inside=unobserved"
        D = _f1(r.opening_depth.value) if r.opening_depth.known else "unobserved"
        di = f"depth_in={_f1(r.depth_in.value)} ±{_f1(r.depth_in.sigma)} cm of {D}" if r.depth_in.known else f"depth_in=unobserved of {D}"
        s += f" | in #{r.ref}.{r.in_part}: {ins}, {di}"
    return s + f" | {r.views.short()}"


def format_measure(o: MeasureOut) -> str:
    """Full text of a measure answer: '{tool} -> CODE: summary.' + rows (contract line_rules.perception_tools)."""
    head = f"measure -> {o.code}: {o.summary.rstrip('.')}."
    if o.code != "DONE":
        return head
    rows: list[str] = []
    if o.what == "shape" and o.shape is not None:
        rows = [format_measure_shape(o.shape)]
    elif o.what == "handles":
        rows = format_measure_handles(o.id, o.handles)
    elif o.what == "surfaces":
        rows = format_measure_surfaces(o.id, o.surfaces)
    elif o.what == "openings":
        rows = format_measure_openings(o.id, o.openings)
    elif o.what == "relation" and o.relation is not None:
        rows = [format_measure_relation(o.relation)]
    if o.unobserved:
        rows.append("unobserved: " + "; ".join(u.text() for u in o.unobserved))
    return "\n".join([head] + rows)


def format_perceive(o: PerceiveOut) -> str:
    head = f"perceive -> {o.code}: {o.summary.rstrip('.')}."
    return "\n".join([head] + [format_perceive_row(r) for r in o.rows])


def format_locate_answer(o: LocateOut) -> str:
    head = f"locate -> {o.code}: {o.summary.rstrip('.')}."
    return head if o.code != "DONE" else head + "\n" + format_locate(o)


def format_vs(v: VsEntry) -> str:
    """'vs #7: offset=(0.1, -2.6) cm of (6.0, 6.0), gap=1.1 ±0.5 cm, overlap=74%' (+ inside / depth_in for openings)."""
    keys = []
    if v.offset_xy is not None:
        off = f"offset=({_f1(v.offset_xy[0])}, {_f1(v.offset_xy[1])}) cm"
        if v.half_size_xy is not None:
            off += f" of ({_f1(v.half_size_xy[0])}, {_f1(v.half_size_xy[1])})"
        keys.append(off)
    if v.gap.known:
        keys.append(f"gap={_f1(v.gap.value)} ±{_f1(v.gap.sigma)} cm")
    if v.overlap_pct is not None:
        keys.append(f"overlap={int(round(v.overlap_pct))}%")
    if v.inside_pct is not None:
        keys.append(f"inside={int(round(v.inside_pct))}% of {v.inside_n} pts")
    if v.depth_in.known:
        D = _f1(v.opening_depth.value) if v.opening_depth.known else "unobserved"
        keys.append(f"depth_in={_f1(v.depth_in.value)} ±{_f1(v.depth_in.sigma)} cm of {D}")
    return f"vs {v.target}: " + ", ".join(keys)


def format_measured_entry(e: MeasuredEntry) -> str:
    """receipt.measured_keys, e.g.
    '#4 centre=(51.0, 28.0, 4.9) ±0.6 cm, tilt=9 ±3 deg, still=0.0 cm in 1.0 s; vs #7: offset=(0.1, -2.6) cm of
    (6.0, 6.0), gap=1.1 ±0.5 cm, overlap=74% (2 views: agentview, wrist)'.
    Groups with different views (extends, between_fingers) end with their own '(n views: ..)'.
    Returns '' for an unobserved entry (use format_unobserved)."""
    if e.status != OBSERVED or not e.centre.known:
        return ""
    keys = [f"#{e.id} centre={_xyz(e.centre.value)} ±{_s_vec(e.centre)} cm"]
    if e.moved is not None:
        keys.append(f"moved={_xyz(e.moved)} cm")
    if e.tilt_deg.known:
        keys.append(f"tilt={_deg(e.tilt_deg.value)} ±{_deg(max(1.0, e.tilt_deg.sigma))} deg")
    if e.yaw_deg.known:
        keys.append(f"yaw={_deg(heading_axis(e.yaw_deg.value))} ±{_deg(max(1.0, e.yaw_deg.sigma))} deg")
    if e.still is not None:
        keys.append(f"still={_f1(e.still[0])} cm in {_f1(e.still[1])} s")
    text = ", ".join(keys)
    if e.vs is not None:
        text += "; " + format_vs(e.vs)
    groups = [text + " " + e.views.long()]
    if e.extends.known:
        v = e.extra_views.get("extends", e.views)
        groups.append(f"extends={_f1(e.extends.value)} ±{_f1(e.extends.sigma)} cm {v.long()}")
    if e.between_fingers is not None:
        v = e.extra_views.get("between_fingers", e.views)
        groups.append(f"between_fingers={e.between_fingers} {v.long()}")
    return "; ".join(groups)


def format_unobserved(items: Sequence[Unobserved]) -> str:
    """'none' or '#1 (outside every view since the door closed); #7.s1 (hidden by the hand)'."""
    return "none" if not items else "; ".join(u.text() for u in items)


def format_closeup_chosen(c: Closeup) -> str:
    """For the 'chosen:' line of grasp / place: 'close-up measurement of #7: unobserved (hidden by the held object)'
    or 'close-up measurement of #7: centre=(..) ±s cm, moved (dx, dy, dz) cm from the table measurement (1 view: wrist)'."""
    if c.status != OBSERVED or not c.centre.known:
        return f"close-up measurement of {c.target}: unobserved ({c.reason or 'not seen'})"
    sh = f", {_xyz(c.shift_cm)} cm from the earlier measurement" if c.shift_cm is not None else ""
    return f"close-up measurement of {c.target}: centre={_xyz(c.centre.value)} ±{_s_vec(c.centre)} cm{sh} {c.views.long()}"
