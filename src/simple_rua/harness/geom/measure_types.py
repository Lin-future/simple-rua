"""Result types of the measurement core (`geom/measure.py`).

Every number the core reports is a `Num` (scalar) or `Vec` (3-vector) with a 1-sigma, a unit, and the evidence it
came from (`Evidence`: views, cameras, pixel/point counts, depth sources, snapshot id and control step).  A result
whose evidence is below its coverage threshold has `status == "unknown"` and a `reason`; its numbers are None.
There is never a silent fallback: when a result uses a weaker method (e.g. back-projection onto the table plane
instead of depth) the `method` field says so and sigma grows accordingly.

Units: centimetres and degrees in every public field (internal computation is in metres/radians).
Frame: the robot base frame of the profile (+x away from the robot across the table, +y left, +z up).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

UNKNOWN = "unknown"
OK = "ok"


def _r(v: Any, nd: int = 2) -> Any:
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [_r(x, nd) for x in v]
    if isinstance(v, float):
        return round(v, nd) if math.isfinite(v) else None
    return v


@dataclass
class Num:
    """Scalar measurement: value +- sigma (1-sigma), unit."""

    value: float | None
    sigma: float | None
    unit: str = "cm"

    @property
    def known(self) -> bool:
        return self.value is not None and self.sigma is not None

    def to_dict(self) -> dict[str, Any]:
        return {"value": _r(self.value), "sigma": _r(self.sigma), "unit": self.unit}

    def text(self, nd: int = 1) -> str:
        if not self.known:
            return "unknown"
        return f"{self.value:.{nd}f}±{self.sigma:.{nd}f} {self.unit}"


@dataclass
class Vec:
    """3-vector measurement with per-axis 1-sigma."""

    value: tuple[float, float, float] | None
    sigma: tuple[float, float, float] | None
    unit: str = "cm"

    @property
    def known(self) -> bool:
        return self.value is not None and self.sigma is not None

    def to_dict(self) -> dict[str, Any]:
        return {"value": _r(list(self.value)) if self.value else None, "sigma": _r(list(self.sigma)) if self.sigma else None,
                "unit": self.unit}

    def text(self, nd: int = 1) -> str:
        if not self.known:
            return "unknown"
        v, s = self.value, self.sigma
        return f"({v[0]:.{nd}f}, {v[1]:.{nd}f}, {v[2]:.{nd}f})±({s[0]:.{nd}f}, {s[1]:.{nd}f}, {s[2]:.{nd}f}) {self.unit}"


def num_unknown(unit: str = "cm") -> Num:
    return Num(None, None, unit)


def vec_unknown(unit: str = "cm") -> Vec:
    return Vec(None, None, unit)


@dataclass
class Evidence:
    n_views: int = 0
    cams: tuple[str, ...] = ()
    n_points: int = 0
    n_frames: dict[str, int] = field(default_factory=dict)  # per camera, >1 = multi-frame median
    depth_sources: dict[str, str] = field(default_factory=dict)  # per camera: sensor | estimated | none
    snapshot_id: int = -1
    step: int = -1
    coverage: float | None = None  # measurement-specific share of the expected support that was observed
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cams"] = list(self.cams)
        d["coverage"] = _r(self.coverage, 3)
        return d


@dataclass
class Result:
    kind: str
    status: str = OK
    reason: str | None = None
    evidence: Evidence = field(default_factory=Evidence)
    latency_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == OK

    def _fields(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in self.__dataclass_fields__:
            if k in ("kind", "status", "reason", "evidence", "latency_ms"):
                continue
            out[k] = _dump(getattr(self, k))
        return out

    def to_dict(self) -> dict[str, Any]:
        d = {"kind": self.kind, "status": self.status, "reason": self.reason}
        d.update(self._fields())
        d["evidence"] = self.evidence.to_dict()
        d["latency_ms"] = _r(self.latency_ms, 1)
        return d


def _dump(v: Any) -> Any:
    if hasattr(v, "to_dict"):
        return v.to_dict()
    if isinstance(v, (list, tuple)):
        return [_dump(x) for x in v]
    if isinstance(v, dict):
        return {k: _dump(x) for k, x in v.items()}
    if isinstance(v, float):
        return _r(v, 4)
    return v


# ----------------------------------------------------------------------------------------------- concrete results
@dataclass
class ObjectRow(Result):
    """One row of the object table."""

    kind: str = "object"
    id: int = 0
    label: str = "object"  # detector's text query, a guess
    score: float = 0.0  # detector confidence
    centre: Vec = field(default_factory=vec_unknown)
    extent: Vec = field(default_factory=vec_unknown)  # (along major, along minor, vertical) cm
    yaw_deg: Num = field(default_factory=lambda: num_unknown("deg"))  # major axis direction in xy, mod 180
    tilt_deg: Num = field(default_factory=lambda: num_unknown("deg"))  # see shape(); M9
    box_1000: tuple[int, int, int, int] | None = None
    edge_clipped: bool = False
    visible_note: str = ""


@dataclass
class ShapeResult(Result):
    kind: str = "shape"
    id: int = 0
    centre: Vec = field(default_factory=vec_unknown)
    extent: Vec = field(default_factory=vec_unknown)  # along (major_xy, minor_xy, z)
    yaw_deg: Num = field(default_factory=lambda: num_unknown("deg"))
    axis_major: tuple[float, float, float] | None = None  # 3D principal axis (unit), +z hemisphere
    axis_tilt_deg: Num = field(default_factory=lambda: num_unknown("deg"))  # angle of 3D major axis from vertical
    elongation: float | None = None  # 3D major / second principal extent
    lowest_z: Num = field(default_factory=num_unknown)  # lowest visible point (bottom contact proxy)


@dataclass
class TopResult(Result):
    kind: str = "top"
    id: int = 0
    z_max: Num = field(default_factory=num_unknown)  # highest point of the object
    surface_z: Num = field(default_factory=num_unknown)  # height of the top support surface at its centroid
    surface_centre: Vec = field(default_factory=vec_unknown)
    tilt_deg: Num = field(default_factory=lambda: num_unknown("deg"))  # surface normal vs vertical
    downhill_yaw_deg: Num = field(default_factory=lambda: num_unknown("deg"))  # meaningful when tilted
    surface_extent: Vec = field(default_factory=vec_unknown)  # (along major, along minor, 0)
    kind_guess: str = ""  # flat | sloped | rim (descriptive, from numbers; not a verdict)


@dataclass
class OpeningResult(Result):
    kind: str = "opening"
    id: int = 0
    facing: str = ""  # "up" (top opening) | "side" (level normal)
    centre: Vec = field(default_factory=vec_unknown)  # centre of the opening plane
    normal: tuple[float, float, float] | None = None  # outward unit normal
    width: Num = field(default_factory=num_unknown)  # larger in-plane size
    height: Num = field(default_factory=num_unknown)  # smaller in-plane size (side: vertical size)
    depth: Num = field(default_factory=num_unknown)  # from the opening plane to the observed floor / back wall
    depth_is_lower_bound: bool = False
    rim_z: Num = field(default_factory=num_unknown)
    floor_z: Num = field(default_factory=num_unknown)
    axis_yaw_deg: Num = field(default_factory=lambda: num_unknown("deg"))


@dataclass
class Handle:
    centre: Vec
    length: Num
    orientation: str  # "level" | "vertical" | "round"
    yaw_deg: Num  # direction of the long axis in xy (level handles)
    protrusion: Num  # distance of the grip from the face behind it
    score: float
    n_points: int
    thickness: Num = field(default_factory=num_unknown)  # cross size of the bar (vertical for level bars)
    out_dir: tuple[float, float, float] | None = None  # unit vector from the face behind toward the bar

    def to_dict(self) -> dict[str, Any]:
        return {"centre": self.centre.to_dict(), "length": self.length.to_dict(), "orientation": self.orientation,
                "yaw_deg": self.yaw_deg.to_dict(), "protrusion": self.protrusion.to_dict(), "score": _r(self.score, 3),
                "n_points": self.n_points, "thickness": self.thickness.to_dict(),
                "out_dir": _r(list(self.out_dir), 3) if self.out_dir is not None else None}


@dataclass
class HandlesResult(Result):
    kind: str = "handles"
    id: int = 0
    handles: list[Handle] = field(default_factory=list)  # sorted by centre z, lowest first
    n_raw_candidates: int = 0
    min_separation_z: Num = field(default_factory=num_unknown)


@dataclass
class JointResult(Result):
    kind: str = "joint"
    id: int = 0
    motion: str = ""  # slide | hinge | none
    direction: tuple[float, float, float] | None = None  # slide direction (unit)
    displacement: Num = field(default_factory=num_unknown)  # cm along direction
    axis: tuple[float, float, float] | None = None  # hinge axis (unit, right-handed with +angle)
    axis_point: Vec = field(default_factory=vec_unknown)
    angle_deg: Num = field(default_factory=lambda: num_unknown("deg"))
    rotation_deg: Num = field(default_factory=lambda: num_unknown("deg"))  # total rotation of the part (any motion)
    translation: Vec = field(default_factory=vec_unknown)
    fit_rms_mm: float | None = None
    before_snapshot: int = -1
    after_snapshot: int = -1


@dataclass
class RelationResult(Result):
    kind: str = "relation"
    a: int = 0
    b: int = 0
    frac_in_footprint: Num = field(default_factory=lambda: num_unknown("frac"))
    frac_in_cavity: Num = field(default_factory=lambda: num_unknown("frac"))
    vertical_gap: Num = field(default_factory=num_unknown)  # A's lowest visible point - B's surface under A
    contact_likelihood: float | None = None  # P(|gap| < contact tolerance) under the Gaussian
    a_tilt_deg: Num = field(default_factory=lambda: num_unknown("deg"))
    a_centre: Vec = field(default_factory=vec_unknown)
    b_surface_z: Num = field(default_factory=num_unknown)


@dataclass
class LocateResult(Result):
    kind: str = "locate"
    cam: str = ""
    u: float = 0.0
    v: float = 0.0
    point: Vec = field(default_factory=vec_unknown)
    method: str = ""  # depth | depth_median | ray_cloud | table_plane | triangulate
    hit: str = ""  # "object #id" | "table" | "surface" | "unknown"
    hit_id: int | None = None
    range_cm: Num = field(default_factory=num_unknown)  # distance along the ray
    crops: list[Any] = field(default_factory=list)  # ImagePayload confirmation crops (marked)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["crops"] = [{"tag": c.tag, "width": c.width, "height": c.height, "sha256": c.sha256[:16]} for c in self.crops]
        return d
