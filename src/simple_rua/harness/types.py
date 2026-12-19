"""Shared dataclasses and interfaces of the harness layers.

Model-visible text formats come from the contract JSON (`receipt.format`,
`receipt.hand_line`, `receipt.line_rules`); `ToolReceipt.format_text` renders exactly that grammar.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class EndReason(str, Enum):
    """Episode end reasons."""

    FINISH = "finish"
    NO_TOOL_CALL = "no_tool_call"
    TURN_TRUNCATED = "turn_truncated"
    TURN_LIMIT = "turn_limit"
    STEP_BUDGET = "step_budget"
    CONTEXT_BUDGET = "context_budget"
    TIMEOUT = "timeout"
    INFRA_ERROR = "infra_error"

    @property
    def is_scored(self) -> bool:
        return self != EndReason.INFRA_ERROR


ONE_ARM_FRAME_NOTE = ("Table frame: origin on the table surface below the robot base, +x away from the robot toward "
                      "the far side of the table, +y to the robot's left, +z up.")
TWO_ARM_FRAME_NOTE = ("Table frame: origin on the table surface below the midpoint between the two arm bases, +x away "
                      "from the robot toward the far side of the table, +y to the robot's left, +z up.")
HOME_RULE_ARMS = " The arms must also be back at their start poses with the fingers open."


@dataclass(frozen=True)
class EmbodimentProfile:
    """Per-bench robot and camera profile: constants only, no task or object knowledge."""

    name: str
    robot_note: str
    arms: tuple[str, ...] = ("right",)
    default_arm: str = "right"
    cameras: tuple[str, ...] = ("agentview", "wrist")
    primary_camera: str = "agentview"
    wrist_cameras: tuple[tuple[str, str], ...] = (("right", "wrist"),)
    camera_notes: tuple[tuple[str, str], ...] = ()  # v1 static notes; v2 generates them per episode (adapter)
    native_resolution: tuple[int, int] = (1024, 1024)
    model_view_max_side: int = 512
    gripper_aperture_cm: float = 8.0
    empty_grasp_width_mm: float = 2.0
    open_gripper_min_mm: float = 68.0
    reach_radius_cm: tuple[float, float] = (14.0, 83.0)
    z_bounds_cm: tuple[float, float] = (-3.5, 52.0)
    vertical_grasp_max_reach_cm: float = 56.5
    corridor_hover_max_z_cm: float = 31.0
    near_base_radius_cm: float = 33.0
    max_hover_z_cm: float = 48.0
    safe_transfer_max_z_cm: float = 45.0
    workspace_xy_bounds_cm: tuple[tuple[float, float], tuple[float, float]] = ((8.0, 82.0), (-52.0, 52.0))
    table_height_band_cm: tuple[float, float] = (-4.0, 8.0)
    default_step_budget: int = 300
    step_budget_multiplier: float = 10.0
    progress_window_steps: int = 26
    progress_min_pos_cm: float = 0.35
    progress_min_rot_deg: float = 2.0
    progress_min_grip_mm: float = 1.5
    robot_mask_simulation_only: bool = True
    # ---- interface settings (contract fill_rules) ----
    tier: str = "I3"  # interface ladder level served (I0..I3)
    frame_note: str = ONE_ARM_FRAME_NOTE
    home_rule: str = ""  # must match the bench's strict judge exactly (empty: the judge ignores the arms)
    gripper_width_source: str = "measured"  # measured | commanded_estimate  -> hand line "(measured|estimated)"
    step_s: float = 0.05  # control period (LIBERO 20 Hz)
    settle_s: float = 0.5  # scene settling before a post-motion measurement
    progress_window_s: float = 1.3  # progress-based stop: no progress over this window -> stop (E5: seconds)
    wait_max_s: float = 10.0
    lift_default_cm: float = 8.0  # grasp lift_cm default (the contract's grasp description says "Default 8")
    lift_max_cm: float = 30.0
    approach_clearance_cm: float = 10.0  # grasp/place: how far above / before the target the move-near pose is
    backaway_cm: float = 10.0  # place: backing-away distance after opening
    guard_speed_mps: float = 0.04  # guarded approach speed to contact
    table_z_search_band_cm: tuple[float, float] = (-10.0, 10.0)  # where the table plane is searched (base frame)
    arm_clearance_cm: float = 8.0  # two-arm profiles: refuse when the arm centrelines come closer (E7)
    pitch_scan_deg: tuple[float, ...] = (-30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)

    @property
    def is_bimanual(self) -> bool:
        return len(self.arms) > 1

    @property
    def opening_tag(self) -> str:
        return "measured" if self.gripper_width_source == "measured" else "estimated"

    def wrist_cam_for(self, arm: str | None = None) -> str | None:
        a = arm or self.default_arm
        for k, v in self.wrist_cameras:
            if k == a:
                return v
        return None

    def format_camera_notes(self) -> str:
        return "; ".join(f"{cam}: {desc}" for cam, desc in self.camera_notes)


PANDA_LIBERO_PROFILE = EmbodimentProfile(
    name="panda_libero",
    # reach facts: IK sampled from the start pose on libero_goal_t8 (2 cm grid, table frame;
    # measured once for the Panda arm in LIBERO)
    robot_note="one arm; fingers open to 8.0 cm; straight-down hand poses (pitch 90) reach x = 28..76 cm at y = 0, "
               "x = 20..74 cm at y = ±20 and x up to 66 cm at y = ±40, for hand heights 2 to 30 cm above the "
               "table; with pitch 45 the hand reaches to x = 86 cm",
    arms=("right",),
    default_arm="right",
    cameras=("agentview", "wrist"),
    primary_camera="agentview",
    wrist_cameras=(("right", "wrist"),),
    native_resolution=(1024, 1024),
    model_view_max_side=512,
    gripper_aperture_cm=8.0,
    empty_grasp_width_mm=2.0,
    open_gripper_min_mm=68.0,
    default_step_budget=300,
    step_budget_multiplier=10.0,
    tier="I3",
    frame_note=ONE_ARM_FRAME_NOTE,
    home_rule="",
    gripper_width_source="measured",
)

ALOHA_ROBOTWIN_PROFILE = EmbodimentProfile(
    name="aloha_robotwin",
    robot_note="two arms, left and right; fingers open to 8.5 cm",
    arms=("left", "right"),
    default_arm="right",
    cameras=("head_camera", "left_wrist", "right_wrist"),
    primary_camera="head_camera",
    wrist_cameras=(("left", "left_wrist"), ("right", "right_wrist")),
    native_resolution=(640, 480),
    gripper_aperture_cm=8.5,
    empty_grasp_width_mm=2.2,
    open_gripper_min_mm=65.0,
    default_step_budget=400,
    frame_note=TWO_ARM_FRAME_NOTE,
    home_rule="",
)

ARX_ROBODOJO_PROFILE = EmbodimentProfile(
    name="arx_robodojo",
    robot_note="two arms, left and right; fingers open to 8.4 cm",
    arms=("left", "right"),
    default_arm="right",
    cameras=("head_camera", "left_wrist", "right_wrist"),
    primary_camera="head_camera",
    wrist_cameras=(("left", "left_wrist"), ("right", "right_wrist")),
    native_resolution=(640, 480),
    gripper_aperture_cm=8.4,
    empty_grasp_width_mm=2.2,
    open_gripper_min_mm=65.0,
    default_step_budget=400,
    frame_note=TWO_ARM_FRAME_NOTE,
    home_rule=HOME_RULE_ARMS,
    gripper_width_source="commanded_estimate",
)


@dataclass
class CameraFrame:
    """Single camera observation at the profile's native resolution (extrinsics in the table frame, v2)."""

    cam: str
    rgb_native: Any  # np.ndarray (H, W, 3) uint8
    depth_native_m: Any  # np.ndarray (H, W) float32, metres along the optical axis (0 = invalid)
    fx: float
    fy: float
    cx: float
    cy: float
    cam_to_world_4x4: Any  # np.ndarray (4, 4), table frame in metres (+x away from the robot, +y left, +z up)
    robot_mask_native: Any | None = None  # np.ndarray (H, W) bool


@dataclass(frozen=True)
class ArmProprio:
    """Proprioception of one arm: forward kinematics of measured joints (table frame) and the finger opening."""

    arm: str
    tcp_xyz_cm: tuple[float, float, float]
    tcp_rpy_deg: tuple[float, float, float]  # (roll, pitch, yaw), contract convention
    tcp_4x4_m: Any  # np.ndarray (4, 4), table frame, metres; columns = hand axes x (fingers), y (fingertips), z
    gripper_width_mm: float
    joints_rad: tuple[float, ...] = ()

    @property
    def opening_cm(self) -> float:
        return float(self.gripper_width_mm) / 10.0


@dataclass(frozen=True)
class MotionResult:
    """Observable outcome of an adapter-level guarded motion (adapter codes; receipts translate them)."""

    ok: bool
    code: str  # "OK" | "IK_FAIL" | "BLOCKED" | "STOPPED" | "SLIPPED" | "STEP_BUDGET"
    reason: str
    steps_used: int
    steps_left: int
    start_xyz_cm: tuple[float, float, float]
    end_xyz_cm: tuple[float, float, float]
    target_xyz_cm: tuple[float, float, float]
    pos_err_cm: float
    gripper_width_mm: float
    contact: bool = False
    stalled: bool = False
    slipped: bool = False
    planned_steps: int = 0
    stop: str = ""  # "" | contact | lag | strain | stretch | joint_limit | stall | slip | budget
    path_xyz_cm: tuple = ()  # hand positions along the executed motion (proprioception, for drag / receipts)


@dataclass
class PerceivedObject:
    """One row of the v1 perception engine's object table (kept for the perception shim)."""

    obj_id: int
    label: str
    score: float
    center_cm: tuple[float, float, float]
    size_cm: tuple[float, float, float]
    yaw_deg: float
    tilt_deg: float = 0.0
    cam: str = "agentview"
    box_norm_1000: tuple[int, int, int, int] | None = None
    points_m: Any | None = field(default=None, repr=False)
    support_z_m: float = 0.0
    mask_native: Any | None = field(default=None, repr=False)

    def format_line(self, *, anonymous: bool = False) -> str:  # v1 format (engine internals only)
        lbl = "object" if anonymous else f"{self.label} ({self.score:.2f})"
        cx, cy, cz = self.center_cm
        sx, sy, sz = self.size_cm
        return (f"#{self.obj_id}: {lbl} | centre=({cx:.1f}, {cy:.1f}, {cz:.1f}) cm | "
                f"size=({sx:.1f}, {sy:.1f}, {sz:.1f}) cm | yaw={self.yaw_deg:.0f} deg | tilt={self.tilt_deg:.0f} deg")


@dataclass(frozen=True)
class ImagePayload:
    png_bytes: bytes
    width: int
    height: int
    tag: str = "view"
    mime_type: str = "image/png"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.png_bytes).hexdigest()


@dataclass(frozen=True)
class ToolCallSpec:
    call_id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    malformed_error: str | None = None


@dataclass
class OpeningObservation:
    """`ToolBackend.reset(...)`: everything `opening_user_message` needs (contract fill_rules)."""

    task: str
    instruction: str
    seed: int
    init_state: int
    step_budget: int
    steps_left: int
    perceive_table_text: str
    objects: list[Any]
    images: list[ImagePayload]  # one 512 px full view per camera, then the labelled perceive image
    camera_notes: str = ""
    hand_lines: str = ""


def fmt_num(v: float, nd: int = 1) -> str:
    """Fixed decimals without a negative zero."""
    s = f"{float(v):.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0.0 else s


def fmt_xyz(v: Any, nd: int = 1) -> str:
    return "(" + ", ".join(fmt_num(x, nd) for x in v) + ")"


def hand_line(arm_label: str, xyz_cm: Any, rpy_deg: Any, opening_cm: float, opening_tag: str, held: str) -> str:
    """`receipt.hand_line`: '{left |right |}hand: xyz=(x, y, z) rpy=(r, p, y) opening=w cm (tag) held=...'."""
    prefix = f"{arm_label} " if arm_label else ""
    return (f"{prefix}hand: xyz={fmt_xyz(xyz_cm, 1)} rpy={fmt_xyz(rpy_deg, 0)} "
            f"opening={fmt_num(opening_cm, 1)} cm ({opening_tag}) held={held}")


ACTION_CODES = ("DONE", "BLOCKED", "STOPPED", "SLIPPED", "EMPTY_GRASP")


@dataclass
class ToolReceipt:
    """One tool result in the contract's grammar (`receipt.format` / `line_rules`).

    Action tools: `{tool} -> {CODE}: {reason}.` / `chosen: ...` (only when the tool picked a value) / one hand line
    per arm (always) / `measured: ...` + `unobserved: ...` (grasp and place, when they reached the measuring step).
    Perception tools: `{tool} -> {CODE}: {summary}.` followed by rows.  `info` goes to traces only.
    """

    tool: str
    code: str
    reason: str
    chosen: list[str] = field(default_factory=list)
    hand_lines: list[str] | None = None
    measured: list[str] | None = None
    unobserved: list[str] | None = None
    rows: list[str] = field(default_factory=list)
    images: list[ImagePayload] = field(default_factory=list)
    steps_used: int = 0
    steps_left: int = 0
    done: bool = False
    end_reason: EndReason | None = None
    info: dict[str, Any] = field(default_factory=dict)  # trace only, never shown
    ok: bool | None = None  # v1 compatibility (perception engine); derived from code when None
    observed: dict[str, Any] = field(default_factory=dict)  # v1 compatibility (perception engine), never shown

    def __post_init__(self) -> None:
        if self.ok is None:
            self.ok = self.code == "DONE"

    def format_text(self) -> str:
        reason = str(self.reason).strip().rstrip(".")
        lines = [f"{self.tool} -> {self.code}: {reason}."]
        if self.chosen:
            lines.append("chosen: " + "; ".join(self.chosen))
        lines.extend(self.rows)
        if self.hand_lines:
            lines.extend(self.hand_lines)
        if self.measured is not None:
            lines.append("measured: " + ("; ".join(self.measured) if self.measured else "none"))
            lines.append("unobserved: " + ("; ".join(self.unobserved) if self.unobserved else "none"))
        return "\n".join(lines)


class ToolBackend(Protocol):
    """Seam between the tool server (layer 3) and the backend (adapter + perception/measurement + motion).

    Tool methods take the contract's argument names (already validated and normalized by the server) and return a
    ToolReceipt; `known_ids`, `known_parts`, `held`, `hand_lines` serve the server's BAD_ARGS rules and its own
    receipts.  `judge_for_reward_only` / `snapshot_judge_trace` read the simulator for reward and audit only.
    """

    @property
    def profile(self) -> EmbodimentProfile: ...

    @property
    def steps_used(self) -> int: ...

    @property
    def steps_left(self) -> int: ...

    def reset(self, task: str, seed: int, *, step_budget: int | None = None) -> OpeningObservation: ...

    def hand_lines(self, first_arm: str | None = None) -> list[str]: ...

    def known_ids(self) -> set[int]: ...

    def known_parts(self, obj_id: int) -> list[str]: ...

    def held(self, arm: str | None = None) -> str: ...

    def judge_for_reward_only(self, *, strict_settle: bool = True) -> dict[str, Any]: ...

    def snapshot_judge_trace(self, event_tag: str) -> dict[str, Any]: ...

    def close(self) -> None: ...
