"""Layer 1 base abstractions and Embodiment-agnostic SE(3) / image utilities.

Zero simulator ground truth may cross `EnvAdapter`'s acting methods (`observe_cameras`,
`get_proprio`, `dry_run_ik`, `move_ee_guarded`, `set_gripper`). Privileged evaluation
is strictly quarantined in `judge_for_reward_only` and `snapshot_judge_trace`.
"""

from __future__ import annotations

import io
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np
from PIL import Image

from simple_rua.harness.types import ArmProprio, CameraFrame, EmbodimentProfile, ImagePayload, MotionResult

#: Near-vertical handling of hand-line rpy (contract notes_for_implementers: "Near pitch +-90 report roll = 0 and put
#: the rotation about the vertical into yaw").  Within _VERTICAL_SIN of vertical the roll is folded into yaw; the
#: printed pose then differs from forward kinematics by at most twice the tilt (<= 3 deg at 1.5 deg).  Between that and
#: _NEAR_VERTICAL_SIN the equivalent decomposition with |roll| <= 90 is printed (roll and yaw are ill-conditioned there,
#: only yaw - roll is well defined), which may show pitch past 90 (fingers tipped past vertical).  Exact otherwise.
_VERTICAL_SIN = math.sin(math.radians(1.5))
_NEAR_VERTICAL_SIN = math.sin(math.radians(10.0))


def wrap_deg(angle_deg: float) -> float:
    """Wrap angle in degrees to (-180, 180]."""
    a = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_from_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Build 3x3 tool rotation `Rz(yaw) @ Ry(pitch) @ Rx(roll)` in robot arm frame (+x fwd, +y left, +z up).

    Tool axes convention (matches `hexashell.benches.pose.rotation_of`):
      - column 0 (+x_tool): approach direction (wrist -> between fingers). `pitch=0` is level (+x),
        `pitch=90` points straight down (-z).
      - column 1 (+y_tool): finger opening/closing line. At `pitch=90, yaw=0, roll=0`, fingers close along +y.
      - column 2 (+z_tool): x_tool x y_tool.
    """
    r = math.radians
    return rot_z(r(float(yaw_deg))) @ rot_y(r(float(pitch_deg))) @ rot_x(r(float(roll_deg)))


def rpy_from_rot(rot_3x3: np.ndarray) -> tuple[float, float, float]:
    """Extract `(roll_deg, pitch_deg, yaw_deg)` matching `ArmProprio.tcp_rpy_deg` and `rot_from_rpy_deg`."""
    rot = np.asarray(rot_3x3, dtype=np.float64).reshape(3, 3)
    approach = rot[:, 0]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(approach[2])))))
    if math.hypot(float(approach[0]), float(approach[1])) < _VERTICAL_SIN:
        fingers = rot[:, 1]
        yaw = math.degrees(math.atan2(-float(fingers[0]), float(fingers[1])))
        return (0.0, round(pitch, 2), round(wrap_deg(yaw), 2))
    yaw = math.degrees(math.atan2(float(approach[1]), float(approach[0])))
    frame = rot_z(math.radians(yaw)) @ rot_y(math.radians(pitch))
    rest = frame.T @ rot
    roll = math.degrees(math.atan2(float(rest[2, 1]), float(rest[1, 1])))
    if math.hypot(float(approach[0]), float(approach[1])) < _NEAR_VERTICAL_SIN and abs(roll) > 90.0:
        # same rotation: (r, p, y) == (r + 180, 180 - p, y + 180); keep the roll small near the vertical
        roll, yaw = roll + 180.0, yaw + 180.0
        pitch = (180.0 - pitch) if pitch > 0 else (-180.0 - pitch)
    return (round(wrap_deg(roll), 2), round(pitch, 2), round(wrap_deg(yaw), 2))


def pose_from_xyz_rpy(xyz_cm: Sequence[float], rpy_deg: Sequence[float]) -> np.ndarray:
    """Construct a 4x4 tool pose in meters from `xyz_cm = (x, y, z)` and `rpy_deg = (roll, pitch, yaw)`."""
    if len(xyz_cm) != 3 or len(rpy_deg) != 3:
        raise ValueError(f"Expected 3-element xyz_cm and rpy_deg, got {xyz_cm!r}, {rpy_deg!r}")
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot_from_rpy_deg(float(rpy_deg[0]), float(rpy_deg[1]), float(rpy_deg[2]))
    pose[:3, 3] = np.array([float(xyz_cm[0]), float(xyz_cm[1]), float(xyz_cm[2])], dtype=np.float64) / 100.0
    return pose


def rot_angle_deg(a_3x3: np.ndarray, b_3x3: np.ndarray) -> float:
    """Geodesic angle in degrees between two 3x3 rotation matrices."""
    a = np.asarray(a_3x3, dtype=np.float64).reshape(3, 3)
    b = np.asarray(b_3x3, dtype=np.float64).reshape(3, 3)
    cos_val = (float(np.trace(a.T @ b)) - 1.0) * 0.5
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_val))))


def encode_rgb_png(rgb: np.ndarray, *, tag: str = "view") -> ImagePayload:
    """Encode an `H x W x 3` uint8 RGB array to PNG without resizing."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint8 RGB array, got shape={arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    if ok:
        png_bytes = buf.tobytes()
    else:
        bio = io.BytesIO()
        Image.fromarray(arr).save(bio, format="PNG")
        png_bytes = bio.getvalue()
    return ImagePayload(png_bytes=png_bytes, width=w, height=h, tag=tag)


def downsample_rgb_to_png(rgb_native: np.ndarray, *, max_side: int = 512, tag: str = "view") -> ImagePayload:
    """Downsample full camera view to `max_side` on the long side (`INTER_AREA`) and encode PNG."""
    arr = np.ascontiguousarray(rgb_native, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint8 RGB array, got shape={arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    long_side = max(h, w)
    if max_side > 0 and long_side > max_side:
        scale = float(max_side) / float(long_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return encode_rgb_png(arr, tag=tag)


def describe_camera_axes_in_robot_frame(cam_to_world_4x4: np.ndarray) -> dict[str, str]:
    """Verify and summarize how image right (+u) and image bottom (+v on level plane) map to robot axes.

    Convention in `CameraFrame.cam_to_world_4x4` (MuJoCo / Isaac pinhole camera):
      - column 0 (+x_cam): image right (+u)
      - column 1 (+y_cam): image up (-v)
      - column 2 (+z_cam): backwards; camera looks along -z_cam
    """
    pose = np.asarray(cam_to_world_4x4, dtype=np.float64).reshape(4, 4)
    axis_names = ("+x", "-x", "+y", "-y", "+z", "-z")
    axis_vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    img_right_world = pose[:3, 0]
    img_down_world = -pose[:3, 1]
    look_world = -pose[:3, 2]

    right_idx = int(np.argmax(axis_vecs @ img_right_world))
    # Project image-down onto level table plane if non-degenerate, else 3D nearest axis
    down_xy = np.array([img_down_world[0], img_down_world[1], 0.0], dtype=np.float64)
    if float(np.linalg.norm(down_xy)) > 0.15:
        down_xy /= float(np.linalg.norm(down_xy))
        down_idx = int(np.argmax(axis_vecs @ down_xy))
    else:
        down_idx = int(np.argmax(axis_vecs @ img_down_world))
    look_xy = np.array([look_world[0], look_world[1], 0.0], dtype=np.float64)
    if float(np.linalg.norm(look_xy)) > 0.15:
        look_xy /= float(np.linalg.norm(look_xy))
        look_idx = int(np.argmax(axis_vecs @ look_xy))
    else:
        look_idx = int(np.argmax(axis_vecs @ look_world))

    return {
        "image_right_robot_axis": f"robot {axis_names[right_idx]}",
        "image_bottom_robot_axis": f"robot {axis_names[down_idx]}",
        "look_horiz_robot_axis": f"robot {axis_names[look_idx]}",
    }


class EnvAdapter(ABC):
    """Thin per-benchmark Layer 1 environment adapter."""

    @property
    @abstractmethod
    def profile(self) -> EmbodimentProfile:
        """Static robot & camera embodiment profile."""

    @property
    @abstractmethod
    def steps_used(self) -> int:
        """Control steps consumed so far in the active episode."""

    @property
    @abstractmethod
    def step_budget(self) -> int:
        """Total control step budget configured for the active episode."""

    @property
    def steps_left(self) -> int:
        return max(0, int(self.step_budget) - int(self.steps_used))

    @property
    @abstractmethod
    def task(self) -> str:
        """Current task identifier."""

    @property
    @abstractmethod
    def instruction(self) -> str:
        """Natural-language task instruction."""

    @property
    @abstractmethod
    def seed(self) -> int:
        """Current episode seed."""

    @property
    @abstractmethod
    def init_state(self) -> int:
        """Resolved initial state index for the active episode."""

    @property
    @abstractmethod
    def last_frames(self) -> dict[str, CameraFrame]:
        """Most recently rendered native-resolution `CameraFrame` per camera at the current step."""

    @abstractmethod
    def reset(self, task: str, seed: int, *, step_budget: int | None = None) -> dict[str, Any]:
        """Reset the environment to `(task, seed)` with optional episode `step_budget`."""

    @abstractmethod
    def observe_cameras(self, cams: Sequence[str] | None = None) -> dict[str, CameraFrame]:
        """Render native-resolution RGB-D frames (0 control steps)."""

    def encode_model_views(
        self,
        cams: Sequence[str] | None = None,
        frames: Mapping[str, CameraFrame] | None = None,
    ) -> list[ImagePayload]:
        """Downsample native camera frames to `profile.model_view_max_side` (512px) for VLM consumption."""
        cam_names = tuple(cams) if cams is not None else self.profile.cameras
        frame_map = frames if frames is not None else self.observe_cameras(cam_names)
        payloads: list[ImagePayload] = []
        for cam in cam_names:
            if cam not in frame_map:
                continue
            payloads.append(
                downsample_rgb_to_png(
                    frame_map[cam].rgb_native,
                    max_side=self.profile.model_view_max_side,
                    tag=cam,
                )
            )
        return payloads

    @abstractmethod
    def get_proprio(self, arm: str | None = None) -> ArmProprio:
        """Observable arm proprioception (TCP pose in robot frame, gripper width in mm, joint angles)."""

    @abstractmethod
    def dry_run_ik(
        self,
        target_4x4_m: Any,
        *,
        arm: str | None = None,
        speed: float | None = None,
        return_links: bool = False,
    ) -> dict[str, Any]:
        """0-step reachability and IK check."""

    @abstractmethod
    def move_ee_guarded(
        self,
        target_4x4_m: Any,
        *,
        arm: str | None = None,
        speed: float | None = None,
        guard: bool = False,
        contact_lag_m: float = 0.004,
        slow_len_m: float | None = None,
        slow_speed: float | None = None,
        grip: float | None = None,
        close_at_m: float | None = None,
        slip_below_mm: float | None = None,
        settle_tol_m: float = 0.004,
        settle_steps: int = 6,
        allow_home_retry: bool = False,
    ) -> MotionResult:
        """Progress-based guarded end-effector motion (replaces fixed MOTION_CAP)."""

    @abstractmethod
    def set_gripper(self, opening: float, *, arm: str | None = None) -> MotionResult:
        """Actuate gripper (`1.0` fully open, `0.0` closed, or fractional `0.0..1.0`)."""

    @abstractmethod
    def judge_for_reward_only(self, *, strict_settle: bool = True) -> dict[str, Any]:
        """Post-episode reward evaluation ONLY (never called during acting)."""

    @abstractmethod
    def snapshot_judge_trace(
        self,
        event_tag: str,
        *,
        ok: bool | None = None,
        code: str | None = None,
    ) -> dict[str, Any]:
        """Offline audit snapshot for `judge_trace.jsonl` (never returned to model)."""

    def forbid_sim_ground_truth(self) -> Any:
        """Context manager that raises `RuntimeError` if simulator object poses/goal truth are accessed during tools."""
        import contextlib

        return contextlib.nullcontext()

    def gt_guard_stats(self) -> dict[str, Any]:
        """Return runtime ground-truth guard invocation and violation counts."""
        return {"enabled": False, "guarded_calls": 0, "violations": 0}

    @abstractmethod
    def close(self) -> None:
        """Release simulator / socket resources."""
