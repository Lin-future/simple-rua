"""LIBERO / LIBERO-PRO / LIBERO-Plus Layer 1 Adapter (`LiberoAdapter`).

Features:
  - Supports standard `LIBERO`, `LIBERO-PRO`, `LIBERO-Plus` (`libero_*_plus_t*`), and direct `.bddl` paths.
  - Native `1024x1024` RGB + finite Depth + robot self-mask on both GPU-EGL and CPU OSMesa (`llvmpipe`),
    plus optional `--sim-socket` warm simulator client.
  - Progress-based guarded motion (`move_ee_guarded`, `move_ee_arc_guarded`, `push_arc_guarded`, `set_gripper`,
    `dry_run_ik`) replacing fixed `MOTION_CAP=90/200`: runs until target pose is reached (`OK`), collision guard
    triggers (`BLOCKED`), progress stalls over `profile.progress_window_steps` (`STOPPED`), or `steps_left == 0`
    (`STEP_BUDGET`).
  - Strict GT isolation: `judge_for_reward_only(strict_settle=True)` and `snapshot_judge_trace(event_tag)` are
    strictly isolated for post-episode reward and offline `judge_trace.jsonl` auditing.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import math
import os
import re
import shutil
import socket
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from simple_rua.harness.types import ArmProprio, CameraFrame, EmbodimentProfile, MotionResult, PANDA_LIBERO_PROFILE
from simple_rua.envs.base import EnvAdapter, describe_camera_axes_in_robot_frame, rot_angle_deg, rpy_from_rot

#: optional JSON file of environment variables for GPU-EGL rendering (``LD_LIBRARY_PATH`` of the NVIDIA EGL
#: libraries, ...); set by the episode runner's ``--egl-env``.  Unused when rendering on the CPU (OSMesa).
EGL_ENV_JSON: Path | None = None
#: robosuite's name of the environment's step limit (constructor keyword and attribute)
RS_STEP_LIMIT = "hori" "zon"

OFFICIAL_SUITE_STEPS: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

GRIP_STEPS_MAX_V2 = 45  # control steps a gripper action may take (closing on nothing needs ~36)
FINGERS_STILL_V2 = 2e-4  # finger speed (sim units) below which the fingers count as still

LIBERO_CAM_MAP: dict[str, str] = {
    "agentview": "agentview",
    "wrist": "robot0_eye_in_hand",
}

ARM_LINKS: tuple[str, ...] = (
    "robot0_link3",
    "robot0_link4",
    "robot0_link5",
    "robot0_link6",
    "robot0_link7",
    "gripper0_right_right_gripper",
)

_TASK_RE = re.compile(r"^(libero_[a-z0-9_]+?)_t(\d+)$")
_ENV_CONFIGURED_BACKEND: str | None = None
_PRIVATE_LIBERO_CFG_DIR: Path | None = None


def parse_libero_task(task: str) -> tuple[str, int]:
    """Parse `<suite>_t<index>` into `(suite, index)`."""
    m = _TASK_RE.match(str(task).strip())
    if not m:
        raise ValueError(f"Unrecognized LIBERO task identifier {task!r} (expected <suite>_t<idx> or .bddl path)")
    return m.group(1), int(m.group(2))


def official_steps_for_task(task: str, fallback: int = 300) -> int:
    """Return the official LIBERO step limit for `task`."""
    raw = str(task).strip()
    if raw.endswith(".bddl") or os.path.isfile(raw):
        for base, steps in OFFICIAL_SUITE_STEPS.items():
            if base in raw:
                return steps
        return fallback
    suite, _ = parse_libero_task(raw)
    base_suite = suite[:-5] if suite.endswith("_plus") else suite
    for base, steps in OFFICIAL_SUITE_STEPS.items():
        if base_suite == base or base_suite.startswith(base + "_"):
            return steps
    return fallback


#: CPU rendering (the setting of the released evaluation): MuJoCo through OSMesa's llvmpipe, no GPU
OSMESA_ENV: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "",
    "MUJOCO_GL": "osmesa",
    "PYOPENGL_PLATFORM": "osmesa",
    "LIBGL_ALWAYS_SOFTWARE": "1",
}


#: CPU rendering through Mesa's EGL (llvmpipe), for Mesa >= 25.1, which no longer ships OSMesa.  Mesa's libraries
#: and its EGL vendor file (50_mesa.json) come from LD_LIBRARY_PATH / __EGL_VENDOR_LIBRARY_FILENAMES (``--egl-env``).
MESA_EGL_ENV: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "",
    # EGL device 0 of Mesa's vendor: llvmpipe (robosuite would read the empty CUDA_VISIBLE_DEVICES as a device list)
    "MUJOCO_EGL_DEVICE_ID": "0",
    "MUJOCO_GL": "egl",
    "PYOPENGL_PLATFORM": "egl",
    "LIBGL_ALWAYS_SOFTWARE": "1",
    "GALLIUM_DRIVER": "llvmpipe",
}


def build_sim_env_vars(
    *,
    render_backend: str = "auto",
    gpu: int | str | None = 0,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a complete process environment dict (rendering variables, thread caps, no proxy) for launching
    GPU-EGL or CPU-OSMesa simulator processes cleanly."""
    env = dict(os.environ if base_env is None else base_env)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, "1")
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"

    req = str(render_backend or "auto").strip().lower()
    gpu_s = "" if gpu is None else str(gpu).strip().lower()
    if req == "mesa-egl":
        env.update(MESA_EGL_ENV)
        env.setdefault("LP_NUM_THREADS", "1")
        return env
    want_mesa = req in ("mesa", "osmesa", "cpu") or gpu_s in ("", "none", "cpu", "mesa", "osmesa")
    if not want_mesa and req == "auto" and not Path("/dev/nvidiactl").exists():
        want_mesa = True

    if want_mesa:
        env.update(OSMESA_ENV)
        env.setdefault("LP_NUM_THREADS", "1")
    else:
        if EGL_ENV_JSON is not None and Path(EGL_ENV_JSON).is_file():
            egl_cfg = json.loads(Path(EGL_ENV_JSON).read_text(encoding="utf-8"))
            egl_ld = str(egl_cfg.get("LD_LIBRARY_PATH", ""))
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{egl_ld}:{cur_ld}" if cur_ld and egl_ld not in cur_ld.split(":") else (cur_ld or egl_ld)
            for k, v in egl_cfg.items():
                if k != "LD_LIBRARY_PATH":
                    env[str(k)] = str(v)
        env.update(
            {
                "MUJOCO_GL": "egl",
                "PYOPENGL_PLATFORM": "egl",
                "EGL_PLATFORM": "device",
            }
        )
        if gpu_s.isdigit():
            env["HEXA_EGL_DEVICE"] = gpu_s
    return env


def _preload_shared_libs(lib_dirs: Sequence[str], lib_patterns: Sequence[str]) -> None:
    """Preload shared libraries (exact names or glob patterns) with `RTLD_GLOBAL` in dependency order."""
    for pat in lib_patterns:
        for d in lib_dirs:
            d_path = Path(d)
            if not d_path.is_dir():
                continue
            matches = sorted(d_path.glob(pat)) if ("*" in pat or "?" in pat) else ([d_path / pat] if (d_path / pat).is_file() else [])
            loaded = False
            for cand in matches:
                if cand.is_file():
                    try:
                        ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                        loaded = True
                        break
                    except OSError:
                        continue
            if loaded:
                break


def _write_abs_icd_json(icd_lib_path: Path, tag: str) -> str:
    icd_file = Path(tempfile.gettempdir()) / f"simple_rua_egl_icd_{tag}_{os.getuid()}.json"
    payload = {"file_format_version": "1.0.0", "ICD": {"library_path": str(icd_lib_path)}}
    icd_file.write_text(json.dumps(payload), encoding="utf-8")
    return str(icd_file)


def configure_sim_env(
    *,
    render_backend: str = "auto",
    gpu: int | str | None = 0,
) -> str:
    """Configure environment variables and preload GL/EGL shared libraries before MuJoCo import.

    Works both when `LD_LIBRARY_PATH` was pre-configured via `build_sim_env_vars` AND when called
    cold inside an already-running Python process (via dependency-ordered `RTLD_GLOBAL` preload +
    absolute-path glvnd ICD JSON).

    Returns resolved backend: `"egl"` (hardware NVIDIA GPU-EGL) or `"osmesa"` (CPU llvmpipe through OSMesa).
    """
    global _ENV_CONFIGURED_BACKEND, _PRIVATE_LIBERO_CFG_DIR

    req = str(render_backend or "auto").strip().lower()
    gpu_s = "" if gpu is None else str(gpu).strip().lower()
    if req == "mesa-egl":
        return _configure_osmesa(MESA_EGL_ENV, "mesa-egl")
    cur_gl = os.environ.get("MUJOCO_GL", "").strip().lower()
    want_osmesa = (
        cur_gl == "osmesa"
        or req in ("mesa", "osmesa", "cpu")
        or gpu_s in ("", "none", "cpu", "mesa", "osmesa")
        or (req == "auto" and not Path("/dev/nvidiactl").exists())
    )
    if want_osmesa:
        return _configure_osmesa()

    target_vars = build_sim_env_vars(render_backend=render_backend, gpu=gpu)
    for k, v in target_vars.items():
        os.environ[k] = v

    # Give each process its own writable LIBERO config.yaml copy to avoid concurrent races
    if _PRIVATE_LIBERO_CFG_DIR is None:
        src_cfg_root = os.environ.get("LIBERO_CONFIG_PATH", "").strip()
        if src_cfg_root and (Path(src_cfg_root) / "config.yaml").is_file():
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"simple_rua_libero_cfg_{os.getpid()}_"))
            shutil.copy2(Path(src_cfg_root) / "config.yaml", tmp_dir / "config.yaml")
            os.environ["LIBERO_CONFIG_PATH"] = str(tmp_dir)
            _PRIVATE_LIBERO_CFG_DIR = tmp_dir

    if _ENV_CONFIGURED_BACKEND is not None:
        if _ENV_CONFIGURED_BACKEND == "egl" and gpu_s.isdigit():
            from simple_rua.envs.libero.hexashell.benches import egl

            egl.pin(int(gpu_s))
        return _ENV_CONFIGURED_BACKEND

    if EGL_ENV_JSON is not None and Path(EGL_ENV_JSON).is_file():
        egl_cfg = json.loads(Path(EGL_ENV_JSON).read_text(encoding="utf-8"))
        egl_ld = str(egl_cfg.get("LD_LIBRARY_PATH", ""))
        lib_dirs = [p for p in egl_ld.split(":") if p]
        _preload_shared_libs(
            lib_dirs,
            (
                "libGLdispatch.so.0",
                "libEGL.so.1",
                "libnvidia-tls.so.*",
                "libnvidia-glsi.so.*",
                "libnvidia-gpucomp.so.*",
                "libnvidia-eglcore.so.*",
                "libnvidia-glcore.so.*",
                "libEGL_nvidia.so.0",
            ),
        )
        for d in lib_dirs:
            cand_icd = Path(d) / "libEGL_nvidia.so.0"
            if cand_icd.is_file():
                os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = _write_abs_icd_json(cand_icd, "nvidia")
                break

    from simple_rua.envs.libero.hexashell.benches import egl

    gpu_idx = int(gpu_s) if gpu_s.isdigit() else 0
    egl.pin(gpu_idx)
    _ENV_CONFIGURED_BACKEND = "egl"
    return "egl"


def _configure_osmesa(render_env: Mapping[str, str] | None = None, name: str = "osmesa") -> str:
    """CPU rendering, before MuJoCo is imported: through OSMesa (the released evaluation's setting), or with
    ``render_env=MESA_EGL_ENV`` through Mesa's EGL."""
    global _ENV_CONFIGURED_BACKEND, _PRIVATE_LIBERO_CFG_DIR

    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(k, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    os.environ.update(OSMESA_ENV if render_env is None else render_env)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LP_NUM_THREADS"):
        os.environ.setdefault(k, "1")

    # Give each process its own writable LIBERO config.yaml copy to avoid concurrent races
    if _PRIVATE_LIBERO_CFG_DIR is None:
        src_cfg_root = os.environ.get("LIBERO_CONFIG_PATH", "").strip()
        if src_cfg_root and (Path(src_cfg_root) / "config.yaml").is_file():
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"simple_rua_libero_cfg_{os.getpid()}_"))
            shutil.copy2(Path(src_cfg_root) / "config.yaml", tmp_dir / "config.yaml")
            os.environ["LIBERO_CONFIG_PATH"] = str(tmp_dir)
            _PRIVATE_LIBERO_CFG_DIR = tmp_dir
            atexit.register(shutil.rmtree, tmp_dir, True)

    _ENV_CONFIGURED_BACKEND = name
    return name


def _load_eval_strict() -> Any:
    from simple_rua.envs.libero import eval_strict

    return eval_strict


def _load_strict_probe() -> Any:
    from simple_rua.envs.libero import strict_probe

    return strict_probe


def _load_judge_trace() -> Any:
    from simple_rua.envs.libero import judge_trace

    return judge_trace


def _load_libero_plus_helper() -> Any:
    from simple_rua.envs.libero import libero_plus

    return libero_plus


def _two_speed_path(
    start: np.ndarray,
    goal: np.ndarray,
    *,
    fast: float,
    slow: float,
    slow_len: float,
    accel: float = 1.0,
    dt: float = 0.05,
) -> tuple[list[np.ndarray], list[float]]:
    """Rest-to-rest straight-line trajectory in link0 frame that slows to `slow` m/s over the final `slow_len` m."""
    from simple_rua.envs.libero.hexashell.benches.arm import rotation, rotvec

    p0, p1 = start[:3, 3], goal[:3, 3]
    dist = float(np.linalg.norm(p1 - p0))
    r0, r1 = start[:3, :3], goal[:3, :3]
    turn = rotvec(r0.T @ r1)
    ls = min(max(float(slow_len), 0.0), dist)
    lf = dist - ls
    vpk = min(float(fast), math.sqrt(max(0.0, (2.0 * accel * lf + slow**2) / 2.0)))
    s, v = 0.0, 0.0
    ss: list[float] = []
    vs: list[float] = []
    for _ in range(4000):
        if s >= dist - 1e-6:
            break
        if s < lf:
            brake = (v**2 - slow**2) / (2.0 * accel) if v > slow else 0.0
            if lf - s <= brake + 1e-9:
                v = max(slow, v - accel * dt)
            else:
                v = min(max(vpk, slow), v + accel * dt)
        else:
            stop = v**2 / (2.0 * accel)
            v = max(0.02 * slow, v - accel * dt) if dist - s <= stop else min(slow, v + accel * dt)
        s = min(dist, s + v * dt)
        ss.append(s)
        vs.append(v)
    poses: list[np.ndarray] = []
    for s_val in ss:
        f = s_val / dist if dist > 1e-9 else 1.0
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = r0 @ rotation(f * turn)
        pose[:3, 3] = p0 + f * (p1 - p0)
        poses.append(pose)
    return poses, vs


class _SocketSimClient:
    """Unix-socket client for `simple_rua.envs.libero.warm_sim_server` (`protocol = "simple_rua.warm_sim/v1"`).

    Forbids legacy H4 `warm_sim_server` connections (which dropped collision guards, hand points,
    link FK, and runtime GT traps), guaranteeing 100% parity between `--sim-socket` and in-process.
    """

    def __init__(self, socket_path: str | Path, timeout_s: float = 300.0) -> None:
        self.socket_path = Path(socket_path)
        self.timeout_s = float(timeout_s)
        self.sock: socket.socket | None = None

    def connect(self, episode_dir: Path | None = None) -> dict[str, Any]:
        from simple_rua.envs.libero.warm_sim_server import SOCKET_PROTOCOL, recv_frame, send_frame

        if self.sock is not None:
            self.close()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(60.0)
        sock.connect(str(self.socket_path))
        sock.settimeout(self.timeout_s)
        try:
            send_frame(
                sock,
                {
                    "op": "hello",
                    "episode_dir": str(episode_dir.resolve()) if episode_dir is not None else None,
                },
            )
            reply = recv_frame(sock)
        except Exception as exc:
            sock.close()
            raise RuntimeError(
                f"Incompatible or missing simulator server at {self.socket_path} "
                f"(start one with `python -m simple_rua.envs.libero.warm_sim_server` or `warm_sim_pool`): {exc}"
            ) from exc
        if not isinstance(reply, dict) or not reply.get("ok") or reply.get("protocol") != SOCKET_PROTOCOL:
            sock.close()
            raise RuntimeError(
                f"Socket server at {self.socket_path} did not advertise {SOCKET_PROTOCOL!r}: {reply!r}"
            )
        self.sock = sock
        return reply

    def rpc(self, op: str, **payload: Any) -> dict[str, Any]:
        from simple_rua.envs.libero.warm_sim_server import recv_frame, send_frame

        if self.sock is None:
            raise RuntimeError("socket sim client is not connected")
        send_frame(self.sock, {"op": op, **payload})
        reply = recv_frame(self.sock)
        if not isinstance(reply, dict):
            raise RuntimeError(f"Invalid RPC reply for {op}: {reply!r}")
        if not reply.get("ok"):
            raise RuntimeError(str(reply.get("error") or f"Sim server {op} failed: {reply}"))
        return reply

    def call_method(self, method: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.rpc("call", method=method, args=list(args), kwargs=dict(kwargs))

    def close(self) -> None:
        if self.sock is not None:
            try:
                from simple_rua.envs.libero.warm_sim_server import recv_frame, send_frame

                send_frame(self.sock, {"op": "close"})
                recv_frame(self.sock)
            except Exception:  # noqa: BLE001
                pass
            try:
                self.sock.close()
            except Exception:  # noqa: BLE001
                pass
            self.sock = None


class LiberoAdapter(EnvAdapter):
    """Clean Layer 1 adapter for `LIBERO`, `LIBERO-PRO`, and `LIBERO-Plus`."""

    floor_z_m: float = -0.05
    elbow_room_rad: float = math.radians(30.0)
    start_room_rad: float = math.radians(20.0)
    home_room_rad: float = math.radians(30.0)
    home_speed_share: float = 0.6

    def __init__(
        self,
        *,
        profile: EmbodimentProfile = PANDA_LIBERO_PROFILE,
        gpu: int | str | None = 0,
        render_backend: str = "auto",
        sim_socket: str | Path | None = None,
        episode_dir: str | Path | None = None,
    ) -> None:
        self._profile = profile
        self._gpu = gpu
        self._requested_backend = render_backend
        self._active_backend: str | None = None
        self._sim_socket_path = Path(sim_socket) if sim_socket else None
        self._sock_client: _SocketSimClient | None = None
        self._episode_dir = Path(episode_dir) if episode_dir else None

        # In-process simulator state
        self._sim: Any = None
        self._robot: Any = None
        self._env_key: tuple[str, int, int] | None = None  # (bddl_path, H, W)
        self._is_plus: bool = False
        self._home_joints: np.ndarray | None = None
        self._start_tcp: np.ndarray | None = None

        # Episode state
        self._task: str = ""
        self._instruction: str = ""
        self._seed: int = 0
        self._init_state: int = 0
        self._step_budget: int = int(profile.default_step_budget)
        self._steps_used: int = 0
        self._facts: dict[str, Any] = {}

        # Native camera cache at the current control step
        self._last_frames: dict[str, CameraFrame] = {}
        self._frames_step: int = -1

        # Private reward-only audit state (NEVER exposed to acting / perception / geom)
        self._audit_native_success: bool = False
        self._audit_first_success_step: int | None = None
        self._audit_gripper_width_at_success_m: float | None = None
        self._audit_gripper_level_at_success: float | None = None
        self._audit_held_at_native_success: bool | None = None
        self._audit_settle_done: bool = False
        self._audit_settle_steps: int = 0
        self._judge_trace_idx: int = 0

        # Runtime GT poison guard state ("no ground truth while executing tools")
        self._gt_forbidden_depth: int = 0
        self._in_private_step_audit: bool = False
        self._gt_guarded_calls: int = 0
        self._gt_violations: int = 0

    @property
    def profile(self) -> EmbodimentProfile:
        return self._profile

    @property
    def render_backend(self) -> str:
        return self._active_backend or self._requested_backend

    @property
    def steps_used(self) -> int:
        return int(self._steps_used)

    @property
    def step_budget(self) -> int:
        return int(self._step_budget)

    @property
    def task(self) -> str:
        return self._task

    @property
    def instruction(self) -> str:
        return self._instruction

    @property
    def seed(self) -> int:
        return int(self._seed)

    @property
    def init_state(self) -> int:
        return int(self._init_state)

    @property
    def last_frames(self) -> dict[str, CameraFrame]:
        return dict(self._last_frames)

    def set_episode_dir(self, episode_dir: str | Path | None) -> None:
        self._episode_dir = Path(episode_dir) if episode_dir else None

    # ------------------------------------------------------------------
    # Episode lifecycle & environment construction
    # ------------------------------------------------------------------

    def reset(self, task: str, seed: int, *, step_budget: int | None = None) -> dict[str, Any]:
        self._task = str(task).strip()
        self._seed = int(seed)
        official = official_steps_for_task(self._task, fallback=self._profile.default_step_budget)
        self._official_steps = int(official)
        mult = float(getattr(self._profile, "step_budget_multiplier", 10.0) or 10.0)
        default_budget = max(1, int(round(float(official) * mult)))
        self._step_budget = int(step_budget) if step_budget is not None else default_budget
        if self._step_budget <= 0:
            raise ValueError(f"step_budget must be >= 1, got {self._step_budget}")

        self._steps_used = 0
        self._last_frames.clear()
        self._frames_step = -1
        self._audit_native_success = False
        self._audit_first_success_step = None
        self._audit_gripper_width_at_success_m = None
        self._audit_gripper_level_at_success = None
        self._audit_held_at_native_success = None
        self._audit_settle_done = False
        self._audit_settle_steps = 0
        self._judge_trace_idx = 0

        if self._sim_socket_path is not None:
            return self._reset_socket()
        return self._reset_inprocess()

    def _sync_from_socket_reply(self, rep: Mapping[str, Any]) -> None:
        if "steps_used" in rep and rep["steps_used"] is not None:
            self._steps_used = int(rep["steps_used"])
        if "step_budget" in rep and rep["step_budget"] is not None:
            self._step_budget = int(rep["step_budget"])
        gt_st = rep.get("gt_stats")
        if isinstance(gt_st, Mapping):
            self._gt_guarded_calls = max(int(self._gt_guarded_calls), int(gt_st.get("guarded_calls") or 0))
            self._gt_violations = max(int(self._gt_violations), int(gt_st.get("violations") or 0))

    def _reset_socket(self) -> dict[str, Any]:
        if self._sock_client is None:
            self._sock_client = _SocketSimClient(self._sim_socket_path)
        hello_reply = self._sock_client.connect(episode_dir=self._episode_dir)
        rep = self._sock_client.call_method("reset", self._task, self._seed, step_budget=self._step_budget)
        self._sync_from_socket_reply(rep)
        facts = dict(rep.get("result") or {})
        if self._episode_dir is not None:
            try:
                (self._episode_dir / "warm_sim.json").write_text(
                    json.dumps(
                        {
                            "hello": hello_reply,
                            "env_reused": bool(rep.get("env_reused")),
                            "step_budget": self._step_budget,
                            "official_steps": self._official_steps,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:  # noqa: BLE001
                pass
        self._instruction = str(facts.get("instruction") or "").strip()
        self._init_state = int(facts.get("init_state", self._seed % 50))
        facts["step_budget"] = self._step_budget
        facts["official_steps"] = self._official_steps
        self._facts = facts
        self._active_backend = "socket"
        return dict(facts)

    def _resolve_task_spec(self, task_str: str) -> tuple[str, int, Any, Any, str, bool]:
        """Resolve `(suite, index, task_info, init_states, bddl_path, is_plus)` for LIBERO / PRO / Plus / BDDL."""
        if task_str.endswith(".bddl") or os.path.isfile(task_str):
            bddl_path = str(Path(task_str).resolve())
            is_plus = ("/LIBERO-plus/" in bddl_path) or ("/libero_plus/" in bddl_path) or (
                "_view_" in bddl_path and "_initstate_" in bddl_path
            )
            # Extract instruction from BDDL (:language ...) line
            lang = Path(bddl_path).stem.replace("_", " ")
            try:
                txt = Path(bddl_path).read_text(encoding="utf-8", errors="ignore")
                m_lang = re.search(r"\(:language\s+([^\n\)]+)\)", txt)
                if m_lang:
                    lang = m_lang.group(1).strip()
            except OSError:
                pass

            class _DirectInfo:
                language = lang
                name = Path(bddl_path).stem

            return ("direct_bddl", 0, _DirectInfo(), None, bddl_path, is_plus)

        suite, index = parse_libero_task(task_str)
        if suite.endswith("_plus"):
            lpa = _load_libero_plus_helper()
            info, states, bddl = lpa.task_of_plus(suite, index)
            return (suite, index, info, states, str(bddl), True)

        from liberopro.liberopro import benchmark, get_libero_path

        suites = benchmark.get_benchmark_dict()
        if suite not in suites:
            raise ValueError(f"{suite!r} is not a registered LIBERO / LIBERO-PRO suite")
        suite_obj = suites[suite]()
        if not (0 <= index < suite_obj.n_tasks):
            raise ValueError(f"{suite} has tasks 0..{suite_obj.n_tasks - 1}, got {index}")
        info = suite_obj.get_task(index)
        states = suite_obj.get_task_init_states(index)
        bddl = os.path.join(get_libero_path("bddl_files"), info.problem_folder, info.bddl_file)
        return (suite, index, info, states, str(bddl), False)

    def _reset_inprocess(self) -> dict[str, Any]:
        self._active_backend = configure_sim_env(
            render_backend=self._requested_backend,
            gpu=self._gpu,
        )
        import mujoco
        from simple_rua.envs.libero.hexashell.benches import arm as A
        from simple_rua.envs.libero.hexashell.benches.libero import control, protocol as P, sim as S
        from robosuite.utils.errors import RandomizationError

        nat_w, nat_h = int(self._profile.native_resolution[0]), int(self._profile.native_resolution[1])
        suite, index, info, init_states, bddl_path, is_plus = self._resolve_task_spec(self._task)
        min_step_limit = max(self._step_budget, 2000) + P.SETTLE_STEPS + 32

        key = (bddl_path, nat_h, nat_w)
        if self._sim is None or self._env_key != key:
            if self._sim is not None:
                try:
                    self._sim.close()
                except Exception:  # noqa: BLE001
                    pass
                self._sim = None
            if is_plus:
                lpa = _load_libero_plus_helper()
                lpa.ensure_libero_plus_imported()
                from libero.libero.envs import OffScreenRenderEnv as PlusOffScreenRenderEnv

                env = PlusOffScreenRenderEnv(
                    bddl_file_name=bddl_path,
                    camera_names=list(LIBERO_CAM_MAP.values()),
                    camera_heights=nat_h,
                    camera_widths=nat_w,
                    camera_depths=False,
                    use_camera_obs=False,
                    hard_reset=False,
                    **{RS_STEP_LIMIT: min_step_limit},
                )
            else:
                from liberopro.liberopro.envs import OffScreenRenderEnv as ProOffScreenRenderEnv

                env = ProOffScreenRenderEnv(
                    bddl_file_name=bddl_path,
                    camera_names=list(LIBERO_CAM_MAP.values()),
                    camera_heights=nat_h,
                    camera_widths=nat_w,
                    camera_depths=False,
                    use_camera_obs=False,
                    hard_reset=False,
                    **{RS_STEP_LIMIT: min_step_limit},
                )

            sim_holder = S.LiberoSim.__new__(S.LiberoSim)
            sim_holder.suite = suite
            sim_holder.index = index
            sim_holder.task = self._task
            sim_holder.size = nat_w
            sim_holder.width = nat_w
            sim_holder.height = nat_h
            sim_holder.step_limit = min_step_limit
            sim_holder.info = info
            sim_holder.init_states = init_states
            sim_holder.bddl = bddl_path
            sim_holder.env = env
            sim_holder.steps = 0
            sim_holder.success = False
            sim_holder.drawn = False
            sim_holder.facts = {}
            self._sim = sim_holder
            self._env_key = key
            self._is_plus = is_plus
        else:
            self._sim.suite = suite
            self._sim.index = index
            self._sim.task = self._task
            self._sim.info = info
            self._sim.init_states = init_states

        sim = self._sim
        sim.step_limit = max(int(sim.step_limit), min_step_limit)
        rs = sim.rs
        setattr(rs, RS_STEP_LIMIT, max(int(getattr(rs, RS_STEP_LIMIT, 0) or 0), min_step_limit))
        rs.ignore_done = False
        rs.done = False

        np.random.seed(self._seed)
        sim.env.seed(self._seed)
        for _ in range(S.RESET_TRIES):
            try:
                rs.reset()
                break
            except RandomizationError:
                continue
        else:
            raise RuntimeError(f"LIBERO could not place fixtures for {self._task} in {S.RESET_TRIES} tries")

        if init_states is not None and len(init_states) > 0:
            init_idx = P.init_index(self._seed, len(init_states))
            sim.env.set_init_state(init_states[init_idx])
        else:
            init_idx = 0

        if is_plus:
            lpa = _load_libero_plus_helper()
            lpa._ensure_perturbed_robot_init(sim)

        sim.model = rs.sim.model._model
        sim.data = rs.sim.data._data

        # Ensure MuJoCo offscreen framebuffer limits cover native_resolution (1024x1024)
        if int(sim.model.vis.global_.offwidth) < nat_w:
            sim.model.vis.global_.offwidth = nat_w
        if int(sim.model.vis.global_.offheight) < nat_h:
            sim.model.vis.global_.offheight = nat_h
        mujoco.mj_forward(sim.model, sim.data)

        for _ in range(P.SETTLE_STEPS):
            sim.env.step(np.array(S.SETTLE_ACTION, dtype=np.float64))

        sim.steps = 0
        sim.success = False
        sim.drawn = False
        sim.to_start = np.linalg.inv(sim.body_world(S.BASE_BODY))
        sim._ids()
        A.check_tool_axes(sim.model, sim.data, sim.site_id, S.SITE_TO_TOOL)

        self._robot = control.Robot(sim)
        self._home_joints = sim.arm_joints().copy()
        self._start_tcp = sim.tcp().copy()
        self._init_state = int(init_idx)
        self._instruction = str(info.language).strip()

        facts: dict[str, Any] = {
            "task": self._task,
            "suite": suite,
            "task_index": index,
            "seed": self._seed,
            "init_state": self._init_state,
            "instruction": self._instruction,
            "task_label": str(info.name),
            "robot": type(rs.robots[0].robot_model).__name__,
            "step_budget": self._step_budget,
            "official_steps": official_steps_for_task(self._task),
            "native_resolution": [nat_w, nat_h],
            "render_backend": self._active_backend,
            "libero_plus": bool(is_plus),
        }
        if is_plus and suite != "direct_bddl":
            lpa = _load_libero_plus_helper()
            meta = lpa.get_task_metadata(suite, index)
            facts.update(
                perturbation_category=meta["category"],
                perturbation_slug=meta["category_slug"],
                difficulty_level=meta["difficulty_level"],
                noise_id=int(getattr(sim.env, "noise", 0) or 0),
                robot_init_state_id=int(getattr(sim.env, "robot_init_state_id", 0) or 0),
            )
        sim.facts = facts
        self._facts = facts
        self._install_sim_gt_hooks(sim)
        return dict(facts)

    def _raise_gt_violation(self, detail: str) -> None:
        self._gt_violations += 1
        raise RuntimeError(f"GT_GUARD_VIOLATION: {detail} accessed while executing a tool")

    def _install_sim_gt_hooks(self, sim: Any) -> None:
        """Install runtime traps on `sim.body_world`, `sim.env.check_success`, and `sim.rs.object_states_dict`."""
        ALLOWED_BODY_PREFIXES = ("robot0_", "gripper0_", "mount0_")
        if not getattr(sim, "_srua_gt_hooked", False):
            orig_body_world = sim.body_world

            def _guarded_body_world(name: str) -> np.ndarray:
                if self._gt_forbidden_depth > 0 and not str(name).startswith(ALLOWED_BODY_PREFIXES):
                    self._raise_gt_violation(f"sim.body_world({name!r})")
                return orig_body_world(name)

            sim.body_world = _guarded_body_world
            sim._srua_gt_hooked = True

        env = getattr(sim, "env", None)
        if env is not None and not getattr(env, "_srua_gt_hooked", False):
            orig_check = env.check_success

            def _guarded_check_success(*args: Any, **kwargs: Any) -> Any:
                if self._gt_forbidden_depth > 0 and not self._in_private_step_audit:
                    self._raise_gt_violation("sim.env.check_success()")
                return orig_check(*args, **kwargs)

            env.check_success = _guarded_check_success
            env._srua_gt_hooked = True

        rs = getattr(sim, "rs", None)
        if rs is not None and not getattr(type(rs), "_srua_gt_prop_hooked", False):
            adapter_ref_attr = "_srua_gt_adapter_ref"
            rs.__dict__[adapter_ref_attr] = self
            base_cls = type(rs)

            class _GuardedRobosuiteEnv(base_cls):  # type: ignore[valid-type,misc]
                _srua_gt_prop_hooked = True

                def __getattribute__(self, item: str) -> Any:
                    if item in ("object_states_dict", "obj_body_id", "obj_geom_id"):
                        ad = object.__getattribute__(self, "__dict__").get(adapter_ref_attr)
                        if ad is not None and ad._gt_forbidden_depth > 0 and not ad._in_private_step_audit:
                            ad._raise_gt_violation(f"sim.rs.{item}")
                    return super().__getattribute__(item)

            rs.__class__ = _GuardedRobosuiteEnv
        elif rs is not None:
            rs.__dict__["_srua_gt_adapter_ref"] = self

    def forbid_sim_ground_truth(self) -> Any:
        import contextlib

        @contextlib.contextmanager
        def _guard():
            self._gt_guarded_calls += 1
            self._gt_forbidden_depth += 1
            if self._sock_client is not None:
                self._sock_client.rpc("gt_enter")
            try:
                yield
            finally:
                self._gt_forbidden_depth = max(0, self._gt_forbidden_depth - 1)
                if self._sock_client is not None:
                    with contextlib.suppress(Exception):
                        self._sock_client.rpc("gt_exit")

        return _guard()

    def gt_guard_stats(self) -> dict[str, Any]:
        if self._sock_client is not None:
            rep = self._sock_client.call_method("gt_guard_stats")
            self._sync_from_socket_reply(rep)
            return dict(rep.get("result") or {})
        return {
            "enabled": True,
            "guarded_calls": int(self._gt_guarded_calls),
            "violations": int(self._gt_violations),
        }

    # ------------------------------------------------------------------
    # Camera observations (Native 1024x1024 RGB + Depth + Robot Mask)
    # ------------------------------------------------------------------

    def _validate_arm(self, arm: str | None) -> str:
        if arm is None or str(arm).strip() == "":
            return self._profile.default_arm
        a = str(arm).strip().lower()
        if a not in self._profile.arms:
            raise ValueError(f"Unsupported arm {arm!r} for profile {self._profile.name} (valid: {self._profile.arms})")
        return a

    def _validate_cam(self, cam: str) -> str:
        c = str(cam).strip().lower()
        aliases = {
            "main": self._profile.primary_camera,
            "front": "agentview",
            "agent": "agentview",
            "agent_view": "agentview",
            "hand": "wrist",
            "eye_in_hand": "wrist",
            "robot0_eye_in_hand": "wrist",
        }
        c = aliases.get(c, c)
        if c not in self._profile.cameras:
            raise ValueError(f"Unknown camera {cam!r} (valid: {self._profile.cameras})")
        return c

    def observe_cameras(self, cams: Sequence[str] | None = None) -> dict[str, CameraFrame]:
        req_cams = [self._validate_cam(c) for c in (cams if cams is not None else self._profile.cameras)]
        if self._frames_step == self._steps_used and all(c in self._last_frames for c in req_cams):
            return {c: self._last_frames[c] for c in req_cams}

        if self._sock_client is not None:
            return self._observe_socket(req_cams)
        return self._observe_inprocess(req_cams)

    def _observe_socket(self, req_cams: list[str]) -> dict[str, CameraFrame]:
        rep = self._sock_client.call_method("observe_cameras", req_cams)
        self._sync_from_socket_reply(rep)
        out: dict[str, CameraFrame] = dict(rep.get("result") or {})
        if self._frames_step != self._steps_used:
            self._last_frames.clear()
        for cam, frame in out.items():
            self._last_frames[cam] = frame
        self._frames_step = self._steps_used
        return out

    def _observe_inprocess(self, req_cams: list[str]) -> dict[str, CameraFrame]:
        if self._sim is None:
            raise RuntimeError("Call reset() before observe_cameras()")
        import mujoco
        from robosuite.utils.camera_utils import get_real_depth_map

        sim = self._sim
        rs_sim = sim.rs.sim
        nat_w, nat_h = int(self._profile.native_resolution[0]), int(self._profile.native_resolution[1])

        if self._frames_step != self._steps_used:
            self._last_frames.clear()

        out: dict[str, CameraFrame] = {}
        for cam in req_cams:
            if cam in self._last_frames and self._frames_step == self._steps_used:
                out[cam] = self._last_frames[cam]
                continue
            mj_cam_name = LIBERO_CAM_MAP[cam]
            rgb_raw, depth_raw = rs_sim.render(width=nat_w, height=nat_h, camera_name=mj_cam_name, depth=True)
            sim.drawn = True
            rgb = np.ascontiguousarray(rgb_raw[::-1], dtype=np.uint8)
            depth_gl = np.ascontiguousarray(depth_raw[::-1], dtype=np.float32)
            if not np.isfinite(depth_gl).all():
                raise RuntimeError(f"Non-finite depth buffer values rendered on camera {cam!r}")
            depth_m = np.ascontiguousarray(
                get_real_depth_map(rs_sim, np.clip(depth_gl, 0.0, 1.0)).astype(np.float32)
            )

            if self._is_plus and cam == "agentview":
                noise_id = int(getattr(sim.env, "noise", 0) or 0)
                if noise_id != 0:
                    lpa = _load_libero_plus_helper()
                    rgb = lpa.apply_noise_if_needed(sim.env, rgb)

            seg_raw = rs_sim.render(width=nat_w, height=nat_h, camera_name=mj_cam_name, segmentation=True)[::-1]
            is_geom = seg_raw[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
            rmask = np.ascontiguousarray(is_geom & np.isin(seg_raw[..., 1], sim.robot_geoms), dtype=bool)

            cam_id = sim.cam_ids[cam]
            pose_w = np.eye(4, dtype=np.float64)
            pose_w[:3, :3] = sim.data.cam_xmat[cam_id].reshape(3, 3)
            pose_w[:3, 3] = sim.data.cam_xpos[cam_id]
            cam_to_arm = sim.to_start @ pose_w
            fovy_rad = math.radians(float(sim.model.cam_fovy[cam_id]))
            fy = 0.5 * nat_h / math.tan(0.5 * fovy_rad)
            fx = fy  # square pixels in MuJoCo pinhole projection

            frame = CameraFrame(
                cam=cam,
                rgb_native=rgb,
                depth_native_m=depth_m,
                fx=float(fx),
                fy=float(fy),
                cx=(nat_w - 1) * 0.5,
                cy=(nat_h - 1) * 0.5,
                cam_to_world_4x4=cam_to_arm,
                robot_mask_native=rmask,
            )
            self._last_frames[cam] = frame
            out[cam] = frame

        self._frames_step = self._steps_used
        return out

    def verify_camera_frame_mapping(self) -> dict[str, Any]:
        """Empirically verify robot-frame axes and `agentview` image axis mapping from live MuJoCo state."""
        frames = self.observe_cameras(["agentview"])
        av = frames["agentview"]
        proprio = self.get_proprio()
        mapping = describe_camera_axes_in_robot_frame(av.cam_to_world_4x4)
        return {
            "robot_frame": {
                "origin": "robot0_base",
                "+x": "away from robot across table",
                "+y": "to the robot's left",
                "+z": "up",
                "tcp_xyz_cm": list(proprio.tcp_xyz_cm),
            },
            "agentview_pose_m": np.round(av.cam_to_world_4x4, 4).tolist(),
            "agentview_mapping": mapping,
        }

    # ------------------------------------------------------------------
    # Proprioception & Robot Self-Geometry (Zero Scene GT)
    # ------------------------------------------------------------------

    def get_proprio(self, arm: str | None = None) -> ArmProprio:
        arm_name = self._validate_arm(arm)
        if self._sock_client is not None:
            rep = self._sock_client.call_method("get_proprio", arm_name)
            self._sync_from_socket_reply(rep)
            return rep["result"]
        if self._sim is None:
            raise RuntimeError("Call reset() before get_proprio()")
        tcp = self._sim.tcp()
        width_m = float(self._sim.finger_width())
        joints = tuple(float(x) for x in self._sim.arm_joints())

        xyz_cm = (
            round(float(tcp[0, 3]) * 100.0, 3),
            round(float(tcp[1, 3]) * 100.0, 3),
            round(float(tcp[2, 3]) * 100.0, 3),
        )
        rpy_deg = rpy_from_rot(tcp[:3, :3])
        return ArmProprio(
            arm=arm_name,
            tcp_xyz_cm=xyz_cm,
            tcp_rpy_deg=rpy_deg,
            tcp_4x4_m=tcp.copy(),
            gripper_width_mm=round(width_m * 1000.0, 2),
            joints_rad=joints,
        )

    def get_hand_points_tool_m(self, arm: str | None = None, stride: int = 3) -> np.ndarray:
        """Return `(N, 3)` float32 points of the gripper's collision surface in tool frame (robot self-model)."""
        arm_name = self._validate_arm(arm)
        if self._sock_client is not None:
            rep = self._sock_client.call_method("get_hand_points_tool_m", arm=arm_name, stride=int(stride))
            self._sync_from_socket_reply(rep)
            return np.asarray(rep["result"], dtype=np.float32)
        if self._sim is None:
            return np.zeros((0, 3), dtype=np.float32)
        import mujoco

        m, d = self._sim.model, self._sim.data
        tcp_world = np.linalg.inv(self._sim.to_start) @ self._sim.tcp()
        inv_tcp = np.linalg.inv(tcp_world)
        pts: list[np.ndarray] = []
        step_k = max(1, int(stride))
        for g in range(int(m.ngeom)):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
            if not bn.startswith("gripper0_"):
                continue
            if int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0:
                continue
            r_mat, pos = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(m.geom_dataid[g])
                adr, num = int(m.mesh_vertadr[mesh_id]), int(m.mesh_vertnum[mesh_id])
                verts = m.mesh_vert[adr : adr + num][::step_k]
            else:
                sz = m.geom_size[g]
                z_half = float(sz[2] if sz[2] else sz[1])
                nx = max(2, int(math.ceil(2.0 * float(sz[0]) / 0.016)) + 1)
                ny = max(2, int(math.ceil(2.0 * float(sz[1]) / 0.016)) + 1)
                nz = max(2, int(math.ceil(2.0 * z_half / 0.016)) + 1)
                xs = np.linspace(-float(sz[0]), float(sz[0]), nx)
                ys = np.linspace(-float(sz[1]), float(sz[1]), ny)
                zs_g = np.linspace(-z_half, z_half, nz)
                face_pts: list[list[float]] = []
                for x_ in xs:
                    for y_ in ys:
                        for z_ in (-z_half, z_half):
                            face_pts.append([float(x_), float(y_), float(z_)])
                for x_ in xs:
                    for z_ in zs_g[1:-1]:
                        for y_ in (-float(sz[1]), float(sz[1])):
                            face_pts.append([float(x_), float(y_), float(z_)])
                for y_ in ys[1:-1]:
                    for z_ in zs_g[1:-1]:
                        for x_ in (-float(sz[0]), float(sz[0])):
                            face_pts.append([float(x_), float(y_), float(z_)])
                verts = np.asarray(face_pts, dtype=np.float64)
            world_pts = verts @ r_mat.T + pos
            pts.append((np.c_[world_pts, np.ones(len(world_pts))] @ inv_tcp.T)[:, :3])
        return np.concatenate(pts, axis=0).astype(np.float32) if pts else np.zeros((0, 3), dtype=np.float32)

    def _link_positions_at_joints(self, joints: np.ndarray) -> list[list[float]]:
        """Forward kinematics of arm link origins in robot frame on a scratch copy (robot self-knowledge)."""
        import mujoco

        sim = self._sim
        m = sim.model
        scratch = mujoco.MjData(m)
        scratch.qpos[:] = sim.data.qpos
        scratch.qpos[np.array(sim.arm_qpos)] = np.asarray(joints, dtype=np.float64)
        mujoco.mj_kinematics(m, scratch)
        out: list[list[float]] = []
        for name in ARM_LINKS:
            bid = m.body(name).id
            p = sim.to_start @ np.r_[scratch.xpos[bid], 1.0]
            out.append([float(v) for v in p[:3]])
        return out

    # ------------------------------------------------------------------
    # IK, Reachability & Progress-Based Guarded Motion
    # ------------------------------------------------------------------

    def _site_goal(self, tool_pose_4x4: np.ndarray) -> np.ndarray:
        from simple_rua.envs.libero.hexashell.benches import arm as A

        goal = np.array(tool_pose_4x4, dtype=np.float64)
        goal[:3, :3] = goal[:3, :3] @ A.PANDA_SITE_TO_TOOL.T
        return goal

    def _link0_goal(self, tool_pose_4x4: np.ndarray) -> np.ndarray:
        return np.linalg.inv(self._sim.link0()) @ self._site_goal(tool_pose_4x4)

    def _check_way_elbow(self, path: list[np.ndarray], start_site: np.ndarray) -> dict[str, Any] | None:
        if not path:
            return None
        rooms = np.array([self._robot.elbow.room(p) for p in path], dtype=np.float64)
        k = int(np.argmin(rooms))
        min_allowed = min(self.elbow_room_rad, self._robot.elbow.room(start_site) - math.radians(1.0))
        if rooms[k] >= min_allowed:
            return None
        share = (k + 1) / len(path)
        deg = math.degrees(float(rooms[k]))
        return {
            "ok": False,
            "stretched": True,
            "elbow_deg": round(deg, 1),
            "way_share": round(share, 3),
            "why": (
                f"straight-line path stretches elbow too straight at {100.0 * share:.0f}% "
                f"({deg:.0f} deg short of straight; requires >= {math.degrees(self.elbow_room_rad):.0f} deg)"
            ),
        }

    def _check_pose_reach(self, tool_pose_4x4: np.ndarray, *, start_joints: np.ndarray | None = None) -> dict[str, Any]:
        from simple_rua.envs.libero.hexashell.benches import arm as A

        pose = np.asarray(tool_pose_4x4, dtype=np.float64)
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            return {"ok": False, "why": "target pose must be a finite 4x4 matrix", "err_m": 1.0, "err_deg": 180.0}
        p = pose[:3, 3]
        if float(p[2]) < self.floor_z_m:
            return {
                "ok": False,
                "floor": True,
                "why": f"target z={p[2] * 100.0:.1f} cm is below workspace floor limit ({self.floor_z_m * 100.0:.1f} cm)",
                "err_m": float(self.floor_z_m - p[2]),
                "err_deg": 0.0,
            }
        shoulder = self._sim.shoulder()
        dist = float(np.linalg.norm(p - shoulder))
        if dist > A.REACH_M:
            return {
                "ok": False,
                "why": f"target is {dist * 100.0:.1f} cm from shoulder (max reach {A.REACH_M * 100.0:.0f} cm)",
                "err_m": dist - A.REACH_M,
                "err_deg": 0.0,
            }
        ik = A.reach(self._sim, self._site_goal(pose), start=start_joints)
        out = dict(ik)
        if out["ok"]:
            bend = self._robot.elbow.room(self._link0_goal(pose))
            out["elbow_deg"] = round(math.degrees(bend), 1)
            if bend < self.elbow_room_rad:
                out.update(
                    ok=False,
                    stretched=True,
                    why=(
                        f"pose stretches elbow too straight ({math.degrees(bend):.0f} deg short of straight; "
                        f"needs >= {math.degrees(self.elbow_room_rad):.0f} deg)"
                    ),
                )
        else:
            out["why"] = (
                f"pose unreachable from current arm configuration "
                f"(closest IK err {out['err_m'] * 100.0:.1f} cm, {out['err_deg']:.0f} deg)"
            )
        return out

    def _reachable_from_home(self, tool_pose_4x4: np.ndarray) -> bool:
        from simple_rua.envs.libero.hexashell.benches import arm as A

        if self._home_joints is None or self._start_tcp is None:
            return False
        if float(np.abs(self._sim.arm_joints() - self._home_joints).max()) < 0.05:
            return False
        chk = self._check_pose_reach(tool_pose_4x4, start_joints=self._home_joints)
        if not chk.get("ok"):
            return False
        goal_l0 = self._link0_goal(tool_pose_4x4)
        start_l0 = self._link0_goal(self._start_tcp)
        path = A.hand_path(start_l0, goal_l0, self._robot.elbow.room, A.ARM_SPEED)
        return self._check_way_elbow(path, start_l0) is None

    def _plan_cartesian_path(
        self,
        tool_pose_4x4: np.ndarray,
        *,
        speed: float | None = None,
        slow_len_m: float | None = None,
        slow_speed: float | None = None,
    ) -> tuple[dict[str, Any], list[np.ndarray], list[float] | None, np.ndarray]:
        from simple_rua.envs.libero.hexashell.benches import arm as A

        pose = np.asarray(tool_pose_4x4, dtype=np.float64)
        _, start_site = self._robot.site_now()
        bend_now = self._robot.bend()
        if bend_now < self.start_room_rad:
            verdict: dict[str, Any] = {
                "ok": False,
                "stretched_now": True,
                "why": f"arm elbow is currently over-extended ({math.degrees(bend_now):.0f} deg short of straight)",
                "err_m": 0.0,
                "err_deg": 0.0,
            }
        else:
            verdict = self._check_pose_reach(pose)

        from_home = False
        if not verdict.get("ok") and not verdict.get("floor") and self._reachable_from_home(pose):
            from_home = True
            verdict["from_home"] = True

        if not verdict.get("ok"):
            return verdict, [], None, start_site

        goal_l0 = self._link0_goal(pose)
        fast_v = A.ARM_SPEED if speed is None else float(speed)
        speeds: list[float] | None = None
        if slow_len_m is not None and slow_speed is not None and float(slow_len_m) > 0.0:
            room_fn = self._robot.elbow.room
            caps = [A.speed_cap(float(room_fn(start_site + (goal_l0 - start_site) * f))) for f in np.linspace(0, 1, 9)]
            turn_rad = float(np.linalg.norm(A.rotvec(goal_l0[:3, :3] @ start_site[:3, :3].T)))
            if turn_rad < math.radians(15.0):
                cap_share = max(0.35, float(min(caps)))
                eff_fast = max(float(slow_speed), fast_v * cap_share)
                eff_accel = max(0.25, float(A.ARM_ACCEL) * cap_share)
                path, speeds = _two_speed_path(
                    start_site,
                    goal_l0,
                    fast=eff_fast,
                    slow=float(slow_speed),
                    slow_len=float(slow_len_m),
                    accel=eff_accel,
                )
            else:
                delta = goal_l0[:3, 3] - start_site[:3, 3]
                dist = float(np.linalg.norm(delta))
                if dist > float(slow_len_m) + 1e-3:
                    mid = goal_l0.copy()
                    mid[:3, 3] = goal_l0[:3, 3] - delta / dist * float(slow_len_m)
                    p1 = A.hand_path(start_site, mid, room_fn, fast_v)
                else:
                    mid, p1 = start_site, []
                p2 = A.hand_path(mid, goal_l0, room_fn, float(slow_speed))
                path = p1 + p2
                speeds = [fast_v] * len(p1) + [float(slow_speed)] * len(p2)
        else:
            path = A.hand_path(start_site, goal_l0, self._robot.elbow.room, fast_v)

        way_err = self._check_way_elbow(path, start_site)
        if way_err is not None:
            if self._reachable_from_home(pose):
                way_err["from_home"] = True
            return way_err, [], None, start_site

        verdict["from_home"] = from_home
        return verdict, path, speeds, start_site

    def dry_run_ik(
        self,
        target_4x4_m: Any,
        *,
        arm: str | None = None,
        speed: float | None = None,
        return_links: bool = False,
    ) -> dict[str, Any]:
        arm_name = self._validate_arm(arm)
        pose = np.asarray(target_4x4_m, dtype=np.float64)
        if self._sock_client is not None:
            rep = self._sock_client.call_method(
                "dry_run_ik",
                pose,
                arm=arm_name,
                speed=speed,
                return_links=bool(return_links),
            )
            self._sync_from_socket_reply(rep)
            return dict(rep["result"])

        if self._sim is None or self._robot is None:
            raise RuntimeError("Call reset() before dry_run_ik()")

        verdict, path, _, _ = self._plan_cartesian_path(pose, speed=speed)
        ok = bool(verdict.get("ok"))
        links_m = None
        hand_pts = None
        if return_links and ok and verdict.get("joints") is not None:
            links_m = self._link_positions_at_joints(verdict["joints"])
            hand_pts = self.get_hand_points_tool_m(arm=arm)
        return {
            "ok": ok,
            "ik_fail": not ok,
            "why": str(verdict.get("why") or ("ok" if ok else "unreachable")),
            "planned_steps": len(path) if ok else 0,
            "err_cm": round(float(verdict.get("err_m") or 0.0) * 100.0, 2),
            "err_deg": round(float(verdict.get("err_deg") or 0.0), 1),
            "elbow_deg": verdict.get("elbow_deg"),
            "from_home": bool(verdict.get("from_home")),
            "links_m": links_m,
            "hand_points_m": hand_pts,
        }

    def _step_one_control(self, arm6: np.ndarray) -> bool:
        """Advance simulator by 1 control step, honoring `step_budget` and updating private audit trackers."""
        if self.steps_left <= 0:
            return False
        act = self._robot.action(np.asarray(arm6, dtype=np.float64), self._robot._grip_sign())
        # Step MuJoCo physics (discarding robosuite's internal obs dict) & update private reward-only audit latch
        self._in_private_step_audit = True
        try:
            self._sim.env.step(np.asarray(act, dtype=np.float64))
            self._sim.steps += 1
            self._steps_used += 1
            self._robot._record()
            check_ok = bool(self._sim.env.check_success())
        finally:
            self._in_private_step_audit = False
        if check_ok and not self._audit_native_success:
            w_m = float(self._sim.finger_width())
            lvl = float(self._robot.level())
            self._audit_native_success = True
            self._audit_first_success_step = int(self._steps_used)
            self._audit_gripper_width_at_success_m = round(w_m, 5)
            self._audit_gripper_level_at_success = round(lvl, 4)
            self._audit_held_at_native_success = bool(
                (0.004 < w_m < 0.065) or (lvl > 0.0 and w_m > 0.004)
            )
        return self.steps_left > 0

    def _give_way_bounded(self, back_joints: np.ndarray | None) -> int:
        """Safe strain / stretch give-way bounded by remaining `steps_left`."""
        from simple_rua.envs.libero.hexashell.benches import arm as A

        if self.steps_left <= 0:
            return 0
        robot = self._robot
        robot.integral[:] = 0.0
        _, now = robot.site_now()
        gain = (
            None
            if back_joints is None
            else (robot.elbow.straight - float(back_joints[A.ELBOW_J])) - robot.bend()
        )
        by_joints = gain is not None and gain >= A.GIVE_WAY_MIN
        if by_joints:
            q = self._sim.arm_joints()
            share = min(1.0, A.GIVE_WAY_BEND / gain)
            path = A.joint_path(self._sim, q + share * (np.asarray(back_joints, float) - q), speed=A.GIVE_WAY_SPEED)
        else:
            toward = robot.elbow.shoulder - now[:3, 3]
            pulled = now.copy()
            pulled[:3, 3] += A.GIVE_WAY_M * toward / max(1e-9, float(np.linalg.norm(toward)))
            path = A.hand_path(now, pulled)
        goal = path[-1] if path else now
        used = 0
        for i, pose in enumerate(path):
            if self.steps_left <= 0:
                break
            before = path[i - 1] if i > 0 else now
            after = path[i + 1] if i + 1 < len(path) else pose
            self._step_one_control(robot.arm_command(before, pose, after))
            used += 1
        for _ in range(A.GIVE_WAY_STEPS):
            if self.steps_left <= 0 or robot.joints_still():
                break
            self._step_one_control(robot.arm_command(goal, goal, goal))
            used += 1
        robot.integral[:] = 0.0
        _, robot.hold = robot.site_now()
        return used

    def _follow_progress_guarded(
        self,
        path: list[np.ndarray],
        start_site: np.ndarray,
        target_xyz_cm: tuple[float, float, float],
        *,
        guard: bool = False,
        contact_lag_m: float = 0.004,
        speeds: list[float] | None = None,
        guard_below_mps: float | None = None,
        close_at_m: float | None = None,
        slip_below_mm: float | None = None,
        settle_tol_m: float = 0.004,
        settle_steps: int = 6,
        check_stretch: bool = True,
        check_error_reduction: bool = True,
        prior_steps_used: int = 0,
        start_xyz_cm_override: tuple[float, float, float] | None = None,
        settle_rot_deg: float = 0.75,
    ) -> MotionResult:
        """Execute `path` + settle with progress-based stopping (zero fixed `MOTION_CAP`).

        v2: the settle phase runs until the hand is within `settle_tol_m` and `settle_rot_deg` of the goal (hand
        lines are printed to 0.1 cm / 1 deg, so a commanded pose should read back as commanded)."""
        from simple_rua.envs.libero.hexashell.benches import arm as A

        robot = self._robot
        sim = self._sim
        goal_site = path[-1] if path else start_site
        tcp0 = sim.tcp()
        start_xyz_cm = start_xyz_cm_override or tuple(round(float(v) * 100.0, 3) for v in tcp0[:3, 3])

        robot.came_from = sim.arm_joints()
        robot.integral[:] = 0.0

        win = max(6, int(round(float(self._profile.progress_window_s) / float(self._profile.step_s))))
        min_pos_cm = float(self._profile.progress_min_pos_cm)
        min_rot_deg = float(self._profile.progress_min_rot_deg)
        min_grip_mm = float(self._profile.progress_min_grip_mm)

        # History entries: (err_pos_cm, err_rot_deg, tcp_xyz_cm_arr, tcp_rot_3x3, grip_mm)
        def _snap_progress() -> tuple[float, float, np.ndarray, np.ndarray, float]:
            err_m, err_r = robot._lag(goal_site)
            t_now = sim.tcp()
            return (
                err_m * 100.0,
                math.degrees(err_r),
                t_now[:3, 3].copy() * 100.0,
                t_now[:3, :3].copy(),
                float(sim.finger_width()) * 1000.0,
            )

        hist: list[tuple[float, float, np.ndarray, np.ndarray, float]] = [_snap_progress()]

        def _is_stalled() -> bool:
            if len(hist) <= win:
                return False
            old_ep, old_er, old_xyz, old_rot, old_g = hist[-1 - win]
            now_ep, now_er, now_xyz, now_rot, now_g = hist[-1]
            grip_delta = abs(now_g - old_g)
            if grip_delta >= min_grip_mm:
                return False
            if check_error_reduction:
                pos_prog = old_ep - now_ep
                rot_prog = old_er - now_er
                # Also check net displacement if error metric is noisy
                disp_cm = float(np.linalg.norm(now_xyz - old_xyz))
                rot_disp = rot_angle_deg(old_rot, now_rot)
                return (
                    pos_prog < min_pos_cm
                    and rot_prog < min_rot_deg
                    and (disp_cm < min_pos_cm or pos_prog <= 0.05)
                    and (rot_disp < min_rot_deg or rot_prog <= 0.2)
                )
            disp_cm = float(np.linalg.norm(now_xyz - old_xyz))
            rot_disp = rot_angle_deg(old_rot, now_rot)
            return disp_cm < min_pos_cm and rot_disp < min_rot_deg

        steps_local = 0
        last_cmd = start_site
        behind = 0
        touch = 0
        base_lag: float | None = None
        closing = False
        blocked = jammed = stretched = contact = stalled = slipped = budget_stop = False
        margin = robot.elbow.margin(robot.bend())

        for i, pose in enumerate(path):
            if self.steps_left <= 0:
                budget_stop = True
                break
            before = path[i - 1] if i > 0 else start_site
            after = path[i + 1] if i + 1 < len(path) else pose
            if (
                close_at_m is not None
                and not closing
                and float(np.linalg.norm(goal_site[:3, 3] - pose[:3, 3])) <= float(close_at_m)
            ):
                robot.set_grip(0.0)
                closing = True

            self._step_one_control(robot.arm_command(before, pose, after))
            steps_local += 1
            hist.append(_snap_progress())
            last_cmd = pose

            if robot.straining():
                jammed = True
                break
            st_now, margin = robot._stretching(margin)
            if check_stretch and st_now:
                stretched = True
                break

            if slip_below_mm is not None and (float(sim.finger_width()) * 1000.0) < float(slip_below_mm):
                slipped = True
                break

            lag_m, lag_r = robot._lag(pose)
            guard_active = guard and (guard_below_mps is None or speeds is None or speeds[i] <= guard_below_mps)
            if guard_active:
                move = after[:3, 3] - before[:3, 3]
                nm = float(np.linalg.norm(move)) + 1e-12
                want_v = nm / (2.0 * A.DT)
                v_lin, _ = robot.velocity()
                along = float(v_lin @ move) / nm
                _, site_cur = robot.site_now()
                lag_along = float((pose[:3, 3] - site_cur[:3, 3]) @ move) / nm
                base_lag = lag_along if base_lag is None else min(base_lag, lag_along)
                if lag_along > max(float(contact_lag_m), base_lag + float(contact_lag_m)) and along < 0.5 * want_v:
                    touch += 1
                else:
                    touch = 0
                if touch >= 2:
                    contact = True
                    break

            if lag_m > A.VERY_FAR[0] or lag_r > A.VERY_FAR[1] or robot._not_keeping_up(lag_m, lag_r, before, after):
                behind += 1
            else:
                behind = 0
            if behind >= A.BLOCKED_STEPS:
                blocked = True
                break

            if _is_stalled():
                stalled = True
                break

        # Post-trajectory settle loop (also governed by progress-based stall + step_budget, no arbitrary cap)
        max_settle = max(int(settle_steps), win + 4) if int(settle_steps) > 0 else 0
        prev_lag: float | None = None
        for s_idx in range(max_settle):
            if blocked or jammed or stretched or contact or stalled or slipped or budget_stop:
                break
            err_m, err_r = robot._lag(goal_site)
            if err_m < float(settle_tol_m) and err_r < math.radians(float(settle_rot_deg)):
                if s_idx >= min(2, int(settle_steps)) or robot.resting():
                    break
            if self.steps_left <= 0:
                budget_stop = True
                break
            if guard and prev_lag is not None and err_m > float(contact_lag_m) and err_m > 0.92 * prev_lag:
                contact = True
                break
            prev_lag = err_m

            self._step_one_control(robot.arm_command(goal_site, goal_site, goal_site))
            steps_local += 1
            hist.append(_snap_progress())
            last_cmd = goal_site

            if robot.straining():
                jammed = True
                break
            st_now, margin = robot._stretching(margin)
            if check_stretch and st_now:
                stretched = True
                break
            if _is_stalled():
                stalled = True
                break

        if jammed or stretched:
            steps_local += self._give_way_bounded(None if jammed else robot.came_from)

        err_m, err_r = robot._lag(goal_site)
        err_deg = math.degrees(err_r)
        arrived_tol_m = max(0.010, float(settle_tol_m) * 2.0)
        reached = (
            not (blocked or jammed or stretched or stalled or slipped)
            and err_m <= arrived_tol_m
            and err_deg <= 3.5
        )
        _, site_final = robot.site_now()
        robot.hold = goal_site.copy() if reached else site_final
        if not reached:
            robot.integral[:] = 0.0

        tcp_end = sim.tcp()
        end_xyz_cm = tuple(round(float(v) * 100.0, 3) for v in tcp_end[:3, 3])
        pos_err_cm = round(float(np.linalg.norm(np.asarray(target_xyz_cm) - np.asarray(end_xyz_cm))), 2)
        width_mm = round(float(sim.finger_width()) * 1000.0, 2)
        tot_steps = int(prior_steps_used + steps_local)
        at_limit = self._joints_near_limit()

        # v2 codes (contract receipt.codes): BLOCKED = resistance stopped it (tracking lag, contact guard, strain, no
        # progress with every joint free); STOPPED = the arm itself (elbow stretch limit, a joint at its limit)
        if reached:
            code, ok, stop = "OK", True, ""
            reason = "reached target pose" if not contact else "reached target pose on guarded contact"
        elif budget_stop and self.steps_left <= 0:
            code, ok, stop = "STEP_BUDGET", False, "budget"
            reason = f"step budget exhausted with {pos_err_cm:.1f} cm remaining"
        elif slipped:
            code, ok, stop = "SLIPPED", False, "slip"
            reason = f"finger opening fell to {width_mm / 10.0:.1f} cm during the motion"
        elif stretched:
            code, ok, stop = "STOPPED", False, "stretch"
            reason = "the elbow reached its stretch limit"
        elif at_limit:
            code, ok, stop = "STOPPED", False, "joint_limit"
            reason = "joint " + ", ".join(str(j) for j in at_limit) + " reached its limit"
        elif contact or blocked or jammed:
            code, ok = "BLOCKED", False
            stop = "contact" if contact else ("strain" if jammed else "lag")
            reason = "resistance stopped the motion"
        else:
            # no progress: resistance when the hand lags the commanded pose, otherwise the arm itself
            stalled = True
            lag_cm = 100.0 * float(robot._lag(last_cmd)[0])
            if lag_cm > 1.0:
                code, ok, stop = "BLOCKED", False, "stall_lag"
                reason = f"no progress, the hand {lag_cm:.1f} cm behind the commanded pose (resistance)"
            else:
                code, ok, stop = "STOPPED", False, "stall"
                reason = "no progress without resistance"

        return MotionResult(
            ok=ok,
            code=code,
            reason=reason,
            steps_used=tot_steps,
            steps_left=self.steps_left,
            start_xyz_cm=start_xyz_cm,
            end_xyz_cm=end_xyz_cm,
            target_xyz_cm=target_xyz_cm,
            pos_err_cm=pos_err_cm,
            gripper_width_mm=width_mm,
            contact=bool(contact or blocked or jammed),
            stalled=bool(stalled),
            slipped=bool(slipped),
            planned_steps=len(path),
            stop=stop,
            path_xyz_cm=tuple(tuple(round(float(v), 3) for v in h[2]) for h in hist),
        )

    def _joints_near_limit(self, tol_deg: float = 2.0) -> list[int]:
        """Arm joints (1-based) within `tol_deg` of a limit (proprioception)."""
        q = np.asarray(self._sim.arm_joints(), dtype=np.float64)
        lim = np.asarray(self._sim.arm_limits, dtype=np.float64)
        margin = np.minimum(q - lim[:, 0], lim[:, 1] - q)
        return [int(i) + 1 for i in np.flatnonzero(margin < math.radians(tol_deg))]

    def home(self, arm: str | None = None, *, fast: bool = False) -> MotionResult:
        """Return arm cleanly to episode home joint configuration."""
        arm_name = self._validate_arm(arm)
        if self._sock_client is not None:
            rep = self._sock_client.call_method("home", arm=arm_name, fast=bool(fast))
            self._sync_from_socket_reply(rep)
            return rep["result"]

        p0 = self.get_proprio(arm_name)
        if self._start_tcp is None:
            return MotionResult(
                ok=True,
                code="OK",
                reason="already at start",
                steps_used=0,
                steps_left=self.steps_left,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p0.tcp_xyz_cm,
                target_xyz_cm=p0.tcp_xyz_cm,
                pos_err_cm=0.0,
                gripper_width_mm=p0.gripper_width_mm,
            )
        target_xyz_cm = tuple(round(float(v) * 100.0, 3) for v in self._start_tcp[:3, 3])
        if self.steps_left <= 0:
            return MotionResult(
                ok=False,
                code="STEP_BUDGET",
                reason="no steps left for home",
                steps_used=0,
                steps_left=0,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p0.tcp_xyz_cm,
                target_xyz_cm=target_xyz_cm,
                pos_err_cm=round(float(np.linalg.norm(np.asarray(target_xyz_cm) - np.asarray(p0.tcp_xyz_cm))), 2),
                gripper_width_mm=p0.gripper_width_mm,
            )

        from simple_rua.envs.libero.hexashell.benches import arm as A

        prior = 0
        if self._robot.bend() < 0.0 and self.steps_left > 0:
            d = self._sim.data
            link0_r = d.xmat[self._sim.link0_id].reshape(3, 3)
            out_dir = (
                link0_r.T @ (d.xanchor[self._robot.elbow.wrist_id] - d.xpos[self._sim.link0_id])
                - self._robot.elbow.shoulder
            )
            _, st = self._robot.site_now()
            goal_u = st.copy()
            goal_u[:3, 3] += A.UNBEND_M * out_dir / max(1e-9, float(np.linalg.norm(out_dir)))
            u_path = A.hand_path(st, goal_u)
            for i, pose in enumerate(u_path):
                if self.steps_left <= 0:
                    break
                before = u_path[i - 1] if i > 0 else st
                after = u_path[i + 1] if i + 1 < len(u_path) else pose
                self._step_one_control(self._robot.arm_command(before, pose, after))
                prior += 1
        room_thr = math.radians(10.0) if fast else self.home_room_rad
        if 0.0 < self._robot.bend() < room_thr and self.steps_left > 0:
            prior += self._give_way_bounded(None)

        _, start_site = self._robot.site_now()
        j_speed = 1.0 if fast else self.home_speed_share
        j_path = A.joint_path(self._sim, self._home_joints, speed=j_speed)
        return self._follow_progress_guarded(
            j_path,
            start_site,
            target_xyz_cm,
            guard=False,
            settle_tol_m=0.020 if fast else 0.003,
            settle_steps=2 if fast else 4,
            check_stretch=False,
            check_error_reduction=False,
            prior_steps_used=prior,
            start_xyz_cm_override=p0.tcp_xyz_cm,
        )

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
        del allow_home_retry  # Rule R4 (audit 2.3c): never silently go-home-and-retry on the model's behalf
        arm_name = self._validate_arm(arm)
        pose = np.asarray(target_4x4_m, dtype=np.float64)
        if self._sock_client is not None:
            rep = self._sock_client.call_method(
                "move_ee_guarded",
                pose,
                arm=arm_name,
                speed=speed,
                guard=bool(guard),
                contact_lag_m=float(contact_lag_m),
                slow_len_m=slow_len_m,
                slow_speed=slow_speed,
                grip=grip,
                close_at_m=close_at_m,
                slip_below_mm=slip_below_mm,
                settle_tol_m=float(settle_tol_m),
                settle_steps=int(settle_steps),
            )
            self._sync_from_socket_reply(rep)
            return rep["result"]

        p0 = self.get_proprio(arm_name)
        target_xyz_cm = tuple(round(float(v) * 100.0, 3) for v in pose[:3, 3])
        init_err_cm = round(float(np.linalg.norm(np.asarray(target_xyz_cm) - np.asarray(p0.tcp_xyz_cm))), 2)

        if self.steps_left <= 0:
            return MotionResult(
                ok=False,
                code="STEP_BUDGET",
                reason="no steps left for this motion",
                steps_used=0,
                steps_left=0,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p0.tcp_xyz_cm,
                target_xyz_cm=target_xyz_cm,
                pos_err_cm=init_err_cm,
                gripper_width_mm=p0.gripper_width_mm,
            )

        verdict, path, speeds, start_site = self._plan_cartesian_path(
            pose,
            speed=speed,
            slow_len_m=slow_len_m,
            slow_speed=slow_speed,
        )
        if not verdict.get("ok"):
            p_cur = self.get_proprio(arm_name)
            err_cur = round(float(np.linalg.norm(np.asarray(target_xyz_cm) - np.asarray(p_cur.tcp_xyz_cm))), 2)
            return MotionResult(
                ok=False,
                code="IK_FAIL",
                reason=str(verdict.get("why") or "target pose out of reach"),
                steps_used=0,
                steps_left=self.steps_left,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p_cur.tcp_xyz_cm,
                target_xyz_cm=target_xyz_cm,
                pos_err_cm=err_cur,
                gripper_width_mm=p_cur.gripper_width_mm,
                planned_steps=0,
            )

        if grip is not None:
            self._robot.set_grip(float(grip))

        guard_below = (1.5 * float(slow_speed)) if (speeds is not None and slow_speed is not None) else None
        return self._follow_progress_guarded(
            path,
            start_site,
            target_xyz_cm,
            guard=bool(guard),
            contact_lag_m=float(contact_lag_m),
            speeds=speeds,
            guard_below_mps=guard_below,
            close_at_m=close_at_m,
            slip_below_mm=slip_below_mm,
            settle_tol_m=float(settle_tol_m),
            settle_steps=int(settle_steps),
            check_stretch=True,
            check_error_reduction=True,
            prior_steps_used=0,
            start_xyz_cm_override=p0.tcp_xyz_cm,
        )

    def move_ee_arc_guarded(
        self,
        center_xyz_m: Sequence[float],
        axis_xyz: Sequence[float],
        angle_rad: float,
        *,
        arm: str | None = None,
        speed: float | None = None,
        grip: float | None = None,
        guard: bool = False,
        contact_lag_m: float = 0.006,
        dry_run: bool = False,
    ) -> MotionResult | dict[str, Any]:
        """Rotate and translate gripper along a circular arc around `(center_xyz_m, axis_xyz)` by `angle_rad`."""
        arm_name = self._validate_arm(arm)
        if self._sock_client is not None:
            rep = self._sock_client.call_method(
                "move_ee_arc_guarded",
                list(center_xyz_m),
                list(axis_xyz),
                float(angle_rad),
                arm=arm_name,
                speed=speed,
                grip=grip,
                guard=bool(guard),
                contact_lag_m=float(contact_lag_m),
                dry_run=bool(dry_run),
            )
            self._sync_from_socket_reply(rep)
            return rep["result"]

        from simple_rua.envs.libero.hexashell.benches import arm as A

        center = np.asarray(center_xyz_m, dtype=np.float64).reshape(3)
        axis = np.asarray(axis_xyz, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(axis)) < 1e-6 or abs(float(angle_rad)) > math.pi + 1e-6:
            if dry_run:
                return {"ok": False, "ik_fail": True, "why": "invalid arc axis or angle > 180 deg", "planned_steps": 0}
            p0 = self.get_proprio(arm)
            return MotionResult(
                ok=False,
                code="IK_FAIL",
                reason="invalid arc axis or angle > 180 deg",
                steps_used=0,
                steps_left=self.steps_left,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p0.tcp_xyz_cm,
                target_xyz_cm=p0.tcp_xyz_cm,
                pos_err_cm=0.0,
                gripper_width_mm=p0.gripper_width_mm,
            )

        link0 = self._sim.link0()
        to_link0 = np.linalg.inv(link0)
        _, start_site = self._robot.site_now()
        c_l0 = (to_link0 @ np.r_[center, 1.0])[:3]
        a_l0 = link0[:3, :3].T @ axis
        fast_v = A.ARM_SPEED if speed is None else float(speed)
        path = A.arc_path(start_site, c_l0, a_l0, float(angle_rad), room=self._robot.elbow.room, speed=fast_v)

        verdict: dict[str, Any] = {"ok": True, "why": "ok"}
        if self._robot.bend() < self.start_room_rad:
            verdict = {"ok": False, "why": "arm elbow is over-extended before arc"}
        for idx in sorted({len(path) // 2, len(path) - 1}) if (path and verdict["ok"]) else []:
            p_tool = link0 @ path[idx]
            p_tool[:3, :3] = p_tool[:3, :3] @ A.PANDA_SITE_TO_TOOL
            chk = self._check_pose_reach(p_tool)
            if not chk.get("ok"):
                verdict = chk
                break
        if verdict.get("ok"):
            way_err = self._check_way_elbow(path, start_site)
            if way_err is not None:
                verdict = way_err

        end_tool = link0 @ (path[-1] if path else start_site)
        end_tool[:3, :3] = end_tool[:3, :3] @ A.PANDA_SITE_TO_TOOL
        target_xyz_cm = tuple(round(float(v) * 100.0, 3) for v in end_tool[:3, 3])

        if dry_run:
            return {
                "ok": bool(verdict.get("ok")),
                "ik_fail": not bool(verdict.get("ok")),
                "why": str(verdict.get("why") or "ok"),
                "planned_steps": len(path) if verdict.get("ok") else 0,
                "end_4x4_m": end_tool,
            }

        p0 = self.get_proprio(arm)
        if not verdict.get("ok"):
            return MotionResult(
                ok=False,
                code="IK_FAIL",
                reason=str(verdict.get("why") or "arc out of reach"),
                steps_used=0,
                steps_left=self.steps_left,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p0.tcp_xyz_cm,
                target_xyz_cm=target_xyz_cm,
                pos_err_cm=round(float(np.linalg.norm(np.asarray(target_xyz_cm) - np.asarray(p0.tcp_xyz_cm))), 2),
                gripper_width_mm=p0.gripper_width_mm,
            )
        if self.steps_left <= 0:
            return MotionResult(
                ok=False,
                code="STEP_BUDGET",
                reason="no steps left for arc motion",
                steps_used=0,
                steps_left=0,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p0.tcp_xyz_cm,
                target_xyz_cm=target_xyz_cm,
                pos_err_cm=round(float(np.linalg.norm(np.asarray(target_xyz_cm) - np.asarray(p0.tcp_xyz_cm))), 2),
                gripper_width_mm=p0.gripper_width_mm,
            )
        if grip is not None:
            self._robot.set_grip(float(grip))
        return self._follow_progress_guarded(
            path,
            start_site,
            target_xyz_cm,
            guard=bool(guard),
            contact_lag_m=float(contact_lag_m),
            settle_tol_m=0.006,
            settle_steps=6,
            check_stretch=True,
            check_error_reduction=False,
            start_xyz_cm_override=p0.tcp_xyz_cm,
        )

    def push_arc_guarded(
        self,
        center_xyz_m: Sequence[float],
        axis_xyz: Sequence[float],
        angle_rad: float,
        push_dir: Sequence[float],
        *,
        press_m: float = 0.03,
        tilt_rad: float = 0.0,
        arm: str | None = None,
        dry_run: bool = False,
    ) -> MotionResult | dict[str, Any]:
        """Guarded compliant hinged door/panel push (`Arm.push_arc`) bounded by `steps_left`."""
        arm_name = self._validate_arm(arm)
        if self._sock_client is not None:
            rep = self._sock_client.call_method(
                "push_arc_guarded",
                list(center_xyz_m),
                list(axis_xyz),
                float(angle_rad),
                list(push_dir),
                press_m=float(press_m),
                tilt_rad=float(tilt_rad),
                arm=arm_name,
                dry_run=bool(dry_run),
            )
            self._sync_from_socket_reply(rep)
            return rep["result"]

        from simple_rua.envs.libero.hexashell.benches import arm as A

        center = np.asarray(center_xyz_m, dtype=np.float64).reshape(3)
        axis = np.asarray(axis_xyz, dtype=np.float64).reshape(3)
        push = np.asarray(push_dir, dtype=np.float64).reshape(3)
        link0 = self._sim.link0()
        c_l0 = (np.linalg.inv(link0) @ np.r_[center, 1.0])[:3]
        a_l0 = link0[:3, :3].T @ axis
        u_l0 = link0[:3, :3].T @ push
        _, start_site = self._robot.site_now()

        if dry_run:
            arc_check = self.move_ee_arc_guarded(center, axis, angle_rad, arm=arm, dry_run=True)
            assert isinstance(arc_check, dict)
            return arc_check

        p0 = self.get_proprio(arm)
        if self.steps_left <= 0:
            return MotionResult(
                ok=False,
                code="STEP_BUDGET",
                reason="no steps left for push_arc",
                steps_used=0,
                steps_left=0,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p0.tcp_xyz_cm,
                target_xyz_cm=p0.tcp_xyz_cm,
                pos_err_cm=0.0,
                gripper_width_mm=p0.gripper_width_mm,
            )

        # Temporarily bind sim.over / step accounting through our budget-safe wrapper
        orig_step = self._robot.step
        steps_taken = 0

        def _budget_step(arm6: np.ndarray, **extra: Any) -> bool:
            nonlocal steps_taken
            alive = self._step_one_control(arm6)
            if alive or self._steps_used > 0:
                steps_taken += 1
            return alive

        self._robot.step = _budget_step
        try:
            res = self._robot.push_arc(c_l0, a_l0, float(angle_rad), u_l0, float(press_m), float(tilt_rad))
        finally:
            self._robot.step = orig_step

        p1 = self.get_proprio(arm)
        end_arc = A.arc_path(start_site, c_l0, a_l0, float(angle_rad))
        end_tool = link0 @ (end_arc[-1] if end_arc else start_site)
        target_xyz_cm = tuple(round(float(v) * 100.0, 3) for v in end_tool[:3, 3])
        err_cm = round(float(np.linalg.norm(np.asarray(target_xyz_cm) - np.asarray(p1.tcp_xyz_cm))), 2)
        stop = str(res.get("stop") or "")
        if stop == "angle":
            code, ok, reason = "OK", True, f"pushed hinged part {math.degrees(float(res.get('angle', 0.0))):.1f} deg"
        elif self.steps_left <= 0:
            code, ok, reason = "STEP_BUDGET", False, "step budget exhausted during push_arc"
        elif res.get("jammed") or res.get("stretched"):
            code, ok, reason = "BLOCKED", False, f"push_arc stopped ({stop})"
        else:
            code, ok, reason = "STOPPED", False, f"push_arc stopped ({stop}, turned {math.degrees(float(res.get('angle', 0.0))):.1f} deg)"
        return MotionResult(
            ok=ok,
            code=code,
            reason=reason,
            steps_used=steps_taken,
            steps_left=self.steps_left,
            start_xyz_cm=p0.tcp_xyz_cm,
            end_xyz_cm=p1.tcp_xyz_cm,
            target_xyz_cm=target_xyz_cm,
            pos_err_cm=err_cm,
            gripper_width_mm=p1.gripper_width_mm,
            contact=bool(res.get("touched") or res.get("jammed")),
            stalled=(stop == "stalled"),
        )

    def set_gripper(self, opening: float, *, arm: str | None = None) -> MotionResult:
        """Actuate gripper (`1.0` open, `0.0` closed, or fractional `0.0..1.0`)."""
        arm_name = self._validate_arm(arm)
        op = float(np.clip(float(opening), 0.0, 1.0))
        if self._sock_client is not None:
            rep = self._sock_client.call_method("set_gripper", op, arm=arm_name)
            self._sync_from_socket_reply(rep)
            return rep["result"]

        p0 = self.get_proprio(arm_name)
        if self.steps_left <= 0:
            return MotionResult(
                ok=False,
                code="STEP_BUDGET",
                reason="no steps left to actuate gripper",
                steps_used=0,
                steps_left=0,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p0.tcp_xyz_cm,
                target_xyz_cm=p0.tcp_xyz_cm,
                pos_err_cm=0.0,
                gripper_width_mm=p0.gripper_width_mm,
            )

        from simple_rua.envs.libero.hexashell.benches import arm as A

        robot = self._robot
        sim = self._sim
        closing = (1.0 - 2.0 * op) > float(robot.level()) + 1e-6  # hexashell level: -1 open .. +1 closed
        robot.set_grip(op)
        used = 0
        widths_mm: list[float] = [float(sim.finger_width()) * 1000.0]
        # v2, closing: run until the fingers are still.  hexashell's rule (finger speed < FINGERS_STILL, or < 0.2 mm in
        # 5 steps) ends a close on nothing at about 3 mm while the fingers still creep to 1.0 mm over ~20 more steps,
        # which is above the 2 mm empty threshold and would set a false held record.  Opening keeps hexashell's rule.
        steps_max = GRIP_STEPS_MAX_V2 if closing else A.GRIP_STEPS_MAX
        still_speed = FINGERS_STILL_V2 if closing else A.FINGERS_STILL
        still_mm = 0.03 if closing else 0.2
        while self.steps_left > 0 and used < steps_max:
            at_goal = abs(robot.level() - robot.grip_goal) < 1e-6
            if at_goal and used >= 2 and float(sim.finger_speed()) < still_speed:
                break
            if len(widths_mm) > 8 and at_goal and abs(widths_mm[-1] - widths_mm[-6]) < still_mm:
                break
            self._step_one_control(robot.arm_command(robot.hold, robot.hold, robot.hold))
            used += 1
            widths_mm.append(float(sim.finger_width()) * 1000.0)
            if robot.straining():
                used += self._give_way_bounded(None)
                break

        p1 = self.get_proprio(arm)
        if self.steps_left <= 0 and abs(robot.level() - robot.grip_goal) > 1e-6:
            return MotionResult(
                ok=False,
                code="STEP_BUDGET",
                reason="step budget exhausted during gripper actuation",
                steps_used=used,
                steps_left=0,
                start_xyz_cm=p0.tcp_xyz_cm,
                end_xyz_cm=p1.tcp_xyz_cm,
                target_xyz_cm=p0.tcp_xyz_cm,
                pos_err_cm=0.0,
                gripper_width_mm=p1.gripper_width_mm,
            )
        return MotionResult(
            ok=True,
            code="OK",
            reason=f"gripper width={p1.gripper_width_mm:.1f} mm",
            steps_used=used,
            steps_left=self.steps_left,
            start_xyz_cm=p0.tcp_xyz_cm,
            end_xyz_cm=p1.tcp_xyz_cm,
            target_xyz_cm=p0.tcp_xyz_cm,
            pos_err_cm=0.0,
            gripper_width_mm=p1.gripper_width_mm,
        )

    # ------------------------------------------------------------------
    # v2 additions (robot base frame; the table frame is applied by geom/motion.py and the measurement API)
    # ------------------------------------------------------------------

    #: base -> table transform (z shift to the measured table surface); set per episode by the backend after it
    #: measured the table (geom/measure_api.MeasureAPI.table_frame reads it from here when set)
    base_to_table_4x4: np.ndarray | None = None

    def joints(self, arm: str | None = None) -> list[float]:
        """Measured arm joint angles (rad)."""
        self._validate_arm(arm)
        if self._sock_client is not None:
            rep = self._sock_client.call_method("joints", arm=arm)
            self._sync_from_socket_reply(rep)
            return list(rep["result"])
        return [float(v) for v in self._sim.arm_joints()]

    def reach_check(self, tool_pose_4x4_m: Any, *, arm: str | None = None, from_home: bool = False) -> dict[str, Any]:
        """IK of one tool pose (base frame), searched from the joints now (or the home joints).  No motion.

        Returns ok, why ('' when ok), err_cm / err_deg of the best IK solution, stretched (elbow too straight),
        floor (below the workspace floor) and joints (the IK solution, for a joint-space move)."""
        self._validate_arm(arm)
        pose = np.asarray(tool_pose_4x4_m, dtype=np.float64)
        if self._sock_client is not None:
            rep = self._sock_client.call_method("reach_check", pose, arm=arm, from_home=bool(from_home))
            self._sync_from_socket_reply(rep)
            return dict(rep["result"])
        chk = self._check_pose_reach(pose, start_joints=self._home_joints if from_home else None)
        q = chk.get("joints")
        return {
            "ok": bool(chk.get("ok")),
            "why": "" if chk.get("ok") else str(chk.get("why") or "out of reach"),
            "err_cm": round(100.0 * float(chk.get("err_m") or 0.0), 2),
            "err_deg": round(float(chk.get("err_deg") or 0.0), 1),
            "stretched": bool(chk.get("stretched")),
            "floor": bool(chk.get("floor")),
            "joints": [float(v) for v in q] if q is not None else None,
        }

    def path_check(self, tool_pose_4x4_m: Any, *, arm: str | None = None, line_chain: bool = True) -> dict[str, Any]:
        """Dry run of the straight-line hand path to a pose (base frame): ok, why, planned_steps, end_ok (the end
        pose alone is reachable from the joints now), joints (IK solution of the end pose).  No motion.
        line_chain: also run IK along the line and refuse it where a joint would come within LINE_MARGIN_DEG of its
        limit or the IK fails on the way (move_to then takes the joint path; move_by does not ask)."""
        self._validate_arm(arm)
        pose = np.asarray(tool_pose_4x4_m, dtype=np.float64)
        if self._sock_client is not None:
            rep = self._sock_client.call_method("path_check", pose, arm=arm, line_chain=bool(line_chain))
            self._sync_from_socket_reply(rep)
            return dict(rep["result"])
        verdict, path, _, _ = self._plan_cartesian_path(pose)
        end = self.reach_check(pose, arm=arm)
        ok, why = bool(verdict.get("ok")), "" if verdict.get("ok") else str(verdict.get("why") or "out of reach")
        chain: dict[str, Any] = {}
        if ok and line_chain:
            chain = self._line_joint_chain(pose)
            if not chain["ok"]:
                ok, why = False, chain["why"]
        return {
            "ok": ok,
            "why": why,
            "planned_steps": len(path),
            "end_ok": bool(end["ok"]),
            "joints": end["joints"],
            "line_min_margin_deg": chain.get("min_margin_deg"),
        }

    LINE_MARGIN_DEG = 4.0  # a joint closer than this to its limit on the hand's straight line: take the joint path

    def _line_joint_chain(self, tool_pose_4x4: np.ndarray) -> dict[str, Any]:
        """IK along the hand's straight line (position lerp, rotation slerp), each waypoint searched from the
        previous solution: whether the joints stay clear of their limits on the way (the controller follows the
        hand's line; a joint that meets its limit on the way stops the arm)."""
        from simple_rua.envs.libero.hexashell.benches import arm as A

        pose = np.asarray(tool_pose_4x4, dtype=np.float64)
        T0 = np.asarray(self.get_proprio().tcp_4x4_m, dtype=np.float64)
        dR = T0[:3, :3].T @ pose[:3, :3]
        rv = A.rotvec(dR)
        dist_cm = 100.0 * float(np.linalg.norm(pose[:3, 3] - T0[:3, 3]))
        turn_deg = math.degrees(float(np.linalg.norm(rv)))
        n = int(min(12, max(3, math.ceil(turn_deg / 15.0), math.ceil(dist_cm / 6.0))))
        lim = np.asarray(self._sim.arm_limits, dtype=np.float64)
        q = np.asarray(self._sim.arm_joints(), dtype=np.float64)
        worst = 180.0
        for k in range(1, n + 1):
            t = k / n
            Pk = np.eye(4)
            Pk[:3, 3] = T0[:3, 3] + t * (pose[:3, 3] - T0[:3, 3])
            ang = float(np.linalg.norm(rv)) * t
            if ang > 1e-9:
                ax = rv / np.linalg.norm(rv)
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                Rk = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
            else:
                Rk = np.eye(3)
            Pk[:3, :3] = T0[:3, :3] @ Rk
            ik = A.reach(self._sim, self._site_goal(Pk), start=q)
            if not ik.get("ok") or ik.get("joints") is None:
                return {"ok": False, "why": f"straight line leaves the reach at {round(100 * t)}%",
                        "min_margin_deg": None}
            q = np.asarray(ik["joints"], dtype=np.float64)
            margin = np.degrees(np.minimum(q - lim[:, 0], lim[:, 1] - q))
            j = int(np.argmin(margin))
            worst = min(worst, float(margin[j]))
            if margin[j] < self.LINE_MARGIN_DEG:
                return {"ok": False, "why": f"straight line reaches joint {j + 1} limit (within "
                                            f"{self.LINE_MARGIN_DEG:.0f} deg) at {round(100 * t)}%",
                        "min_margin_deg": round(worst, 1)}
        return {"ok": True, "why": "", "min_margin_deg": round(worst, 1)}

    def move_joints_guarded(
        self,
        goal_joints: Sequence[float],
        target_xyz_cm: Sequence[float],
        *,
        arm: str | None = None,
        speed_share: float = 0.6,
        guard: bool = True,
        contact_lag_m: float = 0.03,
        slip_below_mm: float | None = None,
    ) -> MotionResult:
        """Joints in a straight line to `goal_joints` (the hand takes a curved path), guarded like the hand moves."""
        arm_name = self._validate_arm(arm)
        if self._sock_client is not None:
            rep = self._sock_client.call_method(
                "move_joints_guarded", list(map(float, goal_joints)), list(map(float, target_xyz_cm)), arm=arm_name,
                speed_share=float(speed_share), guard=bool(guard), contact_lag_m=float(contact_lag_m),
                slip_below_mm=slip_below_mm)
            self._sync_from_socket_reply(rep)
            return rep["result"]
        from simple_rua.envs.libero.hexashell.benches import arm as A

        p0 = self.get_proprio(arm_name)
        tgt = tuple(float(v) for v in target_xyz_cm)
        if self.steps_left <= 0:
            return MotionResult(ok=False, code="STEP_BUDGET", reason="no steps left for this motion", steps_used=0,
                                steps_left=0, start_xyz_cm=p0.tcp_xyz_cm, end_xyz_cm=p0.tcp_xyz_cm, target_xyz_cm=tgt,
                                pos_err_cm=round(float(np.linalg.norm(np.asarray(tgt) - np.asarray(p0.tcp_xyz_cm))), 2),
                                gripper_width_mm=p0.gripper_width_mm, stop="budget")
        _, start_site = self._robot.site_now()
        j_path = A.joint_path(self._sim, np.asarray(goal_joints, dtype=np.float64), speed=float(speed_share))
        return self._follow_progress_guarded(
            j_path, start_site, tgt, guard=bool(guard), contact_lag_m=float(contact_lag_m),
            slip_below_mm=slip_below_mm, settle_tol_m=0.006, settle_steps=4, check_stretch=False,
            check_error_reduction=False, start_xyz_cm_override=p0.tcp_xyz_cm)

    def hold_still(self, seconds: float, *, arm: str | None = None) -> MotionResult:
        """Let `seconds` of simulated time pass with the arm holding its pose and the fingers as they are."""
        arm_name = self._validate_arm(arm)
        if self._sock_client is not None:
            rep = self._sock_client.call_method("hold_still", float(seconds), arm=arm_name)
            self._sync_from_socket_reply(rep)
            return rep["result"]
        p0 = self.get_proprio(arm_name)
        n = max(1, int(round(float(seconds) / float(self._profile.step_s))))
        robot = self._robot
        used = 0
        for _ in range(n):
            if self.steps_left <= 0:
                break
            self._step_one_control(robot.arm_command(robot.hold, robot.hold, robot.hold))
            used += 1
        p1 = self.get_proprio(arm_name)
        ok = used == n
        return MotionResult(
            ok=ok, code="OK" if ok else "STEP_BUDGET",
            reason=f"held still for {used * float(self._profile.step_s):.1f} s",
            steps_used=used, steps_left=self.steps_left, start_xyz_cm=p0.tcp_xyz_cm, end_xyz_cm=p1.tcp_xyz_cm,
            target_xyz_cm=p0.tcp_xyz_cm, pos_err_cm=0.0, gripper_width_mm=p1.gripper_width_mm,
            stop="" if ok else "budget",
        )

    # ------------------------------------------------------------------
    # Strictly Quarantined Post-Episode Judge & Offline Audit
    # ------------------------------------------------------------------

    def judge_for_reward_only(self, *, strict_settle: bool = True) -> dict[str, Any]:
        """Strictly for reward / offline audit AFTER the episode ends. NEVER called inside tool execution.

        Returns the flat `simple_rua.strict_audit/v2` dictionary directly at top level so
        `eval_strict.strict_verdict(outcome.judge)` and `EpisodeWriter` consume it directly.
        """
        if self._gt_forbidden_depth > 0:
            self._raise_gt_violation("judge_for_reward_only()")
        eval_strict = _load_eval_strict()

        if self._sock_client is not None:
            rep = self._sock_client.call_method("judge_for_reward_only", strict_settle=bool(strict_settle))
            self._sync_from_socket_reply(rep)
            return dict(rep.get("result") or {})

        if self._sim is None:
            raise RuntimeError("Call reset() before judge_for_reward_only()")

        SP = _load_strict_probe()
        sim = self._sim
        actor_steps = int(self._steps_used)
        official_limit = int(getattr(self, "_official_steps", 0) or official_steps_for_task(self._task, fallback=self._profile.default_step_budget))
        settle_error: str | None = None

        if strict_settle and not self._audit_settle_done:
            SP.allow_steps_past_limit(sim.rs)
            zero_act = np.asarray(SP.SETTLE_ACTION, dtype=np.float64)
            run_steps = 0
            try:
                for _ in range(SP.SETTLE_STEPS):
                    sim.env.step(zero_act)
                    run_steps += 1
            except Exception as exc:  # noqa: BLE001
                settle_error = f"{type(exc).__name__}: {exc}"
            self._audit_settle_done = True
            self._audit_settle_steps = run_steps

        final = SP.probe(sim.env, sim.model, sim.data)
        audit = {
            "schema": SP.SCHEMA,
            "definition": eval_strict.FROZEN_STRICT["version"],
            "runner": "simple_rua",
            "strict_mode": True,
            "actor_steps": actor_steps,
            "official_step_limit": official_limit,
            "within_official_budget": bool(actor_steps <= official_limit),
            "step_limit": int(self._step_budget),
            "reached_step_limit": bool(actor_steps >= int(self._step_budget)),
            "native_success": bool(self._audit_native_success or final["check_success"]),
            "first_success_step": self._audit_first_success_step,
            "gripper_width_at_success_m": self._audit_gripper_width_at_success_m,
            "gripper_level_at_success": self._audit_gripper_level_at_success,
            "held_at_native_success": self._audit_held_at_native_success,
            "likely_premature_grasp_latch": bool(
                self._audit_native_success and bool(self._audit_held_at_native_success)
            ),
            "settle_action": list(SP.SETTLE_ACTION),
            "settle_steps_run": -1
            if settle_error
            else (int(self._audit_settle_steps) if strict_settle else SP.SETTLE_STEPS),
            "settle_error": settle_error,
            "final_check_success": bool(final["check_success"]),
            "final_gripper_width_m": float(final["gripper_width_m"]),
            "final_max_obj_linvel_mps": float(final["max_obj_linvel_mps"]),
            "final_max_obj_angvel_rps": float(final["max_obj_angvel_rps"]),
            "final_n_free_objects": int(final["n_free_objects"]),
            "final_moving_objects": final["moving_objects"],
            "final_robot_contacts": final["robot_contacts"],
        }
        try:
            audit["obj_of_interest"] = [str(o) for o in (sim.env.obj_of_interest or [])]
        except Exception:  # noqa: BLE001
            audit["obj_of_interest"] = None

        verdict = eval_strict.strict_verdict(audit)
        audit["frozen_verdict_preview"] = verdict
        audit["strict_success"] = bool(verdict.get("strict_success"))
        audit["strict_success_1x"] = bool(verdict.get("strict_success") and actor_steps <= official_limit)
        audit["auditable"] = bool(verdict.get("auditable"))
        audit["fail_reasons"] = list(verdict.get("fail_reasons") or [])
        return audit

    def snapshot_judge_trace(
        self,
        event_tag: str,
        *,
        ok: bool | None = None,
        code: str | None = None,
    ) -> dict[str, Any]:
        """Offline audit row for `judge_trace.jsonl` (never returned to model).

        Always returns the complete snapshot dict (`held_body`, `held_kind`, `gripper_width_m`,
        `obj_poses`, `goal.predicates[...]`, etc.) in both in-process and `sim_socket` modes,
        without appending to `episode_dir / 'judge_trace.jsonl'` (since `ToolServer` writes it).
        """
        if self._gt_forbidden_depth > 0:
            self._raise_gt_violation(f"snapshot_judge_trace({event_tag!r})")
        jt = _load_judge_trace()
        idx = self._judge_trace_idx
        self._judge_trace_idx += 1

        if self._sock_client is not None:
            rep = self._sock_client.call_method(
                "snapshot_judge_trace",
                str(event_tag),
                ok=ok,
                code=code,
            )
            self._sync_from_socket_reply(rep)
            parsed = dict(rep.get("result") or {})
            parsed["i"] = idx
            parsed["event"] = str(event_tag)
            return parsed

        if self._sim is None:
            raise RuntimeError("Call reset() before snapshot_judge_trace()")

        row: dict[str, Any] = {
            "schema": jt.SCHEMA,
            "i": idx,
            "step": int(self._steps_used),
            "verb": str(event_tag),
            "ok": ok,
            "code": code,
        }
        row.update(jt.snapshot(self._sim))
        return row

    def close(self) -> None:
        if self._sock_client is not None:
            self._sock_client.close()
            self._sock_client = None
        if self._sim is not None:
            try:
                self._sim.close()
            except Exception:  # noqa: BLE001
                pass
            self._sim = None
            self._robot = None
            self._env_key = None
        self._last_frames.clear()
