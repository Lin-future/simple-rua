"""LIBERO backend: adapter + sensor model + SAM3 perception + measurement API + motion.

Wires the layers behind the tool server's `ToolBackend` seam (`harness/types.py`):
  - `envs/libero/adapter.LiberoAdapter` (robot base frame, progress-guarded motion, proprioception),
  - `envs/sensor_model.install_sensor_model` (mode ideal / R / stress),
  - `perception/engine.PerceptionEngine` (SAM3; ids) and `geom/measure_api.MeasureAPI` (perceive / locate /
    measure rows in the table frame),
  - `geom/motion.Motion` (action tools in the table frame, hand lines, held record).

The table frame is measured once per episode at reset (MeasureAPI.table_frame on fresh agentview frames) and set on
the adapter (`base_to_table_4x4`), so motion and measurement use the same transform.

No simulator truth reaches any tool: every tool runs inside `adapter.forbid_sim_ground_truth()`.
`judge_for_reward_only` / `snapshot_judge_trace` read the simulator for reward and audit only.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from simple_rua.envs.libero.adapter import LiberoAdapter
from simple_rua.harness.geom.motion import MoveOut, Motion
from simple_rua.harness.types import EmbodimentProfile, OpeningObservation, PANDA_LIBERO_PROFILE, ToolReceipt, fmt_xyz

TABLE_Z_FALLBACK_NOTE = "table plane not measured; z = 0 at the robot base"


def _axis_name(v: np.ndarray, names: Sequence[str] = ("x", "y", "z"), min_share: float = 0.85) -> str:
    """'+y' when v is within ~30 deg of a table axis (level part only for image directions), else 'between'."""
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return "none"
    u = v / n
    k = int(np.argmax(np.abs(u)))
    if abs(u[k]) >= min_share:
        return ("+" if u[k] > 0 else "-") + names[k]
    order = np.argsort(-np.abs(u))[:2]
    return "between " + " and ".join(("+" if u[j] > 0 else "-") + names[j] for j in sorted(order))


def camera_notes(frames: dict[str, Any], T_base_to_table: np.ndarray, profile: EmbodimentProfile,
                 hand_R_base: dict[str, np.ndarray]) -> str:
    """One short line per camera from its (reported) extrinsics: where it is and how image directions map.

    Fixed cameras: position (table frame), viewing heading and downward angle, image right / down as table axes
    (level part).  Wrist cameras: the angle between the viewing direction and the fingers, image right / down
    as hand axes (x = where the fingers point, y = fingertip to fingertip, z = across both)."""
    lines = []
    T = np.asarray(T_base_to_table, dtype=np.float64)
    wrist_of = {cam: arm for arm, cam in profile.wrist_cameras}
    for cam in profile.cameras:
        fr = frames.get(cam)
        if fr is None:
            continue
        c2w = T @ np.asarray(fr.cam_to_world_4x4, dtype=np.float64)
        right, up, back = c2w[:3, 0], c2w[:3, 1], c2w[:3, 2]
        fwd, down = -back, -up
        if cam in wrist_of:
            R = np.asarray(hand_R_base[wrist_of[cam]], dtype=np.float64)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(fwd @ R[:, 0])))))
            look = "looks along the fingers" if ang < 15 else f"looks {ang:.0f} deg off the finger direction"
            hr, hd = R.T @ right, R.T @ down
            side = f"on the {wrist_of[cam]} wrist" if profile.is_bimanual else "on the wrist"
            lines.append(f"{cam}: {side}, {look}; image right = hand {_axis_name(hr)}, image down = hand {_axis_name(hd)}")
            continue
        p = 100.0 * c2w[:3, 3]
        dn = math.degrees(math.asin(max(-1.0, min(1.0, -float(fwd[2])))))
        head = _axis_name(np.array([fwd[0], fwd[1], 0.0]))
        rh = _axis_name(np.array([right[0], right[1], 0.0]))
        dh = _axis_name(np.array([down[0], down[1], 0.0]))
        lines.append(f"{cam}: fixed at {fmt_xyz(p, 0)} cm, looking toward {head} and {dn:.0f} deg "
                     f"down; image right = {rh}, image down = {dh}")
    return "\n".join(lines)


class LiberoBackend:
    """Backend on LIBERO.  Tools follow the contract's argument names (validated by the tool server)."""

    def __init__(
        self,
        *,
        adapter: LiberoAdapter | None = None,
        perception: Any = None,
        profile: EmbodimentProfile = PANDA_LIBERO_PROFILE,
        gpu: int | str | None = 0,
        render_backend: str = "auto",
        sim_socket: str | Path | None = None,
        sam3_url: str = "http://127.0.0.1:19833",
        anonymous_labels: bool = False,
        sam3_timeout_s: float = 30.0,
        episode_dir: str | Path | None = None,
        sensor_mode: str = "R",
        replicate_for_noise: int = 0,
        sensor_log: str | None = None,
    ) -> None:
        from simple_rua.envs.sensor_model import install_sensor_model
        from simple_rua.harness.geom.measure_api import MeasureAPI
        from simple_rua.perception.engine import PerceptionEngine

        self.adapter = adapter or LiberoAdapter(profile=profile, gpu=gpu, render_backend=render_backend,
                                                sim_socket=sim_socket, episode_dir=episode_dir)
        self.sensor_mode = str(sensor_mode)
        self.sensor = install_sensor_model(self.adapter, self.sensor_mode, replicate=int(replicate_for_noise),
                                           log_path=sensor_log)
        self.perception = perception or PerceptionEngine(self.adapter, sam3_url=sam3_url,
                                                         anonymous_labels=anonymous_labels, timeout_s=sam3_timeout_s)
        self.mapi = MeasureAPI(self.adapter, self.perception)
        self.motion = Motion(self.adapter, self.adapter.profile)
        from simple_rua.harness.geom.motion_grasp import GraspPlace

        self.gp = GraspPlace(self.motion, self.mapi, self.adapter.profile)
        from simple_rua.harness.geom.motion_drag import Drag

        self.dragger = Drag(self.motion)
        self.tier = self.adapter.profile.tier
        self.table_info: dict[str, Any] = {}

    # ------------------------------------------------------------------------------------------- seam basics
    @property
    def profile(self) -> EmbodimentProfile:
        return self.adapter.profile

    @property
    def steps_used(self) -> int:
        return int(self.adapter.steps_used)

    @property
    def steps_left(self) -> int:
        return int(self.adapter.steps_left)

    def set_tier(self, tier: str) -> None:
        self.tier = str(tier)

    def gt_guard_stats(self) -> dict[str, Any]:
        return dict(self.adapter.gt_guard_stats())

    def close(self) -> None:
        try:
            self.perception.close()
        finally:
            self.adapter.close()

    def hand_lines(self, first_arm: str | None = None) -> list[str]:
        with self.adapter.forbid_sim_ground_truth():
            return self.motion.hand_lines(first_arm)

    def known_ids(self) -> set[int]:
        return {int(k) for k in self.perception.objects} | {int(k) for k in getattr(self.mapi, "_extra_ids", set())}

    def known_parts(self, obj_id: int) -> list[str]:
        return list(self.mapi.part_names(int(obj_id)))

    def held(self, arm: str | None = None) -> str:
        return self.motion.held_rec.get(self.motion.arm(arm), "none")

    def _held_ids(self) -> dict[int, str]:
        out: dict[int, str] = {}
        for a, rec in self.motion.held_rec.items():
            if rec.startswith("#"):
                out[int(rec[1:].split(".")[0])] = a
        return out

    # ------------------------------------------------------------------------------------------- reset
    def reset(self, task: str, seed: int, *, step_budget: int | None = None) -> OpeningObservation:
        facts = self.adapter.reset(task, seed, step_budget=step_budget)
        self.adapter.base_to_table_4x4 = None
        with self.adapter.forbid_sim_ground_truth():
            frames = self.adapter.observe_cameras(self.profile.cameras)
            instruction = str(facts.get("instruction") or "")
            self.perception.reset(task, seed, instruction, frames=frames)
            self.mapi.reset()
            tf = self.mapi.table_frame()
            T = np.asarray(tf.base_to_table_4x4, dtype=np.float64)
            self.adapter.base_to_table_4x4 = T
            self.table_info = {"source": tf.source, "table_z_base_cm": tf.table_z_base.value,
                               "table_z_sigma_cm": tf.table_z_base.sigma, "tilt_deg": tf.tilt_deg.value}
            self.motion.reset()
            self.gp.reset()
            pout = self.mapi.perceive()
            rows = [self._row_text(r) for r in pout.rows]
            images = self.adapter.encode_model_views(self.profile.cameras, frames=frames) + list(pout.images)
            hand_R = {a: np.asarray(self.adapter.get_proprio(a).tcp_4x4_m, dtype=np.float64)[:3, :3]
                      for a in self.profile.arms}
            notes = camera_notes(frames, T, self.profile, hand_R)
            hands = "\n".join(self.motion.hand_lines())
        return OpeningObservation(
            task=task, instruction=instruction, seed=int(seed), init_state=int(self.adapter.init_state),
            step_budget=int(self.adapter.step_budget), steps_left=self.steps_left,
            perceive_table_text="\n".join(rows) if rows else f"perceive -> {pout.code}: {pout.summary.rstrip('.')}.",
            objects=list(self.perception.last_objects), images=images, camera_notes=notes, hand_lines=hands,
        )

    def _row_text(self, r: Any) -> str:
        from simple_rua.harness.geom.measure_api import format_perceive_row

        arm = r.in_hand
        r.in_hand = None
        txt = format_perceive_row(r)
        if arm:
            txt += f" | in {arm} hand" if self.profile.is_bimanual else " | in hand"
        return txt

    # ------------------------------------------------------------------------------------------- perception tools
    def _rc(self, tool: str, code: str, reason: str, **kw: Any) -> ToolReceipt:
        return ToolReceipt(tool=tool, code=code, reason=reason, steps_used=0, steps_left=self.steps_left, **kw)

    def perceive(self, target: str | None = None, cam: str | None = None) -> ToolReceipt:
        with self.adapter.forbid_sim_ground_truth():
            out = self.mapi.perceive(target, cam, held=self._held_ids())
            return self._rc("perceive", out.code, out.summary, rows=[self._row_text(r) for r in out.rows],
                            images=list(out.images), info={"latency_ms": round(out.latency_ms, 1)})

    def zoom(self, id: int | None = None, box: Sequence[float] | None = None, cam: str | None = None) -> ToolReceipt:
        with self.adapter.forbid_sim_ground_truth():
            rc = self.perception.zoom(id=id, box=list(box) if box is not None else None, cam=cam)
            obs = dict(rc.observed or {})
            if rc.code in ("OK", "DONE"):
                b = obs.get("box_norm_1000") or []
                what = f"#{id}" if id is not None else "box"
                summ = f"{what} in {obs.get('cam', cam)}, crop box [{', '.join(str(int(v)) for v in b)}] of 0..1000"
                return self._rc("zoom", "DONE", summ, images=list(rc.images), info={"observed": obs})
            if rc.code == "BAD_ARGS":
                return self._rc("zoom", "BAD_ARGS", rc.reason, info={"observed": obs})
            return self._rc("zoom", "NOT_FOUND", rc.reason, images=list(rc.images), info={"observed": obs})

    def locate(self, cam: str, x: float, y: float) -> ToolReceipt:
        from simple_rua.harness.geom.measure_api import format_locate

        with self.adapter.forbid_sim_ground_truth():
            out = self.mapi.locate(cam, float(x), float(y))
            rows = [format_locate(out)] if out.code == "DONE" else []
            return self._rc("locate", out.code, out.summary, rows=rows, images=list(out.images),
                            info={"method": out.method, "latency_ms": round(out.latency_ms, 1)})

    def measure(self, id: int, what: str, ref: int | None = None) -> ToolReceipt:
        from simple_rua.harness.geom.measure_api import format_measure

        with self.adapter.forbid_sim_ground_truth():
            out = self.mapi.measure(int(id), what, ref)
            txt = format_measure(out).split("\n")
            head = txt[0]
            summary = head.split(": ", 1)[1] if ": " in head else out.summary
            return self._rc("measure", out.code, summary, rows=txt[1:], images=list(out.images),
                            info={"renamed": bool(getattr(out, "renamed", False))})

    # ------------------------------------------------------------------------------------------- action tools
    def _sync_held(self) -> None:
        """The grasp geometry place uses lives only as long as the held record."""
        for a, rec in self.motion.held_rec.items():
            if rec == "none" or (a in self.gp.held and self.gp.held[a].rec != rec):
                self.gp.held.pop(a, None)

    def _act(self, tool: str, mo: MoveOut, arm: str | None, steps_before: int) -> ToolReceipt:
        self._sync_held()
        hl = self.motion.hand_lines(arm)
        return ToolReceipt(tool=tool, code=mo.code, reason=mo.reason, chosen=list(mo.chosen), hand_lines=hl,
                           steps_used=self.steps_used - steps_before, steps_left=self.steps_left,
                           info=dict(mo.info))

    def move_to(self, xyz_cm: Sequence[float], rpy_deg: Sequence[float] | None = None,
                arm: str | None = None) -> ToolReceipt:
        s0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            return self._act("move_to", self.motion.move_to(xyz_cm, rpy_deg, arm), arm, s0)

    def move_by(self, delta_xyz_cm: Sequence[float] | None = None, delta_rpy_deg: Sequence[float] | None = None,
                frame: str | None = None, arm: str | None = None) -> ToolReceipt:
        s0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            return self._act("move_by", self.motion.move_by(delta_xyz_cm, delta_rpy_deg, frame or "table", arm), arm, s0)

    def gripper(self, action: str, arm: str | None = None) -> ToolReceipt:
        s0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            return self._act("gripper", self.motion.gripper(action, arm), arm, s0)

    def home(self, arm: str | None = None) -> ToolReceipt:
        s0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            return self._act("home", self.motion.home(arm), arm, s0)

    def wait(self, seconds: float, arm: str | None = None) -> ToolReceipt:
        s0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            return self._act("wait", self.motion.wait(float(seconds), arm), arm, s0)

    def _gp(self, tool: str, out: Any, arm: str | None, steps_before: int) -> ToolReceipt:
        return ToolReceipt(tool=tool, code=out.code, reason=out.reason, chosen=list(out.chosen),
                           hand_lines=self.motion.hand_lines(arm), measured=out.measured, unobserved=out.unobserved,
                           steps_used=self.steps_used - steps_before, steps_left=self.steps_left, info=dict(out.info))

    def grasp(self, id: int | None = None, part: str | None = None, xyz_cm: Sequence[float] | None = None,
              pitch_deg: float | None = None, yaw_deg: float | None = None, lift_cm: float | None = None,
              arm: str | None = None) -> ToolReceipt:
        s0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            out = self.gp.grasp(id=id, part=part, xyz_cm=xyz_cm, pitch_deg=pitch_deg, yaw_deg=yaw_deg, lift_cm=lift_cm,
                                arm=arm)
            return self._gp("grasp", out, arm, s0)

    def place(self, to_id: int | None = None, to_part: str | None = None, to_xyz_cm: Sequence[float] | None = None,
              orient: str | None = None, yaw_deg: float | None = None, arm: str | None = None) -> ToolReceipt:
        s0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            out = self.gp.place(to_id=to_id, to_part=to_part, to_xyz_cm=to_xyz_cm, orient=orient, yaw_deg=yaw_deg,
                                arm=arm)
            return self._gp("place", out, arm, s0)

    def drag(self, delta_xyz_cm: Sequence[float] | None = None, delta_rpy_deg: Sequence[float] | None = None,
             frame: str | None = None, arm: str | None = None) -> ToolReceipt:
        s0 = self.steps_used
        with self.adapter.forbid_sim_ground_truth():
            out = self.dragger.drag(delta_xyz_cm=delta_xyz_cm, delta_rpy_deg=delta_rpy_deg, frame=frame, arm=arm)
            self._sync_held()
            return ToolReceipt(tool="drag", code=out.code, reason=out.reason, hand_lines=self.motion.hand_lines(arm),
                               steps_used=self.steps_used - s0, steps_left=self.steps_left, info=dict(out.info))

    # ------------------------------------------------------------------------------------------- judge (reward only)
    def judge_for_reward_only(self, *, strict_settle: bool = True) -> dict[str, Any]:
        res = dict(self.adapter.judge_for_reward_only(strict_settle=strict_settle) or {})
        if res.get("schema") == "simple_rua.strict_audit/v2":
            if "strict_success" not in res:
                verdict = dict(res.get("frozen_verdict_preview") or {})
                res["strict_success"] = bool(verdict.get("strict_success"))
            return res
        audit = dict(res.get("audit") or {})
        merged: dict[str, Any] = {**audit}
        for k, v in res.items():
            if k != "audit":
                merged[k] = v
        return merged

    def snapshot_judge_trace(self, event_tag: str) -> dict[str, Any]:
        return dict(self.adapter.snapshot_judge_trace(event_tag) or {})


def make_backend(
    *,
    task: str | None = None,
    seed: int = 0,
    replicate: int = 0,
    sim_socket: str | Path | None = None,
    gpu: str | int = "0",
    sam3_url: str = "http://127.0.0.1:19833",
    out_dir: Path | str | None = None,
    anonymous_labels: bool = False,
    render_backend: str = "auto",
    profile: EmbodimentProfile = PANDA_LIBERO_PROFILE,
    sensor_mode: str = "R",
    replicate_for_noise: int = 0,
    **kwargs: Any,
) -> LiberoBackend:
    """Factory consumed by `simple_rua.harness.episode`.  `judge_trace.jsonl` is written by the tool server, so the
    adapter gets no episode dir (no duplicate rows).  The sensor-model log goes to `out_dir/sensor_frames.jsonl`."""
    del task, seed, replicate, kwargs
    log = str(Path(out_dir) / "sensor_frames.jsonl") if out_dir else None
    return LiberoBackend(profile=profile, gpu=gpu, render_backend=render_backend, sim_socket=sim_socket,
                           sam3_url=sam3_url, anonymous_labels=anonymous_labels, sensor_mode=sensor_mode,
                           replicate_for_noise=replicate_for_noise, sensor_log=log)


build_backend = make_backend

__all__ = ["LiberoBackend", "build_backend", "make_backend", "camera_notes", "fmt_xyz"]
