"""Motion layer: the action tools on one adapter, in the contract's table frame.

Frames.  The adapter works in the robot base frame (metres); the model sees the table frame (cm): origin on the
table surface below the robot base, +x away from the robot, +y left, +z up.  `base_to_table` is a pure z shift by
the table height the backend measured at reset (`adapter.base_to_table_4x4`).  Rotations are the same in both.

Hand poses.  rpy = [roll, pitch, yaw] with R = Rz(yaw) Ry(pitch) Rx(roll); tool x = where the fingers point, tool
y = fingertip to fingertip, tool z = x cross y (`adapter/base.py rot_from_rpy_deg` / `rpy_from_rot`).  Hand lines
are forward kinematics of the measured joints (`adapter.get_proprio`), printed to 0.1 cm and 1 deg; pitch prints
90 (and roll 0, the turn about the vertical in yaw) only when the fingers are within 0.5 deg of vertical.

Codes (contract receipt.codes) come from the adapter's progress-guarded follower: DONE (ran to its end), BLOCKED
(resistance: contact guard, tracking lag, motor strain, no progress while lagging), STOPPED (the arm itself: elbow
stretch limit, joint limit, no progress without lag), SLIPPED (holding and the opening fell to empty), STEP_BUDGET.
IK_FAIL is decided before any motion (dry run of the whole path) and the reason gives the reachable pitch range at
the point and the nearest reachable point with the requested orientation.

No simulator truth: only proprioception (joints, finger opening) and the adapter's IK on the robot model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from simple_rua.envs.base import rot_angle_deg, rot_from_rpy_deg, rpy_from_rot
from simple_rua.harness.types import EmbodimentProfile, MotionResult, fmt_num, fmt_xyz, hand_line

FREE_MPS = 0.25  # free hand moves (v1 FAST_MPS)
PUSH_MPS = 0.14  # a closed hand moving sideways (pushing)
DOWN_MPS = 0.16  # mostly-downward moves
SLOW_LEN_M = 0.035  # the last part of a descent runs at profile.guard_speed_mps
LAG_SIDE_M = 0.030  # contact guard: tracking lag along the motion that counts as resistance
LAG_DOWN_M = 0.020
NEAR_CM = 0.3  # below this the hand "did not move"
ROT_DPS = 15.0  # turning rate cap: faster reorientations make the Panda's OSC lose position tracking (cm of lag
#                 that the follower reads as resistance); measured in a verification run
JOINT_PATH_REF_MPS = 0.25  # hexashell arm.ARM_SPEED: the hand speed of a joint path at speed_share 1
ARM_SPEED_REF, ARM_TURN_REF = 0.25, math.radians(60.0)  # hexashell arm.hand_path units (ARM_SPEED, ARM_TURN)


def rot_vec(v_deg: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a rotation vector given in degrees (axis * angle)."""
    v = np.radians(np.asarray(v_deg, dtype=np.float64))
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def ranges_text(vals: Sequence[float], step: float) -> str:
    """[0, 15, 30, 60, 75] (step 15) -> '0..30, 60..75'."""
    vals = sorted(vals)
    if not vals:
        return ""
    out, lo, prev = [], vals[0], vals[0]
    for v in vals[1:]:
        if v - prev > step + 1e-6:
            out.append((lo, prev))
            lo = v
        prev = v
    out.append((lo, prev))
    return ", ".join(f"{a:.0f}" if a == b else f"{a:.0f}..{b:.0f}" for a, b in out)


@dataclass
class MoveOut:
    """What a motion tool reports: v2 code, reason (no trailing period), chosen entries, trace info."""

    code: str
    reason: str
    chosen: list[str] = field(default_factory=list)
    res: MotionResult | None = None
    info: dict[str, Any] = field(default_factory=dict)


class Motion:
    """The I0 action tools for one adapter (one arm or several), plus the hand-line / held bookkeeping."""

    def __init__(self, adapter: Any, profile: EmbodimentProfile | None = None) -> None:
        self.adapter = adapter
        self.profile = profile or adapter.profile
        self.held_rec: dict[str, str] = {a: "none" for a in self.profile.arms}

    # ------------------------------------------------------------------------------------------- episode / frames
    def reset(self) -> None:
        self.held_rec = {a: "none" for a in self.profile.arms}

    def arm(self, arm: str | None) -> str:
        return self.profile.default_arm if arm in (None, "") else str(arm)

    @property
    def T(self) -> np.ndarray:
        T = getattr(self.adapter, "base_to_table_4x4", None)
        return np.eye(4) if T is None else np.asarray(T, dtype=np.float64)

    def to_table_cm(self, p_base_m: Sequence[float]) -> np.ndarray:
        T = self.T
        return 100.0 * (T[:3, :3] @ np.asarray(p_base_m, dtype=np.float64) + T[:3, 3])

    def to_base_m(self, p_table_cm: Sequence[float]) -> np.ndarray:
        Ti = np.linalg.inv(self.T)
        return Ti[:3, :3] @ (np.asarray(p_table_cm, dtype=np.float64) / 100.0) + Ti[:3, 3]

    def base_pose(self, xyz_table_cm: Sequence[float], R_table: np.ndarray) -> np.ndarray:
        P = np.eye(4)
        P[:3, 3] = self.to_base_m(xyz_table_cm)
        P[:3, :3] = self.T[:3, :3].T @ np.asarray(R_table, dtype=np.float64)
        return P

    def hand(self, arm: str | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        """(xyz table cm, R table, opening cm) from proprioception."""
        p = self.adapter.get_proprio(self.arm(arm))
        T4 = np.asarray(p.tcp_4x4_m, dtype=np.float64)
        return self.to_table_cm(T4[:3, 3]), self.T[:3, :3] @ T4[:3, :3], float(p.gripper_width_mm) / 10.0

    @staticmethod
    def rpy(R: np.ndarray) -> tuple[float, float, float]:
        return rpy_from_rot(R)

    def hand_lines(self, first_arm: str | None = None) -> list[str]:
        arms = list(self.profile.arms)
        a0 = self.arm(first_arm)
        if a0 in arms:
            arms.remove(a0)
            arms.insert(0, a0)
        out = []
        for a in arms:
            xyz, R, w = self.hand(a)
            label = a if self.profile.is_bimanual else ""
            out.append(hand_line(label, [round(v, 1) for v in xyz], [round(v) for v in self.rpy(R)], w,
                                 self.profile.opening_tag, self.held_rec.get(a, "none")))
        return out

    def _empty_cm(self) -> float:
        return float(self.profile.empty_grasp_width_mm) / 10.0

    def _after_motion_held(self, arm: str, res: MotionResult | None) -> bool:
        """Clear the held record when the opening fell to empty; True when that happened while holding."""
        a = self.arm(arm)
        if self.held_rec.get(a, "none") == "none":
            return False
        _, _, w = self.hand(a)
        if w < self._empty_cm():
            self.held_rec[a] = "none"
            return True
        return False

    # ------------------------------------------------------------------------------------------- reach facts
    def reach_ok(self, xyz_cm: Sequence[float], R: np.ndarray, arm: str) -> bool:
        return bool(self.adapter.reach_check(self.base_pose(xyz_cm, R), arm=arm)["ok"])

    def reach_facts(self, xyz_cm: Sequence[float], R: np.ndarray, arm: str) -> str:
        """IK_FAIL facts: the pitch range that reaches the point (same roll and yaw) and the nearest reachable point
        with the requested orientation (bisection toward the hand now, toward the shoulder, up and down)."""
        r, p, y = self.rpy(R)
        scan = list(self.profile.pitch_scan_deg)
        step = min((b - a for a, b in zip(scan, scan[1:])), default=15.0)
        okp = [pp for pp in scan if self.reach_ok(xyz_cm, rot_from_rpy_deg(r, pp, y), arm)]
        if okp:
            pitch_txt = f"the point is reachable with pitch {ranges_text(okp, step)} (roll {fmt_num(r, 0)}, yaw {fmt_num(y, 0)})"
        else:
            pitch_txt = (f"the point is not reachable with any pitch from {fmt_num(scan[0], 0)} to {fmt_num(scan[-1], 0)} "
                         f"(roll {fmt_num(r, 0)}, yaw {fmt_num(y, 0)})")
        tgt = np.asarray(xyz_cm, dtype=np.float64)
        hand_now, _, _ = self.hand(arm)
        shoulder = self.to_table_cm(self.adapter._sim.shoulder()) if getattr(self.adapter, "_sim", None) is not None else hand_now
        dirs = []
        for goal in (hand_now, shoulder):
            d = goal - tgt
            if np.linalg.norm(d) > 1.0:
                dirs.append((d / np.linalg.norm(d), float(min(np.linalg.norm(d), 80.0))))
        dirs += [(np.array([0.0, 0.0, 1.0]), 40.0), (np.array([0.0, 0.0, -1.0]), 20.0)]
        best: np.ndarray | None = None
        for u, L in dirs:
            if not self.reach_ok(tgt + u * L, R, arm):
                continue
            lo, hi = 0.0, L  # lo unreachable, hi reachable
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                if self.reach_ok(tgt + u * mid, R, arm):
                    hi = mid
                else:
                    lo = mid
            q = tgt + u * hi
            if best is None or np.linalg.norm(q - tgt) < np.linalg.norm(best - tgt):
                best = q
        if best is not None:
            near_txt = (f"nearest reachable point with rpy {fmt_xyz((r, p, y), 0)}: {fmt_xyz(best)} "
                        f"({np.linalg.norm(best - tgt):.1f} cm away)")
        else:
            near_txt = f"no reachable point with rpy {fmt_xyz((r, p, y), 0)} found within 40 cm"
        return f"{pitch_txt}; {near_txt}"

    # ------------------------------------------------------------------------------------------- reasons
    def _moved_text(self, res: MotionResult, start: np.ndarray, R0: np.ndarray, goal: np.ndarray,
                    R1: np.ndarray, arm: str) -> tuple[str, str]:
        """(code, reason) from an executed motion."""
        end, Re, w = self.hand(arm)
        total = float(np.linalg.norm(goal - start))
        done = float(np.linalg.norm(end - start))
        turn_total = rot_angle_deg(R0, R1)
        turn_done = rot_angle_deg(R0, Re)
        if total >= NEAR_CM:
            how = f"moved {done:.1f} of {total:.1f} cm"
            if turn_total >= 1.0:
                how += f" and turned {turn_done:.0f} of {turn_total:.0f} deg"
        elif turn_total >= 1.0:
            how = f"turned {turn_done:.0f} of {turn_total:.0f} deg"
        else:
            how = "the hand did not need to move"
        code = {"OK": "DONE"}.get(res.code, res.code)
        at = fmt_xyz(end)
        if code == "DONE":
            return code, how
        if code == "STEP_BUDGET":
            return code, f"{how}; the step budget ran out at {at}"
        if code == "SLIPPED":
            return code, f"{how}; the finger opening fell to {w:.1f} cm at {at}"
        if code == "BLOCKED":
            why = {"contact": "the hand met resistance", "lag": "the hand lagged behind the command (resistance)",
                   "strain": "a motor reached its torque limit (resistance)",
                   "stall_lag": "no progress while lagging behind the command (resistance)"}.get(res.stop, "resistance")
            return code, f"{how}; stopped at {at}: {why}"
        if code == "STOPPED":
            why = {"stretch": "the elbow reached its stretch limit", "stall": "no progress without resistance"}.get(
                res.stop, res.reason)
            return code, f"{how}; stopped at {at}: {why}"
        return code, f"{how}; {res.reason}"

    # ------------------------------------------------------------------------------------------- tools
    @staticmethod
    def _rate_capped(speed: float, move_cm: float, turn_deg: float) -> float:
        """hand_path speed giving `speed` m/s along the line and at most ROT_DPS deg/s of turning."""
        move, ang = move_cm / 100.0, math.radians(turn_deg)
        length = max(move, ang * ARM_SPEED_REF / ARM_TURN_REF)
        t = max(move / speed, ang / math.radians(ROT_DPS))
        return float(min(speed, length / t)) if t > 1e-9 else float(speed)

    def _guard_params(self, start: np.ndarray, goal: np.ndarray, arm: str, turn_deg: float = 0.0) -> dict[str, Any]:
        d = goal - start
        horiz = float(np.hypot(d[0], d[1]))
        down = d[2] < -2.0 and -d[2] > horiz
        _, _, w = self.hand(arm)
        closed_empty = w < self._empty_cm() + 0.35 and self.held_rec.get(arm, "none") == "none"
        holding = self.held_rec.get(arm, "none") != "none"
        lin = DOWN_MPS if down else (PUSH_MPS if closed_empty else FREE_MPS)
        kw: dict[str, Any] = {"speed": self._rate_capped(lin, float(np.linalg.norm(d)), turn_deg),
                              "guard": not closed_empty, "contact_lag_m": LAG_DOWN_M if down else LAG_SIDE_M,
                              "settle_tol_m": 0.005, "settle_steps": 5}
        if down:
            kw["slow_len_m"] = SLOW_LEN_M
            kw["slow_speed"] = float(self.profile.guard_speed_mps)
        if holding:
            kw["slip_below_mm"] = float(self.profile.empty_grasp_width_mm)
        return kw

    def _run_pose(self, tool: str, goal: np.ndarray, R1: np.ndarray, arm: str, *, straight_only: bool) -> MoveOut:
        start, R0, _ = self.hand(arm)
        pose_b = self.base_pose(goal, R1)
        chk = self.adapter.path_check(pose_b, arm=arm, line_chain=not straight_only)
        info: dict[str, Any] = {"goal_xyz_cm": [round(float(v), 2) for v in goal],
                                "goal_rpy_deg": [round(v, 1) for v in self.rpy(R1)], "path_check": {
                                    k: v for k, v in chk.items() if k != "joints"}}
        r, p, y = self.rpy(R1)
        if not chk["ok"]:
            if chk["end_ok"] and not straight_only and chk.get("joints") is not None:
                # joint-space path, guarded as the line: contact stop, slip, BLOCKED / STOPPED from the same follower;
                # speed: the line's speed for this move (rate cap included) as a share of the follower's hand speed
                kw = self._guard_params(start, goal, arm, rot_angle_deg(R0, R1))
                share = float(min(0.6, kw["speed"] / JOINT_PATH_REF_MPS))
                res = self.adapter.move_joints_guarded(chk["joints"], tuple(float(v) for v in pose_b[:3, 3] * 100.0),
                                                       arm=arm, speed_share=share, guard=kw["guard"],
                                                       contact_lag_m=kw["contact_lag_m"],
                                                       slip_below_mm=kw.get("slip_below_mm"))
                info["path"] = "joint"
                info["joint_speed_share"] = round(share, 3)
                out = self._finish(tool, res, start, R0, goal, R1, arm, info, suffix=" along a curved path")
                out.chosen = [f"path=joint ({chk['why']})"] + list(out.chosen)
                return out
            if chk["end_ok"]:
                why = (f"the straight line to {fmt_xyz(goal)} rpy {fmt_xyz((r, p, y), 0)} passes out of reach "
                       f"({chk['why']}); the end pose alone is reachable; the hand did not move")
            else:
                why = (f"{fmt_xyz(goal)} rpy {fmt_xyz((r, p, y), 0)} is out of reach: "
                       f"{self.reach_facts(goal, R1, arm)}; the hand did not move")
            info["path"] = "none"
            return MoveOut("IK_FAIL", why, info=info)
        kw = self._guard_params(start, goal, arm, rot_angle_deg(R0, R1))
        info["path"] = "line"
        info["guard"] = {k: v for k, v in kw.items()}
        res = self.adapter.move_ee_guarded(pose_b, arm=arm, **kw)
        return self._finish(tool, res, start, R0, goal, R1, arm, info, suffix=" in a straight line" if tool == "move_to" else "")

    def _finish(self, tool: str, res: MotionResult, start: np.ndarray, R0: np.ndarray, goal: np.ndarray,
                R1: np.ndarray, arm: str, info: dict[str, Any], suffix: str = "") -> MoveOut:
        if res.code == "IK_FAIL":  # the follower refused (e.g. the elbow over-extended now)
            return MoveOut("IK_FAIL", f"{res.reason}; the hand did not move", res=res, info=info)
        code, reason = self._moved_text(res, start, R0, goal, R1, arm)
        if code == "DONE" and suffix:
            reason += suffix
        slipped = self._after_motion_held(arm, res)
        if slipped and code not in ("STEP_BUDGET",):
            code = "SLIPPED"
            if "finger opening fell" not in reason:
                end, _, w = self.hand(arm)
                reason += f"; the finger opening fell to {w:.1f} cm by {fmt_xyz(end)}"
        info.update(stop=res.stop, adapter_code=res.code, steps=res.steps_used)
        return MoveOut(code, reason, res=res, info=info)

    def move_to(self, xyz_cm: Sequence[float], rpy_deg: Sequence[float] | None = None, arm: str | None = None) -> MoveOut:
        a = self.arm(arm)
        _, R0, _ = self.hand(a)
        R1 = R0 if rpy_deg is None else rot_from_rpy_deg(*[float(v) for v in rpy_deg])
        return self._run_pose("move_to", np.asarray(xyz_cm, dtype=np.float64), R1, a, straight_only=False)

    def move_by(self, delta_xyz_cm: Sequence[float] | None = None, delta_rpy_deg: Sequence[float] | None = None,
                frame: str = "table", arm: str | None = None) -> MoveOut:
        a = self.arm(arm)
        p0, R0, _ = self.hand(a)
        d = np.asarray(delta_xyz_cm if delta_xyz_cm is not None else (0, 0, 0), dtype=np.float64)
        r = np.asarray(delta_rpy_deg if delta_rpy_deg is not None else (0, 0, 0), dtype=np.float64)
        if (frame or "table") == "hand":
            goal = p0 + R0 @ d
            R1 = R0 @ rot_vec(r)
        else:
            goal = p0 + d
            R1 = rot_vec(r) @ R0
        out = self._run_pose("move_by", goal, R1, a, straight_only=True)
        out.info["frame"] = frame or "table"
        return out

    def gripper(self, action: str, arm: str | None = None) -> MoveOut:
        a = self.arm(arm)
        _, _, w0 = self.hand(a)
        res = self.adapter.set_gripper(1.0 if action == "open" else 0.0, arm=a)
        _, _, w1 = self.hand(a)
        info = {"from_cm": round(w0, 2), "to_cm": round(w1, 2), "steps": res.steps_used}
        if action == "open":
            self.held_rec[a] = "none"
            reason = f"opened from {w0:.1f} to {w1:.1f} cm"
        else:
            reason = f"closed from {w0:.1f} to {w1:.1f} cm"
            if w1 >= self._empty_cm():
                reason += "; the fingers stopped before closing fully"
                if self.held_rec.get(a, "none") == "none":
                    self.held_rec[a] = "something"
            else:
                reason += "; the fingers closed fully"
                self.held_rec[a] = "none"
        if res.code == "STEP_BUDGET":
            return MoveOut("STEP_BUDGET", reason + "; the step budget ran out", res=res, info=info)
        return MoveOut("DONE", reason, res=res, info=info)

    def home(self, arm: str | None = None) -> MoveOut:
        a = self.arm(arm)
        start, R0, _ = self.hand(a)
        res = self.adapter.home(a)
        end, Re, _ = self.hand(a)
        code = {"OK": "DONE"}.get(res.code, res.code)
        info = {"stop": res.stop, "adapter_code": res.code, "steps": res.steps_used}
        moved = float(np.linalg.norm(end - start))
        if code == "DONE":
            reason = f"moved {moved:.1f} cm back to the start pose" if moved >= NEAR_CM else "already at the start pose; the hand did not move"
        else:
            goal = self.to_table_cm(np.asarray(res.target_xyz_cm, dtype=np.float64) / 100.0)
            code, reason = self._moved_text(res, start, R0, goal, R0, a)
            reason += " (on the way to the start pose)"
        if self._after_motion_held(a, res) and code != "STEP_BUDGET":
            code = "SLIPPED"
            reason += f"; the finger opening fell to empty by {fmt_xyz(end)}"
        return MoveOut(code, reason, res=res, info=info)

    def wait(self, seconds: float, arm: str | None = None) -> MoveOut:
        a = self.arm(arm)
        start, _, _ = self.hand(a)
        res = self.adapter.hold_still(float(seconds), arm=a)
        end, _, _ = self.hand(a)
        drift = float(np.linalg.norm(end - start))
        reason = f"waited {res.steps_used * float(self.profile.step_s):.1f} s"
        reason += f"; the hand drifted {drift:.1f} cm" if drift >= NEAR_CM else "; the hand did not move"
        code = "DONE" if res.code == "OK" else res.code
        if self._after_motion_held(a, res) and code != "STEP_BUDGET":
            code = "SLIPPED"
            reason += "; the finger opening fell to empty"
        return MoveOut(code, reason, res=res, info={"steps": res.steps_used, "drift_cm": round(drift, 2)})


def fmt_cm(v: float) -> str:
    return fmt_num(v, 1)
