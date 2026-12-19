"""Grasp and place: exactly the internal steps of the contract's tool descriptions.

grasp: move near, measure the target again from close up (wrist camera), move in until contact, close the fingers,
lift, check the grip from the finger opening and new frames.
place: carry the held object near the target, measure the target again from close up, move in until the object
touches or the target point is reached, open, back away, measure the object in new frames.

No retries, no target substitution, no extra motion.  IK is dry-run for the whole plan before the first motion
(IK_FAIL / INFEASIBLE then mean the hand did not move).  Defaults (grasp point, pitch, yaw, insertion depth,
backing-away distance) are functions of measured geometry (geom/measure_api.MeasureAPI, fresh frames) and the
profile only, never of labels or the instruction, and each is printed in `chosen`.  The close-up re-measure that does
not see the target is a stated fallback ('close-up measurement of #7: unobserved (why)'), never a silent one.

Grasp geometry (all from the measured shape of the target):
  - fits between the fingers from above (narrowest width of the top band <= opening - 2 x margin): from above,
    fingertip line across the long axis, fingertips GRASP_DEPTH_CM below the top (not below 1 cm above the bottom);
  - hollow and open upward but too wide: the rim, at the rim point nearest the robot base, fingertip line radial;
  - fits from the side (narrowest width of the middle slab): from the side, along the line from the base;
  - a handle part: toward the bar against the direction it sticks out, fingertip line across the bar;
  - otherwise INFEASIBLE with the numbers.
The held object's geometry used by place (how far it hangs below the hand, its centre offset, its long axis) is
taken from the fresh measurement just before the grasp plus proprioception at the close.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from simple_rua.envs.base import rot_angle_deg, rot_from_rpy_deg
from simple_rua.harness.types import fmt_num, fmt_xyz
OBSERVED = "observed"  # measure_api.OBSERVED, repeated to keep this module free of a cycle
from simple_rua.harness.geom.motion import MoveOut, Motion, rot_vec

MARGIN_CM = 0.75  # clearance per side between a finger and the object when choosing a grasp from the width
GRASP_DEPTH_CM = 3.0  # how far below the top the fingertips go for a grasp from above
RIM_DEPTH_CM = 2.0  # how far below the rim the fingertips go for a rim grasp
SIDE_HEIGHT_CM = 5.0  # side grasps: fingertips at min(half height, this) above the bottom
RELEASE_GAP_CM = 0.5  # place: the lowest point of the held object this far above the target when no contact comes first


@dataclass
class HeldGeo:
    """What place needs to know about the held object (measured just before the grasp + proprioception)."""

    rec: str  # "#7", "#7.h1", "something"
    obj_id: int | None
    hang_cm: float | None  # hand z minus the object's lowest point, at the close
    offset_tool: np.ndarray | None  # object centre minus hand point, in the hand frame (rotates with the hand)
    axis_tool: np.ndarray | None  # object's long (or up) axis in the hand frame
    yaw_deg: float | None  # object's long-axis yaw on the table scale at the grasp
    size_cm: tuple[float, float, float] | None = None


@dataclass
class GPOut:
    code: str
    reason: str
    chosen: list[str] = field(default_factory=list)
    measured: list[str] | None = None
    unobserved: list[str] | None = None
    info: dict[str, Any] = field(default_factory=dict)


def _sig(v: Any) -> float | None:
    """Mean of the three one-sigma components of a measured Vec, or None when it has none."""
    sg = getattr(v, "sigma", None)
    if sg is None:
        return None
    a = np.asarray(sg, dtype=np.float64).ravel()
    return float(np.mean(np.abs(a))) if a.size else None


def closeup_shift(cu: Any, prior_sigma_cm: float | None,
                  prior_size_cm: Sequence[float] | None = None) -> tuple[np.ndarray, str]:
    """Whether the close-up re-measure replaces the earlier centre, and the line that says so.

    The close-up is used when (a) it is at least as precise as the measurement it refines, (b) the two agree
    within three sigma, and (c) its centre lies inside the earlier measured box (grown by its own sigma): a
    re-measure that moves the target by more than its own size is measuring something else.  Otherwise the
    earlier centre stands.  Both cases are printed (contract note 11: no silent fallback), and the rule reads
    only the two measurements' own numbers.
    """
    if cu.status != OBSERVED or cu.shift_cm is None:
        return np.zeros(3), ""
    d = np.asarray(cu.shift_cm, dtype=np.float64)
    s_new = _sig(cu.centre)
    if s_new is None or prior_sigma_cm is None:
        return d, ""
    comb = math.sqrt(s_new ** 2 + prior_sigma_cm ** 2)
    if s_new > prior_sigma_cm + 0.2:
        return np.zeros(3), (f"kept the earlier centre: the close-up is ±{fmt_num(s_new)} cm against "
                             f"±{fmt_num(prior_sigma_cm)} cm")
    if float(np.linalg.norm(d)) > 3.0 * comb:
        return np.zeros(3), (f"kept the earlier centre: the two differ by {fmt_num(float(np.linalg.norm(d)))} cm, "
                             f"more than 3 sigma ({fmt_num(3.0 * comb)} cm)")
    if prior_size_cm is not None:
        tol = 0.5 * np.asarray(prior_size_cm, dtype=np.float64) + s_new
        over = np.abs(d) > tol
        if over.any():
            k = int(np.argmax(np.abs(d) - tol))
            return np.zeros(3), (f"kept the earlier centre: the close-up moves it {fmt_num(float(abs(d[k])))} cm "
                                 f"along {'xyz'[k]}, past the measured size ({fmt_num(float(tol[k]))} cm)")
    return d, ""


def held_half_z_cm(geo: Any, R_hand: np.ndarray) -> float | None:
    """Half the held object's extent along world z, for the hand orientation `R_hand`.

    The object is taken as a cylinder of length L (its longest measured side) and diameter D (the mean of the
    other two) about the long axis measured at the grasp; its extent along z follows from the axis direction.
    With the orientation it had at the grasp this reproduces the measured box half-height, so `place` can turn
    the object and still put its lowest point on the target.  None when the size or the axis was not measured.
    """
    if getattr(geo, "size_cm", None) is None or getattr(geo, "axis_tool", None) is None:
        return None
    sides = sorted(float(v) for v in geo.size_cm)
    dia, length = 0.5 * (sides[0] + sides[1]), sides[2]
    az = abs(float((R_hand @ np.asarray(geo.axis_tool, dtype=np.float64))[2]))
    az = min(1.0, max(0.0, az))
    return 0.5 * (length * az + dia * math.sqrt(max(0.0, 1.0 - az * az)))


def _unit(v: Sequence[float]) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _heading(v: Sequence[float]) -> float:
    return math.degrees(math.atan2(float(v[1]), float(v[0])))


def _R_from_approach(approach: np.ndarray, tipline_hint: np.ndarray) -> np.ndarray:
    """Hand rotation with tool x = approach and tool y as close as possible to `tipline_hint` (orthogonalised)."""
    x = _unit(approach)
    y = np.asarray(tipline_hint, dtype=np.float64) - x * float(np.dot(tipline_hint, x))
    if np.linalg.norm(y) < 1e-6:
        y = np.cross([0.0, 0.0, 1.0], x)
        if np.linalg.norm(y) < 1e-6:
            y = np.array([0.0, 1.0, 0.0])
    y = _unit(y)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def _closest_R(R: np.ndarray, Rcur: np.ndarray) -> np.ndarray:
    """R or R turned 180 deg about its finger axis (the parallel gripper is symmetric), whichever is nearer Rcur."""
    R2 = R @ np.diag([1.0, -1.0, -1.0])
    return R if rot_angle_deg(R, Rcur) <= rot_angle_deg(R2, Rcur) else R2


class GraspPlace:
    def __init__(self, motion: Motion, mapi: Any, profile: Any) -> None:
        self.m = motion
        self.mapi = mapi
        self.profile = profile
        self.held: dict[str, HeldGeo] = {}

    def reset(self) -> None:
        self.held = {}

    # ------------------------------------------------------------------------------------------- helpers
    @property
    def opening_cm(self) -> float:
        return float(self.profile.gripper_aperture_cm)

    def _fits(self, w: float | None) -> bool:
        return w is not None and w <= self.opening_cm - 2 * MARGIN_CM

    def _wrist(self, arm: str) -> str | None:
        return self.profile.wrist_cam_for(arm)

    def _ik_plan(self, poses: list[tuple[str, np.ndarray, np.ndarray]], arm: str) -> str | None:
        """None when every pose of the plan is reachable from the joints now, else the IK_FAIL reason."""
        for name, p, R in poses:
            if not self.m.reach_ok(p, R, arm):
                r, pi, y = self.m.rpy(R)
                return (f"the {name} pose {fmt_xyz(p)} rpy {fmt_xyz((r, pi, y), 0)} is out of reach: "
                        f"{self.m.reach_facts(p, R, arm)}; the hand did not move")
        return None

    def _approach_move(self, goal: np.ndarray, R: np.ndarray, arm: str, *, slip: bool) -> Any:
        """Guarded move at the profile's guard speed, stopping on contact (the expected end of a move-in)."""
        start, _, _ = self.m.hand(arm)
        pose_b = self.m.base_pose(goal, R)
        kw: dict[str, Any] = {"speed": float(self.profile.guard_speed_mps), "guard": True,
                              "contact_lag_m": 0.010, "settle_tol_m": 0.004, "settle_steps": 4}
        if slip:
            kw["slip_below_mm"] = float(self.profile.empty_grasp_width_mm)
        res = self.m.adapter.move_ee_guarded(pose_b, arm=arm, **kw)
        end, _, _ = self.m.hand(arm)
        return res, float(np.linalg.norm(end - start)), float(np.linalg.norm(goal - start)), end

    def _moveout_reason(self, phase: str, mo: MoveOut) -> str:
        return f"{phase}: {mo.reason}"

    # ------------------------------------------------------------------------------------------- grasp
    def grasp(self, *, id: int | None = None, part: str | None = None, xyz_cm: Sequence[float] | None = None,
              pitch_deg: float | None = None, yaw_deg: float | None = None, lift_cm: float | None = None,
              arm: str | None = None) -> GPOut:
        from simple_rua.harness.geom.measure_api import Unobserved, format_closeup_chosen, format_measured_entry, format_unobserved

        a = self.m.arm(arm)
        chosen: list[str] = []
        info: dict[str, Any] = {}
        if self.m.held_rec.get(a, "none") != "none":
            return GPOut("INFEASIBLE", f"this hand already holds {self.m.held_rec[a]}; the hand did not move")
        lift = float(self.profile.lift_default_cm if lift_cm is None else lift_cm)
        if lift_cm is None:
            chosen.append(f"lift_cm={fmt_num(lift, 0)}")
        hand0, Rcur, w0 = self.m.hand(a)

        # ---- target in fresh frames
        state = None
        target = f"#{id}" + (f".{part}" if part else "") if id is not None else f"point {fmt_xyz(xyz_cm)}"
        bottom = top = None
        centre = None
        if id is not None:
            state = self.mapi.object_state(int(id))
            if state.status != "observed" or not state.centre.known:
                return GPOut("NOT_FOUND", f"#{id} is not seen in fresh frames ({state.reason or 'no valid depth'}); "
                             f"the hand did not move")
            centre = np.asarray(state.centre.value, dtype=np.float64)
            ref_c = centre.copy()
            sz = np.asarray(state.size.value, dtype=np.float64) if state.size.known else np.array([5.0, 5.0, 5.0])
            ref_sig, ref_size = _sig(state.centre), (sz if state.size.known else None)
            bottom, top = centre[2] - sz[2] / 2.0, centre[2] + sz[2] / 2.0
        approach: np.ndarray
        tipline: np.ndarray
        how = ""
        if id is not None and part:
            pf = self.mapi.find_part(int(id), part)
            if pf.status != "found":
                return GPOut("NOT_FOUND", f"{target}: {pf.reason}; the hand did not move")
            g = np.asarray(pf.centre.value, dtype=np.float64)
            ref_c = g.copy()
            ref_sig, ref_size = _sig(pf.centre), None
            d = pf.detail
            if pf.kind == "handle" and getattr(d, "sticks_out", None) is not None:
                so = _unit(d.sticks_out)
                approach = -so
                if d.bar == "level" and d.heading_deg.known:
                    bar = np.array([math.cos(math.radians(d.heading_deg.value)), math.sin(math.radians(d.heading_deg.value)), 0.0])
                else:
                    bar = np.array([0.0, 0.0, 1.0])
                tipline = np.cross(approach, bar)  # across the bar
                how = f"toward handle {part} against the direction it sticks out, fingertip line across the bar"
            else:
                approach = np.array([0.0, 0.0, -1.0])
                tipline = np.array([0.0, 1.0, 0.0])
                how = f"from above onto {part}"
        elif id is not None:
            meas = self.mapi.measure(int(id), "shape")
            sh = meas.shape if meas.code == "DONE" else None
            w_above = sh.narrowest_above_cm.value if sh is not None and sh.narrowest_above_cm.known else None
            w_side = sh.narrowest_side_cm.value if sh is not None and sh.narrowest_side_cm.known else None
            head = sh.heading_deg.value if sh is not None and sh.heading_deg.known else (
                state.yaw_deg.value if state.yaw_deg.known else 0.0)
            info["shape"] = {"w_above": w_above, "w_side": w_side, "hollow": getattr(sh, "hollow", None),
                             "open_toward": getattr(sh, "open_toward", None), "heading": head}
            base_dir = _unit(np.array([centre[0], centre[1], 0.0]))  # from the robot base toward the object
            if pitch_deg is None and self._fits(w_above):
                approach = np.array([0.0, 0.0, -1.0])
                tipline = np.array([math.cos(math.radians(head + 90.0)), math.sin(math.radians(head + 90.0)), 0.0])
                g = np.array([centre[0], centre[1], max(bottom + 1.0, top - GRASP_DEPTH_CM)])
                how = f"from above, across the long axis (narrowest width from above {fmt_num(w_above)} cm)"
            elif pitch_deg is None and sh is not None and sh.hollow and (sh.open_toward or "") == "up":
                rim = sh.rim_cm.value if sh.rim_cm.known else 1.0
                r_out = 0.5 * float(min(sz[0], sz[1]))
                p_rim = centre[:2] - base_dir[:2] * (r_out - 0.5 * rim)
                g = np.array([p_rim[0], p_rim[1], top - RIM_DEPTH_CM])
                approach = np.array([0.0, 0.0, -1.0])
                tipline = np.array([base_dir[0], base_dir[1], 0.0])  # radial
                how = (f"the rim nearest the robot base, fingertip line radial (open upward, too wide from above: "
                       f"{fmt_num(w_above) if w_above is not None else 'unobserved'} cm)")
            elif pitch_deg is None and self._fits(w_side):
                approach = np.array([base_dir[0], base_dir[1], 0.0])
                tipline = np.array([-base_dir[1], base_dir[0], 0.0])
                g = np.array([centre[0], centre[1], bottom + min(0.5 * (top - bottom), SIDE_HEIGHT_CM)])
                how = f"from the side along the line from the robot base (narrowest width from the side {fmt_num(w_side)} cm)"
            elif pitch_deg is None:
                hol = "" if (sh is not None and sh.hollow is not None) else "; whether it is hollow is unobserved"
                return GPOut("INFEASIBLE",
                             f"#{id} is wider than the finger opening allows from above "
                             f"({fmt_num(w_above) if w_above is not None else 'unobserved'} cm) and from the side "
                             f"({fmt_num(w_side) if w_side is not None else 'unobserved'} cm); the fingers open to "
                             f"{fmt_num(self.opening_cm)} cm{hol}; the hand did not move", info=info)
            else:  # the model gave a pitch: approach in the vertical plane through the base direction
                p = math.radians(float(pitch_deg))
                hd = math.radians(float(yaw_deg)) if yaw_deg is not None else math.atan2(base_dir[1], base_dir[0])
                approach = np.array([math.cos(p) * math.cos(hd), math.cos(p) * math.sin(hd), -math.sin(p)])
                tipline = np.array([-math.sin(hd), math.cos(hd), 0.0])
                g = np.array([centre[0], centre[1], max(bottom + 1.0, min(centre[2], top - GRASP_DEPTH_CM))])
                how = "at the measured centre with the given pitch"
        else:
            g = np.asarray(xyz_cm, dtype=np.float64)
            ref_c, ref_sig, ref_size = g.copy(), None, None
            approach = np.array([0.0, 0.0, -1.0])
            tipline = Rcur[:, 1].copy()
            tipline[2] = 0.0
            how = "from above at the point, fingertip line as the hand holds it now"

        R = _closest_R(_R_from_approach(approach, tipline), Rcur)
        # explicit pitch / yaw from the model override the chosen orientation (same tool conventions as move_to)
        r_, p_, y_ = self.m.rpy(R)
        if pitch_deg is not None or yaw_deg is not None:
            R = rot_from_rpy_deg(0.0, float(pitch_deg if pitch_deg is not None else p_),
                                 float(yaw_deg if yaw_deg is not None else y_))
        r_, p_, y_ = self.m.rpy(R)
        if pitch_deg is None:
            chosen.append(f"pitch_deg={fmt_num(p_, 0)}")
        if yaw_deg is None:
            chosen.append(f"yaw_deg={fmt_num(y_, 0)}")
        chosen.append(f"grasp point {fmt_xyz(g)} ({how})")
        clearance = float(self.profile.approach_clearance_cm)
        pre = g - R[:, 0] * clearance
        lifted = g + np.array([0.0, 0.0, lift])
        bad = self._ik_plan([("approach", pre, R), ("grasp", g, R)] + ([("lift", lifted, R)] if lift > 0 else []), a)
        if bad:
            return GPOut("IK_FAIL", bad, chosen=chosen, info=info)

        # ---- 1. move near
        if w0 < self.opening_cm - 0.5:
            self.m.adapter.set_gripper(1.0, arm=a)
        mo = self.m._run_pose("grasp", pre, R, a, straight_only=False)
        chosen.extend(mo.chosen)
        if mo.code != "DONE":
            return GPOut(mo.code, self._moveout_reason(f"moving near ({fmt_num(clearance)} cm before the grasp point)", mo),
                         chosen=chosen, info={**info, **mo.info})
        # ---- 2. close-up re-measure (a stated fallback to the latest fresh measurement that saw the target)
        wc = self._wrist(a)
        shift = np.zeros(3)
        if wc is not None:
            prior = state.centre if (state is not None and not part) else None
            cu = self.mapi.closeup(id=int(id) if id is not None else None, part=part,
                                   xyz_cm=list(map(float, g)) if id is None else None, wrist_cam=wc, prior=prior)
            chosen.append(format_closeup_chosen(cu))
            info["closeup"] = {"status": cu.status, "shift_cm": cu.shift_cm, "method": cu.method, "reason": cu.reason}
            if cu.status == "observed":
                shift, why = closeup_shift(cu, ref_sig, ref_size)
                info["closeup"]["kept_earlier"] = why or None
                if why:
                    chosen[-1] += "; " + why
            elif id is not None:
                c2 = self._fresh_centre(int(id), part)
                if c2 is None:
                    return GPOut("NOT_FOUND", f"{target} is not seen in fresh frames of any camera at this pose "
                                 f"(close-up: {cu.reason or 'not seen'}); the hand stopped {fmt_num(clearance)} cm "
                                 f"before the grasp point", chosen, info=info)
                shift = c2 - ref_c
                chosen[-1] += "; went on with the fixed-camera measurement at this pose"
        g = g + shift
        if centre is not None:
            centre = centre + shift
            bottom, top = bottom + shift[2], top + shift[2]
        # ---- 3. move in until contact
        res, done_cm, want_cm, at = self._approach_move(g, R, a, slip=False)
        info["move_in"] = {"code": res.code, "stop": res.stop, "done_cm": round(done_cm, 2), "want_cm": round(want_cm, 2)}
        if res.code == "STEP_BUDGET":
            return GPOut("STEP_BUDGET", f"moved in {done_cm:.1f} of {want_cm:.1f} cm; the step budget ran out", chosen, info=info)
        if res.code == "STOPPED":
            return GPOut("STOPPED", f"moved in {done_cm:.1f} of {want_cm:.1f} cm; the arm stopped at {fmt_xyz(at)} "
                         f"({res.reason})", chosen, info=info)
        contact = res.code == "BLOCKED"
        movein = f"moved in {done_cm:.1f} of {want_cm:.1f} cm" + (f" until contact at {fmt_xyz(at)}" if contact else "")
        # ---- 4. close
        close_step = self.m.adapter.steps_used
        self.m.adapter.set_gripper(0.0, arm=a)
        hand_c, R_c, w_c = self.m.hand(a)
        if id is not None and state is not None:
            bottom_now = bottom
            Rh = R_c
            off = Rh.T @ (centre - hand_c) if centre is not None else None
            ax = None
            if state.tilt_deg.known and state.yaw_deg.known:
                t, yv = math.radians(state.tilt_deg.value), math.radians(state.yaw_deg.value)
                ax = Rh.T @ np.array([math.sin(t) * math.cos(yv), math.sin(t) * math.sin(yv), math.cos(t)])
            geo = HeldGeo(rec=target.replace("point ", "") if id is not None else "something", obj_id=int(id),
                          hang_cm=float(hand_c[2] - bottom_now), offset_tool=off, axis_tool=ax,
                          yaw_deg=state.yaw_deg.value if state.yaw_deg.known else None,
                          size_cm=tuple(float(v) for v in state.size.value) if state.size.known else None)
        else:
            geo = HeldGeo(rec="something", obj_id=None, hang_cm=None, offset_tool=None, axis_tool=None, yaw_deg=None)
        empty_close = w_c < self.m._empty_cm()
        if not empty_close:
            self.m.held_rec[a] = geo.rec
            self.held[a] = geo
        # ---- 5. lift
        lifted_txt = ""
        if lift > 0:
            res_l, dl, wl, at_l = self._lift(a, lift)
            lifted_txt = f", lifted {dl:.1f} of {wl:.1f} cm"
            info["lift"] = {"code": res_l.code, "stop": res_l.stop}
            if res_l.code == "STEP_BUDGET":
                return GPOut("STEP_BUDGET", f"{movein}, closed to {w_c:.1f} cm{lifted_txt}; the step budget ran out",
                             chosen, info=info)
            if res_l.code in ("BLOCKED", "STOPPED"):
                lifted_txt += f" (the lift stopped at {fmt_xyz(at_l)}: {res_l.code.lower()})"
        _, _, w_l = self.m.hand(a)
        # ---- 6. check the grip: finger opening, then new frames
        reason = f"{movein}, closed to {w_c:.1f} cm{lifted_txt}"
        if empty_close:
            self.m.held_rec[a] = "none"
            self.held.pop(a, None)
            code = "EMPTY_GRASP"
            reason += f"; the finger opening is {w_l:.1f} cm (closed fully)"
        elif w_l < self.m._empty_cm():
            self.m.held_rec[a] = "none"
            self.held.pop(a, None)
            code = "SLIPPED"
            reason += f"; the finger opening fell to {w_l:.1f} cm during the lift, by {fmt_xyz(self.m.hand(a)[0])}"
        else:
            code = "DONE"
            reason += f"; the finger opening is {w_l:.1f} cm"
        measured: list[str] = []
        unobs: list[Unobserved] = []
        since = self.m.adapter.steps_used
        self.m.adapter.hold_still(float(self.profile.settle_s), arm=a)
        if id is not None:
            e = self.mapi.measure_after(int(id), since_step=since, before=state)
            hand_n, R_n, _ = self.m.hand(a)
            hc = self.mapi.held_check(int(id), arm=a, fingertip_xyz_cm=list(hand_n), finger_dir=list(R_n[:, 0]),
                                      closing_dir=list(R_n[:, 1]), wrist_cam=wc)
            if hc.extends.known:
                e.extends = hc.extends
                e.extra_views["extends"] = hc.extends_views
            if hc.between_fingers is not None:
                e.between_fingers = hc.between_fingers
                e.extra_views["between_fingers"] = hc.fingers_views
            txt = format_measured_entry(e)
            if txt:
                measured.append(txt)
            else:
                unobs.append(Unobserved(f"#{id}", e.reason or "not seen in fresh frames"))
            info["measured"] = {"status": e.status, "step": e.step}
        else:
            hand_n, R_n, _ = self.m.hand(a)
            hc = self.mapi.held_check(None, arm=a, fingertip_xyz_cm=list(hand_n), finger_dir=list(R_n[:, 0]),
                                      closing_dir=list(R_n[:, 1]), wrist_cam=wc)
            if hc.between_fingers and hc.between_fingers != "unobserved":
                measured.append(f"between_fingers={hc.between_fingers} {hc.fingers_views.long()}")
            else:
                unobs.append(Unobserved("between the fingers", hc.reason or "not seen"))
        info["close_step"] = close_step
        return GPOut(code, reason, chosen, measured, [] if not unobs else [format_unobserved(unobs)], info)

    def _fresh_centre(self, oid: int, part: str | None) -> np.ndarray | None:
        """Centre of the target in fresh frames of the fixed camera(s) at the current pose, or None."""
        if part:
            pf = self.mapi.find_part(oid, part)
            return np.asarray(pf.centre.value, dtype=np.float64) if pf.status == "found" and pf.centre.known else None
        st = self.mapi.object_state(oid)
        return np.asarray(st.centre.value, dtype=np.float64) if st.status == "observed" and st.centre.known else None

    def _lift(self, a: str, lift: float) -> tuple[Any, float, float, np.ndarray]:
        start, R, _ = self.m.hand(a)
        goal = start + np.array([0.0, 0.0, lift])
        kw = {"speed": 0.12, "guard": False, "settle_tol_m": 0.005, "settle_steps": 4}
        if self.m.held_rec.get(a, "none") != "none":
            kw["slip_below_mm"] = float(self.profile.empty_grasp_width_mm)
        res = self.m.adapter.move_ee_guarded(self.m.base_pose(goal, R), arm=a, **kw)
        end, _, _ = self.m.hand(a)
        return res, float(np.linalg.norm(end - start)), lift, end

    # ------------------------------------------------------------------------------------------- place
    def place(self, *, to_id: int | None = None, to_part: str | None = None, to_xyz_cm: Sequence[float] | None = None,
              orient: str | None = None, yaw_deg: float | None = None, arm: str | None = None) -> GPOut:
        from simple_rua.harness.geom.measure_api import Unobserved, format_closeup_chosen, format_measured_entry, format_unobserved

        a = self.m.arm(arm)
        chosen: list[str] = []
        info: dict[str, Any] = {}
        hand0, Rcur, w0 = self.m.hand(a)
        rec = self.m.held_rec.get(a, "none")
        if rec == "none":
            return GPOut("NOT_HOLDING", f"the hand holds nothing (finger opening {w0:.1f} cm); the hand did not move")
        geo = self.held.get(a) or HeldGeo(rec=rec, obj_id=None, hang_cm=None, offset_tool=None, axis_tool=None,
                                          yaw_deg=None)
        orient = orient or "keep"
        if orient == "keep" and yaw_deg is None:
            chosen.append("orient=keep (as held)")

        # ---- target in fresh frames
        side_normal: np.ndarray | None = None
        insert_cm = 0.0
        tgt_desc = ""
        if to_id is not None and to_part:
            pf = self.mapi.find_part(int(to_id), to_part)
            if pf.status != "found":
                return GPOut("NOT_FOUND", f"#{to_id}.{to_part}: {pf.reason}; the hand did not move")
            c = np.asarray(pf.centre.value, dtype=np.float64)
            ref_sig, ref_size = _sig(pf.centre), None
            d = pf.detail
            if pf.kind == "opening":
                n = _unit(d.normal) if d.normal is not None else np.array([0.0, 0.0, 1.0])
                depth = d.depth.value if d.depth.known else (d.depth_lower_bound.value if d.depth_lower_bound.known else 4.0)
                insert_cm = 0.5 * float(depth)
                chosen.append(f"insertion depth={fmt_num(insert_cm)} cm (half the measured opening depth"
                              f"{'' if d.depth.known else ', lower bound'})")
                if abs(n[2]) < 0.7:  # faces sideways: entered from the side
                    side_normal = _unit(np.array([n[0], n[1], 0.0]))
                    tgt_point = c - side_normal * insert_cm
                    tgt_desc = f"into {to_part} of #{to_id} from the side (faces heading {fmt_num(_heading(side_normal), 0)} deg)"
                else:
                    tgt_point = c - np.array([0.0, 0.0, insert_cm])
                    tgt_desc = f"into {to_part} of #{to_id} from above"
            else:
                tgt_point = c
                tgt_desc = f"onto {to_part} of #{to_id} from above"
        elif to_id is not None:
            st = self.mapi.object_state(int(to_id))
            if st.status != "observed" or not st.centre.known:
                return GPOut("NOT_FOUND", f"#{to_id} is not seen in fresh frames ({st.reason or 'no valid depth'}); "
                             f"the hand did not move")
            c = np.asarray(st.centre.value, dtype=np.float64)
            ref_sig, ref_size = _sig(st.centre), (st.size.value if st.size.known else None)
            hz = float(st.size.value[2]) / 2.0 if st.size.known else 0.0
            tgt_point = np.array([c[0], c[1], c[2] + hz])
            tgt_desc = f"onto #{to_id} from above its centre"
        else:
            tgt_point = np.asarray(to_xyz_cm, dtype=np.float64)
            ref_sig, ref_size = None, None
            tgt_desc = f"to {fmt_xyz(tgt_point)} from above"

        # ---- hand orientation at release (orient / yaw act on the held object's long axis)
        R1 = Rcur.copy()
        if orient in ("upright", "flat") and geo.axis_tool is not None:
            ax = Rcur @ geo.axis_tool
            if orient == "upright":
                up = np.array([0.0, 0.0, 1.0]) if ax[2] >= 0 else np.array([0.0, 0.0, -1.0])
                Q = self._rot_between(ax, up)
            else:
                flat = _unit(np.array([ax[0], ax[1], 0.0])) if np.hypot(ax[0], ax[1]) > 1e-3 else _unit(Rcur[:, 0] * [1, 1, 0])
                Q = self._rot_between(ax, flat)
            R1 = Q @ Rcur
            chosen.append(f"hand turn for orient={orient}: {fmt_num(rot_angle_deg(Rcur, R1), 0)} deg")
        elif orient in ("upright", "flat"):
            return GPOut("INFEASIBLE", f"the long axis of the held object was not measured at the grasp ({geo.rec}); "
                         f"orient={orient} needs it; the hand did not move")
        if yaw_deg is not None:
            if geo.yaw_deg is None:
                return GPOut("INFEASIBLE", f"the yaw of the held object was not measured at the grasp ({geo.rec}); "
                             f"the hand did not move")
            dy = ((float(yaw_deg) - float(geo.yaw_deg) + 90.0) % 180.0) - 90.0  # an axis: the nearer of two turns
            R1 = rot_vec([0.0, 0.0, dy]) @ R1
            chosen.append(f"hand turn about the vertical for yaw_deg={fmt_num(yaw_deg, 0)}: {fmt_num(dy, 0)} deg")

        # ---- where the hand goes: the object's lowest point to the target, its centre over the target point
        off = (R1 @ geo.offset_tool) if geo.offset_tool is not None else np.zeros(3)
        hang = geo.hang_cm if geo.hang_cm is not None else 0.0
        half_z = held_half_z_cm(geo, R1)
        if half_z is not None and geo.offset_tool is not None:
            hang = float(half_z - off[2])  # the turn above moved the object's lowest point with the hand
            info["held_half_z_cm"] = round(half_z, 2)
        if geo.hang_cm is None:
            chosen.append("held object's extent below the hand: unobserved (grasp by point); the hand point goes to the target")
        clearance = float(self.profile.approach_clearance_cm)
        if side_normal is None:
            place_hand = np.array([tgt_point[0] - off[0], tgt_point[1] - off[1], tgt_point[2] + hang + RELEASE_GAP_CM])
            approach_dir = np.array([0.0, 0.0, -1.0])
        else:
            place_hand = tgt_point - off
            approach_dir = -side_normal
        pre = place_hand - approach_dir * clearance
        back = float(self.profile.backaway_cm)
        away = place_hand - approach_dir * back
        chosen.append(f"release pose {fmt_xyz(place_hand)} ({tgt_desc})")
        bad = self._ik_plan([("carry", pre, R1), ("release", place_hand, R1), ("back-away", away, R1)], a)
        if bad:
            return GPOut("IK_FAIL", bad, chosen=chosen, info=info)
        before = self.mapi.object_state(geo.obj_id) if geo.obj_id is not None else None

        # ---- 1. carry near
        mo = self.m._run_pose("place", pre, R1, a, straight_only=False)
        chosen.extend(mo.chosen)
        if mo.code != "DONE":
            return GPOut(mo.code, self._moveout_reason(f"carrying near ({fmt_num(clearance)} cm before the release pose)",
                                                       mo), chosen=chosen, info={**info, **mo.info})
        # ---- 2. close-up re-measure of the target
        wc = self._wrist(a)
        if wc is not None:
            cu = self.mapi.closeup(id=int(to_id) if to_id is not None else None, part=to_part,
                                   xyz_cm=list(map(float, tgt_point)) if to_id is None else None, wrist_cam=wc,
                                   prior=None, held_id=geo.obj_id)
            chosen.append(format_closeup_chosen(cu))
            info["closeup"] = {"status": cu.status, "shift_cm": cu.shift_cm, "method": cu.method, "reason": cu.reason}
            if cu.status == "observed" and to_id is not None:
                shift, why = closeup_shift(cu, ref_sig, ref_size)
                place_hand = place_hand + shift
                info["closeup"]["kept_earlier"] = why or None
                if why:
                    chosen[-1] += "; " + why
            elif cu.status != "observed":
                chosen[-1] += "; went on with the measurement from before the move"
        # ---- 3. move in until the object touches or the release pose is reached
        res, done_cm, want_cm, at = self._approach_move(place_hand, R1, a, slip=True)
        info["move_in"] = {"code": res.code, "stop": res.stop, "done_cm": round(done_cm, 2), "want_cm": round(want_cm, 2)}
        if res.code == "STEP_BUDGET":
            return GPOut("STEP_BUDGET", f"moved in {done_cm:.1f} of {want_cm:.1f} cm; the step budget ran out", chosen, info=info)
        if res.code == "SLIPPED" or self.m._after_motion_held(a, res):
            self.held.pop(a, None)
            _, _, w = self.m.hand(a)
            return GPOut("SLIPPED", f"moved in {done_cm:.1f} of {want_cm:.1f} cm; the finger opening fell to {w:.1f} cm "
                         f"at {fmt_xyz(at)}", chosen, info=info)
        if res.code == "STOPPED":
            return GPOut("STOPPED", f"moved in {done_cm:.1f} of {want_cm:.1f} cm; the arm stopped at {fmt_xyz(at)} "
                         f"({res.reason})", chosen, info=info)
        movein = f"moved in {done_cm:.1f} of {want_cm:.1f} cm" + (
            f" until contact at hand {fmt_xyz(at)}" if res.code == "BLOCKED" else "")
        # ---- 4. open
        _, _, wb = self.m.hand(a)
        self.m.adapter.set_gripper(1.0, arm=a)
        _, _, wo = self.m.hand(a)
        self.m.held_rec[a] = "none"
        self.held.pop(a, None)
        # ---- 5. back away
        start_b, _, _ = self.m.hand(a)
        goal_b = start_b - approach_dir * back
        res_b = self.m.adapter.move_ee_guarded(self.m.base_pose(goal_b, R1), arm=a, speed=0.12, guard=True,
                                               contact_lag_m=0.02, settle_tol_m=0.006, settle_steps=3)
        end_b, _, _ = self.m.hand(a)
        db = float(np.linalg.norm(end_b - start_b))
        way = "upward" if side_normal is None else f"along heading {fmt_num(_heading(side_normal), 0)} deg"
        reason = f"{movein}, opened from {wb:.1f} to {wo:.1f} cm, backed away {db:.1f} of {back:.1f} cm {way}"
        code = "DONE"
        if res_b.code == "STEP_BUDGET":
            return GPOut("STEP_BUDGET", reason + "; the step budget ran out", chosen, info=info)
        if res_b.code not in ("OK",):
            code = {"BLOCKED": "BLOCKED", "STOPPED": "STOPPED"}.get(res_b.code, "BLOCKED")
            reason += f"; the back-away stopped at {fmt_xyz(end_b)}"
        # ---- 6. measure the object in new frames (after the scene settled)
        measured: list[str] = []
        unobs: list[Unobserved] = []
        if geo.obj_id is not None:
            self.m.adapter.hold_still(float(self.profile.settle_s), arm=a)
            since = self.m.adapter.steps_used
            snap_a = self.mapi.snapshot()
            self.m.adapter.hold_still(float(self.profile.settle_s), arm=a)
            snap_b = self.mapi.snapshot()
            e = self.mapi.measure_after(geo.obj_id, since_step=since, before=before if (before and before.status == "observed") else None,
                                        vs_id=int(to_id) if to_id is not None else None, vs_part=to_part,
                                        vs_xyz_cm=list(map(float, tgt_point)) if to_id is None else None,
                                        still_snaps=(snap_a, snap_b), snap=snap_b)
            txt = format_measured_entry(e)
            if txt:
                measured.append(txt)
            else:
                unobs.append(Unobserved(f"#{geo.obj_id}", e.reason or "not seen in fresh frames"))
        else:
            unobs.append(Unobserved("the released thing", "no id (grasped by point)"))
        return GPOut(code, reason, chosen, measured, [] if not unobs else [format_unobserved(unobs)], info)

    @staticmethod
    def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a, b = _unit(a), _unit(b)
        v = np.cross(a, b)
        s, c = float(np.linalg.norm(v)), float(np.dot(a, b))
        if s < 1e-9:
            return np.eye(3) if c > 0 else rot_vec(np.degrees(np.pi) * _unit(np.cross(a, [1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.cross(a, [0.0, 1.0, 0.0])))
        return rot_vec(np.degrees(math.atan2(s, c)) * v / s)
