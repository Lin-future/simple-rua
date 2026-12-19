"""Drag: move the hand together with a part that can only move along its own track.

Contract (tool description + notes_for_implementers 12): arguments as in move_by; the hand starts as given, then
follows the path the part allows, straight or curved, for the same distance or angle; small steps, each re-aimed
along the direction the hand actually travelled (tracking lag projected out: every step starts from the measured
hand pose, not from the previous command); a line or an arc is fitted to the hand path from joint readings (forward
kinematics of measured joints), never from depth.  The part stopping is detected from tracking lag (the adapter has
no force sensing): BLOCKED.  Grip lost (held record set and the finger opening fell to empty): SLIPPED.  The path in
the receipt is proprioception and carries no ±.

Following a curve: once three or more hand positions span a measurable bend, the remaining direction is the tangent
of the fitted arc at the hand, and the hand turns about the arc axis by the angle it sweeps (a hand that grips a
hinged part turns with it).  A dial (rotation only) turns in steps about the commanded axis while the hand's
position follows where the part lets it go.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from simple_rua.envs.base import rot_angle_deg
from simple_rua.harness.types import fmt_num, fmt_xyz
from simple_rua.harness.geom.motion import Motion, rot_vec

STEP_CM = 1.0  # translation per step
STEP_DEG = 4.0  # rotation per step
STEP_MPS = 0.05  # commanded speed of one step
LOW_RATIO = 0.3  # a step that achieved less than this share of its command made no progress
LOW_STEPS = 2  # that many such steps in a row: the part stopped
FIT_LAST = 8  # hand positions used for the line / arc fit
MIN_BEND_CM = 0.25  # sagitta below which the path is a line


@dataclass
class PathFit:
    kind: str  # line | arc
    direction: np.ndarray  # unit tangent at the last point, along the travel
    centre: np.ndarray | None = None
    axis: np.ndarray | None = None  # unit, right-handed with the travel
    radius: float | None = None


@dataclass
class DragOut:
    code: str
    reason: str
    info: dict[str, Any] = field(default_factory=dict)


def fit_path(pts: Sequence[np.ndarray]) -> PathFit | None:
    """Line or arc through hand positions (cm).  None with fewer than 2 distinct points."""
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 2 or np.linalg.norm(P[-1] - P[0]) < 0.2:
        return None
    travel = P[-1] - P[0]
    c0 = P.mean(axis=0)
    _, sv, Vt = np.linalg.svd(P - c0)
    e1 = Vt[0] if np.dot(Vt[0], travel) >= 0 else -Vt[0]
    if len(P) < 3:
        return PathFit("line", e1)
    # sagitta: largest distance of the points from the chord
    chord = travel / max(np.linalg.norm(travel), 1e-9)
    rel = P - P[0]
    off = rel - np.outer(rel @ chord, chord)
    if float(np.max(np.linalg.norm(off, axis=1))) < MIN_BEND_CM:
        return PathFit("line", e1)
    n = Vt[2]
    e2 = np.cross(n, e1)
    xy = np.column_stack([(P - c0) @ e1, (P - c0) @ e2])
    A = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    a_, b_, c_ = sol
    r = math.sqrt(max(c_ + a_ * a_ + b_ * b_, 1e-9))
    if r > 10.0 * float(np.linalg.norm(travel)) + 50.0:
        return PathFit("line", e1)
    centre = c0 + a_ * e1 + b_ * e2
    rad = P[-1] - centre
    axis = np.cross(P[0] - centre, P[-1] - centre)
    if np.linalg.norm(axis) < 1e-9:
        return PathFit("line", e1)
    axis = axis / np.linalg.norm(axis)
    t = np.cross(axis, rad)
    t = t / max(np.linalg.norm(t), 1e-9)
    return PathFit("arc", t, centre=centre, axis=axis, radius=r)


def _sweep_deg(f: PathFit, p0: np.ndarray, p1: np.ndarray) -> float:
    a, b = p0 - f.centre, p1 - f.centre
    a, b = a - f.axis * np.dot(a, f.axis), b - f.axis * np.dot(b, f.axis)
    return math.degrees(math.atan2(float(np.dot(np.cross(a, b), f.axis)), float(np.dot(a, b))))


def _turn_axis(R0: np.ndarray, R1: np.ndarray) -> np.ndarray | None:
    """Unit axis (table frame) of the hand's turn from R0 to R1."""
    M = R1 @ R0.T
    v = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def path_text(pts: Sequence[np.ndarray], R0: np.ndarray, R1: np.ndarray, *, rot_only: bool = False) -> str:
    """'along a straight line toward (ux, uy, uz)' or 'along an arc of radius r cm about the axis (ax, ay, az)
    through (x, y, z), sweeping a deg'; plus the hand's turn.  A turn-only drag (a dial): 'about the axis (..);
    the hand point moved d cm ...'.  Proprioception only."""
    f = fit_path(pts) if len(pts) >= 2 else None
    turn = rot_angle_deg(R0, R1)
    if rot_only:
        ax = _turn_axis(R0, R1)
        head = f"about the axis {fmt_xyz(ax, 2)}" if ax is not None and turn >= 1.0 else "in place"
        P = np.asarray(pts)
        moved = float(np.linalg.norm(P[-1] - P[0])) if len(P) else 0.0
        if moved < 0.3 or f is None:
            return head + "; the hand point stayed within 0.3 cm"
        if f.kind == "arc":
            sweep = _sweep_deg(f, P[0], P[-1])
            return (head + f"; the hand point moved {moved:.1f} cm along an arc of radius {f.radius:.1f} cm through "
                    f"{fmt_xyz(f.centre)}, sweeping {abs(sweep):.0f} deg")
        u = (P[-1] - P[0]) / moved
        return head + f"; the hand point moved {moved:.1f} cm toward {fmt_xyz(u, 2)}"
    turn_txt = f"; the hand turned {turn:.0f} deg" if turn >= 1.0 else ""
    if f is None:
        return "in place" + turn_txt
    if f.kind == "line":
        P = np.asarray(pts)
        u = (P[-1] - P[0]) / max(np.linalg.norm(P[-1] - P[0]), 1e-9)
        return f"along a straight line toward {fmt_xyz(u, 2)}" + turn_txt
    sweep = _sweep_deg(f, np.asarray(pts[0]), np.asarray(pts[-1]))
    ax = f.axis if sweep >= 0 else -f.axis
    return (f"along an arc of radius {f.radius:.1f} cm about the axis {fmt_xyz(ax, 2)} through "
            f"{fmt_xyz(f.centre)}, sweeping {abs(sweep):.0f} deg" + turn_txt)


class Drag:
    def __init__(self, motion: Motion) -> None:
        self.m = motion

    def drag(self, delta_xyz_cm: Sequence[float] | None = None, delta_rpy_deg: Sequence[float] | None = None,
             frame: str | None = None, arm: str | None = None) -> DragOut:
        m = self.m
        a = m.arm(arm)
        p0, R0, w0 = m.hand(a)
        d = np.zeros(3) if delta_xyz_cm is None else np.asarray(delta_xyz_cm, dtype=np.float64)
        rv = np.zeros(3) if delta_rpy_deg is None else np.asarray(delta_rpy_deg, dtype=np.float64)
        if (frame or "table") == "hand":
            d, rv = R0 @ d, R0 @ rv
        L = float(np.linalg.norm(d))
        A = float(np.linalg.norm(rv))
        u = d / L if L > 1e-9 else np.zeros(3)
        w = rv / A if A > 1e-9 else np.zeros(3)
        n_nom = max(L / STEP_CM if L > 0 else 0.0, A / STEP_DEG if A > 0 else 0.0, 1.0)
        ds, dth = L / math.ceil(n_nom), A / math.ceil(n_nom)
        holding = m.held_rec.get(a, "none") != "none"
        info: dict[str, Any] = {"L_cm": round(L, 2), "A_deg": round(A, 2), "step_cm": round(ds, 3),
                                "step_deg": round(dth, 3), "steps": []}

        # the first step must be reachable (later steps are checked as the path unfolds)
        R_first = rot_vec(w * dth) @ R0
        if not m.reach_ok(p0 + u * ds, R_first, a):
            r, pi, y = m.rpy(R_first)
            return DragOut("IK_FAIL", f"the first step to {fmt_xyz(p0 + u * ds)} rpy {fmt_xyz((r, pi, y), 0)} is out "
                                      f"of reach: {m.reach_facts(p0 + u * ds, R_first, a)}; the hand did not move", info)

        pts = [p0.copy()]
        travelled = turned = 0.0
        low = 0
        code, stop_txt = "DONE", ""
        fit: PathFit | None = None
        max_iter = int(3 * math.ceil(n_nom) + 10)
        for _ in range(max_iter):
            if (L <= 0 or travelled >= L - 0.15) and (A <= 0 or turned >= A - 0.5):
                break
            p, R, _ = m.hand(a)
            step_t = u * min(ds, max(L - travelled, 0.0)) if L > 0 else np.zeros(3)
            step_r = w * min(dth, max(A - turned, 0.0)) if A > 0 else np.zeros(3)
            R_follow = np.eye(3)
            if fit is not None and fit.kind == "arc" and np.linalg.norm(step_t) > 0:
                R_follow = rot_vec(np.degrees(np.linalg.norm(step_t) / fit.radius) * fit.axis)
            tgt_p = p + step_t
            tgt_R = rot_vec(step_r) @ R_follow @ R
            if not m.reach_ok(tgt_p, tgt_R, a):
                code, stop_txt = "STOPPED", f"the next step to {fmt_xyz(tgt_p)} is out of reach"
                break
            kw: dict[str, Any] = {"speed": STEP_MPS, "guard": False, "settle_tol_m": 0.002, "settle_steps": 2}
            if holding:
                kw["slip_below_mm"] = float(m.profile.empty_grasp_width_mm)
            res = m.adapter.move_ee_guarded(m.base_pose(tgt_p, tgt_R), arm=a, **kw)
            q, Rq, wq = m.hand(a)
            adv = float(np.linalg.norm(q - p))
            rot_cmd = float(np.linalg.norm(step_r)) + rot_angle_deg(np.eye(3), R_follow)
            rot_act = rot_angle_deg(R, Rq)
            pts.append(q.copy())
            travelled += adv
            turned += rot_act if A > 0 else 0.0
            want_t = float(np.linalg.norm(step_t))
            ratio = max(adv / want_t if want_t > 1e-6 else 0.0, rot_act / rot_cmd if rot_cmd > 1e-6 else 0.0)
            info["steps"].append({"code": res.code, "stop": res.stop, "adv_cm": round(adv, 3),
                                  "rot_deg": round(rot_act, 2), "ratio": round(ratio, 2), "w_cm": round(wq, 2)})
            if res.code == "STEP_BUDGET":
                code, stop_txt = "STEP_BUDGET", "the step budget ran out"
                break
            if res.code == "SLIPPED" or (holding and wq < m._empty_cm()):
                m.held_rec[a] = "none"
                code, stop_txt = "SLIPPED", f"the finger opening fell to {wq:.1f} cm"
                break
            if res.code == "STOPPED" and res.stop in ("stretch", "joint_limit"):
                code, stop_txt = "STOPPED", ("the elbow reached its stretch limit" if res.stop == "stretch"
                                             else "a joint reached its limit")
                break
            low = low + 1 if ratio < LOW_RATIO else 0
            if low >= LOW_STEPS:
                code, stop_txt = "BLOCKED", "the part stopped moving"
                break
            # re-aim along the travelled path (tracking lag projected out)
            if L > 0:
                fit = fit_path(pts[-FIT_LAST:])
                if fit is not None:
                    u = fit.direction
                elif adv > 0.3 * want_t and adv > 1e-6:
                    u = (q - p) / adv
        end, R1, _ = m.hand(a)
        how = []
        if L > 0:
            how.append(f"dragged {travelled:.1f} of {L:.1f} cm")
        if A > 0:
            how.append(f"turned {turned:.0f} of {A:.0f} deg")
        txt = " and ".join(how) + " " + path_text(pts, R0, R1, rot_only=L <= 0)
        info.update(path_cm=[[round(float(v), 2) for v in pt] for pt in pts], travelled_cm=round(travelled, 2),
                    turned_deg=round(turned, 2))
        if code == "DONE":
            return DragOut("DONE", txt, info)
        return DragOut(code, f"{txt}; {stop_txt} at {fmt_xyz(end)}" if code != "STEP_BUDGET"
                       else f"{txt}; the step budget ran out at {fmt_xyz(end)}", info)
