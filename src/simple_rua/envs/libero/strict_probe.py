"""Judge-side physics probe.

FROZEN 2026-11-22.  Nothing returned here is ever shown to the model: it is written only to
``strict_audit.json`` and read back offline by ``eval_strict.py`` (the single source of truth for the
strict verdict).

Measured quantities:
  * ``check_success``     : LIBERO ``env.check_success()`` at the instant of the probe.
  * ``gripper_width_m``   : Panda finger gap ``q[finger1] - q[finger2]`` in metres (0 .. 0.08).
  * ``max_obj_linvel_mps``: max over all non-robot FREE joints of ||qvel[0:3]||.
  * ``max_obj_angvel_rps``: max over all non-robot FREE joints of ||qvel[3:6]||.
  * ``moving_objects``    : free bodies with linvel > 5 mm/s or angvel > 0.05 rad/s.
  * ``robot_contacts``    : non-robot bodies (excluding world/table/floor) touching robot geoms.

The settle procedure itself (zero action ``np.zeros(7)`` for ``SETTLE_STEPS`` control steps) is
also defined here.
"""

from __future__ import annotations

from typing import Any

#: Robot body prefixes in LIBERO / robosuite MJCF.
ROBOT_PREFIXES = ("robot0_", "gripper0_", "mount0_")
#: Number of zero-action settle control steps run after finish() / the step limit (frozen).
SETTLE_STEPS = 10
#: The settle action: 7 zeros = OSC delta-pose hold + gripper command unchanged (sign(0) == 0).
SETTLE_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
SCHEMA = "simple_rua.strict_audit/v2"


def object_motion(model: Any, data: Any) -> dict[str, Any]:
    """Max free-object linear / angular speed and robot contacts from raw MuJoCo model/data."""
    import mujoco
    import numpy as np

    max_lin = 0.0
    max_ang = 0.0
    moving: dict[str, dict[str, float]] = {}
    n_free = 0
    for j in range(int(model.njnt)):
        if int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[j])) or ""
        if not body or body.startswith(ROBOT_PREFIXES):
            continue
        n_free += 1
        adr = int(model.jnt_dofadr[j])
        v_lin = float(np.linalg.norm(data.qvel[adr : adr + 3]))
        v_ang = float(np.linalg.norm(data.qvel[adr + 3 : adr + 6]))
        max_lin = max(max_lin, v_lin)
        max_ang = max(max_ang, v_ang)
        if v_lin > 0.005 or v_ang > 0.05:
            moving[body] = {"linvel": round(v_lin, 5), "angvel": round(v_ang, 5)}

    contacts: set[str] = set()
    for i in range(int(data.ncon)):
        c = data.contact[i]
        b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[int(c.geom1)])) or ""
        b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[int(c.geom2)])) or ""
        r1, r2 = b1.startswith(ROBOT_PREFIXES), b2.startswith(ROBOT_PREFIXES)
        if r1 != r2:
            other = b2 if r1 else b1
            if other and other not in ("world", "table", "floor"):
                contacts.add(other)
    return {
        "max_obj_linvel_mps": round(max_lin, 6),
        "max_obj_angvel_rps": round(max_ang, 6),
        "n_free_objects": n_free,
        "moving_objects": moving,
        "robot_contacts": sorted(contacts),
    }


def finger_width(model: Any, data: Any) -> float:
    """Panda finger gap in metres from the two gripper finger joints."""
    q = []
    for name in ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2"):
        jid = model.joint(name).id
        q.append(float(data.qpos[int(model.jnt_qposadr[jid])]))
    return float(q[0] - q[1])


def probe(env: Any, model: Any, data: Any) -> dict[str, Any]:
    """Full judge-side snapshot: success predicate + gripper + object motion."""
    snap = {
        "check_success": bool(env.check_success()),
        "gripper_width_m": round(finger_width(model, data), 6),
    }
    snap.update(object_motion(model, data))
    return snap


def allow_steps_past_limit(rs_env: Any) -> None:
    """robosuite raises 'executing action in terminated episode' once its timestep reaches the env's
    step limit, so a settle that starts at the step limit would crash.  The judge-side settle
    therefore lifts the done flag (the actor is done)."""
    try:
        rs_env.ignore_done = True
        rs_env.done = False
    except Exception:  # noqa: BLE001
        pass
