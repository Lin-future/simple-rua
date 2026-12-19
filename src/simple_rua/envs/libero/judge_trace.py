"""Judge-side privileged trace for LIBERO-PRO episodes: ``<episode_dir>/judge_trace.jsonl``.

One JSON line per verb call, read from the simulator's own state (MuJoCo + LIBERO BDDL predicates).
Nothing here is ever shown to the model: the line goes only to ``judge_trace.jsonl``.  Scorers take
privileged labels from this file and ``strict_audit.json`` only.

Line (schema ``simple_rua.judge_trace/v1``)::

  {"schema", "i": n-th line of this episode, "step": control step (sim.steps), "verb", "ok", "code",
   "held_body": LIBERO name of the object pinched by the gripper, or null,
   "held_kind": "object" (free body) | "fixture" | "other" | null,
   "finger_contacts": {name: {"L": max|cos|, "R": max|cos|}}   (every non-robot body touching a finger),
   "gripper_width_m": finger gap,
   "obj_poses": {name: [x, y, z]}  centre of mass of every free (non-robot) body,
   "goal": {"predicates": [{"pred", "args", "value"}], "all_sat": bool},
   "obj_up": {name: [ux, uy, uz]}  unit body +z axis of every free body,
   "joint_states": {name: {"qpos": {joint: value}, "open_ranges"|"close_ranges"|"turnon_ranges"|...: [lo, hi],
                    "parent": site's parent object}}   (2026-11-30, additive; objects/sites LIBERO's
                    open/close/turnon/turnoff read, with LIBERO's own thresholds),
   "region_poses": {site: {"pos": [x, y, z], "size": [hx, hy, hz], "R": 9 floats}}   (2026-11-30, additive;
                    goal arguments that are sites/regions),
   "frame": "arm",  [+ "error": "..." when any part failed]}

Positions are in the *arm frame* (body ``robot0_base``: +x forward, +y left, +z up), the frame of
``tcp`` in ``states.jsonl``; ``all_sat`` is the conjunction LIBERO's ``_check_success`` computes.

held_body rule (antipodal pinch).  A body B is held iff, in the current MuJoCo contact list, B touches
at least one left-finger geom AND at least one right-finger geom (Panda ``finger1_collision`` /
``finger1_pad_collision`` vs the ``finger2_*`` pair, i.e. robosuite's ``left_finger`` / ``right_finger``
groups), and on each side some contact normal is within 60 deg of the finger closing axis
(|n . a| >= PINCH_COS_MIN, a = line from the right to the left pad).  This is robosuite's
``_check_grasp`` plus a normal test that rejects the common false positive of both fingertips
resting *on top of* an object (normals vertical).  Child bodies are mapped to their LIBERO object /
fixture (``env.obj_body_id``), so a pinched drawer handle reports the cabinet with kind "fixture".
Several candidates: the one with the best min(cosL, cosR).  A relative-motion test was not used: a
record is one instant and must not step the simulator.

Read-only.  It reads ``data.qpos/xpos/subtree_com/contact`` and calls LIBERO's predicate functions,
which only read MuJoCo state except that ``turn_on/turn_off`` rewrite a burner's visualisation flag
(``object_properties["vis_site_names"]``); those flags are snapshotted and restored around the goal
evaluation.  No ``env.step``, no ``mj_forward``, no rendering, no RNG.  Every failure is caught: the
line is still written with an ``error`` field, and ``snapshot`` never raises.

API: ``snapshot(env)`` returns one line's privileged fields; ``LiberoAdapter.snapshot_judge_trace`` adds the
schema, index, step, tool name and receipt code, and the tool server appends it to ``judge_trace.jsonl``.

The finish line is taken before the judge's 10 settle steps; the post-settle verdict stays in
``strict_audit.json``.
"""

from __future__ import annotations

from typing import Any

SCHEMA = "simple_rua.judge_trace/v1"
TRACE_NAME = "judge_trace.jsonl"
ROBOT_PREFIXES = ("robot0_", "gripper0_", "mount0_")
LEFT_FINGER_GEOMS = ("finger1_collision", "finger1_pad_collision")
RIGHT_FINGER_GEOMS = ("finger2_collision", "finger2_pad_collision")
LEFT_PAD, RIGHT_PAD = "finger1_pad_collision", "finger2_pad_collision"
FINGER_JOINTS = ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")
BASE_BODY = "robot0_base"
#: |cos| between a finger contact normal and the closing axis (0.5 = within 60 deg)
PINCH_COS_MIN = 0.5
POS_DECIMALS = 4


# ------------------------------------------------------------------------------------------- env access
def _problem_env(env: Any) -> Any:
    """The LIBERO BDDL problem env (has ``parsed_problem``) behind a LiberoSim / ControlEnv / itself."""
    cur = env
    for _ in range(4):
        if cur is None:
            break
        if hasattr(cur, "parsed_problem"):
            return cur
        cur = getattr(cur, "env", None)
    rs = getattr(env, "rs", None)  # LiberoSim.rs
    if rs is not None and hasattr(rs, "parsed_problem"):
        return rs
    raise AttributeError(f"no LIBERO problem env (parsed_problem) behind {type(env).__name__}")


def _raw(rs: Any) -> tuple[Any, Any]:
    """Raw ``mujoco.MjModel`` / ``mujoco.MjData`` of a robosuite env."""
    m, d = rs.sim.model, rs.sim.data
    return getattr(m, "_model", m), getattr(d, "_data", d)


def _body_name(m: Any, b: int) -> str:
    import mujoco

    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or ""


def _to_arm(env: Any, m: Any, d: Any):
    """4x4 world -> arm-frame transform (LiberoSim caches it as ``to_start``; same value)."""
    import numpy as np

    t = getattr(env, "to_start", None)
    if t is not None:
        return np.asarray(t, float)
    i = m.body(BASE_BODY).id
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(d.xmat[i]).reshape(3, 3)
    pose[:3, 3] = d.xpos[i]
    return np.linalg.inv(pose)


def _names_of_bodies(rs: Any, m: Any) -> dict[int, tuple[str, str]]:
    """MuJoCo body id -> (LIBERO name, kind) for every object / fixture root body."""
    out: dict[int, tuple[str, str]] = {}
    fixtures = set(getattr(rs, "fixtures_dict", {}) or {})
    for name, bid in (getattr(rs, "obj_body_id", {}) or {}).items():
        out[int(bid)] = (str(name), "fixture" if name in fixtures else "object")
    return out


def _owner(m: Any, b: int, named: dict[int, tuple[str, str]]) -> tuple[str, str]:
    """LIBERO name/kind owning body ``b`` (walking up the tree), else the MuJoCo body name."""
    cur = int(b)
    while cur > 0:
        if cur in named:
            return named[cur]
        cur = int(m.body_parentid[cur])
    return _body_name(m, b) or f"body{int(b)}", "other"


def _r(v, n: int = POS_DECIMALS) -> list[float]:
    return [round(float(x), n) for x in v]


# ---------------------------------------------------------------------------------------------- parts
def finger_width(m: Any, d: Any) -> float:
    q = [float(d.qpos[int(m.jnt_qposadr[m.joint(j).id])]) for j in FINGER_JOINTS]
    return q[0] - q[1]


def free_object_poses(env: Any, rs: Any, m: Any, d: Any) -> dict[str, list[float]]:
    """Centre of mass (arm frame) of every non-robot body with a free joint, by LIBERO name."""
    import mujoco
    import numpy as np

    to_arm = _to_arm(env, m, d)
    named = _names_of_bodies(rs, m)
    out: dict[str, list[float]] = {}
    for j in range(int(m.njnt)):
        if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        b = int(m.jnt_bodyid[j])
        if _body_name(m, b).startswith(ROBOT_PREFIXES):
            continue
        name, _ = _owner(m, b, named)
        p = to_arm @ np.r_[np.asarray(d.subtree_com[b], float), 1.0]
        out[name] = _r(p[:3])
    return out


def free_object_up_vectors(env: Any, rs: Any, m: Any, d: Any) -> dict[str, list[float]]:
    """Unit body +z axis (arm frame) of every non-robot free body, for training disturbance/tip detection."""
    import mujoco
    import numpy as np

    to_arm_rot = _to_arm(env, m, d)[:3, :3]
    named = _names_of_bodies(rs, m)
    out: dict[str, list[float]] = {}
    for j in range(int(m.njnt)):
        if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        b = int(m.jnt_bodyid[j])
        if _body_name(m, b).startswith(ROBOT_PREFIXES):
            continue
        name, _ = _owner(m, b, named)
        rot = np.asarray(d.xmat[b], float).reshape(3, 3)
        up = to_arm_rot @ rot[:, 2]
        norm = float(np.linalg.norm(up))
        if norm > 1e-9:
            up = up / norm
        out[name] = _r(up, 3)
    return out


def _articulation_ranges(obj: Any) -> dict[str, list[float]]:
    """LIBERO's success thresholds of an articulated object: ``default_open_ranges`` -> ``open_ranges`` etc."""
    art = ((getattr(obj, "object_properties", None) or {}).get("articulation") or {})
    out: dict[str, list[float]] = {}
    for k, v in art.items():
        if isinstance(k, str) and k.startswith("default_") and k.endswith("_ranges") and v:
            out[k[len("default_"):]] = [round(float(x), 5) for x in v]
    return out


def _scalar_qpos(rs: Any, joint: Any) -> float | None:
    """qpos of a 1-dof joint (robosuite MjSim binding); None for multi-dof joints (a free joint)."""
    addr = rs.sim.model.get_joint_qpos_addr(joint)
    if isinstance(addr, (tuple, list)):
        return None
    return round(float(rs.sim.data.qpos[int(addr)]), 5)


def articulated_joint_states(rs: Any) -> dict[str, dict[str, Any]]:
    """Joint positions that LIBERO's open / close / turnon / turnoff predicates read, with their thresholds.

    ``{name: {"qpos": {joint: rad or m}, "open_ranges": [..], "close_ranges": [..], ...}}``: objects and fixtures
    with joints and articulation ranges (microwave door, stove knob: ``ObjectState`` reads the object's own
    joints), and sites with joints (a cabinet drawer region: ``SiteObjectState`` reads the site's joints against
    its parent's ranges, recorded under ``"parent"``).  Read-only: qpos values only, no stepping."""
    out: dict[str, dict[str, Any]] = {}
    pools = list((getattr(rs, "objects_dict", None) or {}).items()) + \
        list((getattr(rs, "fixtures_dict", None) or {}).items())
    for name, obj in pools:
        joints = list(getattr(obj, "joints", None) or [])
        ranges = _articulation_ranges(obj)
        if not joints or not ranges:
            continue
        q = {}
        for j in joints:
            v = _scalar_qpos(rs, j)
            if v is not None:
                q[str(j)] = v
        if q:
            out[str(name)] = {"qpos": q, **ranges}
    get_object = getattr(rs, "get_object", None)
    for name, site in (getattr(rs, "object_sites_dict", None) or {}).items():
        joints = list(getattr(site, "joints", None) or [])
        if not joints:
            continue
        q = {}
        for j in joints:
            v = _scalar_qpos(rs, j)
            if v is not None:
                q[str(j)] = v
        if not q:
            continue
        row: dict[str, Any] = {"qpos": q}
        parent = getattr(site, "parent_name", None)
        if parent is not None:
            row["parent"] = str(parent)
            try:
                row.update(_articulation_ranges(get_object(parent) if callable(get_object) else None))
            except Exception:  # noqa: BLE001  (ranges are optional; qpos stays)
                pass
        out[str(name)] = row
    return out


def goal_region_poses(env: Any, rs: Any, m: Any, d: Any) -> dict[str, dict[str, list[float]]]:
    """Arm-frame pose and half-size of every BDDL goal argument that is a site (region), e.g.
    ``basket_1_contain_region``, ``flat_stove_1_cook_region``, ``wooden_cabinet_1_top_region``:
    ``{site: {"pos": [x, y, z], "size": [hx, hy, hz], "R": 9 floats (row-major, arm frame)}}``."""
    import numpy as np

    sites = getattr(rs, "object_sites_dict", None) or {}
    names: list[str] = []
    for state in rs.parsed_problem["goal_state"]:
        for a in state[1:]:
            if str(a) in sites and str(a) not in names:
                names.append(str(a))
    if not names:
        return {}
    to_arm = _to_arm(env, m, d)
    out: dict[str, dict[str, list[float]]] = {}
    for name in names:
        p = np.asarray(rs.sim.data.get_site_xpos(name), float)
        rot = np.asarray(rs.sim.data.get_site_xmat(name), float).reshape(3, 3)
        sid = int(rs.sim.model.site_name2id(name))
        size = np.asarray(rs.sim.model.site_size[sid], float)
        out[name] = {"pos": _r((to_arm @ np.r_[p, 1.0])[:3]), "size": _r(size),
                     "R": _r((to_arm[:3, :3] @ rot).reshape(-1), 4)}
    return out


def held_body(rs: Any, m: Any, d: Any) -> dict[str, Any]:
    """Antipodal-pinch rule (module docstring).  Returns held_body, held_kind, finger_contacts."""
    import mujoco
    import numpy as np

    left: set[int] = set()
    right: set[int] = set()
    pad_l: list[int] = []
    pad_r: list[int] = []
    for g in range(int(m.ngeom)):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not _body_name(m, int(m.geom_bodyid[g])).startswith("gripper0_"):
            continue
        if gname.endswith(LEFT_FINGER_GEOMS):
            left.add(g)
            if gname.endswith(LEFT_PAD):
                pad_l.append(g)
        elif gname.endswith(RIGHT_FINGER_GEOMS):
            right.add(g)
            if gname.endswith(RIGHT_PAD):
                pad_r.append(g)
    if not left or not right:
        raise LookupError("Panda finger geoms not found (finger1_*/finger2_* collision geoms)")
    pl = np.mean([d.geom_xpos[g] for g in (pad_l or sorted(left))], axis=0)
    pr = np.mean([d.geom_xpos[g] for g in (pad_r or sorted(right))], axis=0)
    axis = pl - pr
    n_axis = float(np.linalg.norm(axis))
    axis = axis / n_axis if n_axis > 1e-9 else np.zeros(3)

    named = _names_of_bodies(rs, m)
    touch: dict[str, dict[str, Any]] = {}
    for i in range(int(d.ncon)):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in left or g1 in right:
            side, other = ("L" if g1 in left else "R"), g2
        elif g2 in left or g2 in right:
            side, other = ("L" if g2 in left else "R"), g1
        else:
            continue
        ob = int(m.geom_bodyid[other])
        if _body_name(m, ob).startswith(ROBOT_PREFIXES):
            continue
        name, kind = _owner(m, ob, named)
        cos = abs(float(np.dot(np.asarray(c.frame[:3], float), axis)))
        t = touch.setdefault(name, {"kind": kind, "L": None, "R": None})
        t[side] = round(cos, 3) if t[side] is None else max(t[side], round(cos, 3))
    best, best_score = None, -1.0
    for name, t in touch.items():
        if t["L"] is None or t["R"] is None:
            continue
        score = min(t["L"], t["R"])
        if score >= PINCH_COS_MIN and score > best_score:
            best, best_score = name, score
    return {
        "held_body": best,
        "held_kind": touch[best]["kind"] if best else None,
        "finger_contacts": {k: {"L": v["L"], "R": v["R"]} for k, v in sorted(touch.items())},
    }


class _VisFlagsKept:
    """Snapshot / restore LIBERO's ``object_properties["vis_site_names"]`` (turn_on/turn_off write them)."""

    def __init__(self, rs: Any):
        self.saved: list[tuple[dict, dict]] = []
        for group in ("objects_dict", "fixtures_dict", "object_sites_dict"):
            for obj in (getattr(rs, group, None) or {}).values():
                props = getattr(obj, "object_properties", None)
                vsn = props.get("vis_site_names") if isinstance(props, dict) else None
                if isinstance(vsn, dict):
                    self.saved.append((vsn, dict(vsn)))

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        for live, copy in self.saved:
            if live != copy:
                live.clear()
                live.update(copy)
        return False


def goal_predicates(rs: Any) -> dict[str, Any]:
    """Every predicate of the BDDL goal (``parsed_problem["goal_state"]``) with its truth value now."""
    goal_state = rs.parsed_problem["goal_state"]
    eval_one = getattr(rs, "_eval_predicate", None)
    if not callable(eval_one):
        from liberopro.liberopro.envs.predicates import eval_predicate_fn

        def eval_one(state):
            return eval_predicate_fn(state[0], *[rs.object_states_dict[a] for a in state[1:]])

    preds: list[dict[str, Any]] = []
    errors: list[str] = []
    with _VisFlagsKept(rs):
        for state in goal_state:
            row: dict[str, Any] = {"pred": str(state[0]), "args": [str(a) for a in state[1:]]}
            try:
                row["value"] = bool(eval_one(state))
            except Exception as exc:  # noqa: BLE001
                row["value"] = None
                errors.append(f"{state}: {type(exc).__name__}: {exc}")
            preds.append(row)
    out: dict[str, Any] = {"predicates": preds, "all_sat": bool(preds) and all(p["value"] is True for p in preds)}
    if errors:
        out["error"] = "; ".join(errors)[:500]
    return out


def snapshot(env: Any) -> dict[str, Any]:
    """All privileged fields of one line; each part fails on its own (``error`` lists what failed)."""
    out: dict[str, Any] = {"held_body": None, "held_kind": None, "finger_contacts": None,
                           "gripper_width_m": None, "obj_poses": None, "goal": None, "frame": "arm"}
    errors: list[str] = []
    try:
        rs = _problem_env(env)
        m, d = _raw(rs)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"env: {type(exc).__name__}: {exc}"[:500]
        return out
    parts = (
        ("held", lambda: out.update(held_body(rs, m, d))),
        ("width", lambda: out.__setitem__("gripper_width_m", round(finger_width(m, d), 5))),
        ("obj_poses", lambda: out.__setitem__("obj_poses", free_object_poses(env, rs, m, d))),
        ("obj_up", lambda: out.__setitem__("obj_up", free_object_up_vectors(env, rs, m, d))),
        ("goal", lambda: out.__setitem__("goal", goal_predicates(rs))),
    )
    for label, fn in parts:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
    # 2026-11-30 additive observation fields.  Their failures go to ``extra_error``, never to ``error``: readers
    # treat a line with ``error`` as invalid, and these fields must not
    # be able to invalidate an otherwise good line.
    extra_errors: list[str] = []
    for label, fn in (
        ("joint_states", lambda: out.__setitem__("joint_states", articulated_joint_states(rs))),
        ("region_poses", lambda: out.__setitem__("region_poses", goal_region_poses(env, rs, m, d))),
    ):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            extra_errors.append(f"{label}: {type(exc).__name__}: {exc}")
    if extra_errors:
        out["extra_error"] = "; ".join(extra_errors)[:500]
    if isinstance(out.get("goal"), dict) and out["goal"].get("error"):
        errors.append("goal predicate: " + out["goal"].pop("error"))
    if errors:
        out["error"] = "; ".join(errors)[:800]
    return out
