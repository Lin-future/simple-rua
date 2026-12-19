"""LIBERO-Plus (the 7-dimension robustness benchmark) for the LIBERO adapter.

LIBERO-Plus is not vendored (no licence found in its release): point ``SIMPLE_RUA_LIBERO_PLUS_ROOT`` at a
checkout (the folder holding ``libero/libero/``).  Its package is also called ``libero``; it is imported from
that folder only for ``*_plus`` tasks and never shadows ``liberopro``.

Task naming: ``<base_suite>_plus_t<idx>`` (``libero_spatial_plus``, ``libero_object_plus``, ``libero_goal_plus``,
``libero_10_plus``), where ``idx`` is the 0-based index in LIBERO-Plus's ``libero_suite_task_map`` (and equals
``id - 1`` in ``task_classification.json``).

Sensor noise: the adapter renders on demand, so LIBERO-Plus's ``apply_sensor_noise`` corruption (1..50: motion blur,
gaussian blur, zoom blur, fog, glass blur) is applied to ``agentview`` frames by ``apply_noise_if_needed``.
Robot initial states: ``_ensure_perturbed_robot_init`` keeps the perturbed arm pose after the init state loads.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

SUITE_ALIAS_TO_BASE: dict[str, str] = {
    "libero_spatial_plus": "libero_spatial",
    "libero_object_plus": "libero_object",
    "libero_goal_plus": "libero_goal",
    "libero_10_plus": "libero_10",
}
BASE_TO_SUITE_ALIAS: dict[str, str] = {v: k for k, v in SUITE_ALIAS_TO_BASE.items()}

PERTURBATION_DIMENSIONS: tuple[str, ...] = (
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
    "Objects Layout",
)

PERTURBATION_SLUGS: dict[str, str] = {
    "Camera Viewpoints": "camera",
    "Robot Initial States": "robot_init",
    "Language Instructions": "language",
    "Light Conditions": "light",
    "Background Textures": "background",
    "Sensor Noise": "sensor_noise",
    "Objects Layout": "layout",
}

_BENCHMARK_CACHE: dict[str, Any] = {}
_CLASSIFICATION_CACHE: dict[str, list[dict[str, Any]]] | None = None
_LIBERO_PLUS_READY = False


def resolve_libero_plus_root() -> Path:
    """The LIBERO-Plus checkout named by ``SIMPLE_RUA_LIBERO_PLUS_ROOT`` (the folder holding ``libero/libero/``)."""
    raw = os.environ.get("SIMPLE_RUA_LIBERO_PLUS_ROOT", "").strip()
    if not raw:
        raise FileNotFoundError("LIBERO-Plus tasks need SIMPLE_RUA_LIBERO_PLUS_ROOT: the path of a LIBERO-Plus "
                                "checkout (the folder holding libero/libero/__init__.py)")
    root = Path(raw).expanduser().resolve()
    pkg_init = root / "libero" / "libero" / "__init__.py"
    if not pkg_init.is_file():
        raise FileNotFoundError(f"SIMPLE_RUA_LIBERO_PLUS_ROOT={raw}: no LIBERO-Plus checkout there (missing {pkg_init})")
    return root


def is_libero_plus_suite(suite_name: str) -> bool:
    return str(suite_name).strip().lower() in SUITE_ALIAS_TO_BASE


def ensure_libero_plus_imported() -> Path:
    """Ensure ``libero`` resolves to the LIBERO-Plus repo (never shadowing ``liberopro``)."""
    global _LIBERO_PLUS_READY
    root = resolve_libero_plus_root()
    root_str = str(root)
    if _LIBERO_PLUS_READY:
        mod = sys.modules.get("libero")
        if mod is not None and getattr(mod, "__file__", "").startswith(root_str):
            return root

    # Evict any previously imported site-packages `libero` so LIBERO-Plus loads cleanly.
    existing = sys.modules.get("libero")
    if existing is not None:
        existing_file = str(getattr(existing, "__file__", "") or "")
        if not existing_file.startswith(root_str):
            for k in list(sys.modules.keys()):
                if k == "libero" or k.startswith("libero."):
                    sys.modules.pop(k, None)

    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)
    os.environ["SIMPLE_RUA_LIBERO_PLUS_ROOT"] = root_str
    import importlib

    importlib.invalidate_caches()
    import libero.libero  # noqa: F401

    loaded_file = str(Path(libero.libero.__file__).resolve())
    if not loaded_file.startswith(root_str):
        raise ImportError(
            f"Expected libero.libero from {root_str}, got {loaded_file}"
        )
    _LIBERO_PLUS_READY = True
    return root


def load_task_classification() -> dict[str, list[dict[str, Any]]]:
    """Load LIBERO-Plus's ``task_classification.json`` keyed by base suite name."""
    global _CLASSIFICATION_CACHE
    if _CLASSIFICATION_CACHE is None:
        root = resolve_libero_plus_root()
        tc_path = root / "libero" / "libero" / "benchmark" / "task_classification.json"
        _CLASSIFICATION_CACHE = json.loads(tc_path.read_text(encoding="utf-8"))
    return _CLASSIFICATION_CACHE


def get_task_metadata(suite_name: str, index: int) -> dict[str, Any]:
    """Return perturbation category, difficulty, and parsed params for ``(suite_name, index)``."""
    base_suite = SUITE_ALIAS_TO_BASE.get(suite_name, suite_name)
    tc = load_task_classification()
    items = tc.get(base_suite) or []
    idx = int(index)
    if not (0 <= idx < len(items)):
        raise ValueError(f"{suite_name} has tasks 0-{len(items) - 1}, not {idx}")
    row = items[idx]
    name = str(row["name"])
    noise_id = 0
    robot_init_id = 0
    camera_params = None
    if "_view_" in name and "_initstate_" in name:
        _, rest = name.split("_view_", 1)
        angle_part, init_part = rest.split("_initstate_", 1)
        if "_noise_" in init_part:
            init_part, noise_part = init_part.split("_noise_", 1)
            noise_id = int(noise_part)
        robot_init_id = int(init_part)
        hv, vv, sf, er, ev = angle_part.split("_")
        camera_params = {
            "view_h": int(hv),  # the five numbers of the task name's ``_view_`` part, in order
            "view_v": int(vv),
            "scale_factor": float(int(sf) / 100.0),
            "end_point_rot": int(er),
            "end_point_vertical": int(ev),
        }
    cat = str(row.get("category") or "Unknown")
    return {
        "suite": BASE_TO_SUITE_ALIAS.get(base_suite, suite_name),
        "base_suite": base_suite,
        "task_index": idx,
        "task_id_1based": int(row.get("id", idx + 1)),
        "task_name_raw": name,
        "category": cat,
        "category_slug": PERTURBATION_SLUGS.get(cat, re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_")),
        "difficulty_level": row.get("difficulty_level"),
        "noise_id": noise_id,
        "robot_init_state_id": robot_init_id,
        "camera_params": camera_params,
    }


def task_of_plus(suite_name: str, index: int):
    """(task, its initial states, the path of its BDDL file) from LIBERO-Plus's registry."""
    ensure_libero_plus_imported()
    from libero.libero import benchmark, get_libero_path

    base_suite = SUITE_ALIAS_TO_BASE.get(str(suite_name).strip().lower())
    if base_suite is None:
        raise ValueError(f"{suite_name!r} is not a LIBERO-Plus suite (valid: {sorted(SUITE_ALIAS_TO_BASE)})")

    suite_obj = _BENCHMARK_CACHE.get(base_suite)
    if suite_obj is None:
        suites = benchmark.get_benchmark_dict()
        suite_obj = suites[base_suite]()
        _BENCHMARK_CACHE[base_suite] = suite_obj

    idx = int(index)
    if not (0 <= idx < suite_obj.n_tasks):
        raise ValueError(f"{suite_name} has tasks 0-{suite_obj.n_tasks - 1}, not {idx}")
    task = suite_obj.get_task(idx)
    states = suite_obj.get_task_init_states(idx)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    return task, states, bddl


def apply_noise_if_needed(env: Any, rgb: Any) -> Any:
    """Apply LIBERO-Plus sensor noise to an agentview RGB frame when ``env.noise != 0``."""
    noise_id = int(getattr(env, "noise", 0) or 0)
    if noise_id == 0:
        return rgb
    import numpy as np
    from libero.libero.envs.env_wrapper import apply_sensor_noise

    return np.ascontiguousarray(apply_sensor_noise(rgb, noise_id))


def _ensure_perturbed_robot_init(sim_obj: Any) -> None:
    """For LIBERO-Plus Robot Initial States tasks (robot_init_state_id != 0), ensure the
    robot starts at MountedPanda<k>.init_qpos after ``env.set_init_state`` loads object poses.

    Why: in robosuite 1.5, ``set_state_from_flattened`` overwrites robot joint qpos from the
    base ``.pruned_init`` file (which stores the nominal Panda joints), and OSC_POSE may not
    reach a large joint perturbation in 10 zero-action settle steps (or if controller goal is
    re-synced). Preserving object qpos from ``.pruned_init`` while applying the perturbed
    robot model's ``init_qpos`` and resetting the robot controller goal guarantees exact
    LIBERO-Plus Robot Initial States perturbation in robosuite 1.5.
    """
    robot_init_id = int(getattr(sim_obj.env, "robot_init_state_id", 0) or 0)
    if robot_init_id == 0:
        return
    import numpy as np

    rs = sim_obj.rs
    robot = rs.robots[0]
    target_qpos = np.asarray(robot.robot_model.init_qpos, dtype=np.float64)
    # Apply perturbed arm joint angles while leaving all scene object joints from .pruned_init untouched.
    m, d = rs.sim.model._model, rs.sim.data._data
    import mujoco
    from simple_rua.envs.libero.hexashell.benches import arm as A

    arm_qpos, arm_dof, _ = A.arm_joints(m)
    if len(arm_qpos) == len(target_qpos):
        d.qpos[arm_qpos] = target_qpos
        d.qvel[arm_dof] = 0.0
        mujoco.mj_forward(m, d)
        # Re-anchor robosuite 1.5 composite controller goal to the perturbed arm pose so
        # the 10 zero-action settle steps hold the perturbed initial pose cleanly.
        ctrl = getattr(robot, "composite_controller", None)
        if ctrl is not None and hasattr(ctrl, "part_controllers"):
            for part in ctrl.part_controllers.values():
                if hasattr(part, "update") and hasattr(part, "reset_goal"):
                    try:
                        part.update(force=True)
                        part.reset_goal()
                    except Exception:  # noqa: BLE001
                        pass
        elif hasattr(robot, "controller") and hasattr(robot.controller, "reset_goal"):
            try:
                robot.controller.update(force=True)
                robot.controller.reset_goal()
            except Exception:  # noqa: BLE001
                pass
