#!/usr/bin/env python3
"""Minimal, idempotent compatibility patcher adapting upstream sylvestf/LIBERO-plus
(commit 4976dc30028e805ff8094b55501d532c48fec182) to the Python 3.11 / robosuite 1.5.2 /
MuJoCo 3.3.0 / PyTorch 2.7 runtime that LIBERO and LIBERO-PRO use in Simple-RUA.

Usage: python patch_libero_plus_robosuite15.py <LIBERO-plus checkout>
Running it twice changes nothing (each patched file carries PATCH_MARKER).

Changes applied to <libero_plus_root>/libero/libero/:
  1. __init__.py: auto-resolve benchmark_root/bddl_files/init_states/assets from
     SIMPLE_RUA_LIBERO_PLUS_ROOT or the package directory (no interactive input(), never
     collides with LIBERO_CONFIG_PATH used by liberopro).
  2. benchmark/__init__.py: torch.load(..., weights_only=False); safe default
     init_states_path; concise log line instead of printing 2,500 ints.
  3. envs/bddl_base_domain.py: robosuite 1.5 ManipulationEnv + base_types="default" +
     disable extra robosuite 1.5 proprio observables (robot0_joint_acc, robot0_eef_quat_site).
  4. envs/robots/mounted_panda.py & on_the_ground_panda.py: robosuite 1.5 arms=["right"],
     default_base, dict-form default_gripper & default_controller_config (inherited by all
     500 MountedPanda1..500 / OnTheGroundPanda1..500 perturbed robot init-state classes).
  5. envs/robots/__init__.py: robosuite 1.5 FixedBaseRobot instead of SingleArm.
  6. envs/objects/custom_objects.py: robosuite 1.5 get_elements(obj, "geom") inside
     hack_robosuite() instead of removed self._get_geoms(obj) / deepcopy(obj).
  7. envs/env_wrapper.py:
       - Pure OpenCV/SciPy sensor-noise functions (no libmagickwand/wand or scikit-image);
       - Dynamic power-of-2 mapsize in plasma_fractal() so 512x512 / 1024x1024 fog works;
       - Fast local-shuffle glass_blur() preserving exact (sigma, max_delta, iterations);
       - Standalone apply_sensor_noise(rgb_uint8, noise_id) helper;
       - robosuite 1.5 load_composite_controller_config(controller=None, robot="Panda")
         for all Panda* variants and seed() fallback;
       - Guard use_camera_obs=False in step()/reset() so the harness's on-demand rendering
         never hits KeyError('agentview_image').
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PATCH_MARKER = "# [SIMPLE-RUA-LIBERO-PLUS-ROBOSUITE15-PATCHED]"


def _replace_once(text: str, old: str, new: str, *, label: str) -> str:
    if old not in text:
        raise RuntimeError(f"Expected anchor not found for {label!r}")
    return text.replace(old, new, 1)


def patch_init_py(root: Path) -> bool:
    p = root / "libero/libero/__init__.py"
    src = p.read_text(encoding="utf-8")
    if PATCH_MARKER in src:
        return False
    patched = f"""{PATCH_MARKER}
import os
import yaml

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_root():
    env_root = os.environ.get("SIMPLE_RUA_LIBERO_PLUS_ROOT", "").strip()
    if env_root:
        cand = os.path.join(env_root, "libero", "libero")
        if os.path.isdir(cand):
            return cand
        if os.path.isdir(os.path.join(env_root, "bddl_files")):
            return env_root
    return _PKG_DIR


def get_default_path_dict(custom_location=None):
    benchmark_root_path = _resolve_root() if custom_location is None else custom_location
    return {{
        "benchmark_root": benchmark_root_path,
        "bddl_files": os.path.join(benchmark_root_path, "bddl_files"),
        "init_states": os.path.join(benchmark_root_path, "init_files"),
        "datasets": os.path.join(benchmark_root_path, "../datasets"),
        "assets": os.path.join(benchmark_root_path, "assets"),
    }}


libero_config_path = os.environ.get(
    "LIBERO_PLUS_CONFIG_PATH", ""
).strip()
config_file = os.path.join(libero_config_path, "config.yaml") if libero_config_path else ""


def get_libero_path(query_key):
    if config_file and os.path.isfile(config_file):
        with open(config_file, "r") as f:
            config = dict(yaml.load(f.read(), Loader=yaml.FullLoader))
    else:
        config = get_default_path_dict()
    assert (
        query_key in config
    ), f"Key {{query_key}} not found in LIBERO-plus paths. Available keys: {{list(config.keys())}}"
    return config[query_key]


def set_libero_default_path(custom_location=None):
    if not config_file:
        return
    os.makedirs(os.path.dirname(config_file), exist_ok=True)
    with open(config_file, "w") as f:
        yaml.dump(get_default_path_dict(custom_location), f)
"""
    p.write_text(patched, encoding="utf-8")
    return True


def patch_benchmark_init(root: Path) -> bool:
    p = root / "libero/libero/benchmark/__init__.py"
    src = p.read_text(encoding="utf-8")
    if PATCH_MARKER in src:
        return False
    out = f"{PATCH_MARKER}\n" + src
    out = out.replace(
        'print(f"[info] using task orders {task_order_dict[self.name][self.task_order_index]}")',
        'print(f"[info] LIBERO-plus {self.name}: {len(task_order_dict[self.name][self.task_order_index])} tasks (order {self.task_order_index})")',
    )
    out = out.replace(
        "init_states = torch.load(init_states_path)",
        "init_states = torch.load(init_states_path, weights_only=False)",
    )
    out = _replace_once(
        out,
        '    def get_task_init_states(self, i):\n'
        '        # print("======", re.sub(r\'_table_\\d+$\', \'\', self.tasks[i].init_states_file))\n'
        '        # print("====init_states_path=====", self.tasks[i].init_states_file)\n'
        '        if "_language_" in self.tasks[i].init_states_file:',
        '    def get_task_init_states(self, i):\n'
        '        init_states_path = os.path.join(\n'
        '            get_libero_path("init_states"),\n'
        '            self.tasks[i].problem_folder,\n'
        '            self.tasks[i].init_states_file,\n'
        '        )\n'
        '        if "_language_" in self.tasks[i].init_states_file:',
        label="benchmark.get_task_init_states fallback",
    )
    p.write_text(out, encoding="utf-8")
    return True


def patch_bddl_base_domain(root: Path) -> bool:
    p = root / "libero/libero/envs/bddl_base_domain.py"
    src = p.read_text(encoding="utf-8")
    if PATCH_MARKER in src:
        return False
    out = f"{PATCH_MARKER}\n" + src
    out = _replace_once(
        out,
        "from robosuite.environments.manipulation.single_arm_env import SingleArmEnv",
        "from robosuite.environments.manipulation.manipulation_env import ManipulationEnv",
        label="bddl_base_domain SingleArmEnv import",
    )
    out = _replace_once(
        out,
        "class BDDLBaseDomain(SingleArmEnv):",
        "class BDDLBaseDomain(ManipulationEnv):",
        label="bddl_base_domain base class",
    )
    out = _replace_once(
        out,
        'mount_types="default",',
        'base_types="default",',
        label="bddl_base_domain mount_types",
    )
    out = _replace_once(
        out,
        '        observables = super()._setup_observables()\n\n'
        '        observables["robot0_joint_pos"]._active = True',
        '        observables = super()._setup_observables()\n'
        '        # robosuite 1.5 adds two extra proprio observables not present in 1.4.\n'
        '        for _name in ("robot0_joint_acc", "robot0_eef_quat_site"):\n'
        '            if _name in observables:\n'
        '                observables[_name].set_enabled(False)\n'
        '                observables[_name].set_active(False)\n\n'
        '        observables["robot0_joint_pos"]._active = True',
        label="bddl_base_domain extra observables",
    )
    p.write_text(out, encoding="utf-8")
    return True


def patch_panda_file(p: Path, default_base_val: str) -> bool:
    src = p.read_text(encoding="utf-8")
    if PATCH_MARKER in src:
        return False
    out = f"{PATCH_MARKER}\n" + src
    out = _replace_once(
        out,
        "    def __init__(self, idn=0):",
        '    arms = ["right"]\n\n    def __init__(self, idn=0):',
        label=f"{p.name} arms",
    )
    old_mount = (
        f"    @property\n    def default_mount(self):\n        return {default_base_val[0]}\n"
    )
    new_base = (
        f"    @property\n    def default_base(self):\n        return {default_base_val[1]}\n"
    )
    out = _replace_once(out, old_mount, new_base, label=f"{p.name} default_base")
    out = _replace_once(
        out,
        '    @property\n    def default_gripper(self):\n        return "PandaGripper"\n',
        '    @property\n    def default_gripper(self):\n        return {"right": "PandaGripper"}\n',
        label=f"{p.name} default_gripper",
    )
    out = _replace_once(
        out,
        '    @property\n    def default_controller_config(self):\n        return "default_panda"\n',
        '    @property\n    def default_controller_config(self):\n        return {"right": "default_panda"}\n',
        label=f"{p.name} default_controller_config",
    )
    p.write_text(out, encoding="utf-8")
    return True


def patch_robots_init(root: Path) -> bool:
    p = root / "libero/libero/envs/robots/__init__.py"
    src = p.read_text(encoding="utf-8")
    if PATCH_MARKER in src:
        return False
    out = f"{PATCH_MARKER}\n" + src
    out = _replace_once(
        out,
        "from robosuite.robots.single_arm import SingleArm",
        "from robosuite.robots import FixedBaseRobot",
        label="robots/__init__ SingleArm import",
    )
    out = out.replace(": SingleArm", ": FixedBaseRobot")
    p.write_text(out, encoding="utf-8")
    return True


def patch_custom_objects(root: Path) -> bool:
    p = root / "libero/libero/envs/objects/custom_objects.py"
    src = p.read_text(encoding="utf-8")
    if PATCH_MARKER in src:
        return False
    old_block = """def hack_robosuite():
    \"\"\"
    Hack 'robosuite.models.objects.objects.MujocoXMLObject._get_object_subtree' function for custom objects supports.
    \"\"\"
    from robosuite.models.objects.objects import (
        MujocoXMLObject, GEOMTYPE2GROUP, array_to_string, OBJECT_COLLISION_COLOR,
        ET, new_joint
    )

    def _get_object_subtree(self):
        # Parse object

        # # ===== Original Code =====================================
        # obj = copy.deepcopy(self.worldbody.find("./body/body[@name='object']"))
        # # =========================================================

        # ===== Modified Code =====================================
        obj = self.worldbody.find("./body/body[@name='object']")
        if obj is None:
            obj = self.worldbody.find("./body[@name='object']")
        if obj is None:
            raise ValueError(
                "Could not find object body with name='object' at either "
                "./body[@name='object'] or ./body/body[@name='object']. "
                "Please check your XML structure."
            )
        obj = copy.deepcopy(obj)
        # =========================================================

        # Rename this top level object body (will have self.naming_prefix added later)
        obj.attrib["name"] = "main"
        # Get all geom_pairs in this tree
        geom_pairs = self._get_geoms(obj)"""

    new_block = f"""{PATCH_MARKER}
def hack_robosuite():
    \"\"\"
    Hack 'robosuite.models.objects.objects.MujocoXMLObject._get_object_subtree' function for custom objects supports
    (compatible with robosuite 1.5 get_elements API).
    \"\"\"
    from robosuite.models.objects.objects import (
        MujocoXMLObject, GEOMTYPE2GROUP, array_to_string, OBJECT_COLLISION_COLOR,
        ET, new_joint
    )
    try:
        from robosuite.utils.mjcf_utils import get_elements as _rs_get_elements
    except ImportError:
        _rs_get_elements = None

    def _get_object_subtree(self):
        obj = self.worldbody.find("./body/body[@name='object']")
        if obj is None:
            obj = self.worldbody.find("./body[@name='object']")
        if obj is None:
            raise ValueError(
                "Could not find object body with name='object' at either "
                "./body[@name='object'] or ./body/body[@name='object']. "
                "Please check your XML structure."
            )
        # Rename this top level object body (will have self.naming_prefix added later)
        obj.attrib["name"] = "main"
        # Get all geom_pairs in this tree (robosuite 1.5 uses get_elements(obj, 'geom'))
        if _rs_get_elements is not None:
            geom_pairs = _rs_get_elements(obj, "geom")
        else:
            geom_pairs = self._get_geoms(obj)"""

    out = _replace_once(src, old_block, new_block, label="custom_objects hack_robosuite")
    p.write_text(out, encoding="utf-8")
    return True


def patch_env_wrapper(root: Path) -> bool:
    p = root / "libero/libero/envs/env_wrapper.py"
    src = p.read_text(encoding="utf-8")
    if PATCH_MARKER in src:
        return False

    # Replace top sensor-noise section + ControlEnv __init__/step/reset/seed cleanly
    noise_section = f'''{PATCH_MARKER}
import os
import re
import numpy as np
import robosuite as suite
import matplotlib.cm as cm

from robosuite.utils.errors import RandomizationError

import libero.libero.envs.bddl_utils as BDDLUtils
from libero.libero.envs import *

import time
import cv2
from scipy.ndimage import gaussian_filter as _scipy_gaussian_filter
from scipy.ndimage import zoom as scizoom


def _motion_blur_kernel(radius: float, sigma: float, angle_deg: float) -> np.ndarray:
    """Exact 1D directional Gaussian kernel matching ImageMagick MagickMotionBlurImage."""
    width = max(3, int(round(radius)))
    if width % 2 == 0:
        width += 1
    half = width // 2
    # 1D half-Gaussian along the motion ray (length = width, sigma)
    k1d = np.exp(-0.5 * (np.arange(width, dtype=np.float64) / max(float(sigma), 1e-6)) ** 2)
    k1d /= k1d.sum()
    size = 2 * width - 1
    kernel = np.zeros((size, size), dtype=np.float64)
    center = width - 1
    rad = np.deg2rad(float(angle_deg))
    dx = np.cos(rad)
    dy = np.sin(rad)
    for step in range(width):
        x = int(round(center + step * dx))
        y = int(round(center + step * dy))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] += k1d[step]
    s = kernel.sum()
    if s > 0:
        kernel /= s
    else:
        kernel[center, center] = 1.0
    return kernel.astype(np.float32)


def motion_blur(x, severity=1):
    c = [
        (5, 2),
        (8, 3),
        (10, 4),
        (12, 5),
        (15, 6),
        (18, 8),
        (20, 10),
        (25, 12),
        (30, 15),
        (35, 20),
    ][severity - 1]
    arr = np.asarray(x, dtype=np.uint8)
    angle = float(np.random.uniform(-45.0, 45.0))
    kernel = _motion_blur_kernel(radius=c[0], sigma=c[1], angle_deg=angle)
    out = cv2.filter2D(arr, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 255).astype(np.uint8)


def gaussian_blur(x, severity=1):
    c = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10][severity - 1]
    arr = np.asarray(x, dtype=np.float32) / 255.0
    out = _scipy_gaussian_filter(arr, sigma=(float(c), float(c), 0.0), mode="nearest")
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def clipped_zoom(img, zoom_factor):
    h, w = img.shape[0], img.shape[1]
    ch = int(np.ceil(h / float(zoom_factor)))
    cw = int(np.ceil(w / float(zoom_factor)))
    top = (h - ch) // 2
    left = (w - cw) // 2
    zoomed = scizoom(img[top:top + ch, left:left + cw], (zoom_factor, zoom_factor, 1), order=1)
    trim_top = max(0, (zoomed.shape[0] - h) // 2)
    trim_left = max(0, (zoomed.shape[1] - w) // 2)
    return zoomed[trim_top:trim_top + h, trim_left:trim_left + w]


def zoom_blur(x, severity=1):
    c = [
        np.arange(1, 1.11, 0.01),
        np.arange(1, 1.16, 0.01),
        np.arange(1, 1.21, 0.02),
        np.arange(1, 1.26, 0.02),
        np.arange(1, 1.31, 0.03),
        np.arange(1, 1.36, 0.01),
        np.arange(1, 1.41, 0.01),
        np.arange(1, 1.46, 0.02),
        np.arange(1, 1.51, 0.02),
        np.arange(1, 1.56, 0.03),
    ][severity - 1]
    arr = (np.asarray(x, dtype=np.float32) / 255.0)
    out = np.zeros_like(arr)
    for zoom_factor in c:
        out += clipped_zoom(arr, zoom_factor)
    arr = (arr + out) / (len(c) + 1)
    return (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


def plasma_fractal(mapsize=256, wibbledecay=3):
    assert (mapsize & (mapsize - 1) == 0)
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100.0

    def wibbledmean(array):
        return array / 4.0 + wibble * np.random.uniform(-wibble, wibble, array.shape)

    def fillsquares():
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)

    def filldiamonds():
        ms = maparray.shape[0]
        drgrid = maparray[stepsize // 2:ms:stepsize, stepsize // 2:ms:stepsize]
        ulgrid = maparray[0:ms:stepsize, 0:ms:stepsize]
        ldrsum = drgrid + np.roll(drgrid, 1, axis=0)
        lulsum = ulgrid + np.roll(ulgrid, -1, axis=1)
        ltsum = ldrsum + lulsum
        maparray[0:ms:stepsize, stepsize // 2:ms:stepsize] = wibbledmean(ltsum)
        tdrsum = drgrid + np.roll(drgrid, 1, axis=1)
        tulsum = ulgrid + np.roll(ulgrid, -1, axis=0)
        ttsum = tdrsum + tulsum
        maparray[stepsize // 2:ms:stepsize, 0:ms:stepsize] = wibbledmean(ttsum)

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay

    maparray -= maparray.min()
    denom = maparray.max()
    return maparray / denom if denom > 0 else maparray


def fog(x, severity=1):
    c = [
        (0.5, 3), (1.0, 2.8), (1.5, 2.5), (2.0, 2.2), (2.5, 2.0),
        (3.0, 1.8), (3.5, 1.6), (4.0, 1.5), (4.5, 1.4), (5.0, 1.3),
    ][severity - 1]
    arr = np.asarray(x, dtype=np.float32) / 255.0
    max_val = float(arr.max())
    h, w = arr.shape[0], arr.shape[1]
    # Power-of-two mapsize >= max(h, w) so 512x512 and 1024x1024 render cleanly.
    ms = 256
    while ms < max(h, w):
        ms *= 2
    arr = arr + c[0] * plasma_fractal(mapsize=ms, wibbledecay=c[1])[:h, :w][..., np.newaxis]
    denom = max_val + c[0]
    if denom > 0:
        arr = arr * max_val / denom
    return (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


def glass_blur(x, severity=1):
    c = [
        (0.5, 1, 3), (0.7, 1, 3), (0.9, 2, 3), (1.0, 2, 2), (1.1, 3, 2),
        (1.3, 3, 2), (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1),
    ][severity - 1]
    sigma, max_delta, iters = c
    arr = np.clip(_scipy_gaussian_filter(np.asarray(x, dtype=np.float32) / 255.0, sigma=(sigma, sigma, 0.0), mode="nearest"), 0.0, 1.0)
    arr_u8 = (arr * 255.0).astype(np.uint8)
    h, w = arr_u8.shape[0], arr_u8.shape[1]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    for _ in range(iters):
        dy = np.random.randint(-max_delta, max_delta + 1, size=(h, w))
        dx = np.random.randint(-max_delta, max_delta + 1, size=(h, w))
        ny = np.clip(yy + dy, 0, h - 1)
        nx = np.clip(xx + dx, 0, w - 1)
        arr_u8 = arr_u8[ny, nx]
    out = _scipy_gaussian_filter(arr_u8.astype(np.float32) / 255.0, sigma=(sigma, sigma, 0.0), mode="nearest")
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_sensor_noise(img_array: np.ndarray, noise_id: int) -> np.ndarray:
    """Apply LIBERO-plus sensor noise (1..50) to an RGB image array; returns uint8 (H, W, 3)."""
    nid = int(noise_id)
    if nid == 0:
        return np.asarray(img_array, dtype=np.uint8)
    arr = np.asarray(img_array)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    if 1 <= nid <= 10:
        return motion_blur(arr, severity=nid)
    if 11 <= nid <= 20:
        return gaussian_blur(arr, severity=nid - 10)
    if 21 <= nid <= 30:
        return zoom_blur(arr, severity=nid - 20)
    if 31 <= nid <= 40:
        return fog(arr, severity=nid - 30)
    if 41 <= nid <= 50:
        return glass_blur(arr, severity=nid - 40)
    raise ValueError(f"Unsupported LIBERO-plus sensor noise id: {{nid}} (expected 0..50)")
'''

    anchor = "class ControlEnv:"
    idx = src.find(anchor)
    if idx < 0:
        raise RuntimeError("Could not find 'class ControlEnv:' in env_wrapper.py")
    tail = src[idx:]

    # Patch robosuite 1.5 composite controller loading in ControlEnv.__init__
    tail = _replace_once(
        tail,
        "        self.noise = noise\n\n"
        "        assert os.path.exists(\n"
        "            bddl_file_name\n"
        "        ), f\"[error] {bddl_file_name} does not exist!\"\n\n"
        "        controller_configs = suite.load_controller_config(default_controller=controller)",
        "        self.noise = int(noise)\n"
        "        self.robot_init_state_id = int(init_state)\n"
        "        self.camera_params = {\n"
        "            \"horizon_view\": int(horizon_view),\n"
        "            \"vertical_view\": int(vertical_view),\n"
        "            \"scale_factor\": float(scale_factor),\n"
        "            \"end_point_rot\": int(end_point_rot),\n"
        "            \"end_point_vertical\": int(end_point_vertical),\n"
        "        }\n"
        "        self.bddl_file_name_resolved = bddl_file_name\n\n"
        "        assert os.path.exists(\n"
        "            bddl_file_name\n"
        "        ), f\"[error] {bddl_file_name} does not exist!\"\n\n"
        "        # robosuite 1.5 nests the arm controller inside a composite config;\n"
        "        # strip numeric init-state suffix (Panda1..Panda500 -> Panda) for default lookup.\n"
        "        raw_robot = robots[0] if isinstance(robots, (list, tuple)) else robots\n"
        "        base_robot = re.sub(r\"\\d+$\", \"\", str(raw_robot)) or \"Panda\"\n"
        "        controller_configs = suite.load_composite_controller_config(\n"
        "            controller=None, robot=base_robot\n"
        "        )\n"
        "        if controller is not None:\n"
        "            for part_cfg in controller_configs.get(\"body_parts\", {}).values():\n"
        "                part_cfg[\"type\"] = controller",
        label="env_wrapper controller_configs",
    )

    # Patch step() to guard use_camera_obs=False and call apply_sensor_noise
    old_step = """    def step(self, action):
        # print("=====STEP=====", self.noise)
        obs = self.env.step(action)
        if self.noise != 0:
            from PIL import Image
            img_array = obs[0]["agentview_image"]
            if img_array.dtype != np.uint8:
                img_array = (img_array * 255).astype(np.uint8)
            pil_image = Image.fromarray(img_array)
            if self.noise <= 10:
                blurred_array = motion_blur(pil_image, severity=self.noise)
            elif self.noise <= 20:
                blurred_array = gaussian_blur(pil_image, severity=self.noise-10)
                blurred_array = blurred_array.astype(np.uint8)
            elif self.noise <= 30:
                blurred_array = zoom_blur(pil_image, severity=self.noise-20)
                blurred_array = blurred_array.astype(np.uint8)
            elif self.noise <= 40:
                blurred_array = fog(pil_image, severity=self.noise-30)
                blurred_array = blurred_array.astype(np.uint8)
            elif self.noise <= 50:
                blurred_array = glass_blur(pil_image, severity=self.noise-40)
                blurred_array = blurred_array.astype(np.uint8)
            obs[0]["agentview_image"] = blurred_array
        return obs"""

    new_step = """    def step(self, action):
        obs = self.env.step(action)
        if self.noise != 0 and isinstance(obs[0], dict) and "agentview_image" in obs[0]:
            obs[0]["agentview_image"] = apply_sensor_noise(obs[0]["agentview_image"], self.noise)
        return obs"""
    tail = _replace_once(tail, old_step, new_step, label="env_wrapper step")

    # Patch reset() to use apply_sensor_noise
    old_reset = """        if self.noise != 0:
            if "agentview_image" in obs:
                from PIL import Image
                img_array = obs["agentview_image"]
                if img_array.dtype != np.uint8:
                    img_array = (img_array * 255).astype(np.uint8)
                pil_image = Image.fromarray(img_array)

                if self.noise <= 10:
                    blurred_array = motion_blur(pil_image, severity=self.noise)
                elif self.noise <= 20:
                    blurred_array = gaussian_blur(pil_image, severity=self.noise-10)
                    blurred_array = blurred_array.astype(np.uint8)
                elif self.noise <= 30:
                    blurred_array = zoom_blur(pil_image, severity=self.noise-20)
                    blurred_array = blurred_array.astype(np.uint8)
                elif self.noise <= 40:
                    blurred_array = fog(pil_image, severity=self.noise-30)
                    blurred_array = blurred_array.astype(np.uint8)
                elif self.noise <= 50:
                    blurred_array = glass_blur(pil_image, severity=self.noise-40)
                    blurred_array = blurred_array.astype(np.uint8)
                    

                obs["agentview_image"] = blurred_array"""

    new_reset = """        if self.noise != 0 and isinstance(obs, dict) and "agentview_image" in obs:
            obs["agentview_image"] = apply_sensor_noise(obs["agentview_image"], self.noise)"""
    tail = _replace_once(tail, old_reset, new_reset, label="env_wrapper reset")

    # Patch seed() for robosuite 1.5
    tail = _replace_once(
        tail,
        "    def seed(self, seed):\n        self.env.seed(seed)",
        "    def seed(self, seed):\n"
        "        if callable(getattr(self.env, \"seed\", None)):\n"
        "            self.env.seed(seed)\n"
        "            return\n"
        "        self.env.seed = seed\n"
        "        self.env.rng = np.random.default_rng(seed)",
        label="env_wrapper seed",
    )

    p.write_text(noise_section + "\n\n" + tail, encoding="utf-8")
    return True


def patch_top_pkg_init(root: Path) -> bool:
    """Ensure libero/__init__.py exists so LIBERO-plus is a regular package (PEP 420
    namespace packages lose to regular site-packages/libero/__init__.py even at sys.path[0])."""
    p = root / "libero/__init__.py"
    if p.is_file() and PATCH_MARKER in p.read_text(encoding="utf-8"):
        return False
    p.write_text(f"{PATCH_MARKER}\n", encoding="utf-8")
    return True


def apply_all(root: Path) -> dict[str, bool]:
    results = {
        "libero/__init__.py": patch_top_pkg_init(root),
        "libero/libero/__init__.py": patch_init_py(root),
        "libero/libero/benchmark/__init__.py": patch_benchmark_init(root),
        "libero/libero/envs/bddl_base_domain.py": patch_bddl_base_domain(root),
        "libero/libero/envs/robots/mounted_panda.py": patch_panda_file(
            root / "libero/libero/envs/robots/mounted_panda.py",
            ('"RethinkMount"', '"RethinkMount"'),
        ),
        "libero/libero/envs/robots/on_the_ground_panda.py": patch_panda_file(
            root / "libero/libero/envs/robots/on_the_ground_panda.py",
            ("None", '"NullBase"'),
        ),
        "libero/libero/envs/robots/__init__.py": patch_robots_init(root),
        "libero/libero/envs/objects/custom_objects.py": patch_custom_objects(root),
        "libero/libero/envs/env_wrapper.py": patch_env_wrapper(root),
    }
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch LIBERO-plus repo for robosuite 1.5.2 / PyTorch 2.7")
    ap.add_argument("repo_root", type=Path, help="Path to cloned LIBERO-plus directory")
    args = ap.parse_args()
    root = args.repo_root.resolve()
    if not (root / "libero/libero/envs/env_wrapper.py").is_file():
        raise SystemExit(f"Not a LIBERO-plus root: {root}")
    res = apply_all(root)
    print(json.dumps({"root": str(root), "patched": res}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
