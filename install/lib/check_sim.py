#!/usr/bin/env python3
"""Check a simulator install: imports, suites, one headless frame, versions.

    python install/lib/check_sim.py --target libero        # the four LIBERO suites (through liberopro)
    python install/lib/check_sim.py --target libero_pro    # + the 16 LIBERO-PRO suites
    python install/lib/check_sim.py --target libero_plus --plus-root DIR

The frame is rendered in a child process per backend, because MUJOCO_GL must be set before MuJoCo
is imported: `--backend auto` tries EGL (GPU) first and then OSMesa (CPU). Exit code 0 means every
check passed and at least one backend rendered a non-blank frame.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from importlib import metadata

BASE_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PRO_SUITES = tuple(f"{b}_{p}" for b in BASE_SUITES for p in ("lan", "object", "swap", "task"))
# Empty upstream and left out of the 1590-episode LIBERO-PRO list (see third_party/libero_pro/UPSTREAM).
KNOWN_EMPTY = {("libero_10_object", 4)}
RENDER_ENV = {
    "egl": {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"},
    "osmesa": {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"},
}


def versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for dist in ("mujoco", "robosuite", "numpy", "torch", "gym", "bddl", "PyOpenGL",
                 "rpent-libero", "rpent-liberopro"):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = "-"
    return out


def check_suites(target: str) -> tuple[bool, list[str]]:
    """Every expected suite is registered and every task has init states (except KNOWN_EMPTY)."""
    lines, ok = [], True
    if target == "libero_plus":
        from libero.libero import benchmark  # the LIBERO-Plus checkout, put first on sys.path by main()

        suites = benchmark.get_benchmark_dict()
        for name in BASE_SUITES:
            if name not in suites:
                ok = False
                lines.append(f"FAIL suite {name} not registered")
                continue
            s = suites[name]()
            lines.append(f"ok   {name}: {s.n_tasks} tasks")
        return ok, lines

    from liberopro.liberopro import benchmark

    suites = benchmark.get_benchmark_dict()
    names = BASE_SUITES + (PRO_SUITES if target == "libero_pro" else ())
    for name in names:
        if name not in suites:
            ok = False
            lines.append(f"FAIL suite {name} not registered")
            continue
        s = suites[name]()
        empty = []
        for i in range(s.n_tasks):
            try:
                n = len(s.get_task_init_states(i))
            except Exception:  # noqa: BLE001
                n = 0
            if n == 0:
                empty.append(i)
        bad = [i for i in empty if (name, i) not in KNOWN_EMPTY]
        ok &= not bad
        note = f", no init states: tasks {empty}" if empty else ""
        lines.append(f"{'FAIL' if bad else 'ok  '} {name}: {s.n_tasks} tasks{note}")
    return ok, lines


def render_child(target: str, plus_root: str | None, size: int, save: str | None) -> dict:
    """Runs in the child: build task 0 of libero_spatial, load its first init state, grab one frame."""
    import numpy as np

    t0 = time.time()
    if target == "libero_plus":
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
    else:
        from liberopro.liberopro import benchmark, get_libero_path
        from liberopro.liberopro.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=size, camera_widths=size)
    try:
        env.seed(0)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(0)[0])
        img = np.asarray(obs["agentview_image"])
    finally:
        env.close()
    if save:
        from PIL import Image

        Image.fromarray(img[::-1].copy()).save(save)
    return {"ok": bool(img.size and img.std() > 1.0), "shape": list(img.shape),
            "mean": round(float(img.mean()), 2), "std": round(float(img.std()), 2),
            "task": task.language, "seconds": round(time.time() - t0, 1), "saved": save}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", choices=("libero", "libero_pro", "libero_plus"), default="libero_pro")
    ap.add_argument("--plus-root", default=os.environ.get("SIMPLE_RUA_LIBERO_PLUS_ROOT"),
                    help="LIBERO-Plus checkout (default $SIMPLE_RUA_LIBERO_PLUS_ROOT)")
    ap.add_argument("--backend", choices=("auto", "egl", "osmesa"), default="auto")
    ap.add_argument("--size", type=int, default=256, help="frame side in pixels")
    ap.add_argument("--save", default=None, help="write the frame to this PNG")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if a.target == "libero_plus":
        if not a.plus_root or not os.path.isfile(os.path.join(a.plus_root, "libero", "libero", "__init__.py")):
            print(f"FAIL LIBERO-Plus root not found: {a.plus_root!r} (set SIMPLE_RUA_LIBERO_PLUS_ROOT)")
            return 1
        sys.path.insert(0, os.path.abspath(a.plus_root))
        os.environ["SIMPLE_RUA_LIBERO_PLUS_ROOT"] = os.path.abspath(a.plus_root)

    if a.child:
        print(json.dumps(render_child(a.target, a.plus_root, a.size, a.save)))
        return 0

    print("versions: " + "  ".join(f"{k} {v}" for k, v in versions().items()))
    ok = True
    for mod in (("libero", "liberopro") if a.target != "libero_plus" else ("libero",)):
        try:
            m = __import__(mod)
            print(f"ok   import {mod}  ({os.path.dirname(m.__file__ or '')})")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"FAIL import {mod}: {type(exc).__name__}: {exc}")
    if not ok:
        return 1
    suites_ok, lines = check_suites(a.target)
    print("\n".join(lines))

    rendered = False
    for backend in (("egl", "osmesa") if a.backend == "auto" else (a.backend,)):
        env = dict(os.environ, **RENDER_ENV[backend])
        if backend == "egl" and os.environ.get("SIMPLE_RUA_RENDER", "").lower() == "mesa-egl":
            # the evaluation's CPU EGL setup (src/simple_rua/eval/runner.py episode_env)
            env.update(CUDA_VISIBLE_DEVICES="", MUJOCO_EGL_DEVICE_ID="0", LIBGL_ALWAYS_SOFTWARE="1",
                       GALLIUM_DRIVER="llvmpipe")
            egl_file = os.environ.get("SIMPLE_RUA_EGL_ENV", "")
            if egl_file and os.path.isfile(egl_file):
                with open(egl_file, encoding="utf-8") as fh:
                    for key, val in json.load(fh).items():
                        old = env.get(key)
                        env[key] = f"{val}:{old}" if key == "LD_LIBRARY_PATH" and old else str(val)
        cmd = [sys.executable, os.path.abspath(__file__), "--child", "--target", a.target, "--size", str(a.size)]
        if a.plus_root:
            cmd += ["--plus-root", a.plus_root]
        if a.save:
            cmd += ["--save", a.save]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
        result = None
        for line in reversed(proc.stdout.strip().splitlines()):
            if line.startswith("{"):
                result = json.loads(line)
                break
        if proc.returncode == 0 and result and result["ok"]:
            print(f"ok   render {backend}: {result['shape']} mean {result['mean']} std {result['std']} "
                  f"in {result['seconds']} s, task '{result['task']}'" + (f", saved {a.save}" if a.save else ""))
            rendered = True
            break
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        print(f"{'warn' if a.backend == 'auto' else 'FAIL'} render {backend}: "
              + (f"blank frame {result}" if result else " | ".join(tail)))
    if not rendered:
        print("FAIL no backend rendered a frame (see install/README.md: system packages for EGL / OSMesa)")
    good = ok and suites_ok and rendered
    print("check: " + ("PASSED" if good else "FAILED"))
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
