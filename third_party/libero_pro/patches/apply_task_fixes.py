#!/usr/bin/env python3
"""Install the init states of the three LIBERO-PRO tasks that ship with none (see ../UPSTREAM).

Run it on a LIBERO-PRO checkout (RLinf/LIBERO-PRO @ d1e11fb) after `git apply
0001-task-suites-goal-and.patch` and before `pip install`:

    python apply_task_fixes.py <LIBERO-PRO checkout>          # write the files
    python apply_task_fixes.py <LIBERO-PRO checkout> --check  # only verify, exit 1 if not fixed

The states are kept here as plain .npy arrays (no pickle) and written in the format the package
reads (torch.save of a float64 numpy array, loaded with torch.load(weights_only=False)).
Running it twice changes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = Path("liberopro/liberopro")

# relative init-file path -> (shape, sha256 of the array's float64 C-order bytes)
FIXES = {
    "libero_10_task/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.pruned_init":
        ((50, 47), "309ad82cd4b28ba000ef50cea419492b08fd384801537a20dcc93ca01f153f64"),
    "libero_spatial_task/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate.pruned_init":
        ((50, 92), "b0c1910d37452d743f219377c8b421ec7e9093635a74a709cc902df2f20d14bd"),
    "libero_spatial_task/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate.pruned_init":
        ((50, 92), "13d17cdaf97dedc3bdd2689bb6ae14119f9add4852057333f524c17c75e2afa1"),
}
GOAL_FIXED = {
    "libero_10_task/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.bddl":
        "(And (Turnon flat_stove_1) (On chefmate_8_frypan_1 flat_stove_1_cook_region))",
    "libero_spatial_task/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate.bddl":
        "(And (On akita_black_bowl_2 plate_1))",
    "libero_spatial_task/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate.bddl":
        "(And (On akita_black_bowl_2 plate_1))",
}


def array_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def load_states(path: Path) -> np.ndarray | None:
    import torch

    try:
        a = torch.load(str(path), weights_only=False)
    except Exception:  # noqa: BLE001
        return None
    return np.asarray(a) if a is not None else None


def check(root: Path) -> list[str]:
    problems = []
    for rel, goal in GOAL_FIXED.items():
        p = root / PKG / "bddl_files" / rel
        if goal not in p.read_text(encoding="utf-8"):
            problems.append(f"goal not fixed: {p}")
    for rel, (shape, sha) in FIXES.items():
        p = root / PKG / "init_files" / rel
        a = load_states(p)
        if a is None or a.shape != shape or array_sha(a) != sha:
            problems.append(f"init states not fixed: {p}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo_root", type=Path, help="LIBERO-PRO checkout (the folder holding liberopro/)")
    ap.add_argument("--check", action="store_true", help="only verify; exit 1 if a fix is missing")
    a = ap.parse_args(argv)
    root = a.repo_root.expanduser().resolve()
    if not (root / PKG / "init_files").is_dir():
        print(f"not a LIBERO-PRO checkout: {root}", file=sys.stderr)
        return 2
    if not a.check:
        import torch

        for rel, (shape, sha) in FIXES.items():
            src = HERE / "init_states" / f"{rel}.npy"
            states = np.load(src, allow_pickle=False)
            if states.shape != shape or array_sha(states) != sha:
                print(f"corrupt patch file: {src}", file=sys.stderr)
                return 2
            dst = root / PKG / "init_files" / rel
            cur = load_states(dst)
            if cur is not None and cur.shape == shape and array_sha(cur) == sha:
                continue
            torch.save(np.ascontiguousarray(states, dtype=np.float64), str(dst))
            print(f"wrote {shape[0]} init states: {dst.relative_to(root)}")
    problems = check(root)
    for p in problems:
        print(p, file=sys.stderr)
    if not problems:
        print("LIBERO-PRO task fixes: ok (3 goals, 3 init-state files)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
