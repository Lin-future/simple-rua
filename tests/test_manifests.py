"""The episode lists: sizes, unique ids, held-out slice, and that build_episodes.py reproduces them."""

from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from simple_rua.eval.runner import load_manifest

EPISODES = Path(__file__).resolve().parents[1] / "episodes"
SIZES = {"libero2000.jsonl": 2000, "liberopro1590.jsonl": 1590, "liberoplus280.jsonl": 280, "heldout240.jsonl": 240}
FIELDS = {"ep_id", "split", "group", "category", "base_suite", "perturbation", "suite", "task", "task_id",
          "init_state", "replicate"}


@pytest.mark.parametrize("name, n", SIZES.items())
def test_size_ids_fields(name, n):
    eps = load_manifest(EPISODES / name)
    assert len(eps) == n
    assert len({e["ep_id"] for e in eps}) == n
    for e in eps:
        assert FIELDS <= set(e)
        assert e["task"] == f"{e['suite']}_t{e['task_id']}"
        assert e["base_suite"] in ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def test_libero2000_layout():
    eps = load_manifest(EPISODES / "libero2000.jsonl")
    assert Counter(e["suite"] for e in eps) == {s: 500 for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")}
    assert {e["init_state"] for e in eps} == set(range(50))


def test_heldout_is_inits_11_to_16_of_libero2000():
    l2k = {e["ep_id"]: e for e in load_manifest(EPISODES / "libero2000.jsonl")}
    held = load_manifest(EPISODES / "heldout240.jsonl")
    assert all(l2k.get(e["ep_id"]) == e for e in held)
    assert {e["init_state"] for e in held} == set(range(11, 17))
    assert len({e["task"] for e in held}) == 40


def test_liberopro_layout():
    eps = load_manifest(EPISODES / "liberopro1590.jsonl")
    assert Counter(e["perturbation"] for e in eps) == {"lan": 400, "object": 390, "swap": 400, "task": 400}
    assert "libero_10_object_t4" not in {e["task"] for e in eps}
    assert sum(e["is_bad_task"] for e in eps) == 96


def test_liberoplus_layout():
    eps = load_manifest(EPISODES / "liberoplus280.jsonl")
    assert Counter(e["perturbation"] for e in eps) == {p: 40 for p in (
        "background", "camera", "language", "light", "layout", "robot_init", "sensor_noise")}
    assert Counter(e["base_suite"] for e in eps) == {s: 70 for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")}
    assert sum(e["in_lplus70"] for e in eps) == 70
    assert {e["init_state"] for e in eps} == {0}
    assert all(e["suite"].endswith("_plus") for e in eps)


def test_build_script_reproduces_the_files():
    spec = importlib.util.spec_from_file_location("build_episodes", EPISODES / "build_episodes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, rows in mod.build().items():
        assert (EPISODES / name).read_text(encoding="utf-8") == mod.dumps(rows), name
