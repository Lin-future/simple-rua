"""The release recipe (configs/rupo.yaml) resolves to the values the release run used (CPU only)."""
from __future__ import annotations

import math

import pytest

from simple_rua.rl import config as rl_config
from simple_rua.rl.algo import entropy_guard

RECIPE = rl_config.load_yaml(rl_config.DEFAULT_RECIPE)

# Learning rates the trainer logged in the release run (stage, step within the stage, lr).
LOGGED_LR = [
    ("A", 1, 5e-07),
    ("A", 90, 1.5e-06),
    ("B", 1, 2.5e-07),
    ("B", 10, 9.783669675728695e-07),
    ("C", 1, 2.5e-07),
    ("C", 10, 9.851101321288536e-07),
    ("C", 20, 9.351552153529606e-07),
]


def test_stage_order_and_handoff() -> None:
    assert rl_config.stage_names(RECIPE) == ["A", "B", "C"]
    assert rl_config.stage_field(RECIPE, "A", "init") == "base"
    assert rl_config.stage_field(RECIPE, "B", "init") == {"stage": "A", "step": 90}
    assert rl_config.stage_field(RECIPE, "C", "init") == {"stage": "B", "step": 10}
    assert [rl_config.stage_field(RECIPE, s, "steps") for s in "ABC"] == [90, 10, 20]
    for s in "ABC":
        env = rl_config.resolve_stage(RECIPE, s)
        steps = rl_config.stage_field(RECIPE, s, "steps")
        # the hand-off checkpoint must be one the trainer writes
        assert steps % int(env["SAVE_CKPT_EVERY"]) == 0


@pytest.mark.parametrize(
    "stage,expected",
    [
        ("A", dict(RUPO_VARIANT="stage_ab", LR_SCHEDULE="constant", PROGRESS_TURN_LAMBDA="0.3", PROGRESS_TURN_CLIP="2.0",
                   FINISH_FP_PENALTY="-0.1", ENTROPY_ABS_THRESH="2.45", MAX_GRAD_NORM="1.0", VISUAL_LR_MULT="2.0",
                   SENSOR_MODE="R", MM_SERVING_OPTS="0", EXTRA_EPISODE_ARGS="--auto-dual-cam --auto-agent-px 256 --auto-wrist-px 320")),
        ("B", dict(RUPO_VARIANT="stage_ab", LR_SCHEDULE="cosine", LR_DECAY_STEPS="80", TURN2_MAX_TOKENS="8192",
                   ENTROPY_ABS_THRESH="1.55", MAX_GRAD_NORM="0.5", SENSOR_MODE="R")),
        ("C", dict(RUPO_VARIANT="stage_c", PROGRESS_TURN_LAMBDA="0.45", PROGRESS_TURN_CLIP="0.3", PROGRESS_TURN_BUDGET="50",
                   FINISH_FP_PENALTY="0.0", EMPTY_GRASP_TURN_PENALTY="0.08", GRASP_SLIP_TURN_PENALTY="0.12",
                   WRONG_GRASP_TURN_PENALTY="0.12", FIRST_GRASP_CLEAN_BONUS="0.1", CLEAN_GRASP_WIN_BONUS="0.15",
                   CAUSAL_PREV_TURN_FRAC="0.5", SENSOR_MODE="ideal", NO_WRIST_D405="1", MAX_SEQ_LEN="96000",
                   MM_SERVING_OPTS="1", TRAIN_SIM_WORKERS="32",
                   EXTRA_EPISODE_ARGS="--auto-dual-cam --auto-agent-px 512 --auto-wrist-px 512 --auto-dual-collage")),
    ],
)
def test_stage_values(stage: str, expected: dict[str, str]) -> None:
    env = rl_config.resolve_stage(RECIPE, stage)
    for k, v in expected.items():
        assert env[k] == v, f"stage {stage}: {k}={env[k]!r}, expected {v!r}"


def test_overrides_and_exports() -> None:
    env = rl_config.resolve_stage(RECIPE, "C", topology={"env": {"NNODES": 4}}, overrides=["LR=2e-6"])
    assert env["NNODES"] == "4" and env["LR"] == "2e-6"
    lines = rl_config.export_lines({"A": "x y"})
    assert lines == ["export A='x y'"]
    with pytest.raises(ValueError):
        rl_config.resolve_stage({"shared": {"trainer": {"LR": 1}}, "stages": {"X": {"trainer": {"LRR": 2}}}}, "X")


def _resume_multiplier(global_step: int, warmup: int) -> float:
    torch = pytest.importorskip("torch")  # noqa: F841  (the trainer module needs torch)
    from simple_rua.rl.actor.fsdp2_actor import compute_resume_lr_multiplier

    return compute_resume_lr_multiplier(
        global_step=global_step, resume_base_step=0, resume_warmup_steps=warmup, resumed_optimizer=False
    )


@pytest.mark.parametrize("stage,step,logged", LOGGED_LR)
def test_learning_rate_schedule_matches_release_logs(stage: str, step: int, logged: float) -> None:
    env = rl_config.resolve_stage(RECIPE, stage)
    global_step = step - 1  # weights-only hand-off: every stage restarts its step counter at 0
    lr = entropy_guard.scheduled_lr(
        global_step,
        float(env["LR"]),
        mode=env["LR_SCHEDULE"],
        lr_min=float(env["LR_MIN"]),
        decay_steps=int(env["LR_DECAY_STEPS"]),
        warmup_steps=int(env["LR_WARMUP_STEPS"]),
    )
    if rl_config.stage_field(RECIPE, stage, "init") != "base":
        lr *= _resume_multiplier(global_step, int(env["RESUME_WARMUP_STEPS"]))
    assert math.isclose(lr, logged, rel_tol=1e-12), f"stage {stage} step {step}: {lr!r} != {logged!r}"
