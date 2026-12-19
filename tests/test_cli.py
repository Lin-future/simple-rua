"""The ``simple-rua`` command line and the episode's flags."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
import io

from simple_rua import cli, presets
from simple_rua.harness import episode

SRC = Path(__file__).resolve().parents[1] / "src"


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def test_help_runs_as_a_program():
    out = subprocess.run([sys.executable, "-m", "simple_rua.cli", "--help"], env=_env(), capture_output=True,
                         text=True, check=True).stdout
    for sub in ("run", "eval", "score", "check-env"):
        assert sub in out


@pytest.mark.parametrize("sub", ["run", "eval", "score", "check-env"])
def test_subcommand_help(sub, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([sub, "--help"])
    assert e.value.code == 0


def test_episode_help():
    out = subprocess.run([sys.executable, "-m", "simple_rua.harness.episode", "--help"], env=_env(),
                         capture_output=True, text=True, check=True).stdout
    assert "--auto-dual-collage" in out and "--step-budget" in out


def test_run_print_command_has_release_flags(capsys, tmp_path):
    assert cli.main(["run", "--task", "libero_10_t3", "--seed", "12", "--out", str(tmp_path), "--print-command",
                     "--llm-url", "http://model.invalid/v1", "--sam3-url", "http://sam3.invalid"]) == 0
    cmd = capsys.readouterr().out.split()
    a = episode.parse_args(cmd[cmd.index("simple_rua.harness.episode") + 1:])
    assert (a.task, a.seed, a.step_budget, a.max_turns, a.budget_s) == ("libero_10_t3", 12, 5200, 60, 1800.0)
    assert (a.max_tokens, a.max_images, a.context_budget, a.context_reserve) == (16384, 220, 131072, 16384)
    assert (a.temperature, a.top_p, a.top_k, a.chat_reasoning_effort) == (1.0, 0.95, 20, "xhigh")
    assert (a.sensor_mode, a.wrist_d405, a.strict_mode, a.render_backend, a.gpu) == ("ideal", False, True, "mesa", "cpu")
    assert (a.auto_dual_cam, a.auto_dual_collage, a.auto_agent_px, a.auto_wrist_px) == (True, True, 512, 512)
    assert a.request_timeout_s == 300 and a.vllm_url == "http://model.invalid/v1"


def test_plus_preset():
    assert presets.BENCHMARKS["liberoplus280"] == {"max_turns": 50, "budget_s": 1770}
    argv = presets.release_episode_argv(task="libero_goal_plus_t1", init_state=0, replicate=0, out="x",
                                        vllm_url="u", model="m", sam3_url="s", max_turns=50, budget_s=1770)
    a = episode.parse_args(argv)
    assert (a.max_turns, a.budget_s, a.step_budget) == (50, 1770.0, 3000)


def test_episode_parser_keeps_rollout_flags():
    """The training rollout passes these flags (with --sim-socket and --logprobs 1)."""
    a = episode.parse_args([
        "--task", "libero_goal_t1", "--seed", "3", "--replicate", "2", "--out", "/x", "--gpu", "cpu",
        "--sam3-url", "http://s", "--api", "chat", "--vllm-url", "http://p/v1", "--model", "m",
        "--chat-reasoning-effort", "xhigh", "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20",
        "--max-turns", "60", "--max-tokens", "16384", "--max-images", "220", "--context-budget", "131072",
        "--context-reserve", "16384", "--step-budget", "3000", "--request-timeout-s", "300", "--budget-s", "1800",
        "--sensor-mode", "R", "--wrist-d405", "--render-backend", "mesa", "--strict-mode", "--logprobs", "1",
        "--save-pictures", "0", "--sim-socket", "/tmp/s.sock", "--auto-dual-cam", "--auto-agent-px", "512",
        "--auto-wrist-px", "512", "--auto-dual-collage",
    ])
    assert a.logprobs == 1 and a.sim_socket == "/tmp/s.sock" and a.wrist_d405 and a.sensor_mode == "R"


def test_dual_camera_collage_geometry():
    rng = np.random.default_rng(0)
    agent = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    wrist = rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)
    im = episode._build_dual_cam_collage(agent, wrist, agent_px=512, wrist_px=512)
    assert (im.width, im.height) == (1024, 544)
    png = Image.open(io.BytesIO(im.png_bytes))
    assert png.size == (1024, 544)
    arr = np.asarray(png.convert("RGB"))
    assert (arr[32:, 511:513] == 24).all()  # 2-px seam
    assert (arr[40:, 600:1000] == wrist[8:, 88:488]).all()  # the wrist panel is copied unchanged at 512 px
