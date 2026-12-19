"""One episode end to end through the real entry point (``simple_rua.harness.episode.main``), the real loop and
tool server, with a fake robot and a scripted model endpoint; then the run is scored."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pytest

from simple_rua import presets
from simple_rua.eval.runner import extract_record_from_dir, find_episode_dir
from simple_rua.eval.scoring import score_run
from simple_rua.harness import episode
from simple_rua.harness.loop.llm_client import ChatClient

from _harness_fakes import FakeEEFBackend, ScriptedEndpoint, tool_call

SCRIPT = [
    [tool_call("perceive")],
    [tool_call("move_to", xyz_cm=[60, -12, 5], point_dir=[0, 0, -1]), tool_call("gripper", action="close")],
    [tool_call("gripper", action="close")],
    [tool_call("move_to", xyz_cm=[48, 20, 10], path="line")],
    [tool_call("gripper", action="open")],
    [tool_call("finish", summary="the bowl is on the plate")],
]


@pytest.fixture()
def fake_episode(tmp_path, monkeypatch, capsys):
    endpoint = ScriptedEndpoint(SCRIPT)
    monkeypatch.setattr(episode, "_make_backend", lambda a, out_dir, **kw: FakeEEFBackend())
    monkeypatch.setattr(episode, "ChatClient", functools.partial(ChatClient, transport=endpoint.transport()))
    monkeypatch.setattr(episode, "_get_json", lambda url: {})
    ep = {"ep_id": "std__libero_spatial_t0__i11__r0", "suite": "libero_spatial", "base_suite": "libero_spatial",
          "task": "libero_spatial_t0", "task_id": 0, "init_state": 11, "replicate": 0, "perturbation": "none"}
    out = tmp_path / "episodes" / ep["ep_id"]
    argv = presets.release_episode_argv(task=ep["task"], init_state=11, replicate=0, out=out,
                                        vllm_url="http://model.invalid/v1", model="OneTN/Simple-RUA",
                                        sam3_url="http://sam3.invalid")
    rc = episode.main(argv)
    return rc, endpoint, ep, tmp_path, capsys.readouterr().out


def test_episode_runs_and_succeeds(fake_episode):
    rc, endpoint, ep, run_dir, stdout = fake_episode
    assert rc == 0
    line = json.loads(stdout.strip().splitlines()[-1])
    assert line["end"] == "finish" and line["success"] is True and line["turns"] == 6

    ep_dir = find_episode_dir(run_dir / "episodes" / ep["ep_id"])
    assert ep_dir is not None
    result = json.loads((ep_dir / "result.json").read_text())
    audit = json.loads((ep_dir / "strict_audit.json").read_text())
    assert result["strict_settled_success"] is True and audit["native_success"] is True and audit["strict_success"] is True
    assert audit["step_limit"] == 2800  # 10 x 280 for libero_spatial
    cfg = json.loads((ep_dir / "run_config.json").read_text())
    assert cfg["sensor_mode"] == "ideal" and cfg["auto_dual_collage"] and cfg["auto_agent_px"] == 512
    assert cfg["max_turns"] == 60 and cfg["budget_s"] == 1800 and cfg["context_budget"] == 131072

    rec = extract_record_from_dir(ep, ep_dir, 0, 1.0, line)
    assert rec["strict_success"] and rec["native_success"] and not rec["infra_error"] and rec["turns"] == 6


def test_requests_carry_the_release_settings(fake_episode):
    _, endpoint, ep, _, _ = fake_episode
    assert len(endpoint.requests) == 6
    first = endpoint.requests[0]
    assert first["model"] == "OneTN/Simple-RUA"
    assert (first["temperature"], first["top_p"], first["top_k"], first["max_tokens"]) == (1.0, 0.95, 20, 16384)
    assert first["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "xhigh"}
    assert first["tool_choice"] == "auto" and first["stream"] is False
    assert [t["function"]["name"] for t in first["tools"]][:3] == ["perceive", "zoom", "locate"]
    assert first["messages"][0]["role"] == "system" and first["messages"][1]["role"] == "user"
    seeds = [r["seed"] for r in endpoint.requests]
    assert seeds == [episode.per_request_seed(ep["task"], 11, 0, t) for t in range(1, 7)]
    assert len(set(seeds)) == 6
    # the second action of turn 2 was refused (one action per turn) and the model was told so
    tool_msgs = [m for m in endpoint.requests[2]["messages"] if m["role"] == "tool"]
    assert any("NOT_RUN" in json.dumps(m) for m in tool_msgs)


def test_scoring_the_fake_run(fake_episode):
    _, _, ep, run_dir, _ = fake_episode
    res = score_run([ep], run_dir)
    ov = res["overall"]
    assert ov["n"] == 1 and ov["valid"] == 1
    assert ov["native_pct"] == 100.0 and ov["strict_full_release_pct"] == 100.0
    assert ov["settled_10x_pct"] == 100.0 and ov["curve"]["1x"]["snr_pct"] == 100.0
    assert res["step_limits_seen"] == {"libero_spatial": {"2800": 1}}
