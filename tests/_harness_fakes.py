"""Test doubles: a fake robot with the release tool set and a scripted OpenAI-compatible endpoint (no simulator, no network)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from simple_rua.envs.libero import eval_strict as es
from simple_rua.harness.tools.fake_backend import FakeBackend


class FakeEEFBackend(FakeBackend):
    """FakeBackend with the release argument set (point_dir, close_dir, path, symmetric, frame, compliant, points).

    Success: object #2 was closed on, then released (the fake puts it on #3)."""

    def __init__(self, **kw: Any):
        super().__init__(**kw)
        self.first_success_step: int | None = None

    def locate(self, *, cam: str, x: float | None = None, y: float | None = None,
               points: list[float] | None = None) -> Any:
        if points:
            x, y = points[0], points[1]
        return super().locate(cam=cam, x=float(x or 0.0), y=float(y or 0.0))

    def move_to(self, *, xyz_cm: list[float], rpy_deg: list[float] | None = None, point_dir: Any = None,
                close_dir: Any = None, path: str | None = None, symmetric: bool | None = None,
                arm: str | None = None) -> Any:
        return super().move_to(xyz_cm=xyz_cm, rpy_deg=rpy_deg, arm=arm)

    def move_by(self, *, delta_xyz_cm: list[float] | None = None, delta_rpy_deg: list[float] | None = None,
                frame: str = "table", compliant: bool | None = None, arm: str | None = None) -> Any:
        return super().move_by(delta_xyz_cm=delta_xyz_cm, delta_rpy_deg=delta_rpy_deg, frame=frame, arm=arm)

    def gripper(self, *, action: str, arm: str | None = None) -> Any:
        rc = super().gripper(action=action, arm=arm)
        if action == "close":
            self.held_rec[arm or self.profile.default_arm] = "#2"
        if self._success() and self.first_success_step is None:
            self.first_success_step = self.steps_used
        return rc

    def judge_for_reward_only(self, *, strict_settle: bool = True) -> dict[str, Any]:
        audit = super().judge_for_reward_only(strict_settle=strict_settle)
        audit["first_success_step"] = self.first_success_step
        audit["strict_success"] = bool(es.strict_verdict(audit).get("strict_success"))
        return audit

    def gt_guard_stats(self) -> dict[str, int]:
        return {}


def tool_call(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "arguments": args}


class ScriptedEndpoint:
    """An httpx transport answering /chat/completions with one scripted reply per request."""

    def __init__(self, replies: list[list[dict[str, Any]]]):
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        calls = self.replies.pop(0) if self.replies else [tool_call("finish", summary="out of script")]
        turn = len(self.requests)
        msg = {
            "role": "assistant",
            "content": "",
            "reasoning_content": f"thinking about turn {turn}",
            "tool_calls": [
                {"id": f"call_{turn}_{i}", "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for i, c in enumerate(calls)
            ],
        }
        data = {
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 1000 * turn, "completion_tokens": 50,
                      "completion_tokens_details": {"reasoning_tokens": 30}},
        }
        return httpx.Response(200, json=data)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)
