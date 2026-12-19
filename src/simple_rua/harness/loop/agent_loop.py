"""Agent loop (layer 4).

* One linear, append-only message list is the trajectory: system (contract prompt) + opening user message
  (task + automatic opening perceive), then per turn exactly ONE model request and its observations.  Earlier
  messages are never edited, trimmed or re-ordered; the assistant message keeps the reply verbatim (content,
  ``reasoning_content``, tool_calls as returned).
* Tool results: one ``tool`` message per call (text only), then ONE user message ``Attached image(s) from tool
  result:`` + all images of the turn (``contract.format_tool_turn_messages``).  Never images in assistant messages.
* A text-only reply gets the fixed line ``No action was taken.`` (budgets are never shown); two text-only replies in a row end
  the episode (``no_tool_call``).  ``finish_reason == "length"`` ends it (``turn_truncated``).
* Before each request: wall clock (``timeout``), then the context budget: last request's prompt + completion tokens
  + an estimate of the messages added since + the reserve (default: max_tokens) must fit ``context_budget``, and the
  image count must not exceed ``max_images`` (else ``context_budget``).
* Infra errors (endpoint down, LoRA 404, 5xx after the client's bounded retry of the same request, simulator crash)
  end the episode with ``infra_error``; such episodes are excluded from training.
* No hidden injections, no repair calls, no continuations, no auxiliary model calls.  After the end the simulator
  judge is read for the reward only (``outcome.judge``); it never enters the messages.
"""

from __future__ import annotations

import base64
import json
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from simple_rua.harness.loop.llm_client import LLMDeadline, LLMInfraError, LLMReply
from simple_rua.harness.tools.tool_server import ToolServer, parse_tool_call
from simple_rua.harness.types import EndReason

CHARS_PER_TOKEN = 1.8  # conservative for numeric receipts (measured on full-history episodes)


def image_tokens(width: int, height: int) -> int:
    """Qwen3.8 vision tokens: one per 32x32 px (512^2 -> 256) + the vision start/end markers."""
    return math.ceil(width / 32) * math.ceil(height / 32) + 2


def _png_size(url: str) -> tuple[int, int]:
    try:
        head = base64.b64decode(url.split(",", 1)[1][:44])
        return struct.unpack(">II", head[16:24])
    except Exception:  # noqa: BLE001  not a base64 PNG: assume a full 512^2 view
        return 512, 512


def estimate_tokens(msg: dict) -> tuple[int, int]:
    """(token estimate, image count) of one message (only used for the context-budget check)."""
    content = msg.get("content")
    chars, toks, n_img = 0, 0, 0
    for part in ([{"type": "text", "text": content}] if isinstance(content, str) else content or []):
        if part.get("type") == "text":
            chars += len(part.get("text") or "")
        elif part.get("type") == "image_url":
            iu = part["image_url"]
            toks += image_tokens(*_png_size(iu["url"] if isinstance(iu, dict) else iu))
            n_img += 1
    chars += len(msg.get("reasoning_content") or "") + len(json.dumps(msg.get("tool_calls") or []))
    return toks + int(chars / CHARS_PER_TOKEN) + 8, n_img


@dataclass
class Outcome:
    end_reason: EndReason
    end_detail: str = ""
    infra_cause: str | None = None  # "endpoint" | "backend" for infra_error
    turns: int = 0
    messages: list = field(default_factory=list)
    per_turn: list = field(default_factory=list)
    tokens: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0})
    tito: dict = field(default_factory=lambda: {"checked": 0, "prefix_ok": 0, "breaks": [], "ids_missing": 0})
    images_sent: int = 0
    judge: dict | None = None
    judge_error: str | None = None
    seconds: float = 0.0
    open_s: float = 0.0


class AgentLoop:
    def __init__(self, server: ToolServer, llm: Any, *, max_turns: int = 30, context_budget: int = 65536,
                 context_reserve: int | None = None, max_images: int = 160, budget_s: float = 10800.0,
                 event: Callable[[dict], None] | None = None, on_reply: Callable[[int, LLMReply], None] | None = None,
                 strict_settle: bool = True, clock: Callable[[], float] = time.monotonic):
        self.server, self.llm, self.contract = server, llm, server.contract
        self.max_turns, self.context_budget, self.max_images = int(max_turns), int(context_budget), int(max_images)
        self.reserve = int(context_reserve if context_reserve is not None else llm.max_tokens)
        self.budget_s, self.strict_settle, self.clock = float(budget_s), bool(strict_settle), clock
        self.event = event or (lambda ev: None)
        self.on_reply = on_reply or (lambda turn, r: None)
        server.max_turns = self.max_turns

    # ------------------------------------------------------------------------------------------ the episode
    def run(self, task: str, seed: int, *, step_budget: int | None = None) -> Outcome:
        t0 = self.clock()
        out = Outcome(EndReason.TURN_LIMIT)
        self._prev_ids = None
        try:
            obs = self.server.reset(task, seed, step_budget=step_budget)
        except Exception as exc:  # noqa: BLE001
            return self._finish(out, EndReason.INFRA_ERROR, f"reset: {type(exc).__name__}: {exc}"[:500], t0,
                                cause="backend", judge=False)
        out.open_s = round(self.clock() - t0, 2)
        msgs = out.messages
        msgs += [{"role": "system", "content": self.contract.system_prompt},
                 self.contract.opening_message(obs)]
        self.event({"kind": "verbs_start", "version": "simple_rua.loop/v1", "tools": self.contract.tool_names,
                    "tier": self.contract.tier, "camera_notes": obs.camera_notes, "hand_lines": obs.hand_lines,
                    "contract": self.contract.hashes(), "step_budget": obs.step_budget, "instruction": obs.instruction,
                    "opening": {"receipt": {"ok": True, "code": "DONE", "verb": "perceive", "steps": 0, "auto": True},
                                "images": len(obs.images), "objects": len(obs.objects)}})
        known_tokens, est_from = 0, 0  # prompt+completion of the last request; messages after index est_from are new
        prev_text_only = False
        for turn in range(1, self.max_turns + 1):
            if self.clock() - t0 > self.budget_s:
                return self._finish(out, EndReason.TIMEOUT, f"wall clock over {self.budget_s:.0f}s", t0)
            est = known_tokens + sum(estimate_tokens(m)[0] for m in msgs[est_from:])
            n_img = sum(estimate_tokens(m)[1] for m in msgs)
            if est + self.reserve > self.context_budget or n_img > self.max_images:
                why = (f"estimated prompt {est} + reserve {self.reserve} > {self.context_budget}"
                       if n_img <= self.max_images else f"image_limit: {n_img} images > {self.max_images}")
                return self._finish(out, EndReason.CONTEXT_BUDGET, why, t0)
            self.event({"kind": "llm_request", **self.llm.request_meta(turn), "n_messages": len(msgs),
                        "prompt_estimate": est, "images": n_img})
            try:
                r = self.llm.chat(msgs, self.contract.tools, turn=turn,
                                  deadline=time.monotonic() + max(1.0, self.budget_s - (self.clock() - t0)))
            except LLMInfraError as exc:
                self.event({"kind": "request", "turn": turn, "status": exc.status, "error": str(exc)[:500]})
                if isinstance(exc, LLMDeadline):
                    return self._finish(out, EndReason.TIMEOUT, f"wall clock: {exc}"[:500], t0)
                return self._finish(out, EndReason.INFRA_ERROR, f"endpoint: {exc}"[:500], t0, cause="endpoint")
            out.turns = turn
            out.images_sent = n_img
            self._account(out, turn, r)
            assistant: dict[str, Any] = {"role": "assistant", "content": r.content}
            if r.reasoning:
                assistant["reasoning_content"] = r.reasoning
            if r.tool_calls:
                assistant["tool_calls"] = r.tool_calls
            assistant.update(r.private)
            msgs.append(assistant)
            known_tokens = r.usage["prompt_tokens"] + r.usage["completion_tokens"]
            est_from = len(msgs)
            rec = {"turn": turn, "finish_reason": r.finish_reason, "prompt_tokens": r.usage["prompt_tokens"],
                   "completion_tokens": r.usage["completion_tokens"], "reasoning_tokens": r.usage["reasoning_tokens"],
                   "cached_tokens": r.usage["cached_tokens"], "calls": [c["function"]["name"] for c in r.tool_calls],
                   "no_tool_call": not r.tool_calls, "seconds": round(r.seconds, 2), "attempts": r.attempts}
            out.per_turn.append(rec)
            if r.finish_reason == "length":
                self.event({"kind": "turn", **rec, "end": "turn_truncated"})
                return self._finish(out, EndReason.TURN_TRUNCATED, "the reply hit max_tokens", t0)
            if not r.tool_calls:
                if prev_text_only:
                    self.event({"kind": "turn", **rec, "end": "no_tool_call"})
                    return self._finish(out, EndReason.NO_TOOL_CALL, "two text-only replies in a row", t0)
                prev_text_only = True
                msgs.append({"role": "user", "content": self.contract.line("no_action")})
                self.event({"kind": "turn", **rec, "steps_left": self.server.steps_left()})
                continue
            prev_text_only = False
            specs = [parse_tool_call(tc) for tc in r.tool_calls]
            receipts = self.server.run_turn(turn, specs)
            for c in self.server.last_records:
                self.event({"kind": "fc_call", **c})
            if self.server.infra_error:
                self.event({"kind": "turn", **rec, "end": "infra_error"})
                return self._finish(out, EndReason.INFRA_ERROR, self.server.infra_error, t0, cause="backend")
            msgs += self.contract.tool_turn_messages([(s.call_id, rc) for s, rc in zip(specs, receipts)])
            rec.update(steps_left=self.server.steps_left(), steps_used=self.server.steps_used())
            self.event({"kind": "turn", **rec})
            if self.server.done:
                return self._finish(out, self.server.end_reason or EndReason.FINISH, self.server.end_detail, t0)
        return self._finish(out, EndReason.TURN_LIMIT, f"{self.max_turns} turns used", t0)

    # ------------------------------------------------------------------------------------------ helpers
    def _account(self, out: Outcome, turn: int, r: LLMReply) -> None:
        """Token totals, the client-side token-in/token-out exactness check, and the request / reply events."""
        for k in ("prompt", "completion", "cached", "reasoning"):
            out.tokens[k] += int(r.usage.get(f"{k}_tokens") or 0)
        tito, prev = out.tito, getattr(self, "_prev_ids", None)
        ids_ok = r.prompt_token_ids is not None and r.completion_token_ids is not None
        prefix = None
        if not ids_ok:
            tito["ids_missing"] += 1
        elif prev is not None:
            want = prev[0] + prev[1]
            got = list(r.prompt_token_ids[:len(want)])
            prefix = got == want
            tito["checked"] += 1
            tito["prefix_ok"] += int(prefix)
            if not prefix:
                diff = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                tito["breaks"].append({"turn": turn, "first_diff": diff, "prev_len": len(want),
                                       "prompt_len": len(r.prompt_token_ids)})
        self._prev_ids = (list(r.prompt_token_ids), list(r.completion_token_ids)) if ids_ok else None
        self.event({"kind": "request", "turn": turn, "status": 200, "attempts": r.attempts,
                    "seconds": round(r.seconds, 2), "bytes": r.request_bytes, "body_sha256": r.request_sha256,
                    "usage": r.usage, "finish_reason": r.finish_reason, "tito_prefix_ok": prefix,
                    "prompt_ids": len(r.prompt_token_ids or []), "completion_ids": len(r.completion_token_ids or [])})
        self.event({"kind": "reply", "turn": turn, "text": r.content, "reasoning": r.reasoning,
                    "calls": [c["function"]["name"] for c in r.tool_calls], "tool_calls": r.tool_calls,
                    "finish_reason": r.finish_reason, "usage": r.usage})
        self.on_reply(turn, r)

    def _finish(self, out: Outcome, reason: EndReason, detail: str, t0: float, *, cause: str | None = None,
                judge: bool = True) -> Outcome:
        out.end_reason, out.end_detail, out.infra_cause = reason, detail, cause
        if judge and reason != EndReason.INFRA_ERROR:  # reward only; never appended to the messages
            try:
                out.judge = dict(self.server.backend.judge_for_reward_only(strict_settle=self.strict_settle))
            except Exception as exc:  # noqa: BLE001
                out.judge_error = f"strict_audit: {type(exc).__name__}: {exc}"[:500]
        out.seconds = round(self.clock() - t0, 2)
        self.event({"kind": "end", "end": reason.value, "detail": detail, "infra_cause": cause, "turns": out.turns,
                    "tokens": out.tokens, "tito": {k: v for k, v in out.tito.items() if k != "breaks"},
                    "tito_breaks": out.tito["breaks"][:20], "seconds": out.seconds})
        return out
