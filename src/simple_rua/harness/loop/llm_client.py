"""Model client of the loop: exactly one HTTP request per turn (plus a bounded retry of the SAME bytes on transport
errors / 5xx / 429).

:class:`ChatClient` -- OpenAI Chat Completions (vLLM / SGLang).  Non-streamed (nothing is ever cut by a disconnect),
``tools`` on every request, ``return_token_ids`` (prompt + completion ids recorded per turn), explicit sampling + the
frozen per-request seed, ``chat_template_kwargs = {"enable_thinking": True, "reasoning_effort": effort}``.  Earlier
thinking goes back on each assistant message as ``reasoning_content`` (``reasoning_key``).

The API key is never printed, logged or written (error texts are redacted).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx


class LLMInfraError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class LLMDeadline(LLMInfraError):
    """The episode's wall-clock budget ran out before the model answered (the loop ends with ``timeout``)."""


@dataclass
class LLMReply:
    content: str
    reasoning: str | None
    tool_calls: list  # chat format: [{"id", "type": "function", "function": {"name", "arguments"}}]
    finish_reason: str | None
    usage: dict  # prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens
    prompt_token_ids: list | None = None
    completion_token_ids: list | None = None
    logprobs: list | None = None
    attempts: int = 1
    seconds: float = 0.0
    request_sha256: str = ""
    request_bytes: int = 0
    raw: dict = field(default_factory=dict)
    private: dict = field(default_factory=dict)  # "_"-prefixed fields kept on the assistant message for this API


def dumps(obj: Any) -> str:
    """The one serialization of every request body (stable key order = insertion order)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class _Base:
    api = ""

    def __init__(self, url: str, model: str, *, api_key: str, max_tokens: int, timeout_s: float, retries: int,
                 transport: Any = None):
        self.url, self.model, self.max_tokens, self.retries = url, model, int(max_tokens), int(retries)
        self._key = api_key or ""
        self.sleep: Callable[[float], None] = time.sleep
        self._http = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=30.0), trust_env=False,  # never a proxy
                                  transport=transport)

    def _redact(self, text: str) -> str:
        return text.replace(self._key, "<key>") if len(self._key) >= 8 else text

    def _post(self, body: dict, deadline: float | None) -> tuple[dict, int, float, str, int]:
        payload = dumps(body).encode("utf-8")
        sha = hashlib.sha256(payload).hexdigest()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key or 'EMPTY'}"}
        t0, last, status = time.monotonic(), "", None
        for attempt in range(1, self.retries + 2):
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 1.0:
                raise LLMDeadline(f"out of time before the model answered (last: {last})", status)
            try:
                status, data, text = self._send(payload, headers, None if left is None else max(1.0, left))
            except httpx.TransportError as exc:
                last, status = self._redact(f"{type(exc).__name__}: {exc}")[:300], None
            else:
                if status == 200 and isinstance(data, dict):
                    return data, attempt, time.monotonic() - t0, sha, len(payload)
                last = self._redact(f"HTTP {status}: {text}")[:300]
                if status not in (200, 429) and status < 500:  # 400/401/404 (e.g. LoRA not loaded): no retry
                    raise LLMInfraError(last, status)
            if attempt <= self.retries:
                self.sleep(min(30.0, 2.0 * 2 ** (attempt - 1)))
        raise LLMInfraError(f"gave up after {self.retries + 1} attempts; last: {last}", status)

    def close(self) -> None:
        self._http.close()


class ChatClient(_Base):
    api = "chat"

    def __init__(self, base_url: str, model: str, *, api_key: str = "EMPTY", effort: str = "medium",
                 temperature: float = 1.0, top_p: float = 0.95, top_k: int = 20, max_tokens: int = 8192,
                 seed_fn: Callable[[int], int] | None = None, logprobs: bool = False,
                 reasoning_key: str = "reasoning_content", timeout_s: float = 900.0, retries: int = 2,
                 transport: Any = None):
        super().__init__(base_url.rstrip("/") + "/chat/completions", model, api_key=api_key, max_tokens=max_tokens,
                         timeout_s=timeout_s, retries=retries, transport=transport)
        self.base_url, self.effort, self.seed_fn = base_url.rstrip("/"), effort, seed_fn
        self.sampling = {"temperature": float(temperature), "top_p": float(top_p), "top_k": int(top_k)}
        self.logprobs, self.reasoning_key = bool(logprobs), reasoning_key

    def _wire(self, m: dict) -> dict:
        return {(self.reasoning_key if k == "reasoning_content" else k): v for k, v in m.items() if k[:1] != "_"}

    def request_body(self, messages: list[dict], tools: list[dict], *, turn: int) -> dict:
        body: dict[str, Any] = {"model": self.model, "messages": [self._wire(m) for m in messages], "tools": tools,
                                "tool_choice": "auto", "max_tokens": self.max_tokens, **self.sampling}
        if self.seed_fn is not None:
            body["seed"] = int(self.seed_fn(turn))
        body["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": self.effort}
        body["return_token_ids"] = True
        if self.logprobs:
            body["logprobs"], body["top_logprobs"] = True, 0
        body["stream"] = False
        return body

    def request_meta(self, turn: int) -> dict:
        """Fields of the per-request event (``llm_request`` in events.jsonl)."""
        return {"request_index": turn, "seed": None if self.seed_fn is None else int(self.seed_fn(turn)),
                **self.sampling, "max_tokens": self.max_tokens,
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": self.effort},
                "stream": False, "return_token_ids": True}

    def _send(self, payload: bytes, headers: dict, timeout: float | None):
        r = self._http.post(self.url, content=payload, headers=headers,
                            timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout)
        if r.status_code != 200:
            return r.status_code, None, r.text[:300]
        try:
            return 200, r.json(), ""
        except ValueError:
            return 200, None, f"unparseable answer: {r.text[:200]}"

    def chat(self, messages: list[dict], tools: list[dict], *, turn: int, deadline: float | None = None) -> LLMReply:
        data, attempts, secs, sha, nbytes = self._post(self.request_body(messages, tools, turn=turn), deadline)
        ch = (data.get("choices") or [None])[0]
        if not isinstance(ch, dict):
            raise LLMInfraError(f"answer without choices: {dumps(data)[:200]}", 200)
        msg = ch.get("message") or {}
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            calls.append({"id": str(tc.get("id") or f"call_{turn}_{i}"), "type": "function",
                          "function": {"name": str(fn.get("name") or ""),
                                       "arguments": args if isinstance(args, str) else dumps(args or {})}})
        u = data.get("usage") or {}
        lp = (ch.get("logprobs") or {}).get("content") or []
        return LLMReply(
            content=msg.get("content") or "", reasoning=msg.get("reasoning_content") or msg.get("reasoning"),
            tool_calls=calls, finish_reason=ch.get("finish_reason"),
            usage={"prompt_tokens": int(u.get("prompt_tokens") or 0),
                   "completion_tokens": int(u.get("completion_tokens") or 0),
                   "cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                   "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)},
            prompt_token_ids=data.get("prompt_token_ids"), completion_token_ids=ch.get("token_ids"),
            logprobs=[x.get("logprob") for x in lp] or None, attempts=attempts, seconds=secs, request_sha256=sha,
            request_bytes=nbytes, raw=data)

    def describe(self) -> dict:
        return {"api": self.api, "url": self.url, "model": self.model, "effort": self.effort, **self.sampling,
                "max_tokens": self.max_tokens, "reasoning_key": self.reasoning_key, "logprobs": self.logprobs,
                "retries": self.retries}

