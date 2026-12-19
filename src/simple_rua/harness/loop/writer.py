"""Episode files of one run, in the layout the scorers (eval_strict, simple_rua.eval) read.

``<out>/<task>_s<seed>-<UTC stamp>/``:
  events.jsonl       verbs_start (opening receipt, for judge-row alignment), per turn llm_request /
                     request / reply / fc_call* / turn, end
  verb_trace.jsonl   one row per tool call (+ the automatic opening perceive), written by the tool server
  judge_trace.jsonl  simulator snapshot rows (offline only), written by the tool server
  run_config.json    written by the episode runner
  result.json        end, success, turns, steps, tokens, runtime.{turns, fc.per_call, fc.per_turn, verbs, aux}
  strict_audit.json  backend.judge_for_reward_only() (schema simple_rua.strict_audit/v2), when the episode was judged
  transcript.json    the exact message list (images replaced by their sha256), pictures/<sha256>.png, token_ids.jsonl.gz
"""

from __future__ import annotations

import base64
import datetime as dt
import gzip
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from simple_rua.harness.types import EndReason

LOOP_VERSION = "simple_rua.loop/v1"


def _default(o: Any) -> Any:
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, bytes):
        return f"<{len(o)} bytes>"
    return str(o)


def jdump(obj: Any, **kw: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=_default, **kw)


class EpisodeWriter:
    def __init__(self, out_root: Path, task: str, seed: int, *, save_pictures: bool = True):
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
        base = Path(out_root) / f"{task}_s{int(seed)}-{stamp}"
        d, k = base, 1
        while d.exists():
            d, k = Path(f"{base}_{k}"), k + 1
        d.mkdir(parents=True)
        self.dir, self.save_pictures, self.t0 = d, save_pictures, time.time()
        self._ids: list[dict] = []
        self._prev: tuple[list, list] | None = None

    def append(self, name: str, row: dict) -> None:
        with (self.dir / name).open("a", encoding="utf-8") as fh:
            fh.write(jdump(row) + "\n")

    def event(self, ev: dict) -> None:
        self.append("events.jsonl", {"t": round(time.time() - self.t0, 3), **ev})

    def trace(self, name: str, row: dict) -> None:  # ToolServer(trace=...)
        self.append(name, row)

    def write_json(self, name: str, obj: Any) -> Path:
        p = self.dir / name
        tmp = p.with_name(f".{p.name}.tmp")
        tmp.write_text(jdump(obj, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
        return p

    def on_reply(self, turn: int, r: Any) -> None:  # AgentLoop(on_reply=...): exact ids per turn, prefix-delta coded
        p, c = r.prompt_token_ids, r.completion_token_ids
        row: dict[str, Any] = {"turn": turn, "prompt_len": len(p or []), "completion_ids": c, "logprobs": r.logprobs}
        if p is not None and self._prev is not None and p[:len(self._prev[0]) + len(self._prev[1])] == \
                self._prev[0] + self._prev[1]:
            row["prompt_prefix"] = "prev_prompt+prev_completion"
            row["prompt_suffix_ids"] = p[len(self._prev[0]) + len(self._prev[1]):]
        else:
            row["prompt_prefix"], row["prompt_ids"] = None, p
        self._ids.append(row)
        self._prev = (list(p), list(c)) if p is not None and c is not None else None

    # ---------------------------------------------------------------------------------------------- final
    def transcript(self, messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            m = {k: v for k, v in m.items() if k[:1] != "_"}
            if isinstance(m.get("content"), list):
                parts = []
                for part in m["content"]:
                    if part.get("type") == "image_url":
                        raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                        sha = hashlib.sha256(raw).hexdigest()
                        if self.save_pictures:
                            (self.dir / "pictures").mkdir(exist_ok=True)
                            pic = self.dir / "pictures" / f"{sha}.png"
                            if not pic.exists():
                                pic.write_bytes(raw)
                        part = {"type": "image_url", "image_url": {"sha256": sha, "bytes": len(raw)}}
                    parts.append(part)
                m = {**m, "content": parts}
            out.append(m)
        return out

    def finalize(self, outcome: Any, server: Any, meta: dict, strict: dict | None = None) -> dict:
        result = build_result(outcome, server, meta, strict)
        if outcome.judge is not None:
            self.write_json("strict_audit.json", outcome.judge)
        self.write_json("transcript.json", self.transcript(outcome.messages))
        if self._ids:
            with gzip.open(self.dir / "token_ids.jsonl.gz", "wt", encoding="utf-8") as fh:
                for row in self._ids:
                    fh.write(jdump(row) + "\n")
        self.write_json("result.json", result)
        return result


def build_result(outcome: Any, server: Any, meta: dict, strict: dict | None = None) -> dict:
    """result.json: the episode's values under the field names the scorer and the RL loader read."""
    end = outcome.end_reason.value
    legacy_end = end
    if outcome.end_reason == EndReason.INFRA_ERROR:  # frozen eval_strict.INFRA_END_REASONS -> infra_invalid
        legacy_end = "gateway_error" if outcome.infra_cause == "endpoint" else "error"
    audit = outcome.judge or {}
    success = (strict or {}).get("strict_success") if strict else audit.get("final_check_success")
    per_call, summ = server.per_call, server.summary()
    fc_turns = []
    for t in outcome.per_turn:
        calls = [c for c in per_call if c["turn"] == t["turn"]]
        n = {s: sum(1 for c in calls if c["status"] == s) for s in ("ok", "failed", "malformed", "not_executed")}
        fc_turns.append({"turn": t["turn"], "calls": len(calls), **n,
                         "malformed_kinds": [c.get("malformed") for c in calls if c["status"] == "malformed"],
                         "reasoning_tokens": t["reasoning_tokens"],
                         "action_tokens": max(0, t["completion_tokens"] - t["reasoning_tokens"]),
                         "no_tool_call": t["no_tool_call"], "finish_reason": t["finish_reason"]})
    tito = outcome.tito
    errors = []
    if outcome.end_reason == EndReason.INFRA_ERROR:
        errors.append(outcome.end_detail if outcome.infra_cause == "endpoint" else f"simulator: {outcome.end_detail}")
    if outcome.judge_error:
        errors.append(outcome.judge_error)
    steps_used = _safe(lambda: server.steps_used(), 0)
    step_limit = server.obs.step_budget if server.obs is not None else None
    return {
        "bench": meta.get("bench"), "harness": "simple_rua", "task": meta.get("task"), "seed": meta.get("seed"),
        "init_state": meta.get("init_state"), "replicate": meta.get("replicate"),
        "instruction": server.obs.instruction if server.obs is not None else None,
        "success": success, "native_success": audit.get("native_success"), "strict_settled_success": success,
        "success_semantics": "strict_frozen:" + str((strict or {}).get("definition") or audit.get("definition")),
        "step": steps_used, "step_limit": step_limit,
        "verdict": {"success": success, "step": steps_used, "step_limit": step_limit, "finished": end == "finish"},
        "end": legacy_end, "end_reason": end, "end_detail": outcome.end_detail, "infra_cause": outcome.infra_cause,
        "finish": {"status": "done", "summary": server.finish_summary} if end == "finish" else None,
        "turns": outcome.turns, "robot_calls": summ["calls"], "tokens": outcome.tokens,
        "pictures": {"shown": outcome.images_sent, "dropped": 0}, "seconds": outcome.seconds,
        "open_s": outcome.open_s, "settings": meta.get("settings") or {}, "errors": errors, "strict_mode": True,
        "strict_audit": outcome.judge, "frozen_verdict": strict,
        "runtime": {
            "version": LOOP_VERSION, "turns": outcome.turns, "repairs": 0, "budget_hits": 0,
            "per_turn": outcome.per_turn,
            "fc": {"version": "simple_rua.tool_server/v1", "tools_sha": meta.get("tools_sha"), "calls": len(per_call),
                   "malformed": summ["malformed"], "per_turn": fc_turns, "per_call": per_call},
            "verbs": {"version": "simple_rua.tools/v1", "calls": summ["calls"], "failure_codes": summ["failure_codes"],
                      "per_call": [{"turn": c["turn"], "verb": c["name"], "args": c["kwargs"],
                                    "ok": c["status"] == "ok", "code": c["code"], "err": None, "steps": c["steps"]}
                                   for c in per_call],
                      "finished_via_verb": end == "finish"},
            "aux": {"opening_error": None, "backend": meta.get("backend"),
                    "phrase_source": "none (no auxiliary model call)"},
            "full_history": {"requests": outcome.turns, "ids_missing": tito["ids_missing"],
                             "tito_ok": tito["prefix_ok"], "tito_broken": len(tito["breaks"])},
        },
        "harness_details": {"end_reason": end, "end_detail": outcome.end_detail, "contract": meta.get("contract"),
                            "observation": meta.get("observation"), "sensor_mode": meta.get("sensor_mode"),
                            "tito_client": tito, "judge_rows": summ["judge_rows"]},
    }


def _safe(fn: Any, default: Any) -> Any:
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return default
