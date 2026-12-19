"""Tool server (layer 3): argument parsing and checks, turn rules T1/T2, dispatch to a `ToolBackend`, traces.

One code path for every client: the agent loop calls `ToolServer.run_turn` in-process with all calls of one model
reply; `mcp_stdio.py` calls `ToolServer.call` once per MCP `tools/call` with the client's turn id.

Arguments (contract notes_for_implementers): they arrive as text in `<parameter=...>` blocks, so parsing is lenient
per the schema type: integers accept '3', '#3', 3.0; numbers accept numeric strings; arrays of numbers accept a list,
'[1, 2, 3]', '1, 2, 3', '(1, 2, 3)'; enums match case-insensitively; a JSON null is a left-out argument.  Array
lengths are not in the schema and are checked here (box 4, every other array 3).

BAD_ARGS (names the argument and lists the valid alternatives; never guesses): not a JSON object, unknown tool
(lists the served tools of this tier), unknown argument (lists the tool's arguments), missing required argument,
type/enum/length errors, and the contract's rules (1)-(9): zoom exactly one of id/box, cam with box; grasp exactly one
of id/xyz_cm, part only with id; place exactly one of to_id/to_xyz_cm, to_part only with to_id, to_id not the object
in the acting hand; measure ref with relation only; part/to_part a name measure returned for that id; move_by/drag
need a non-zero delta; arm='both' only for a table-frame translation of move_by, and for gripper/home; image
coordinates in 0..1000, wait seconds in (0, 10], lift_cm in [0, 30]; ids that were issued; cameras of the profile.

Turn rules: T1 at most one action per turn (actions = tools without "Does not move the robot." except finish, read
from the contract); the first action that passes the checks runs, later ones get NOT_RUN with the fixed line.  T2
finish runs only alone in its turn.  Action receipts always carry the hand lines, also BAD_ARGS / NOT_RUN ones.

The episode ends on finish, on a STEP_BUDGET receipt (a motion ran out of the hidden step budget), or on a backend
exception (infra_error; never shown to the model).

Traces (offline only): one `verb_trace.jsonl` row per call (+ the automatic opening perceive); one `judge_trace.jsonl`
row from `backend.snapshot_judge_trace` for the opening and for every call that reached the backend or finish.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from simple_rua.harness import contract as C
from simple_rua.harness.tools.receipt_lint import lint
from simple_rua.harness.types import (
    EmbodimentProfile,
    EndReason,
    ImagePayload,
    OpeningObservation,
    PANDA_LIBERO_PROFILE,
    ToolCallSpec,
    ToolReceipt,
)

JUDGE_SCHEMA = "simple_rua.judge_trace/v1"
ARRAY_LEN = {"box": 4}  # every other array parameter of the contract has 3 numbers
ID_ARGS = ("id", "ref", "to_id")


@dataclass
class Contract:
    """The contract for one profile and tier, loaded from the contract JSON (harness/contract/; nothing copied)."""

    profile: EmbodimentProfile
    tier: str
    path: Path
    raw: dict
    tools: list
    system_prompt: str
    action_tools: frozenset
    perception_tools: frozenset

    @classmethod
    def load(cls, profile: EmbodimentProfile = PANDA_LIBERO_PROFILE, path: Path = C.SCHEMA_JSON_PATH,
             *, tier: str | None = None) -> "Contract":
        path = Path(path)
        tier = str(tier or profile.tier).upper()
        C.tier_index(tier)
        return cls(profile, tier, path, C.load_contract_json(path), C.build_tools_schema(profile, tier, path=path),
                   C.build_system_prompt(profile, path=path), C.action_tools(path), C.perception_tools(path))

    @property
    def tool_names(self) -> list[str]:
        return [t["function"]["name"] for t in self.tools]

    def params(self, name: str) -> dict:
        return next(t["function"]["parameters"] for t in self.tools if t["function"]["name"] == name)

    def line(self, key: str) -> str:
        return str(self.raw["fixed_lines"][key])

    def opening_message(self, obs: OpeningObservation) -> dict:
        return C.build_opening_user_message(obs, self.profile, path=self.path)

    def tool_turn_messages(self, pairs: list[tuple[str, ToolReceipt]]) -> list[dict]:
        return C.format_tool_turn_messages(pairs, path=self.path)

    def hashes(self) -> dict:
        return C.contract_hashes(self.profile, self.tier, path=self.path)


def parse_tool_call(tc: dict) -> ToolCallSpec:
    """OpenAI chat `tool_calls[i]` -> ToolCallSpec (unparseable arguments are kept and flagged, never repaired)."""
    fn = tc.get("function") or {}
    raw = fn.get("arguments")
    err = None
    if isinstance(raw, dict):
        args, raw_s = raw, json.dumps(raw, ensure_ascii=False)
    else:
        raw_s = "" if raw is None else str(raw)
        try:
            args = json.loads(raw_s) if raw_s.strip() else {}
        except ValueError as exc:
            args, err = {}, str(exc)
        if err is None and not isinstance(args, dict):
            args, err = {}, "the arguments must be a JSON object"
    return ToolCallSpec(call_id=str(tc.get("id") or ""), name=str(fn.get("name") or ""), arguments=args,
                        raw_arguments=raw_s, malformed_error=err)


def image_meta(im: ImagePayload) -> dict:
    return {"sha256": im.sha256, "width": im.width, "height": im.height, "tag": im.tag}


_NUM_SPLIT = re.compile(r"[,\s;]+")


def _strip_quotes(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1].strip()
    return s


def _as_number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, str):
        s = _strip_quotes(v)
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def coerce(schema: dict, value: Any, where: str) -> tuple[Any, str | None]:
    """Lenient parse of one argument against its contract schema; returns (normalized value, error or None)."""
    t = schema.get("type")
    if t == "integer":
        s = value
        if isinstance(s, str):
            s = _strip_quotes(s).lstrip("#").strip()
        f = _as_number(s)
        if f is None or not float(f).is_integer():
            return value, f"{where} must be an integer, got {json.dumps(value)}"
        value = int(f)
    elif t == "number":
        f = _as_number(value)
        if f is None:
            return value, f"{where} must be a number, got {json.dumps(value)}"
        value = int(f) if isinstance(value, int) and not isinstance(value, bool) else f
    elif t == "string":
        if not isinstance(value, str):
            return value, f"{where} must be a string, got {json.dumps(value)}"
        value = _strip_quotes(value)
        enum = schema.get("enum")
        if enum and value not in enum:
            hit = [e for e in enum if str(e).lower() == value.lower()]
            if hit:
                value = hit[0]
    elif t == "array":
        items = value
        if isinstance(items, str):
            s = items.strip()
            if s[:1] in "[(" and s[-1:] in "])":
                s = s[1:-1]
            items = [p for p in _NUM_SPLIT.split(s.strip()) if p != ""]
        if not isinstance(items, (list, tuple)):
            return value, f"{where} must be a list of numbers, got {json.dumps(value)}"
        out = []
        for i, v in enumerate(items):
            f = _as_number(v)
            if f is None:
                return value, f"{where}[{i}] must be a number, got {json.dumps(v)}"
            out.append(f)
        value = out
    if "enum" in schema and value not in schema["enum"]:
        return value, f"{where} must be one of: {', '.join(map(str, schema['enum']))}"
    return value, None


class ToolServer:
    def __init__(self, backend: Any, contract: Contract, *, max_turns: int = 30,
                 trace: Callable[[str, dict], None] | None = None, clock: Callable[[], float] = time.time):
        self.backend, self.contract, self.max_turns = backend, contract, int(max_turns)
        self.trace, self.clock = trace, clock
        self.done = False
        self.end_reason: EndReason | None = None
        self.end_detail = ""
        self.infra_error: str | None = None
        self.finish_summary: str | None = None
        self.lint_violations: list[str] = []  # receipt_lint findings (trace only; tests fail on any)
        self.per_call: list[dict] = []
        self.last_records: list[dict] = []
        self.obs: OpeningObservation | None = None
        self._judge_i = 0
        self._turn: dict[str, Any] = {"id": None, "n": 0, "action": False}
        if hasattr(backend, "set_tier"):
            backend.set_tier(contract.tier)

    # ---------------------------------------------------------------------------------------------- episode
    def steps_left(self) -> int:
        return int(self.backend.steps_left)

    def steps_used(self) -> int:
        return int(self.backend.steps_used)

    def reset(self, task: str, seed: int, *, step_budget: int | None = None) -> OpeningObservation:
        """Adapter reset + the automatic opening perceive (stated as automatic in the opening message)."""
        obs = self.obs = self.backend.reset(task, seed, step_budget=step_budget)
        self._emit("verb_trace.jsonl", {"t": self.clock(), "turn": 0, "index": 0, "verb": "perceive",
                                        "args": {}, "auto": True, "status": "ok",
                                        "receipt": {"code": "DONE", "steps_used": 0, "steps_left": obs.steps_left},
                                        "text": obs.perceive_table_text, "hand_lines": obs.hand_lines,
                                        "camera_notes": obs.camera_notes,
                                        "images": [image_meta(im) for im in obs.images]})
        self._judge(0, 0, "perceive", True, None, "opening")
        return obs

    def _end(self, reason: EndReason, detail: str) -> None:
        if not self.done:
            self.done, self.end_reason, self.end_detail = True, reason, detail

    # ---------------------------------------------------------------------------------------------- checks
    def check_args(self, name: str, args: dict) -> tuple[dict, str | None, str]:
        """(normalized args, error or None, malformed kind) for a served tool."""
        params = self.contract.params(name)
        props = params.get("properties") or {}
        args = {k: v for k, v in args.items() if v is not None}
        unknown = sorted(set(args) - set(props))
        if unknown:
            takes = ", ".join(props) or "no arguments"
            return args, f"unknown argument(s) {', '.join(unknown)}; {name} takes {takes}", "schema"
        missing = [k for k in params.get("required") or [] if k not in args]
        if missing:
            return args, f"missing required argument(s) {', '.join(missing)}; {name} takes {', '.join(props)}", "schema"
        clean = {}
        for k, v in args.items():
            clean[k], err = coerce(props[k], v, k)
            if err:
                return args, err, "schema"
            if props[k].get("type") == "array":
                want = ARRAY_LEN.get(k, 3)
                if len(clean[k]) != want:
                    return args, f"{k} must have {want} numbers, got {len(clean[k])}", "schema"
        cams = self.contract.profile.cameras
        if isinstance(clean.get("cam"), str) and clean["cam"] not in cams:  # camera names match case-insensitively
            hit = [c for c in cams if c.lower() == clean["cam"].lower()]
            clean["cam"] = hit[0] if hit else clean["cam"]
        err = self._rules(name, clean)
        return clean, err, "rule" if err else ""

    def _known_ids(self) -> set[int]:
        try:
            return set(int(i) for i in self.backend.known_ids())
        except Exception:  # noqa: BLE001
            return set()

    def _rules(self, name: str, a: dict) -> str | None:
        prof = self.contract.profile
        cams = prof.cameras
        if "cam" in a and a["cam"] not in cams:
            return f"cam '{a['cam']}' is not a camera of this robot; cameras: {', '.join(cams)}"
        for k in ID_ARGS:  # (9) ids that were issued
            if k in a:
                ids = self._known_ids()
                if a[k] not in ids:
                    listed = ", ".join(f"#{i}" for i in sorted(ids)) or "none"
                    return f"{k}={a[k]} was never issued; ids issued in this episode: {listed}"
        if name == "zoom":  # (1)
            if ("id" in a) == ("box" in a):
                return "give exactly one of id or box"
            if "box" in a:
                if "cam" not in a:
                    return f"cam is required with box; cameras: {', '.join(cams)}"
                x0, y0, x1, y1 = a["box"]
                if not all(0 <= v <= 1000 for v in a["box"]):
                    return "box values must be within 0..1000"
                if not (x0 < x1 and y0 < y1):
                    return "box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1"
        if name == "locate":  # (8)
            for k in ("x", "y"):
                if not 0 <= a[k] <= 1000:
                    return f"{k}={a[k]:g} is outside 0..1000"
        if name == "wait" and not 0 < a["seconds"] <= prof.wait_max_s:  # (8)
            return f"seconds={a['seconds']:g} is outside (0, {prof.wait_max_s:g}]"
        if name == "grasp":  # (2)
            if ("id" in a) == ("xyz_cm" in a):
                return "give exactly one of id or xyz_cm"
            if "part" in a and "id" not in a:
                return "part is accepted only together with id"
            if "lift_cm" in a and not 0 <= a["lift_cm"] <= prof.lift_max_cm:
                return f"lift_cm={a['lift_cm']:g} is outside [0, {prof.lift_max_cm:g}]"
        if name == "place":  # (3)
            if ("to_id" in a) == ("to_xyz_cm" in a):
                return "give exactly one of to_id or to_xyz_cm"
            if "to_part" in a and "to_id" not in a:
                return "to_part is accepted only together with to_id"
            if "to_id" in a:
                held = str(self.backend.held(a.get("arm")))
                if held.startswith("#") and int(held[1:].split(".")[0]) == a["to_id"]:
                    return f"to_id={a['to_id']} is the object in the acting hand (held={held})"
        if name == "measure":  # (4)
            if a["what"] == "relation" and "ref" not in a:
                return "ref is required with what=relation"
            if a["what"] != "relation" and "ref" in a:
                return f"ref is accepted only with what=relation, not with what={a['what']}"
        for pk, ik in (("part", "id"), ("to_part", "to_id")):  # (5)
            if pk in a and ik in a:
                names = list(self.backend.known_parts(a[ik]))
                if a[pk] not in names:
                    return (f"{pk} '{a[pk]}' is not a name measure returned for #{a[ik]}; "
                            f"names returned for #{a[ik]}: {', '.join(names) or 'none'}")
        if name in ("move_by", "drag"):  # (6)
            dx, dr = a.get("delta_xyz_cm"), a.get("delta_rpy_deg")
            if not any(abs(v) > 0 for v in (dx or []) + (dr or [])):
                return "give a non-zero delta_xyz_cm or delta_rpy_deg"
        if a.get("arm") == "both" and name == "move_by":  # (7)
            if a.get("frame", "table") != "table" or any(abs(v) > 0 for v in a.get("delta_rpy_deg") or []):
                return "arm=both takes only delta_xyz_cm with frame=table (both hands make the same shift)"
            if not any(abs(v) > 0 for v in a.get("delta_xyz_cm") or []):
                return "arm=both needs a non-zero delta_xyz_cm"
        return None

    # ---------------------------------------------------------------------------------------------- calls
    def run_turn(self, turn_id: int, calls: list[ToolCallSpec]) -> list[ToolReceipt]:
        """All tool calls of one model reply, in order (the loop's in-process path)."""
        self._turn = {"id": turn_id, "n": 0, "action": False}
        self.last_records = []
        return [self.call(turn_id, c, turn_size=len(calls)) for c in calls]

    def call(self, turn_id: int, spec: ToolCallSpec, *, turn_size: int | None = None) -> ToolReceipt:
        """One tool call of turn `turn_id` (turn_size None = calls arrive one by one, as over MCP)."""
        if self._turn["id"] != turn_id:
            self._turn = {"id": turn_id, "n": 0, "action": False}
            self.last_records = []
        index = self._turn["n"]
        self._turn["n"] += 1
        name, args, kind, ran = spec.name, dict(spec.arguments or {}), "", False
        if self.done:
            rc, status = self._made(name, "NOT_RUN", "the episode has ended", args), "not_executed"
        elif spec.malformed_error:
            rc = self._made(name, "BAD_ARGS", f"the arguments are not a valid JSON object ({spec.malformed_error})",
                            args)
            status, kind = "malformed", "json"
        elif name not in self.contract.tool_names:
            rc = self._made(name, "BAD_ARGS", f"unknown tool '{name}'; tools: {', '.join(self.contract.tool_names)}",
                            args)
            status, kind = "malformed", "unknown_tool"
        else:
            args, err, kind = self.check_args(name, args)
            if err:
                rc, status = self._made(name, "BAD_ARGS", err, args), "malformed"
            elif name == "finish" and ((turn_size or 1) > 1 or index > 0):
                rc, status = self._not_run(name, "not_run_finish_alone", args), "not_executed"
            elif name in self.contract.action_tools and self._turn["action"]:
                rc, status = self._not_run(name, "not_run_one_action", args), "not_executed"
            else:
                rc, ran = self._run(name, args), True
                status = "ok" if rc.code == "DONE" else "failed"
                self._turn["action"] |= name in self.contract.action_tools
        code = None if rc.code == "DONE" else rc.code
        rec = {"turn": turn_id, "index": index, "name": name,
               "arguments": spec.raw_arguments or json.dumps(spec.arguments, ensure_ascii=False),
               "kwargs": json.dumps(args, sort_keys=True, ensure_ascii=False), "status": status, "code": code,
               "steps": int(rc.steps_used)}
        if kind and status == "malformed":
            rec["malformed"] = kind
        self.per_call.append(rec)
        text = rc.format_text()
        images = [image_meta(im) for im in rc.images]
        bad = lint(text)
        if bad:
            self.lint_violations.extend(bad)
            rc.info = {**(rc.info or {}), "lint": bad}
        self.last_records.append({**rec, "text": text, "images": images})
        self._emit("verb_trace.jsonl", {"t": self.clock(), "turn": turn_id, "index": index, "verb": name,
                                        "args": args, "status": status, "tier": self.contract.tier,
                                        "receipt": {"code": rc.code, "reason": rc.reason, "chosen": rc.chosen,
                                                    "steps_used": rc.steps_used, "steps_left": rc.steps_left,
                                                    "info": rc.info},
                                        "text": text, "images": images})
        if ran and self.infra_error is None:
            self._judge(turn_id, index, name, rc.code == "DONE", code, f"t{turn_id}.{index}:{name}")
        return rc

    def _run(self, name: str, args: dict) -> ToolReceipt:
        if name == "finish":
            self.finish_summary = args.get("summary")
            self._end(EndReason.FINISH, "finish called")
            return ToolReceipt(tool="finish", code="DONE", reason="the episode ends", steps_left=self.steps_left(),
                               done=True, end_reason=EndReason.FINISH)
        try:
            rc = getattr(self.backend, name)(**args)
            if not isinstance(rc, ToolReceipt):
                raise TypeError(f"backend.{name} returned {type(rc).__name__}, not ToolReceipt")
            rc.tool = name
            rc.steps_left = self.steps_left()
        except Exception as exc:  # noqa: BLE001  simulator / perception crash -> infra_error, not the model's fault
            self.infra_error = f"backend.{name}: {type(exc).__name__}: {exc}"[:500]
            self._end(EndReason.INFRA_ERROR, self.infra_error)
            return ToolReceipt(tool=name, code="INFRA_ERROR", reason="the tool stopped on an infrastructure "
                               "error", steps_left=0)
        if rc.done or rc.code == "STEP_BUDGET":
            reason = rc.end_reason if isinstance(rc.end_reason, EndReason) else EndReason.STEP_BUDGET
            self._end(reason, f"{name} -> {rc.code}; steps_left={rc.steps_left}")
        return rc

    def _hand_lines(self, args: dict) -> list[str] | None:
        try:
            arm = args.get("arm") if isinstance(args.get("arm"), str) else None
            return list(self.backend.hand_lines(arm if arm in self.contract.profile.arms else None))
        except Exception:  # noqa: BLE001
            return None

    def _made(self, name: str, code: str, reason: str, args: dict | None = None) -> ToolReceipt:
        try:
            left = self.steps_left()
        except Exception:  # noqa: BLE001
            left = 0
        hl = self._hand_lines(args or {}) if name in self.contract.action_tools else None
        return ToolReceipt(tool=name, code=code, reason=reason, hand_lines=hl, steps_left=left)

    def _not_run(self, name: str, key: str, args: dict) -> ToolReceipt:
        line = self.contract.line(key)  # "NOT_RUN: <reason>" -> "{tool} -> NOT_RUN: <reason>"
        return self._made(name, "NOT_RUN", line.split(":", 1)[1].strip() if line.startswith("NOT_RUN:") else line,
                          args)

    # ---------------------------------------------------------------------------------------------- traces
    def _judge(self, turn: int, index: int, verb: str, ok: bool, code: str | None, tag: str) -> None:
        try:
            snap = dict(self.backend.snapshot_judge_trace(tag) or {})
        except Exception as exc:  # noqa: BLE001  keep the row (1-to-1 alignment), mark it
            snap = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        row = {"schema": JUDGE_SCHEMA, **snap, "i": self._judge_i, "step": self.steps_used(), "turn": turn,
               "index": index, "verb": verb, "ok": ok, "code": code, "event": tag}
        self._judge_i += 1
        self._emit("judge_trace.jsonl", row)

    def _emit(self, name: str, row: dict) -> None:
        if self.trace is not None:
            self.trace(name, row)

    def summary(self) -> dict:
        calls: dict[str, int] = {}
        fails: dict[str, int] = {}
        malformed: dict[str, int] = {}
        for c in self.per_call:
            calls[c["name"]] = calls.get(c["name"], 0) + 1
            if c["status"] == "failed" and c["code"]:
                fails[c["code"]] = fails.get(c["code"], 0) + 1
            if c["status"] == "malformed":
                malformed[c.get("malformed") or "schema"] = malformed.get(c.get("malformed") or "schema", 0) + 1
        return {"calls": calls, "failure_codes": fails, "malformed": malformed, "n_calls": len(self.per_call),
                "finish_summary": self.finish_summary, "judge_rows": self._judge_i,
                "receipt_lint": list(self.lint_violations)}
