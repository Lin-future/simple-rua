"""Contract loader: reads ``tool_contract.json`` (next to this file) directly (nothing copied by hand).

What the model sees is built here and only here:
  - `build_tools_schema(profile, tier)`: the tools of the interface ladder up to `tier` (I0..I3), `tier` never sent;
    one-arm profiles drop every `arm` property, two-arm profiles resolve `#/arm_param` / `#/arm_both_param` and add
    `arm` to `required` (no default arm).
  - `build_system_prompt(profile)`: the system prompt with `{home_rule}` and `{frame_note}` from the profile (constant
    per bench, so the prefix is shared by every episode of a bench).
  - `build_opening_user_message(obs, profile)`: task, robot note, per-episode camera notes, start hand lines, the
    automatic opening perceive table, then the images (one full view per camera, then the labelled perceive image).
  - `format_tool_turn_messages(...)`: text-only tool messages, then ONE user message with every image of the turn.
  - `count_tokens(profile, tier)`: the served size, counted as the contract's `size.method` says (Qwen3.8 tokenizer,
    system prompt + one `json.dumps` line per served tool).

Action tools (turn rule T1) are derived from the contract itself: every tool whose description does not carry the
marker "Does not move the robot." except `finish` (the system prompt's rule 1 defines actions exactly this way).
"""

from __future__ import annotations

import base64
import copy
import functools
import hashlib
import json
from pathlib import Path
from typing import Any

from simple_rua.harness.types import EmbodimentProfile, ImagePayload, OpeningObservation, PANDA_LIBERO_PROFILE, ToolReceipt

SCHEMA_JSON_PATH = Path(__file__).resolve().parent / "tool_contract.json"
TIERS = ("I0", "I1", "I2", "I3")
NOT_ACTION_MARK = "Does not move the robot."
ARM_REFS = {"#/arm_param": "arm_param", "#/arm_both_param": "arm_both_param"}


@functools.lru_cache(maxsize=8)
def _load_contract_cached(resolved_path: str, mtime_ns: int) -> tuple[bytes, dict[str, Any]]:
    raw_bytes = Path(resolved_path).read_bytes()
    return raw_bytes, json.loads(raw_bytes.decode("utf-8"))


def load_contract_json(path: Path = SCHEMA_JSON_PATH) -> dict[str, Any]:
    p = Path(path).resolve()
    _, data = _load_contract_cached(str(p), p.stat().st_mtime_ns)
    return data


def tier_index(tier: str) -> int:
    t = str(tier).strip().upper()
    if t not in TIERS:
        raise ValueError(f"tier must be one of {', '.join(TIERS)}, got {tier!r}")
    return TIERS.index(t)


def action_tools(path: Path = SCHEMA_JSON_PATH) -> frozenset[str]:
    """T1's action set, from the contract: tools without the 'Does not move the robot.' marker, except finish."""
    raw = load_contract_json(path)
    return frozenset(t["name"] for t in raw["tools"]
                     if t["name"] != "finish" and NOT_ACTION_MARK not in str(t["description"]))


def perception_tools(path: Path = SCHEMA_JSON_PATH) -> frozenset[str]:
    raw = load_contract_json(path)
    return frozenset(t["name"] for t in raw["tools"] if NOT_ACTION_MARK in str(t["description"]))


def tool_tiers(path: Path = SCHEMA_JSON_PATH) -> dict[str, str]:
    return {t["name"]: t["tier"] for t in load_contract_json(path)["tools"]}


def build_tools_schema(profile: EmbodimentProfile = PANDA_LIBERO_PROFILE, tier: str | None = None, *,
                       path: Path = SCHEMA_JSON_PATH) -> list[dict[str, Any]]:
    """The served tools (OpenAI function format) of `tier` (default: the profile's) in contract order."""
    raw = load_contract_json(path)
    limit = tier_index(tier or profile.tier)
    two_arms = profile.is_bimanual
    out: list[dict[str, Any]] = []
    for t in raw["tools"]:
        if tier_index(t["tier"]) > limit:
            continue
        params = copy.deepcopy(t["parameters"])
        props = params.get("properties") or {}
        for k, v in list(props.items()):
            if isinstance(v, dict) and v.get("$ref") in ARM_REFS:
                if two_arms:
                    props[k] = copy.deepcopy(raw[ARM_REFS[v["$ref"]]])
                    params["required"] = [*params.get("required", []), k]
                else:
                    del props[k]
        out.append({"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                      "parameters": params}})
    return out


def fill(template: str, **values: str) -> str:
    """Replace `{name}` placeholders by plain substitution (the prompt may contain other braces)."""
    out = str(template)
    for k, v in values.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def build_system_prompt(profile: EmbodimentProfile = PANDA_LIBERO_PROFILE, *, path: Path = SCHEMA_JSON_PATH) -> str:
    raw = load_contract_json(path)
    return fill(raw["system_prompt"], home_rule=profile.home_rule, frame_note=profile.frame_note)


def _image_block(im: ImagePayload) -> dict[str, Any]:
    b64 = base64.b64encode(im.png_bytes).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{im.mime_type};base64,{b64}"}}


def build_opening_user_message(obs: OpeningObservation, profile: EmbodimentProfile, *,
                               path: Path = SCHEMA_JSON_PATH) -> dict[str, Any]:
    """The first user message: `opening_user_message.text` filled from the profile and the reset observation."""
    raw = load_contract_json(path)
    text = fill(raw["opening_user_message"]["text"], instruction=obs.instruction, robot_note=profile.robot_note,
                camera_notes=obs.camera_notes, hand_lines=obs.hand_lines, perceive_table=obs.perceive_table_text)
    return {"role": "user", "content": [{"type": "text", "text": text}, *(_image_block(im) for im in obs.images)]}


def format_tool_turn_messages(call_ids_and_receipts: list[tuple[str, ToolReceipt]], *,
                              path: Path = SCHEMA_JSON_PATH) -> list[dict[str, Any]]:
    """One text-only `tool` message per call, then one user message with every image of the turn (v1 wire format)."""
    raw = load_contract_json(path)
    msgs: list[dict[str, Any]] = []
    images: list[ImagePayload] = []
    for call_id, receipt in call_ids_and_receipts:
        msgs.append({"role": "tool", "tool_call_id": call_id, "content": receipt.format_text()})
        images.extend(receipt.images)
    if images:
        msgs.append({"role": "user", "content": [{"type": "text", "text": str(raw["fixed_lines"]["attached_images"])},
                                                 *(_image_block(im) for im in images)]})
    return msgs


class TokenizerUnavailable(RuntimeError):
    """The model's tokenizer could not be loaded (``SIMPLE_RUA_TOKENIZER`` unset, missing or unreadable)."""


@functools.lru_cache(maxsize=1)
def _tokenizer() -> Any:
    """A tokenizer from ``SIMPLE_RUA_TOKENIZER``: a ``tokenizer.json`` file, or a folder or Hugging Face repo id
    holding one (the contract sizes were counted with the Qwen3.8 tokenizer)."""
    from simple_rua.config import tokenizer_spec

    spec = tokenizer_spec()
    if not spec:
        raise TokenizerUnavailable("no tokenizer (optional): set SIMPLE_RUA_TOKENIZER to a tokenizer.json file, or a "
                                   "folder or Hugging Face repo id holding one")
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise TokenizerUnavailable("the 'tokenizers' package is not installed (pip install tokenizers)") from exc
    p = Path(spec).expanduser()
    try:
        if p.is_file():
            return Tokenizer.from_file(str(p))
        if p.is_dir():
            if not (p / "tokenizer.json").is_file():
                raise TokenizerUnavailable(f"SIMPLE_RUA_TOKENIZER={spec}: the folder has no tokenizer.json")
            return Tokenizer.from_file(str(p / "tokenizer.json"))
        return Tokenizer.from_pretrained(spec)
    except TokenizerUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001  network down, unknown repo, unreadable file
        raise TokenizerUnavailable(f"SIMPLE_RUA_TOKENIZER={spec}: could not load a tokenizer "
                                   f"({type(exc).__name__}: {exc})") from exc


def count_tokens(profile: EmbodimentProfile = PANDA_LIBERO_PROFILE, tier: str | None = None, *,
                 path: Path = SCHEMA_JSON_PATH, filled: bool = False) -> dict[str, int]:
    """Served size as the contract's `size.method`: system prompt (placeholders unfilled unless `filled`) + one
    `json.dumps` line per served tool, Qwen3.8 tokenizer.  Matches `size.tokens` of the contract file."""
    raw = load_contract_json(path)
    tok = _tokenizer()
    n = lambda s: len(tok.encode(s, add_special_tokens=False).ids)  # noqa: E731
    prompt = build_system_prompt(profile, path=path) if filled else str(raw["system_prompt"])
    tools = "\n".join(json.dumps(t) for t in build_tools_schema(profile, tier, path=path))
    out = {"system_prompt": n(prompt), "tools": n(tools)}
    out["total"] = out["system_prompt"] + out["tools"]
    return out


def contract_hashes(profile: EmbodimentProfile = PANDA_LIBERO_PROFILE, tier: str | None = None, *,
                    path: Path = SCHEMA_JSON_PATH) -> dict[str, str]:
    p = Path(path).resolve()
    raw_bytes, _ = _load_contract_cached(str(p), p.stat().st_mtime_ns)
    tools_s = json.dumps(build_tools_schema(profile, tier, path=path), sort_keys=True, separators=(",", ":"))
    prompt_s = build_system_prompt(profile, path=path)
    return {
        "schema_json_sha16": hashlib.sha256(raw_bytes).hexdigest()[:16],
        "tools_sha16": hashlib.sha256(tools_s.encode("utf-8")).hexdigest()[:16],
        "prompt_sha16": hashlib.sha256(prompt_s.encode("utf-8")).hexdigest()[:16],
        "tier": str(tier or profile.tier),
    }
