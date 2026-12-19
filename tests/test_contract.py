"""The tool contract: system prompt, opening message and tool schemas."""

from __future__ import annotations

import json

from simple_rua.harness.contract import SCHEMA_JSON_PATH, build_system_prompt, load_contract_json
from simple_rua.harness.tools.fake_backend import FakeBackend
from simple_rua.harness.tools.tool_server import Contract
from simple_rua.harness.types import PANDA_LIBERO_PROFILE

TOOL_NAMES = ["perceive", "zoom", "locate", "move_to", "move_by", "gripper", "home", "wait", "finish"]
# hashes of the released contract (tools as sent to the model, system prompt); any change here changes behaviour
RELEASED_TOOLS_SHA16 = "a68c47bc59962504"
RELEASED_PROMPT_SHA16 = "911d2b019e9dcb6a"


def _contract() -> Contract:
    return Contract.load(PANDA_LIBERO_PROFILE, path=SCHEMA_JSON_PATH, tier="I0")


def test_contract_loads_with_the_nine_tools():
    raw = load_contract_json(SCHEMA_JSON_PATH)
    assert raw["schema"] == "simple_rua.tool_contract/v1.0"
    c = _contract()
    assert c.tool_names == TOOL_NAMES
    assert set(c.action_tools) == {"move_to", "move_by", "gripper", "home", "wait"}


def test_released_hashes():
    h = _contract().hashes()
    assert h["tools_sha16"] == RELEASED_TOOLS_SHA16
    assert h["prompt_sha16"] == RELEASED_PROMPT_SHA16
    assert h["tier"] == "I0"


def test_system_prompt_and_opening_message():
    c = _contract()
    prompt = build_system_prompt(PANDA_LIBERO_PROFILE, path=SCHEMA_JSON_PATH)
    assert prompt == c.system_prompt and len(prompt) > 500
    obs = FakeBackend().reset("libero_goal_t3", 11, step_budget=3000)
    msg = c.opening_message(obs)
    assert msg["role"] == "user"
    text = " ".join(p.get("text", "") for p in msg["content"] if p.get("type") == "text")
    images = [p for p in msg["content"] if p.get("type") == "image_url"]
    assert "put the mug on the plate" in text
    assert len(images) == len(obs.images)
    assert all(p["image_url"]["url"].startswith("data:image/png;base64,") for p in images)


def test_tool_schemas_are_valid_openai_functions():
    c = _contract()
    for tool in c.tools:
        assert tool["type"] == "function"
        fn = tool["function"]
        assert fn["name"] in TOOL_NAMES and fn["description"]
        params = fn["parameters"]
        assert params["type"] == "object"
        props = params.get("properties", {})
        assert set(params.get("required", [])) <= set(props)
        assert "arm" not in props  # one-arm robot: the arm argument is dropped
        for spec in props.values():
            assert spec["type"] in ("string", "number", "integer", "boolean", "array")
            if spec["type"] == "array":
                assert spec["items"]["type"] in ("number", "integer")
        json.dumps(tool)  # serialisable as sent
    move_to = c.params("move_to")
    assert move_to["required"] == ["xyz_cm"]
    assert move_to["properties"]["path"]["enum"] == ["auto", "line", "joint"]
    assert c.params("gripper")["properties"]["action"]["enum"] == ["open", "close"]
    assert c.params("move_by")["properties"]["frame"]["enum"] == ["table", "hand"]
