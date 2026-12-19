"""Tool-call parsing and argument checking (what the model's JSON turns into)."""

from __future__ import annotations

from simple_rua.harness.contract import SCHEMA_JSON_PATH
from simple_rua.harness.tools.eef_tool_server import EEFToolServer
from simple_rua.harness.tools.tool_server import Contract, parse_tool_call
from simple_rua.harness.types import PANDA_LIBERO_PROFILE

from _harness_fakes import FakeEEFBackend


def _server() -> EEFToolServer:
    backend = FakeEEFBackend()
    server = EEFToolServer(backend, Contract.load(PANDA_LIBERO_PROFILE, path=SCHEMA_JSON_PATH, tier="I0"))
    server.reset("libero_goal_t0", 0, step_budget=3000)
    return server


def test_parse_string_arguments():
    spec = parse_tool_call({"id": "c1", "function": {"name": "move_to", "arguments": '{"xyz_cm": [50, 0, 10]}'}})
    assert (spec.call_id, spec.name, spec.arguments, spec.malformed_error) == ("c1", "move_to", {"xyz_cm": [50, 0, 10]}, None)
    assert spec.raw_arguments == '{"xyz_cm": [50, 0, 10]}'


def test_parse_dict_and_empty_arguments():
    spec = parse_tool_call({"id": "c2", "function": {"name": "home", "arguments": {}}})
    assert spec.arguments == {} and spec.malformed_error is None
    spec = parse_tool_call({"id": "c3", "function": {"name": "home", "arguments": ""}})
    assert spec.arguments == {} and spec.malformed_error is None


def test_parse_malformed_is_flagged_not_repaired():
    spec = parse_tool_call({"id": "c4", "function": {"name": "move_to", "arguments": '{"xyz_cm": [50, 0, 10]'}})
    assert spec.arguments == {} and spec.malformed_error
    spec = parse_tool_call({"id": "c5", "function": {"name": "move_to", "arguments": "[1, 2, 3]"}})
    assert spec.malformed_error == "the arguments must be a JSON object"


def test_check_args_coercion_and_errors():
    s = _server()
    clean, err, _ = s.check_args("move_to", {"xyz_cm": ["50", 0, "10.5"], "symmetric": "true", "path": "line"})
    assert err is None and clean == {"xyz_cm": [50.0, 0.0, 10.5], "symmetric": True, "path": "line"}
    clean, err, _ = s.check_args("locate", {"cam": "AGENTVIEW", "points": [[100, 200], [300, 400]]})
    assert err is None and clean == {"cam": "agentview", "points": [100.0, 200.0, 300.0, 400.0]}
    _, err, kind = s.check_args("move_to", {"xyz": [1, 2, 3]})
    assert kind == "schema" and "unknown argument" in err
    _, err, kind = s.check_args("gripper", {})
    assert kind == "schema" and "missing required" in err
    _, err, kind = s.check_args("move_to", {"xyz_cm": [1, 2]})
    assert "3 numbers" in err
    _, err, kind = s.check_args("move_to", {"xyz_cm": [50, 0, 10], "rpy_deg": [180, 0, 0], "point_dir": [0, 0, -1]})
    assert kind == "rule" and "not both" in err
    _, err, kind = s.check_args("wait", {"seconds": 30})
    assert kind == "rule"
    _, err, kind = s.check_args("move_by", {"delta_xyz_cm": [0, 0, 0]})
    assert kind == "rule" and "non-zero" in err


def test_one_action_per_turn_and_finish_alone():
    s = _server()
    specs = [parse_tool_call({"id": f"c{i}", "function": f}) for i, f in enumerate([
        {"name": "perceive", "arguments": "{}"},
        {"name": "move_to", "arguments": '{"xyz_cm": [50, 0, 10]}'},
        {"name": "gripper", "arguments": '{"action": "close"}'},
        {"name": "finish", "arguments": '{"summary": "x"}'},
    ])]
    codes = [r.code for r in s.run_turn(1, specs)]
    assert codes == ["DONE", "DONE", "NOT_RUN", "NOT_RUN"]
    assert not s.done
