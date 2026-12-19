"""Deterministic synthetic RUPO rollout groups for CPU tests (no simulator, no model).

Each episode directory has the files the harness writes (result.json, strict_audit.json,
verb_trace.jsonl, judge_trace.jsonl, table_frame_audit.json, optional events.jsonl) plus a TITO
trace, covering: strict wins, false ``finish``, native-only successes, turn-limit / truncation /
budget / timeout endings, empty grasps, slips, wrong-object grasps, knocked distractors, repeated
turns, length-truncated turns, prefix-broken TITO chains and mixed policy versions.

The generator only uses ``random.Random.random()`` (whose sequence Python keeps stable across
versions), so the episodes, and therefore the expected values in ``data/``, are reproducible.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

THINK_END = 248069  # </think> token id of the Qwen4 tokenizer (dataset.DEFAULT_THINK_END_TOKEN_ID)
ARCH = ["on", "in", "two_sub", "on_push", "on"]
SUITES = ["libero_goal", "libero_spatial", "libero_object", "libero_10"]
PROFILE = {"long_turn_p": 0.0, "topk_p": 0.1, "comp_max": 40}


class Rng:
    """Small RNG facade built only on ``random.Random.random()``."""

    def __init__(self, seed: int) -> None:
        self._r = random.Random(seed)

    def random(self) -> float:
        return self._r.random()

    def uniform(self, a: float, b: float) -> float:
        return a + (b - a) * self._r.random()

    def randint(self, a: int, b: int) -> int:
        return a + min(b - a, int(self._r.random() * (b - a + 1)))

    def choice(self, seq):
        return seq[min(len(seq) - 1, int(self._r.random() * len(seq)))]

    def gauss(self, mu: float, sigma: float) -> float:
        # Irwin-Hall approximation (sum of 12 uniforms - 6): no transcendental functions
        return mu + sigma * (sum(self._r.random() for _ in range(12)) - 6.0)


def _goal(arch: str, *, value_main: bool, value_sub1: bool = False) -> dict:
    if arch in ("on", "on_push"):
        return {"predicates": [{"pred": "on", "args": ["bowl_1", "plate_1"], "value": value_main}]}
    if arch == "in":
        return {"predicates": [{"pred": "in", "args": ["soup_1", "basket_1_contain_region"], "value": value_main}]}
    return {"predicates": [
        {"pred": "turnon", "args": ["flat_stove_1"], "value": value_sub1},
        {"pred": "on", "args": ["moka_pot_1", "flat_stove_1_cook_region"], "value": value_main},
    ]}


def _mover(arch: str) -> str:
    return {"on": "bowl_1", "on_push": "bowl_1", "in": "soup_1", "two_sub": "moka_pot_1"}[arch]


def _dest(arch: str) -> tuple[str, list[float]]:
    if arch in ("on", "on_push"):
        return "plate_1", [0.30, 0.0, 0.05]
    if arch == "in":
        return "basket_1_contain_region", [0.25, 0.10, 0.06]
    return "flat_stove_1_cook_region", [0.28, -0.05, 0.08]


def make_episode(rng: Rng, root: Path, ep_id: str, group_id: str, task: str, arch: str, skill: float,
                 *, pv_base: int, force: dict) -> dict:
    ep_dir = root / "eps" / ep_id
    tr_dir = root / "traces"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tr_dir.mkdir(parents=True, exist_ok=True)
    mover = _mover(arch)
    dest_name, dest = _dest(arch)
    start = [rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.05]
    distractor0 = [0.10 + rng.uniform(-0.02, 0.02), 0.20, 0.05]
    n_turns = rng.randint(3, 11)
    if force.get("n_turns"):
        n_turns = force["n_turns"]

    # Outcome plan
    reach = skill + rng.uniform(-0.25, 0.25)  # how far along the task this episode gets
    success = reach > 0.85
    wrong = rng.random() < 0.10
    empty = rng.random() < 0.20
    slip = rng.random() < 0.12
    knock = rng.random() < 0.12
    if wrong:
        success = False
    end_choices = ["turn_limit"] * 6 + ["turn_truncated", "context_budget", "budget_exhausted", "timeout", "finish", "finish"]
    if success:
        end_reason = "finish"
    else:
        end_reason = rng.choice(end_choices)
    if force.get("end"):
        end_reason = force["end"]
    native_ok = success or (end_reason == "finish" and rng.random() < 0.5)
    strict_ok = success and not (knock and rng.random() < 0.5)
    if force.get("strict") is not None:
        strict_ok = bool(force["strict"])
        native_ok = native_ok or strict_ok
    if end_reason != "finish" and strict_ok:
        strict_ok = rng.random() < 0.3  # a few strict wins that did not call finish (turn limit after settling)

    # Turn-by-turn physical trajectory
    j_rows = []
    v_rows = []
    sub1 = False
    obj = list(start)
    dis = list(distractor0)
    held = None
    gw = 0.08
    eef = [0.0, -0.30, 0.20]
    j0 = {"event": "opening", "turn": 0, "index": 0, "verb": "perceive", "held_body": None,
          "gripper_width_m": 0.08, "finger_contacts": {},
          "obj_poses": {mover: list(obj), "mug_1": list(dis)},
          "region_poses": {dest_name: list(dest)},
          "joint_states": {"flat_stove_1": {"qpos": [0.0], "turnon_ranges": [[0.5, 1.0]]}} if arch == "two_sub" else {},
          "goal": _goal(arch, value_main=False)}
    j_rows.append(j0)
    v_rows.append({"auto": True, "turn": 0, "index": 0, "verb": "perceive",
                   "text": f"hand: xyz=({eef[0]*100:.1f}, {eef[1]*100:.1f}, {eef[2]*100:.1f})"})
    slip_turn = rng.randint(2, max(2, n_turns - 1)) if slip else -1
    empty_turn = rng.randint(1, max(1, n_turns - 1)) if empty else -1
    knock_turn = rng.randint(1, n_turns) if knock else -1
    for t in range(1, n_turns + 1):
        frac = min(1.0, t / max(1, n_turns - 1)) * max(0.0, reach)
        verb = "move_to"
        args: dict = {}
        contacts: dict = {}
        value_main = False
        if arch == "two_sub" and frac > 0.25:
            sub1 = True
        if t == empty_turn:
            verb, args = "gripper", {"action": "close"}
            held, gw = None, 0.001
        elif frac < 0.2:
            verb = rng.choice(["perceive", "move_to", "zoom"])
            eef = [obj[0] + rng.uniform(-0.1, 0.1), obj[1] - 0.1 * (1 - frac), 0.12]
            held, gw = None, 0.08
        elif frac < 0.35:
            verb, args = "gripper", {"action": "close"}
            if wrong:
                held, gw = "mug_1", 0.04
                contacts = {"mug_1": {"L": 1, "R": 1}}
            elif arch == "on_push":
                held, gw = None, 0.02
                obj[0] += 0.05
            else:
                held, gw = mover, 0.04
                contacts = {mover: {"L": 1, "R": 1}}
            eef = [obj[0], obj[1], obj[2] + 0.01]
        elif frac < 0.85:
            verb = rng.choice(["move_to", "move", "move_to"])
            if held == mover or arch == "on_push":
                a = (frac - 0.35) / 0.5
                obj = [start[0] + (dest[0] - start[0]) * a, start[1] + (dest[1] - start[1]) * a,
                       0.11 if arch != "on_push" else 0.05]
                eef = [obj[0], obj[1], obj[2] + 0.01]
            if t == slip_turn and held == mover:
                held, gw = None, 0.08
                obj = [obj[0], obj[1], 0.05]
        else:
            verb, args = "gripper", {"action": "open"}
            obj = [dest[0] + rng.uniform(-0.01, 0.01), dest[1] + rng.uniform(-0.01, 0.01), dest[2]]
            held, gw = None, 0.08
            value_main = success or rng.random() < 0.3
            eef = [obj[0], obj[1] - 0.05, 0.2]
        if t == knock_turn:
            dis = [dis[0] + rng.uniform(0.025, 0.08), dis[1] + rng.uniform(-0.03, 0.03), dis[2]]
        if t == n_turns and end_reason == "finish":
            verb, args = "finish", {}
        jr = {"turn": t, "index": 0, "verb": verb, "held_body": held, "gripper_width_m": gw,
              "finger_contacts": contacts, "obj_poses": {mover: [round(x, 5) for x in obj], "mug_1": [round(x, 5) for x in dis]},
              "region_poses": {dest_name: list(dest)},
              "joint_states": ({"flat_stove_1": {"qpos": [0.7 if sub1 else 0.0], "turnon_ranges": [[0.5, 1.0]]}}
                               if arch == "two_sub" else {}),
              "goal": _goal(arch, value_main=value_main, value_sub1=sub1)}
        if rng.random() < 0.15:
            # multi-action turn: an extra judged sub-step with index 1
            j_rows.append(dict(jr, index=1))
        j_rows.append(jr)
        v_rows.append({"turn": t, "index": 0, "verb": verb, "args": args,
                       "text": f"hand: xyz=({eef[0]*100:.1f}, {eef[1]*100:.1f}, {eef[2]*100:.1f})"})

    # TITO trace
    turns = []
    prompt = [rng.randint(1000, 5000) for _ in range(rng.randint(30, 80))]
    if force.get("huge_prompt"):
        prompt = [rng.randint(1000, 5000) for _ in range(force["huge_prompt"])]
    break_at = rng.randint(2, n_turns) if (rng.random() < 0.12 and n_turns >= 3) else -1
    repeat_at = rng.randint(1, n_turns - 1) if (rng.random() < 0.08 and n_turns >= 3) else -1
    mixed_pv = rng.random() < 0.15
    comp_total = 0
    prev_comp = None
    ev_rows = []
    for t in range(n_turns):
        if force.get("long_turns"):
            L = rng.randint(4200, 6500)
        elif rng.random() < PROFILE["long_turn_p"]:
            L = rng.randint(4100, 6200)
        else:
            L = rng.randint(8, PROFILE["comp_max"])
        if t == repeat_at and prev_comp is not None:
            comp = list(prev_comp)
        else:
            comp = [rng.randint(5000, 9000) for _ in range(L)]
            if rng.random() < 0.85 and len(comp) > 3:
                comp[rng.randint(1, len(comp) - 2)] = THINK_END
        lps = [round(-abs(rng.gauss(0.3, 0.4)), 5) for _ in comp]
        trunc = (t == n_turns - 1 and end_reason == "turn_truncated") or rng.random() < 0.03
        pv = pv_base + (1 if (mixed_pv and t >= n_turns // 2) else 0)
        if t == break_at:
            prompt = [rng.randint(1000, 5000) for _ in range(rng.randint(40, 90))]
        row = {
            "turn": t,
            "tito_exact": bool(t > 0 and t != break_at),
            "prompt_token_ids": list(prompt),
            "completion_token_ids": comp,
            "completion_logprobs": lps,
            "finish_reason": "length" if trunc else "stop",
            "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
            "weight_version": f"step_{pv}",
        }
        if rng.random() < PROFILE["topk_p"]:
            row["completion_topk_ids"] = [[c] + [rng.randint(5000, 9000) for _ in range(7)] for c in comp]
            row["completion_topk_logprobs"] = [[lp] + sorted([lp - rng.uniform(0.5, 4) for _ in range(7)], reverse=True) for lp in lps]
        turns.append(row)
        comp_total += len(comp)
        ev_rows.append({"kind": "turn", "turn": t + 1, "completion_tokens": len(comp), "finish_reason": row["finish_reason"]})
        prompt = prompt + comp + [rng.randint(1000, 5000) for _ in range(rng.randint(5, 40))]
        prev_comp = comp
    ev_rows.append({"kind": "end", "end": end_reason, "tokens": {"completion": comp_total}})

    (ep_dir / "result.json").write_text(json.dumps({"task": task, "init_state": 0, "success": bool(native_ok),
                                                    "end": end_reason, "turns": n_turns}))
    audit = {"strict_success": bool(strict_ok), "native_success": bool(native_ok), "end": end_reason}
    if rng.random() < 0.5:
        audit["disturbance_material_score_sum"] = 1.0 if knock else 0.0
        audit["material_disturbance"] = bool(knock)
    if rng.random() < 0.3:
        audit["strict_settled_success"] = bool(strict_ok)
    (ep_dir / "strict_audit.json").write_text(json.dumps(audit))
    (ep_dir / "table_frame_audit.json").write_text(json.dumps({"table_z_base_m": 0.0}))
    (ep_dir / "verb_trace.jsonl").write_text("\n".join(json.dumps(r) for r in v_rows) + "\n")
    (ep_dir / "judge_trace.jsonl").write_text("\n".join(json.dumps(r) for r in j_rows) + "\n")
    if rng.random() < 0.75:
        (ep_dir / "events.jsonl").write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n")
    (tr_dir / f"{ep_id}.tito.jsonl").write_text("\n".join(json.dumps(r) for r in turns) + "\n")
    # stdout JSON line of the episode process (what the orchestrator parses)
    stdout_rec = {"ok": True, "strict_success": bool(strict_ok), "success": bool(native_ok), "end": end_reason,
                  "turns": n_turns}
    return {"ep_id": ep_id, "group_id": group_id, "task": task, "seed": 0, "ep_dir": str(ep_dir),
            "tito_path": str(tr_dir / f"{ep_id}.tito.jsonl"), "_stdout": stdout_rec}


def make_small_batch(seed: int, root: Path) -> list[dict]:
    """6 groups x 4 episodes with short turns; returns the episode specs (also written to specs.json)."""
    rng = Rng(seed)
    specs = []
    for g in range(6):
        suite = SUITES[g % 4]
        arch = "two_sub" if suite == "libero_10" else ARCH[g % len(ARCH)]
        task = f"{suite}_t{g}"
        gid = f"s{seed}_g{g:02d}"
        skill = [0.95, 0.05, 0.6, 0.75, 0.4, 0.85][g]
        pv_base = 18 + (g % 3)
        for e in range(4):
            force: dict = {"n_turns": rng.randint(3, 6)}
            if g == 2 and e == 0:
                force["strict"] = True
                force["end"] = "finish"
            spec = make_episode(rng, root, f"{gid}_e{e}", gid, task, arch, skill, pv_base=pv_base, force=force)
            specs.append(spec)
    (root / "specs.json").write_text(json.dumps(specs))
    return specs
