"""RUPO stage-C (``rupo_variant=stage_c``) reward / advantage / admission unit tests (CPU only).

Ported from the algorithm tests that ran against the stage-C code. They check:
  1. progress ``_score_state`` for ``on``/``in`` goals: monotone release (+0.35 / +0.11), no release dip,
     no EEF-retreat dip, push tasks (``d_init - d_cur >= 0.04``), ``is_held`` before ``value == True``.
  2. ``libero_10`` two-subgoal independence and articulation ``pinching_target`` (0.80 vs 1.0).
  3. ``partial_native_floor = 0.0`` (latched ``native_ok`` knocked to the floor gets 0.0);
     ``turn_truncated`` / ``context_budget`` / ``budget_exhausted`` give ``R_base = 0.0``.
  4. stage-C admission in ``dataset.build_training_batch``:
       - groups with a strict win keep binary 1.0 / 0.0 ``R_base``;
       - 0-win groups need ``max(R) - min(R) >= 0.25 * alpha_p`` and are capped to the top 3 by span;
       - per-turn credit ``clip(0.45 * dp_t, -0.30, +0.30)`` (exactly 0.0 on perceive / zoom);
       - batch stats log ``progress_turn_adv_abs_mean`` and ``n_zero_win_groups_kept``.
  5. ``finish_fp`` (``finish && !strict``, including ``native_success=True``): final turn clamped
     ``<= -0.20`` with and without the progress reward, earlier turns unclamped.
  6. ``AsyncGroupCollector`` + ``AsyncCarryBuffer``: ``max_zero_win_groups=3`` applied consistently in
     ``n_ready()``, ``n_live_kept()`` and ``select()``; top-6 lowest-span eviction (no supply-cap deadlock).
"""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from simple_rua.rl import dataset as tito_dataset
from simple_rua.rl import orchestrator as arl
from simple_rua.rl.algo import carry_over
from simple_rua.rl.reward import progress


def _make_on_judge_row(
    *,
    obj_pos: list[float],
    dest_pos: list[float],
    value: bool = False,
    held_body: str | None = None,
    gripper_width_m: float = 0.08,
    finger_contacts: dict[str, Any] | None = None,
    turn: int = 0,
    index: int = 0,
    verb: str = "perceive",
) -> dict[str, Any]:
    return {
        "turn": turn,
        "index": index,
        "verb": verb,
        "held_body": held_body,
        "gripper_width_m": gripper_width_m,
        "finger_contacts": finger_contacts or {},
        "obj_poses": {"bowl_1": obj_pos},
        "region_poses": {"plate_1": dest_pos},
        "joint_states": {},
        "goal": {"predicates": [{"pred": "on", "args": ["bowl_1", "plate_1"], "value": value}]},
    }


def _write_synthetic_episode(
    root: Path,
    *,
    ep_id: str,
    group_id: str,
    strict_ok: bool,
    native_ok: bool,
    end_reason: str,
    judge_rows: list[dict[str, Any]],
    verb_rows: list[dict[str, Any]],
    n_turns: int,
    toks_per_turn: int = 12,
    truncated_last_turn: bool = False,
) -> dict[str, Any]:
    ep_dir = root / "eps" / ep_id
    tr_dir = root / "traces"
    ep_dir.mkdir(parents=True, exist_ok=True)
    tr_dir.mkdir(parents=True, exist_ok=True)

    (ep_dir / "result.json").write_text(
        json.dumps({
            "task": "libero_goal_t0",
            "init_state": 0,
            "success": bool(native_ok),
            "end": end_reason,
        }),
        encoding="utf-8",
    )
    (ep_dir / "strict_audit.json").write_text(
        json.dumps({
            "strict_success": bool(strict_ok),
            "native_success": bool(native_ok),
            "end": end_reason,
            "disturbance_material_score_sum": 0.0,
            "material_disturbance": False,
        }),
        encoding="utf-8",
    )
    (ep_dir / "table_frame_audit.json").write_text(json.dumps({"table_z_base_m": 0.0}), encoding="utf-8")
    (ep_dir / "verb_trace.jsonl").write_text(
        "\n".join(json.dumps(r) for r in verb_rows) + "\n", encoding="utf-8"
    )
    (ep_dir / "judge_trace.jsonl").write_text(
        "\n".join(json.dumps(r) for r in judge_rows) + "\n", encoding="utf-8"
    )

    tito_path = tr_dir / f"{ep_id}.tito.jsonl"
    tito_rows = []
    cur_prompt = [10, 11, 12]
    for t_i in range(n_turns):
        comp = [100 + t_i * 20 + k for k in range(toks_per_turn)]
        lps = [-0.2] * toks_per_turn
        fin_reason = "length" if (truncated_last_turn and t_i == n_turns - 1) else "stop"
        tito_rows.append({
            "turn": t_i,
            "tito_exact": t_i > 0,
            "prompt_token_ids": list(cur_prompt),
            "completion_token_ids": comp,
            "completion_logprobs": lps,
            "finish_reason": fin_reason,
            "temperature": 1.0,
            "top_p": 1.0,
            "weight_version": "step_20",
        })
        cur_prompt = cur_prompt + comp + [200 + t_i, 201 + t_i]
    tito_path.write_text("\n".join(json.dumps(r) for r in tito_rows) + "\n", encoding="utf-8")
    return {
        "ep_id": ep_id,
        "group_id": group_id,
        "task": "libero_goal_t0",
        "seed": 0,
        "ep_dir": str(ep_dir),
        "tito_path": str(tito_path),
    }


def _make_progress_trace_rows(p_stage: str, n_turns: int = 3) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic verb_trace + judge_trace rows reaching a known physical progress level."""
    start_obj = [0.0, 0.0, 0.05]
    dest = [0.30, 0.0, 0.05]  # d_init = 0.30m
    j0 = _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, gripper_width_m=0.08, turn=0, index=0)
    j0["event"] = "opening"
    v_open = {"auto": True, "turn": 0, "index": 0, "verb": "perceive", "text": "hand: xyz=(0.0, -30.0, 20.0)"}

    v_rows: list[dict[str, Any]] = [v_open]
    j_rows: list[dict[str, Any]] = [j0]

    for t in range(1, n_turns + 1):
        if p_stage == "zero":
            jr = _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, gripper_width_m=0.08, turn=t, index=0, verb="perceive")
            eef_txt = "hand: xyz=(0.0, -30.0, 20.0)"
        elif p_stage == "grasp_only":
            # Turn 1 perceive (0.0), Turn 2 grasp+lift at start (0.45), Turn 3 finish/hold (0.45)
            if t == 1:
                jr = _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, gripper_width_m=0.08, turn=t, index=0, verb="perceive")
                eef_txt = "hand: xyz=(0.0, -30.0, 20.0)"
            else:
                jr = _make_on_judge_row(obj_pos=[0.0, 0.0, 0.11], dest_pos=dest, held_body="bowl_1", gripper_width_m=0.04, turn=t, index=0, verb="grasp")
                eef_txt = "hand: xyz=(0.0, 0.0, 11.0)"
        elif p_stage == "rim_release":
            # Turn 1 perceive (0.0), Turn 2 held at goal (0.65), Turn 3 released on rim raw_prog~0.90 (0.755)
            if t == 1:
                jr = _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, gripper_width_m=0.08, turn=t, index=0, verb="perceive")
                eef_txt = "hand: xyz=(0.0, -30.0, 20.0)"
            elif t == 2:
                jr = _make_on_judge_row(obj_pos=[0.27, 0.0, 0.11], dest_pos=dest, held_body="bowl_1", gripper_width_m=0.04, turn=t, index=0, verb="move")
                eef_txt = "hand: xyz=(27.0, 0.0, 11.0)"
            else:
                jr = _make_on_judge_row(obj_pos=[0.243, 0.0, 0.05], dest_pos=dest, value=False, held_body=None, gripper_width_m=0.08, turn=t, index=0, verb="open")
                eef_txt = "hand: xyz=(0.0, -25.0, 25.0)"
        elif p_stage == "clean_win":
            if t == 1:
                jr = _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, gripper_width_m=0.08, turn=t, index=0, verb="perceive")
                eef_txt = "hand: xyz=(0.0, -30.0, 20.0)"
            elif t == 2:
                jr = _make_on_judge_row(obj_pos=[0.30, 0.0, 0.11], dest_pos=dest, value=True, held_body="bowl_1", gripper_width_m=0.04, turn=t, index=0, verb="move")
                eef_txt = "hand: xyz=(30.0, 0.0, 11.0)"
            else:
                jr = _make_on_judge_row(obj_pos=dest, dest_pos=dest, value=True, held_body=None, gripper_width_m=0.08, turn=t, index=0, verb="finish")
                eef_txt = "hand: xyz=(30.0, 0.0, 20.0)"
        else:
            raise ValueError(p_stage)
        v_rows.append({"turn": t, "index": 0, "verb": jr["verb"], "text": eef_txt})
        j_rows.append(jr)
    return v_rows, j_rows


class TestProgressMonotoneBranches(unittest.TestCase):
    def test_on_in_monotone_release_no_dip_no_retreat_dip_and_push(self) -> None:
        start_obj = [0.0, 0.0, 0.05]
        dest = [0.30, 0.0, 0.05]  # d_init = 0.30m
        eef0 = (0.0, -0.30, 0.20)
        j0 = _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, gripper_width_m=0.08)
        mz: dict[str, float] = {}

        # 1. Untouched near start with bilateral contact <= 0.25 (< 0.35 grasp floor!)
        j_touch = _make_on_judge_row(
            obj_pos=start_obj,
            dest_pos=dest,
            held_body=None,
            gripper_width_m=0.06,
            finger_contacts={"bowl_1": {"L": 1, "R": 1}},
        )
        p_touch = progress._score_state(j_touch, j0, (0.0, 0.0, 0.05), eef0, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_touch, 0.25, places=4)

        # 2. Grasped at start -> >= 0.35 (strictly jumps +0.10+ over untouched!)
        j_grasp = _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body="bowl_1", gripper_width_m=0.04)
        p_grasp = progress._score_state(j_grasp, j0, (0.0, 0.0, 0.05), eef0, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_grasp, 0.35, places=4)
        self.assertGreaterEqual(p_grasp - p_touch, 0.10 - 1e-6)

        # 3. Held lifted right over destination (EVEN IF value==True!) -> capped at 0.65!
        j_hover_val_true = _make_on_judge_row(
            obj_pos=[0.30, 0.0, 0.11], dest_pos=dest, value=True, held_body="bowl_1", gripper_width_m=0.04
        )
        p_held_goal = progress._score_state(j_hover_val_true, j0, (0.30, 0.0, 0.11), eef0, max_z_held_by_obj=mz)
        self.assertLessEqual(p_held_goal, 0.65)
        self.assertGreater(p_held_goal, 0.60)

        # 4. Clean release on target (unheld & value==True) -> jumps to 0.95 (branch 1.0, +0.30..+0.35 jump, 0 dip!)
        j_release_clean = _make_on_judge_row(
            obj_pos=dest, dest_pos=dest, value=True, held_body=None, gripper_width_m=0.08
        )
        p_clean = progress._score_state(j_release_clean, j0, (0.30, 0.0, 0.15), eef0, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_clean, 0.95, places=4)
        self.assertGreater(p_clean, p_held_goal)

        # 5. Rim release (unheld, value==False, raw_prog ~ 0.90 -> 0.35 + 0.45*0.90 = 0.755 > 0.65 -> +0.105 jump!)
        #    d_cur = 0.057 -> raw_prog = (0.30 - 0.057) / (0.30 - 0.03) = 0.243 / 0.27 = 0.90
        j_rim = _make_on_judge_row(
            obj_pos=[0.243, 0.0, 0.05], dest_pos=dest, value=False, held_body=None, gripper_width_m=0.08
        )
        p_rim_near_eef = progress._score_state(j_rim, j0, (0.243, 0.0, 0.06), eef0, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_rim_near_eef, 0.755, places=4)
        self.assertGreater(p_rim_near_eef - 0.65, 0.10)  # +0.105 (~+0.11) jump, ZERO release dip!

        # 6. EEF retreats far away to inspect rim placement -> ZERO retreat dip (no c_approach tether!)
        p_rim_retreat = progress._score_state(j_rim, j0, (-0.20, -0.40, 0.35), eef0, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_rim_retreat, p_rim_near_eef, places=6)

        # 7. Push task (never lifted -> max_z_held==0, unheld, (d_init - d_cur) >= 0.04) -> earns 0.35 + 0.45*raw_prog!
        mz_push: dict[str, float] = {}
        j_push = _make_on_judge_row(
            obj_pos=[0.20, 0.0, 0.05], dest_pos=dest, value=False, held_body=None, gripper_width_m=0.08
        )
        p_push = progress._score_state(j_push, j0, (0.18, 0.0, 0.05), eef0, max_z_held_by_obj=mz_push)
        exp_raw = (0.30 - 0.10) / (0.30 - 0.03)
        self.assertAlmostEqual(p_push, round(0.35 + 0.45 * exp_raw, 6), places=5)
        self.assertGreater(p_push, 0.65)

        # 8. Wedged-open gripper (`gw >= 0.070` even if held_body still set) treated as UNHELD!
        j_open_rim = _make_on_judge_row(
            obj_pos=dest, dest_pos=dest, value=True, held_body="bowl_1", gripper_width_m=0.075
        )
        p_open_rim = progress._score_state(j_open_rim, j0, (0.30, 0.0, 0.10), eef0, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_open_rim, 0.95, places=4)

    def test_libero10_two_subgoals_and_articulation_pinching_target(self) -> None:
        j0 = {
            "held_body": None,
            "gripper_width_m": 0.08,
            "finger_contacts": {},
            "obj_poses": {"moka_pot_1": [0.0, 0.0, 0.05]},
            "region_poses": {"flat_stove_1_cook_region": [0.30, 0.0, 0.05]},
            "joint_states": {"flat_stove_1": {"qpos": [0.0], "turnon_ranges": [[0.5, 1.0]]}},
            "goal": {
                "predicates": [
                    {"pred": "turnon", "args": ["flat_stove_1"], "value": False},
                    {"pred": "on", "args": ["moka_pot_1", "flat_stove_1_cook_region"], "value": False},
                ]
            },
        }
        mz: dict[str, float] = {}

        # Subgoal 1 satisfied while STILL pinching stove knob -> branch 1 = 0.80, branch 2 = 0.0 -> p = 0.40
        j_pinch = {
            **j0,
            "held_body": "flat_stove_1",
            "gripper_width_m": 0.03,
            "goal": {
                "predicates": [
                    {"pred": "turnon", "args": ["flat_stove_1"], "value": True},
                    {"pred": "on", "args": ["moka_pot_1", "flat_stove_1_cook_region"], "value": False},
                ]
            },
        }
        p_pinch = progress._score_state(j_pinch, j0, None, None, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_pinch, 0.40, places=5)

        # Release stove knob -> branch 1 jumps 0.80 -> 1.0 (+0.20 branch / +0.10 total -> p = 0.50)
        j_rel = {**j_pinch, "held_body": None, "gripper_width_m": 0.08}
        p_rel = progress._score_state(j_rel, j0, None, None, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_rel, 0.50, places=5)

        # Now grasp & hold moka_pot_1 (Subgoal 2) while stove stays turned on ->
        # Subgoal 1 MUST stay 1.0 (NOT penalized because held_body == moka_pot_1 != flat_stove_1!),
        # Subgoal 2 held at start = 0.35 -> total p = (1.0 + 0.35) / 2 = 0.675!
        j_s2_hold = {
            **j_rel,
            "held_body": "moka_pot_1",
            "gripper_width_m": 0.04,
        }
        p_s2_hold = progress._score_state(j_s2_hold, j0, None, None, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_s2_hold, 0.675, places=5)

        # Release moka_pot_1 cleanly on stove (value=True, unheld) -> branch 1=1.0, branch 2=1.0 -> p=0.95
        j_both = {
            **j_rel,
            "obj_poses": {"moka_pot_1": [0.30, 0.0, 0.05]},
            "goal": {
                "predicates": [
                    {"pred": "turnon", "args": ["flat_stove_1"], "value": True},
                    {"pred": "on", "args": ["moka_pot_1", "flat_stove_1_cook_region"], "value": True},
                ]
            },
        }
        p_both = progress._score_state(j_both, j0, None, None, max_z_held_by_obj=mz)
        self.assertAlmostEqual(p_both, 0.95, places=5)

    def test_partial_native_floor_zero_and_trunc_zero_reward(self) -> None:
        # 1. Latched native_ok=True knocked onto floor (p_final=0.0) -> reward MUST be 0.0 (no 0.55 floor!)
        v_zero, j_zero = _make_progress_trace_rows("zero", n_turns=3)
        res_latched = progress.compute_progress_trace(
            None,
            verb_rows=v_zero,
            judge_rows=j_zero,
            strict_ok=False,
            native_ok=True,
            end_reason="turn_limit",
            alpha_p=0.45,
        )
        self.assertAlmostEqual(res_latched.reward, 0.0, places=6)
        self.assertEqual(res_latched.reward_tier, "progress_native_only")

        # 2. High progress (rim_release, p_final=0.755) ending in turn_truncated / context_budget / budget_exhausted
        #    MUST receive R_base = 0.0!
        v_rim, j_rim = _make_progress_trace_rows("rim_release", n_turns=3)
        for trunc_end in ("turn_truncated", "context_budget", "budget_exhausted"):
            res_t = progress.compute_progress_trace(
                None,
                verb_rows=v_rim,
                judge_rows=j_rim,
                strict_ok=False,
                native_ok=False,
                end_reason=trunc_end,
                alpha_p=0.45,
            )
            self.assertGreater(res_t.p_final, 0.70)
            self.assertAlmostEqual(res_t.reward, 0.0, places=6)
            self.assertEqual(res_t.reward_tier, f"progress_trunc_zero_{trunc_end}")

        # 3. Non-truncated rim_release ending in turn_limit or finish_fp (penalty=0.0, no clawback) -> 0.45 * p_final!
        res_fp = progress.compute_progress_trace(
            None,
            verb_rows=v_rim,
            judge_rows=j_rim,
            strict_ok=False,
            native_ok=True,
            end_reason="finish",
            alpha_p=0.45,
            finish_fp_penalty=0.0,
        )
        self.assertEqual(res_fp.reward_tier, "progress_finish_fp")
        self.assertAlmostEqual(res_fp.reward, round(0.45 * res_fp.p_final, 6), places=5)
        self.assertEqual(len(res_fp.p_by_turn), 3)


class TestD2CleanAndFinishFpInTitoDataset(unittest.TestCase):
    def test_d2_clean_mixed_binary_rbase_direct_delta_p_and_zero_win_cap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rupo_d2_") as td:
            root = Path(td)
            tr_dir = root / "traces"
            specs: list[dict[str, Any]] = []

            # Group 1 (mixed): 1 strict win + 1 high-progress rim_release fail + 2 zero-progress fails
            # Under stage C, a mixed group MUST use exact binary R_base = [1.0, 0.0, 0.0, 0.0] (NO -30% compression!)
            v_win, j_win = _make_progress_trace_rows("clean_win", n_turns=3)
            v_rim, j_rim = _make_progress_trace_rows("rim_release", n_turns=3)
            v_zero, j_zero = _make_progress_trace_rows("zero", n_turns=3)
            specs.append(_write_synthetic_episode(root, ep_id="m_w", group_id="g_mixed", strict_ok=True, native_ok=True, end_reason="finish", judge_rows=j_win, verb_rows=v_win, n_turns=3))
            specs.append(_write_synthetic_episode(root, ep_id="m_rim", group_id="g_mixed", strict_ok=False, native_ok=False, end_reason="turn_limit", judge_rows=j_rim, verb_rows=v_rim, n_turns=3))
            specs.append(_write_synthetic_episode(root, ep_id="m_z1", group_id="g_mixed", strict_ok=False, native_ok=False, end_reason="turn_limit", judge_rows=j_zero, verb_rows=v_zero, n_turns=3))
            specs.append(_write_synthetic_episode(root, ep_id="m_z2", group_id="g_mixed", strict_ok=False, native_ok=False, end_reason="turn_limit", judge_rows=j_zero, verb_rows=v_zero, n_turns=3))

            # Groups 2..6 (five qualifying 0-win groups with different spans): MUST cap to top <= 3!
            # Wait: create 4 high-span 0-win groups (rim_release vs zero -> span ~0.34 >= 0.1125)
            # plus 1 truncated-only 0-win group (rim_release turn_truncated -> R=0.0 vs zero R=0.0 -> DROPPED!)
            for idx_z in range(4):
                gid = f"g_zw_{idx_z}"
                v_hi, j_hi = _make_progress_trace_rows("rim_release" if idx_z < 3 else "grasp_only", n_turns=3)
                specs.append(_write_synthetic_episode(root, ep_id=f"{gid}_hi", group_id=gid, strict_ok=False, native_ok=False, end_reason="turn_limit", judge_rows=j_hi, verb_rows=v_hi, n_turns=3))
                specs.append(_write_synthetic_episode(root, ep_id=f"{gid}_lo", group_id=gid, strict_ok=False, native_ok=False, end_reason="turn_limit", judge_rows=j_zero, verb_rows=v_zero, n_turns=3))

            # Group with ONLY truncated high-progress ep vs zero ep -> span = 0.0 -> MUST BE DROPPED!
            specs.append(_write_synthetic_episode(root, ep_id="g_trunc_hi", group_id="g_zw_trunc", strict_ok=False, native_ok=False, end_reason="turn_truncated", judge_rows=j_rim, verb_rows=v_rim, n_turns=3, truncated_last_turn=True))
            specs.append(_write_synthetic_episode(root, ep_id="g_trunc_lo", group_id="g_zw_trunc", strict_ok=False, native_ok=False, end_reason="turn_limit", judge_rows=j_zero, verb_rows=v_zero, n_turns=3))

            cfg = tito_dataset.AdvantageConfig(
                agg="group_balanced_token_sum",
                adv_center="group_loo",
                drop_zero_var_groups=True,
                strict_zero_center_tokens=False,
                disturbance_enabled=False,
                progress_reward=True,
                progress_alpha_p=0.45,
                progress_turn_lambda=0.45,
                progress_turn_clip=0.30,
                finish_fp_penalty=0.0,
                finish_fp_turn_penalty=0.30,
                load_workers=1,
            )
            chains, stats = tito_dataset.build_training_batch(specs, trace_dir=tr_dir, cfg=cfg)

            # 1. Mixed group + top 3 0-win groups kept (4th lower-span grasp_only 0-win group capped; truncated group dropped!)
            kept_gids = {c.group_id for c in chains}
            self.assertEqual(kept_gids, {"g_mixed", "g_zw_0", "g_zw_1", "g_zw_2"})
            self.assertEqual(stats["n_zero_win_groups_kept"], 3)
            self.assertAlmostEqual(stats["zero_win_groups_frac"], 0.75, places=4)
            self.assertGreater(stats["progress_turn_adv_abs_mean"], 0.0)

            # 2. Mixed group R_base MUST be exact binary [1.0, 0.0, 0.0, 0.0] -> m_rim and m_z1 have IDENTICAL a_ep!
            by_ep = {c.ep_id: c for c in chains}
            self.assertAlmostEqual(by_ep["m_w"].reward, 1.0, places=6)
            self.assertAlmostEqual(by_ep["m_rim"].reward, 0.0, places=6)
            self.assertAlmostEqual(by_ep["m_z1"].reward, 0.0, places=6)
            self.assertAlmostEqual(by_ep["m_rim"].advantage_ep, by_ep["m_z1"].advantage_ep, places=6)
            # Binary 1-win/3-loss group_loo: A(win) = +0.75, A(loss) = -0.25 -> ΔA = 1.00 (no compression!)
            self.assertAlmostEqual(by_ep["m_w"].advantage_ep - by_ep["m_rim"].advantage_ep, 1.0, places=5)

            # 3. Direct Δp_t on m_rim:
            #    Turn 0 (perceive, Δp = 0.0) -> progress_term = 0.0 -> token_adv == a_ep!
            #    Turn 1 (held at goal, p: 0.0 -> 0.65) -> clip(0.45 * 0.65, ±0.30) = +0.2925!
            #    Turn 2 (rim release, p: 0.65 -> 0.755) -> clip(0.45 * 0.105, ±0.30) = +0.04725!
            c_rim = by_ep["m_rim"]
            a_ep_rim = c_rim.advantage_ep
            t0_advs = [a for a, ti in zip(c_rim.token_advantages, c_rim.turn_indices) if ti == 0]
            t1_advs = [a for a, ti in zip(c_rim.token_advantages, c_rim.turn_indices) if ti == 1]
            t2_advs = [a for a, ti in zip(c_rim.token_advantages, c_rim.turn_indices) if ti == 2]
            self.assertAlmostEqual(t0_advs[0] - a_ep_rim, 0.0, places=5)
            self.assertGreater(t1_advs[0] - a_ep_rim, 0.25)
            self.assertLessEqual(t1_advs[0] - a_ep_rim, 0.30 + 1e-6)
            self.assertGreater(t2_advs[0] - a_ep_rim, 0.03)

    def test_finish_fp_clamp_both_arms_including_native_true(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rupo_finfp_") as td:
            root = Path(td)
            tr_dir = root / "traces"
            v_win, j_win = _make_progress_trace_rows("clean_win", n_turns=3)
            v_rim, j_rim = _make_progress_trace_rows("rim_release", n_turns=3)
            v_zero, j_zero = _make_progress_trace_rows("zero", n_turns=3)

            # Arm 1 (Binary, PROGRESS_REWARD=0): mixed group with a `finish` + `native_success=True, strict_success=False` ep!
            specs_a1 = [
                _write_synthetic_episode(root, ep_id="a1_w", group_id="g1", strict_ok=True, native_ok=True, end_reason="finish", judge_rows=j_win, verb_rows=v_win, n_turns=3),
                _write_synthetic_episode(root, ep_id="a1_fp_nat", group_id="g1", strict_ok=False, native_ok=True, end_reason="finish", judge_rows=j_rim, verb_rows=v_rim, n_turns=3),
                _write_synthetic_episode(root, ep_id="a1_lo", group_id="g1", strict_ok=False, native_ok=False, end_reason="turn_limit", judge_rows=j_zero, verb_rows=v_zero, n_turns=3),
            ]
            cfg_a1 = tito_dataset.AdvantageConfig(
                agg="group_balanced_token_sum",
                adv_center="group_loo",
                drop_zero_var_groups=True,
                strict_zero_center_tokens=False,
                disturbance_enabled=False,
                progress_reward=False,
                finish_fp_turn_penalty=0.30,
                load_workers=1,
            )
            chains_a1, stats_a1 = tito_dataset.build_training_batch(specs_a1, trace_dir=tr_dir, cfg=cfg_a1)
            self.assertEqual(stats_a1["n_finish_fp_penalized_turns"], 1)
            c_fp1 = {c.ep_id: c for c in chains_a1}["a1_fp_nat"]
            t1_a1 = [a for a, ti in zip(c_fp1.token_advantages, c_fp1.turn_indices) if ti == 1][0]
            t2_a1 = [a for a, ti in zip(c_fp1.token_advantages, c_fp1.turn_indices) if ti == 2][0]
            self.assertLessEqual(t2_a1, -0.20)
            self.assertLess(t2_a1, t1_a1 - 0.25)

            # Arm 2 (stage-C 0-win group): high-progress `finish` + `native_success=True, strict=False` ep
            # has POSITIVE a_ep (+0.17) vs zero-progress ep, YET final turn MUST be clamped <= -0.20
            # while pre-finish turns stay positive!
            specs_a2 = [
                _write_synthetic_episode(root, ep_id="a2_fp_nat", group_id="g_zw", strict_ok=False, native_ok=True, end_reason="finish", judge_rows=j_rim, verb_rows=v_rim, n_turns=3),
                _write_synthetic_episode(root, ep_id="a2_z1", group_id="g_zw", strict_ok=False, native_ok=False, end_reason="turn_limit", judge_rows=j_zero, verb_rows=v_zero, n_turns=3),
                _write_synthetic_episode(root, ep_id="a2_z2", group_id="g_zw", strict_ok=False, native_ok=False, end_reason="turn_limit", judge_rows=j_zero, verb_rows=v_zero, n_turns=3),
            ]
            cfg_a2 = tito_dataset.AdvantageConfig(
                agg="group_balanced_token_sum",
                adv_center="group_loo",
                drop_zero_var_groups=True,
                strict_zero_center_tokens=False,
                disturbance_enabled=False,
                progress_reward=True,
                progress_alpha_p=0.45,
                progress_turn_lambda=0.45,
                progress_turn_clip=0.30,
                finish_fp_penalty=0.0,
                finish_fp_turn_penalty=0.30,
                load_workers=1,
            )
            chains_a2, stats_a2 = tito_dataset.build_training_batch(specs_a2, trace_dir=tr_dir, cfg=cfg_a2)
            self.assertEqual(stats_a2["n_finish_fp_penalized_turns"], 1)
            c_fp2 = {c.ep_id: c for c in chains_a2}["a2_fp_nat"]
            self.assertGreater(c_fp2.advantage_ep, 0.15)  # positive episode progress credit in 0-win group
            t1_a2 = [a for a, ti in zip(c_fp2.token_advantages, c_fp2.turn_indices) if ti == 1][0]
            t2_a2 = [a for a, ti in zip(c_fp2.token_advantages, c_fp2.turn_indices) if ti == 2][0]
            self.assertGreater(t1_a2, 0.15)       # pre-finish transport turn stays positive!
            self.assertLessEqual(t2_a2, -0.20)    # premature finish final turn clamped <= -0.20!


class TestAsyncCarryBufferAndCollectorD2Clean(unittest.TestCase):
    def _mk_group(self, gid: str, *, n_pass: int, span: float, submit_seq: int, tier: str = "mid") -> carry_over.CompletedGroup:
        return carry_over.CompletedGroup(
            gid=gid,
            unit_id=gid,
            task=f"libero_10_t{submit_seq % 10}",
            init_state=submit_seq % 5,
            suite="libero_10",
            node_id="local",
            category="kept",
            versions=["step_20"],
            min_idx=20,
            max_idx=20,
            completed_utc=carry_over.now_utc(),
            completed_t=time.time() + submit_seq * 0.001,
            harvested_step=20,
            submit_step=20,
            submit_seq=submit_seq,
            submit_t=time.time() + submit_seq * 0.001,
            n_episodes=8,
            n_pass=n_pass,
            episodes=[{"ep_id": f"{gid}_e0", "reward": span}, {"ep_id": f"{gid}_e1", "reward": 0.0}],
            tier=tier,
        )

    def test_carry_buffer_max_zero_win_3_and_top6_eviction_no_supply_cap_deadlock(self) -> None:
        buf = arl.AsyncCarryBuffer(max_policy_lag=4, mid_group_size=8, max_zero_win_groups=3, max_buffered_zero_win=6)

        # Flood buffer with 30 0-win groups (spans 0.12..0.41) + 8 mixed-win groups
        for i in range(30):
            g = self._mk_group(f"zw_{i:02d}", n_pass=0, span=0.12 + 0.01 * i, submit_seq=i)
            buf.add(g, reward_span=0.12 + 0.01 * i, n_trainable_wins=0)
        for i in range(8):
            g = self._mk_group(f"win_{i:02d}", n_pass=3, span=1.0, submit_seq=100 + i)
            buf.add(g, reward_span=1.0, n_trainable_wins=3)

        # 1. Eviction MUST retain ONLY top-6 highest-span 0-win groups (+ 8 win = 14 total in buffer!)
        zw_in_buf = [g for g in buf._buf.groups.values() if g.n_pass == 0]
        self.assertEqual(len(zw_in_buf), 6)
        self.assertEqual({g.gid for g in zw_in_buf}, {f"zw_{i:02d}" for i in range(24, 30)})
        self.assertEqual(buf.zero_win_evicted_count, 24)

        # 2. n_ready() and n_live_kept() MUST BOTH return 8 + min(6, 3) = 11 (NEVER 38 -> zero SUPPLY_CAP=38 deadlock!)
        self.assertEqual(buf.n_ready(20), 11)
        self.assertEqual(buf.n_live_kept(20), 11)
        self.assertIsNone(buf.select(20, target=16, max_groups=16))

        # 3. Add 5 more mixed-win groups -> 13 win + min(6, 3) = 16 -> select() returns 16 with top-3 highest-span 0-win!
        for i in range(8, 13):
            g = self._mk_group(f"win_{i:02d}", n_pass=2, span=1.0, submit_seq=100 + i)
            buf.add(g, reward_span=1.0, n_trainable_wins=2)
        self.assertEqual(buf.n_ready(20), 16)
        self.assertEqual(buf.n_live_kept(20), 16)
        sel = buf.select(20, target=16, max_groups=16)
        self.assertIsNotNone(sel)
        assert sel is not None
        self.assertEqual(len(sel), 16)
        sel_zw = [g for g in sel if g.n_pass == 0]
        self.assertEqual(len(sel_zw), 3)
        self.assertEqual({g.gid for g in sel_zw}, {"zw_29", "zw_28", "zw_27"})

    def test_collector_mirrors_d2_clean_admission(self) -> None:
        yt = arl.PairYieldTracker(arl.PairGRESOConfig(mid_group_size=4), wave_groups=4)
        buf = arl.AsyncCarryBuffer(max_policy_lag=4, mid_group_size=4, max_zero_win_groups=3, max_buffered_zero_win=6)
        col = arl.AsyncGroupCollector(
            run_id="test_d2",
            yield_tracker=yt,
            carry_buffer=buf,
            max_policy_lag=4,
            progress_reward=True,
            progress_alpha_p=0.45,
        )

        def _run_group(task: str, outcomes: list[tuple[bool, float]]) -> dict[str, Any]:
            grp, jobs = col.open_group(
                arl.PlannedGroup(task=task, init_state=0, suite="libero_10", tier="mid", group_size=len(outcomes)),
                current_policy_version=20,
            )
            res = {}
            for j, (s_ok, rew) in zip(jobs, outcomes):
                res = col.on_episode_complete(
                    {
                        "ep_id": j.ep_id,
                        "group_id": grp.group_id,
                        "task": task,
                        "seed": 0,
                        "ok": True,
                        "strict_success": s_ok,
                        "reward": rew,
                        "n_asst_tokens": 100,
                        "overbudget_masked": False,
                        "min_policy_version": 20,
                        "max_policy_version": 20,
                    },
                    current_policy_version=20,
                )
            return res

        # 1. 0-win with small span 0.08 < 0.25 * 0.45 = 0.1125 -> DROPPED!
        r_low = _run_group("libero_10_t0", [(False, 0.08), (False, 0.0), (False, 0.0), (False, 0.0)])
        self.assertEqual(r_low["action"], "zero_var_dropped")

        # 2. 0-win with valid span 0.30 >= 0.1125 -> KEPT!
        r_hi = _run_group("libero_10_t1", [(False, 0.30), (False, 0.0), (False, 0.0), (False, 0.0)])
        self.assertEqual(r_hi["action"], "kept")

        # 3. All strict wins (4/4) even with varying turn efficiency rewards -> DROPPED (binary mixed rule)!
        r_allwin = _run_group("libero_10_t2", [(True, 1.04), (True, 1.01), (True, 1.02), (True, 1.00)])
        self.assertEqual(r_allwin["action"], "zero_var_dropped")

        # 4. Mixed strict win + loss -> KEPT!
        r_mix = _run_group("libero_10_t3", [(True, 1.02), (False, 0.0), (False, 0.25), (False, 0.0)])
        self.assertEqual(r_mix["action"], "kept")


class TestDensePhysicsFixes(unittest.TestCase):
    def test_approach_75mm_deadzone_eliminates_hollow_bowl_center_bias(self) -> None:
        start_obj = [0.0, 0.0, 0.05]
        dest = [0.30, 0.0, 0.05]
        eef0 = (0.0, -0.35, 0.20)
        j0 = _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, gripper_width_m=0.08)

        # Rim position (~6.5 cm from bowl center) vs center (0.2 cm from bowl center):
        # BOTH lie inside the 7.5 cm approach deadzone -> identical c_approach = 1.0 (0.18 score),
        # ZERO gradient pulling the gripper into the hollow bowl cavity!
        p_rim = progress._score_state(j0, j0, (0.065, 0.0, 0.05), eef0, max_z_held_by_obj={})
        p_center = progress._score_state(j0, j0, (0.002, 0.0, 0.05), eef0, max_z_held_by_obj={})
        self.assertAlmostEqual(p_rim, 0.18, places=5)
        self.assertAlmostEqual(p_center, 0.18, places=5)

        # Far EEF still increases smoothly & continuously toward 0.18 as it reaches 7.5 cm
        p_far = progress._score_state(j0, j0, (0.0, -0.25, 0.15), eef0, max_z_held_by_obj={})
        p_near = progress._score_state(j0, j0, (0.076, 0.0, 0.05), eef0, max_z_held_by_obj={})
        self.assertGreater(p_near, p_far)
        self.assertAlmostEqual(p_near, 0.18, delta=0.002)  # continuous at 7.5 cm boundary

        # Continuity check even when init_d is small (e.g., 15 cm)
        eef_close0 = (0.15, 0.0, 0.05)
        p_small_out = progress._score_state(j0, j0, (0.076, 0.0, 0.05), eef_close0, max_z_held_by_obj={})
        p_small_in = progress._score_state(j0, j0, (0.074, 0.0, 0.05), eef_close0, max_z_held_by_obj={})
        self.assertAlmostEqual(p_small_in, 0.18, places=5)
        self.assertAlmostEqual(p_small_out, p_small_in, delta=0.004)

    def test_turn_truncated_split_single_turn_runaway_vs_ep_budget_cap(self) -> None:
        v_rows, j_rows = _make_progress_trace_rows("rim_release", n_turns=3)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Case A: Genuine single-turn >=8192 tok <think> runaway -> HARD 0.0!
            ep_runaway = root / "ep_runaway"
            ep_runaway.mkdir()
            (ep_runaway / "table_frame_audit.json").write_text(json.dumps({"table_z_base_m": 0.0}))
            (ep_runaway / "events.jsonl").write_text(
                "\n".join([
                    json.dumps({"kind": "turn", "turn": 3, "completion_tokens": 10240, "finish_reason": "length"}),
                    json.dumps({"kind": "end", "end": "turn_truncated", "tokens": {"completion": 49000}}),
                ]) + "\n"
            )
            r_run = progress.compute_progress_trace(
                ep_runaway, verb_rows=v_rows, judge_rows=j_rows, strict_ok=False, native_ok=False,
                end_reason="turn_truncated", alpha_p=0.45,
            )
            self.assertEqual(r_run.reward, 0.0)
            self.assertEqual(r_run.reward_tier, "progress_trunc_zero_turn_truncated")

            # Case B: Normal multi-turn episode hitting 48K/56K completion budget (last turn 1200 < 8192)
            # -> discounted progress 0.5 * alpha_p * p_final (strictly < turn_limit and << strict_win!)
            ep_bud = root / "ep_budget"
            ep_bud.mkdir()
            (ep_bud / "table_frame_audit.json").write_text(json.dumps({"table_z_base_m": 0.0}))
            (ep_bud / "events.jsonl").write_text(
                "\n".join([
                    json.dumps({"kind": "turn", "turn": 30, "completion_tokens": 1200, "finish_reason": "length"}),
                    json.dumps({"kind": "end", "end": "turn_truncated", "tokens": {"completion": 48000}}),
                ]) + "\n"
            )
            r_bud = progress.compute_progress_trace(
                ep_bud, verb_rows=v_rows, judge_rows=j_rows, strict_ok=False, native_ok=False,
                end_reason="turn_truncated", alpha_p=0.45,
            )
            r_tlim = progress.compute_progress_trace(
                ep_bud, verb_rows=v_rows, judge_rows=j_rows, strict_ok=False, native_ok=False,
                end_reason="turn_limit", alpha_p=0.45,
            )
            self.assertEqual(r_bud.reward_tier, "progress_ep_budget_cap")
            self.assertAlmostEqual(r_bud.reward, round(0.5 * r_tlim.reward, 6), places=4)
            self.assertGreater(r_bud.reward, 0.0)
            self.assertLess(r_bud.reward, r_tlim.reward)

            # Case C: context_budget ALWAYS stays hard 0.0 even with small last turn!
            r_ctx = progress.compute_progress_trace(
                ep_bud, verb_rows=v_rows, judge_rows=j_rows, strict_ok=False, native_ok=False,
                end_reason="context_budget", alpha_p=0.45,
            )
            self.assertEqual(r_ctx.reward, 0.0)
            self.assertEqual(r_ctx.reward_tier, "progress_trunc_zero_context_budget")

            # Case D: Missing events.jsonl -> fail-closed hard 0.0!
            r_none = progress.compute_progress_trace(
                None, verb_rows=v_rows, judge_rows=j_rows, strict_ok=False, native_ok=False,
                end_reason="turn_truncated", alpha_p=0.45,
            )
            self.assertEqual(r_none.reward, 0.0)

    def test_articulation_and_fixture_close_exempt_from_empty_grasp(self) -> None:
        # 1. Pure articulation task (turnon stove): closing fingers to push knob is NOT an empty grasp!
        jt_art = [
            {"event": "opening", "turn": 0, "index": 0, "verb": "perceive", "held_body": None, "finger_contacts": {},
             "joint_states": {"flat_stove_1": {"qpos": [0.0]}},
             "goal": {"predicates": [{"pred": "turnon", "args": ["flat_stove_1"], "value": False}]}},
            {"turn": 1, "index": 0, "verb": "move_to", "held_body": None, "finger_contacts": {},
             "joint_states": {"flat_stove_1": {"qpos": [0.0]}},
             "goal": {"predicates": [{"pred": "turnon", "args": ["flat_stove_1"], "value": False}]}},
            {"turn": 2, "index": 0, "verb": "gripper", "held_body": None, "finger_contacts": {},
             "joint_states": {"flat_stove_1": {"qpos": [0.0]}},
             "goal": {"predicates": [{"pred": "turnon", "args": ["flat_stove_1"], "value": False}]}},
        ]
        vt_art = [
            {"auto": True, "turn": 0, "index": 0, "verb": "perceive"},
            {"turn": 1, "index": 0, "verb": "move_to", "args": {}},
            {"turn": 2, "index": 0, "verb": "gripper", "args": {"action": "close"}},
        ]
        pe_art = tito_dataset.extract_causal_physics_events(None, verb_rows=vt_art, judge_rows=jt_art)
        self.assertEqual(pe_art["empty_grasp_turns"], set())

        # 2. Mixed task (turnon + on): closing on stove knob (fixture contact) is exempt AND does NOT
        #    consume first_grasp_clean_turn; subsequent clean pick of moka_pot_1 gets first_grasp_clean_turn,
        #    while an air clamp away from fixtures DOES trigger empty_grasp + prev_move!
        goal_mix = {"predicates": [
            {"pred": "turnon", "args": ["flat_stove_1"], "value": False},
            {"pred": "on", "args": ["moka_pot_1", "flat_stove_1_cook_region"], "value": False},
        ]}
        jt_mix = [
            {"event": "opening", "turn": 0, "index": 0, "verb": "perceive", "held_body": None, "finger_contacts": {},
             "joint_states": {"flat_stove_1": {"qpos": [0.0]}}, "goal": goal_mix},
            {"turn": 1, "index": 0, "verb": "move_to", "held_body": None, "finger_contacts": {},
             "joint_states": {"flat_stove_1": {"qpos": [0.0]}}, "goal": goal_mix},
            # Turn 2: close gripper while touching flat_stove_1 fixture -> NOT empty grasp!
            {"turn": 2, "index": 0, "verb": "gripper", "held_body": None, "finger_contacts": {"flat_stove_1_knob": {"L": 1}},
             "joint_states": {"flat_stove_1": {"qpos": [0.0]}}, "goal": goal_mix},
            {"turn": 3, "index": 0, "verb": "move_to", "held_body": None, "finger_contacts": {},
             "joint_states": {"flat_stove_1": {"qpos": [0.7]}}, "goal": goal_mix},
            # Turn 4: clean 1st pick of moka_pot_1 -> earns first_grasp_clean_turn!
            {"turn": 4, "index": 0, "verb": "gripper", "held_body": "moka_pot_1", "finger_contacts": {"moka_pot_1": {"L": 1, "R": 1}},
             "joint_states": {"flat_stove_1": {"qpos": [0.7]}}, "goal": goal_mix},
            # Turn 5: move_to slips moka_pot_1 -> slip turn=4 (0-based), origin_close=3, revokes first_grasp_clean!
            {"turn": 5, "index": 0, "verb": "move_to", "held_body": None, "finger_contacts": {},
             "joint_states": {"flat_stove_1": {"qpos": [0.7]}}, "goal": goal_mix},
            # Turn 6: empty close in air -> empty_grasp turn=5 (0-based), prev_move=4!
            {"turn": 6, "index": 0, "verb": "gripper", "held_body": None, "finger_contacts": {},
             "joint_states": {"flat_stove_1": {"qpos": [0.7]}}, "goal": goal_mix},
        ]
        vt_mix = [
            {"auto": True, "turn": 0, "index": 0, "verb": "perceive"},
            {"turn": 1, "index": 0, "verb": "move_to", "args": {}},
            {"turn": 2, "index": 0, "verb": "gripper", "args": {"action": "close"}},
            {"turn": 3, "index": 0, "verb": "move_to", "args": {}},
            {"turn": 4, "index": 0, "verb": "gripper", "args": {"action": "close"}},
            {"turn": 5, "index": 0, "verb": "move_to", "args": {}},
            {"turn": 6, "index": 0, "verb": "gripper", "args": {"action": "close"}},
        ]
        pe_mix = tito_dataset.extract_causal_physics_events(None, verb_rows=vt_mix, judge_rows=jt_mix)
        self.assertEqual(pe_mix["empty_grasp_turns"], {5})
        self.assertEqual(pe_mix["empty_grasp_prev_move_turns"], {4})
        self.assertEqual(pe_mix["grasp_slip_turns"], {4})
        self.assertEqual(pe_mix["grasp_slip_origin_close_turns"], {3})
        self.assertIsNone(pe_mix["first_grasp_clean_turn"])  # revoked because initial grasp slipped!

        # Without the slip (first 5 rows only), first_grasp_clean_turn == 3 (0-based turn 4)!
        pe_clean = tito_dataset.extract_causal_physics_events(None, verb_rows=vt_mix[:5], judge_rows=jt_mix[:5])
        self.assertEqual(pe_clean["empty_grasp_turns"], set())
        self.assertEqual(pe_clean["first_grasp_clean_turn"], 3)

    def test_end_to_end_causal_physics_and_progress_batch(self) -> None:
        """End-to-end build_training_batch with the progress reward + causal grasp/slip/wrong/first_clean credits."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            start_obj = [0.0, 0.0, 0.05]
            dest = [0.30, 0.0, 0.05]
            # Winner with clean 1st grasp (no slip, no empty)
            v_win = [
                {"auto": True, "turn": 0, "index": 0, "verb": "perceive", "text": "hand: xyz=(0.0, -30.0, 20.0)"},
                {"turn": 1, "index": 0, "verb": "move_to", "args": {}, "text": "hand: xyz=(6.5, 0.0, 5.0)"},
                {"turn": 2, "index": 0, "verb": "gripper", "args": {"action": "close"}, "text": "hand: xyz=(6.5, 0.0, 5.0)"},
                {"turn": 3, "index": 0, "verb": "finish", "args": {}, "text": "hand: xyz=(30.0, 0.0, 15.0)"},
            ]
            j_win = [
                {**_make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, turn=0, index=0), "event": "opening"},
                _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, turn=1, index=0, verb="move_to"),
                _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body="bowl_1", gripper_width_m=0.04, turn=2, index=0, verb="gripper"),
                _make_on_judge_row(obj_pos=dest, dest_pos=dest, value=True, held_body=None, gripper_width_m=0.08, turn=3, index=0, verb="finish"),
            ]
            # Loser with empty grasp on turn 2 (prev move turn 1), wrong grasp on turn 3
            v_lose = [
                {"auto": True, "turn": 0, "index": 0, "verb": "perceive", "text": "hand: xyz=(0.0, -30.0, 20.0)"},
                {"turn": 1, "index": 0, "verb": "move_to", "args": {}, "text": "hand: xyz=(0.2, 0.0, 7.0)"},
                {"turn": 2, "index": 0, "verb": "gripper", "args": {"action": "close"}, "text": "hand: xyz=(0.2, 0.0, 7.0)"},
                {"turn": 3, "index": 0, "verb": "gripper", "args": {"action": "close"}, "text": "hand: xyz=(10.0, 0.0, 5.0)"},
            ]
            j_lose = [
                {**_make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, turn=0, index=0), "event": "opening"},
                _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, turn=1, index=0, verb="move_to"),
                _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body=None, gripper_width_m=0.001, turn=2, index=0, verb="gripper"),
                _make_on_judge_row(obj_pos=start_obj, dest_pos=dest, held_body="other_mug_1", gripper_width_m=0.04, turn=3, index=0, verb="gripper"),
            ]
            ep_w = _write_synthetic_episode(
                root, ep_id="ep_w", group_id="g1", strict_ok=True, native_ok=True, end_reason="finish",
                judge_rows=j_win, verb_rows=v_win, n_turns=3,
            )
            ep_l = _write_synthetic_episode(
                root, ep_id="ep_l", group_id="g1", strict_ok=False, native_ok=False, end_reason="turn_limit",
                judge_rows=j_lose, verb_rows=v_lose, n_turns=3,
            )
            acfg = tito_dataset.AdvantageConfig(
                agg="group_balanced_token_sum",
                adv_center="group_loo",
                drop_zero_var_groups=True,
                disturbance_enabled=False,
                progress_reward=True,
                progress_alpha_p=0.45,
                progress_alpha_e=0.05,
                progress_turn_lambda=0.45,
                progress_turn_clip=0.30,
                empty_grasp_turn_penalty=0.08,
                grasp_slip_turn_penalty=0.12,
                wrong_grasp_turn_penalty=0.12,
                first_grasp_clean_bonus=0.10,
                causal_prev_turn_frac=0.50,
                strict_zero_center_tokens=True,
                load_workers=1,
            )
            chains, stats = tito_dataset.build_training_batch([ep_w, ep_l], trace_dir=root / "traces", cfg=acfg)
            self.assertEqual(stats["n_empty_grasp_penalized_turns"], 1)
            self.assertEqual(stats["n_wrong_grasp_penalized_turns"], 1)
            self.assertEqual(stats["n_first_grasp_clean_turns"], 1)
            self.assertGreaterEqual(stats["n_causal_prev_turns"], 1)
            by_ep = {c.ep_id: c for c in chains}
            # Winner's clean 1st grasp turn (turn index 1) should be strictly higher than turn 0
            c_w = by_ep["ep_w"]
            t_adv_w = {int(t): float(a) for t, a in zip(c_w.turn_indices, c_w.token_advantages)}
            self.assertGreater(t_adv_w[1], 0.0)
            self.assertGreater(t_adv_w[1], t_adv_w[0])
            # Loser's empty grasp turn (turn index 1) and wrong grasp turn (turn index 2) are strictly negative
            c_l = by_ep["ep_l"]
            t_adv_l = {int(t): float(a) for t, a in zip(c_l.turn_indices, c_l.token_advantages)}
            self.assertLess(t_adv_l[1], 0.0)
            self.assertLess(t_adv_l[2], 0.0)


if __name__ == "__main__":
    unittest.main()
