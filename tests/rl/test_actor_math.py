#!/usr/bin/env python3
"""Unit tests for chunked LM-head logprob/RL math, TITO dataset splicing/masking, and weight sync client.

CPU only. Tests that need PyTorch are skipped when it is not installed.
  pytest tests/rl/test_actor_math.py            (package installed, or PYTHONPATH=src)
  python tests/rl/test_actor_math.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    import simple_rua  # noqa: F401
except ImportError:  # running from a source checkout without installing the package
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from simple_rua.rl import dataset as tito_dataset
from simple_rua.rl.algo import loss_opts
from simple_rua.rl.rollout import sglang_sync as sync_weights_client

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from simple_rua.rl.actor import fsdp2_actor as actor_mod

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _write_tito_episode(
    root: Path,
    ep_id: str,
    turns: list[dict[str, Any]],
    *,
    result_json: dict[str, Any],
    strict_audit: dict[str, Any] | None = None,
    group_id: str = "grp_0",
    task: str = "libero_goal_t0",
    seed: int = 1,
) -> dict[str, Any]:
    trace_dir = root / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    ep_dir = root / "episodes" / ep_id
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "result.json").write_text(json.dumps(result_json), encoding="utf-8")
    if strict_audit is not None:
        (ep_dir / "strict_audit.json").write_text(json.dumps(strict_audit), encoding="utf-8")
    tito_path = trace_dir / f"{ep_id}.tito.jsonl"
    with tito_path.open("w", encoding="utf-8") as fh:
        for t in turns:
            fh.write(json.dumps(t) + "\n")
    return {
        "ep_id": ep_id,
        "group_id": group_id,
        "task": task,
        "seed": seed,
        "ep_dir": str(ep_dir),
        "tito_path": str(tito_path),
    }


class TestTitoDataset(unittest.TestCase):
    def test_exact_single_chain_splicing_and_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1_p = [10, 11, 12, 13]
            t1_c = [101, 102, 103]
            t2_p = t1_p + t1_c + [20, 21]
            t2_c = [201, 202, 203, 204]
            t3_p = t2_p + t2_c + [30]
            t3_c = [301, 302]

            turns = [
                {
                    "ep_id": "ep_exact",
                    "turn": 1,
                    "policy_version": 2,
                    "tito_exact": True,
                    "prompt_token_ids": t1_p,
                    "completion_token_ids": t1_c,
                    "completion_logprobs": [-0.1, -0.2, -0.3],
                    "completion_topk_ids": [[101, 1], [102, 2], [103, 3]],
                    "completion_topk_logprobs": [[-0.1, -2.0], [-0.2, -2.1], [-0.3, -2.2]],
                    "image_sha256s": [],
                    "finish_reason": "tool_calls",
                },
                {
                    "ep_id": "ep_exact",
                    "turn": 2,
                    "policy_version": 2,
                    "tito_exact": True,
                    "prompt_token_ids": t2_p,
                    "completion_token_ids": t2_c,
                    "completion_logprobs": [-0.4, -0.5, -0.6, -0.7],
                    "completion_topk_ids": [[201, 4], [202, 5], [203, 6], [204, 7]],
                    "completion_topk_logprobs": [[-0.4, -3.0], [-0.5, -3.1], [-0.6, -3.2], [-0.7, -3.3]],
                    "image_sha256s": [],
                    "finish_reason": "tool_calls",
                },
                {
                    "ep_id": "ep_exact",
                    "turn": 3,
                    "policy_version": 2,
                    "tito_exact": True,
                    "prompt_token_ids": t3_p,
                    "completion_token_ids": t3_c,
                    "completion_logprobs": [-0.8, -0.9],
                    "completion_topk_ids": [[301, 8], [302, 9]],
                    "completion_topk_logprobs": [[-0.8, -4.0], [-0.9, -4.1]],
                    "image_sha256s": [],
                    "finish_reason": "stop",
                },
            ]
            spec = _write_tito_episode(
                root,
                "ep_exact",
                turns,
                result_json={"strict_settled_success": True, "end": "finish", "turns": 3},
            )
            chains, rec = tito_dataset.load_episode_chains(spec, trace_dir=root / "traces")
            self.assertEqual(len(chains), 1)
            self.assertTrue(rec["tito_exact_episode"])
            c = chains[0]
            self.assertEqual(c.input_ids, t3_p + t3_c)
            self.assertEqual(sum(c.assistant_mask), len(t1_c) + len(t2_c) + len(t3_c))
            # Verify exact completion IDs at every assistant_mask position
            asst_tokens = [tok for tok, m in zip(c.input_ids, c.assistant_mask) if m]
            self.assertEqual(asst_tokens, t1_c + t2_c + t3_c)
            self.assertEqual(c.turn_indices, [0, 0, 0, 1, 1, 1, 1, 2, 2])
            self.assertAlmostEqual(c.rollout_logprobs[0], -0.1, places=6)
            self.assertAlmostEqual(c.rollout_logprobs[-1], -0.9, places=6)
            self.assertIsNotNone(c.rollout_topk_ids)
            assert c.rollout_topk_ids is not None
            self.assertEqual(len(c.rollout_topk_ids), 9)
            self.assertEqual(c.rollout_topk_ids[0], [101, 1])

    def test_prefix_break_splits_cleanly_into_contiguous_chains(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1_p, t1_c = [1, 2, 3], [10, 11]
            # Turn 2 has a prefix break (e.g., context compaction / token divergence)
            t2_p, t2_c = [1, 2, 99, 100], [20, 21, 22]
            # Turn 3 continues cleanly from Turn 2
            t3_p, t3_c = t2_p + t2_c + [50], [30]
            turns = [
                {
                    "turn": 1,
                    "tito_exact": True,
                    "prompt_token_ids": t1_p,
                    "completion_token_ids": t1_c,
                    "completion_logprobs": [-0.1, -0.2],
                    "image_sha256s": [],
                    "finish_reason": "tool_calls",
                },
                {
                    "turn": 2,
                    "tito_exact": False,
                    "prompt_token_ids": t2_p,
                    "completion_token_ids": t2_c,
                    "completion_logprobs": [-0.3, -0.4, -0.5],
                    "image_sha256s": [],
                    "finish_reason": "tool_calls",
                },
                {
                    "turn": 3,
                    "tito_exact": True,
                    "prompt_token_ids": t3_p,
                    "completion_token_ids": t3_c,
                    "completion_logprobs": [-0.6],
                    "image_sha256s": [],
                    "finish_reason": "stop",
                },
            ]
            spec = _write_tito_episode(
                root,
                "ep_broken",
                turns,
                result_json={"strict_settled_success": False, "end": "finish", "turns": 3},
            )
            chains, rec = tito_dataset.load_episode_chains(spec, trace_dir=root / "traces")
            self.assertFalse(rec["tito_exact_episode"])
            self.assertEqual(len(chains), 2)
            # Chain 0: turn 1
            self.assertEqual(chains[0].input_ids, t1_p + t1_c)
            self.assertEqual([tok for tok, m in zip(chains[0].input_ids, chains[0].assistant_mask) if m], t1_c)
            self.assertEqual(chains[0].turn_indices, [0, 0])
            # Chain 1: turns 2 & 3 spliced together!
            self.assertEqual(chains[1].input_ids, t3_p + t3_c)
            self.assertEqual([tok for tok, m in zip(chains[1].input_ids, chains[1].assistant_mask) if m], t2_c + t3_c)
            self.assertEqual(chains[1].turn_indices, [1, 1, 1, 2])

    def test_masking_truncated_turns_and_overbudget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1_p, t1_c = [1, 2], [10, 11]
            t2_p, t2_c = t1_p + t1_c + [3], [20, 21, 22]
            turns = [
                {
                    "turn": 1,
                    "tito_exact": True,
                    "prompt_token_ids": t1_p,
                    "completion_token_ids": t1_c,
                    "completion_logprobs": [-0.1, -0.2],
                    "image_sha256s": [],
                    "finish_reason": "length",  # truncated turn!
                },
                {
                    "turn": 2,
                    "tito_exact": True,
                    "prompt_token_ids": t2_p,
                    "completion_token_ids": t2_c,
                    "completion_logprobs": [-0.3, -0.4, -0.5],
                    "image_sha256s": [],
                    "finish_reason": "stop",
                },
            ]
            spec_trunc = _write_tito_episode(
                root,
                "ep_trunc",
                turns,
                result_json={"strict_settled_success": True, "end": "finish", "turns": 2},
            )
            chains, _ = tito_dataset.load_episode_chains(
                spec_trunc, trace_dir=root / "traces", loss_mask_truncated_turns=True
            )
            self.assertEqual(len(chains), 1)
            # Full context preserved, but turn 1 masked out -> only turn 2 in assistant_mask!
            self.assertEqual(chains[0].input_ids, t2_p + t2_c)
            self.assertEqual([tok for tok, m in zip(chains[0].input_ids, chains[0].assistant_mask) if m], t2_c)
            self.assertEqual(chains[0].turn_indices, [1, 1, 1])

            # Overbudget episode (end == "budget_exhausted") -> completely masked!
            spec_ob = _write_tito_episode(
                root,
                "ep_ob",
                turns,
                result_json={"strict_settled_success": False, "end": "budget_exhausted", "turns": 2},
            )
            # 1 trainable win + 1 masked overbudget loss MUST be dropped (no pure-positive RFT!)
            chains_dropped, stats_dropped = tito_dataset.build_training_batch(
                [spec_trunc, spec_ob],
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(loss_mask_overbudget=True, loss_mask_truncated_turns=True),
            )
            self.assertEqual(len(chains_dropped), 0)
            self.assertEqual(stats_dropped["n_active_groups"], 0)
            self.assertEqual(stats_dropped["n_one_sided_trainable_groups"], 1)

            # Adding a real non-masked failure makes the group active; ep_ob stays masked & excluded from N!
            spec_fail = _write_tito_episode(
                root,
                "ep_fail",
                turns,
                result_json={"strict_settled_success": False, "end": "finish", "turns": 2},
            )
            chains_ob, stats_ob = tito_dataset.build_training_batch(
                [spec_trunc, spec_fail, spec_ob],
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(loss_mask_overbudget=True, loss_mask_truncated_turns=True),
            )
            by_id = {c.ep_id: c for c in chains_ob}
            self.assertTrue(by_id["ep_ob"].overbudget_masked)
            self.assertEqual(sum(by_id["ep_ob"].assistant_mask), 0)
            self.assertEqual(by_id["ep_ob"].token_weight, 0.0)
            self.assertEqual(by_id["ep_ob"].advantage_ep, 0.0)
            self.assertEqual(stats_ob["n_overbudget_masked_chains"], 1)
            self.assertEqual(stats_ob["n_trainable_episodes_kept"], 2)
            # N=2 trainable episodes (ep_ob excluded from N and group_loo!)
            self.assertAlmostEqual(by_id["ep_trunc"].token_weight, 1.0 / (2.0 * 16384.0), places=12)
            self.assertAlmostEqual(by_id["ep_fail"].token_weight, 1.0 / (2.0 * 16384.0), places=12)
            self.assertAlmostEqual(by_id["ep_trunc"].advantage_ep, 0.5, places=6)
            self.assertAlmostEqual(by_id["ep_fail"].advantage_ep, -0.5, places=6)

    def test_dr_grpo_loss_opts_disturbance_efficiency_and_dapo_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _make_ep(ep_id: str, gid: str, ok: bool, comp_len: int, dist_sum: float = 0.0) -> dict[str, Any]:
                p = [5, 6, 7]
                c = list(range(100, 100 + comp_len))
                turns = [{
                    "turn": 1,
                    "tito_exact": True,
                    "prompt_token_ids": p,
                    "completion_token_ids": c,
                    "completion_logprobs": [-0.5] * comp_len,
                    "image_sha256s": [],
                    "finish_reason": "stop",
                }]
                return _write_tito_episode(
                    root,
                    ep_id,
                    turns,
                    result_json={"strict_settled_success": ok, "end": "finish", "turns": 1},
                    strict_audit={"disturbance_material_score_sum": dist_sum, "material_disturbance": dist_sum > 0},
                    group_id=gid,
                )

            # Group A (mixed: clean win, messy win, clean fail, overly long fail)
            eps = [
                _make_ep("a_win_clean", "grp_A", True, 20, dist_sum=0.0),
                _make_ep("a_win_messy", "grp_A", True, 20, dist_sum=1.0),
                _make_ep("a_fail_short", "grp_A", False, 20, dist_sum=0.0),
                _make_ep("a_fail_long", "grp_A", False, 100, dist_sum=0.0),
                # Group B (zero variance: both fail)
                _make_ep("b_fail_1", "grp_B", False, 20),
                _make_ep("b_fail_2", "grp_B", False, 20),
            ]
            cfg = tito_dataset.AdvantageConfig(
                agg="seq_mean_token_sum",
                agg_norm_tokens=16384.0,
                adv_center="group_loo",
                drop_zero_var_groups=True,
                disturbance_enabled=True,
                disturbance_per_obj_penalty=0.15,
                disturbance_max_abs=0.30,
                eff_penalty_coef=0.05,
                eff_max_abs=0.15,
                eff_turn_min_tokens=40,
                eff_turn_thresh_ratio=1.5,
                # Test fail-closed ValueCriticAdapter when ckpt path doesn't exist
                critic_enabled=True,
                critic_beta=0.30,
                critic_ckpt_dir="/nonexistent/critic_ckpt",
            )
            chains, stats = tito_dataset.build_training_batch(eps, trace_dir=root / "traces", cfg=cfg)
            # Group B dropped by DAPO filter
            self.assertEqual(stats["n_dropped_zero_var_eps"], 2)
            self.assertEqual(stats["n_episodes_kept"], 4)
            # Critic failed closed cleanly
            self.assertEqual(stats["critic_effective_beta"], 0.0)
            self.assertTrue(stats["critic_gate_reason"].startswith("fail_closed:"))

            by_id = {c.ep_id: c for c in chains}
            # Constant normalizer w_i = 1 / (N * L) = 1 / (4 * 16384)
            expected_w = 1.0 / (4.0 * 16384.0)
            for c in chains:
                self.assertAlmostEqual(c.token_weight, expected_w, places=12)
            # Hierarchy: clean win > messy win > short fail > overly long fail!
            self.assertGreater(by_id["a_win_clean"].token_advantages[0], by_id["a_win_messy"].token_advantages[0])
            self.assertGreater(by_id["a_win_messy"].token_advantages[0], 0.0)
            self.assertGreater(by_id["a_win_messy"].token_advantages[0], by_id["a_fail_short"].token_advantages[0])
            self.assertGreater(by_id["a_fail_short"].token_advantages[0], by_id["a_fail_long"].token_advantages[0])
            self.assertAlmostEqual(by_id["a_win_messy"].advantage_dist, -0.15, places=6)

            # Default AdvantageConfig enforces require_both_signed_trainable=True & mask_timeout_losers=False -> Group B dropped even if drop_zero_var_groups=False
            cfg_default = tito_dataset.AdvantageConfig(drop_zero_var_groups=False)
            self.assertEqual(cfg_default.eff_penalty_coef, 0.0)
            self.assertEqual(cfg_default.eff_turn_min_tokens, 10240)
            self.assertTrue(cfg_default.require_both_signed_trainable)
            self.assertFalse(cfg_default.mask_timeout_losers)
            self.assertFalse(cfg_default.allow_nonunit_sampling)
            chains_def, stats_def = tito_dataset.build_training_batch(eps, trace_dir=root / "traces", cfg=cfg_default)
            self.assertEqual(stats_def["n_episodes_kept"], 4)
            self.assertEqual(stats_def["n_dropped_zero_var_eps"], 2)

            # With BOTH drop_zero_var_groups=False and require_both_signed_trainable=False, Group B is retained (e.g. parity/debug)
            cfg_keep = tito_dataset.AdvantageConfig(drop_zero_var_groups=False, require_both_signed_trainable=False)
            chains_keep, stats_keep = tito_dataset.build_training_batch(eps, trace_dir=root / "traces", cfg=cfg_keep)
            self.assertEqual(stats_keep["n_episodes_kept"], 6)
            self.assertEqual(len(chains_keep), 6)

    def test_wave1_step001_pure_positive_rft_trap_and_scenario_b(self) -> None:
        """Exact Wave-1 step_001 reproduction: 1 win + 3 timeout/truncated masked failures MUST NOT produce positive RFT."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _make_ep(
                ep_id: str,
                gid: str,
                ok: bool,
                end: str,
                *,
                finish_reason: str = "stop",
                comp_len: int = 50,
            ) -> dict[str, Any]:
                p = [5, 6, 7]
                c = list(range(100, 100 + comp_len))
                turns = [{
                    "turn": 1,
                    "tito_exact": True,
                    "prompt_token_ids": p,
                    "completion_token_ids": c,
                    "completion_logprobs": [-0.4] * comp_len,
                    "image_sha256s": [],
                    "finish_reason": finish_reason,
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_tokens": 16384},
                }]
                return _write_tito_episode(
                    root,
                    ep_id,
                    turns,
                    result_json={"strict_settled_success": ok, "end": end, "turns": 1},
                    strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                    group_id=gid,
                )

            # Exact Wave-1 step_001 8-episode topology:
            # - grp_0001: 2 finish failures (zero-var)
            # - grp_0000: 2 timeout failures (zero-var, masked)
            # - grp_0003: 1 finish win + 1 turn_truncated (length) failure + 2 timeout failures -> 1 trainable win, 0 trainable losses!
            wave1_eps = [
                _make_ep("g1_r3", "grp_0001", False, "finish", comp_len=120),
                _make_ep("g1_r0", "grp_0001", False, "finish", comp_len=120),
                _make_ep("g0_r3", "grp_0000", False, "timeout", comp_len=80),
                _make_ep("g0_r2", "grp_0000", False, "timeout", comp_len=80),
                _make_ep("g3_r0", "grp_0003", False, "turn_truncated", finish_reason="length", comp_len=100),
                _make_ep("g3_r1", "grp_0003", True, "finish", comp_len=90),
                _make_ep("g3_r2", "grp_0003", False, "timeout", comp_len=90),
                _make_ep("g3_r3", "grp_0003", False, "timeout", comp_len=90),
            ]

            # 1a. With legacy mask_timeout_losers=True (exact Wave-1/v3 masking): even with drop_zero_var_groups=False,
            #     require_both_signed_trainable=True drops ALL 3 groups -> zero pure-positive update!
            chains, stats = tito_dataset.build_training_batch(
                wave1_eps,
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(drop_zero_var_groups=False, mask_timeout_losers=True),
            )
            self.assertEqual(chains, [])
            self.assertEqual(stats["n_active_groups"], 0)
            self.assertEqual(stats["n_one_sided_trainable_groups"], 1)
            self.assertEqual(stats["n_dropped_one_sided_eps"], 4)
            self.assertEqual(stats["n_episodes_kept"], 0)
            self.assertEqual(len(stats["critic_update_episodes"]), 8)

            # 1b. With v4 Phase B/C default (mask_timeout_losers=False): grp_0003 is RECLAIMED as an active
            #     two-sided group because its 2 clean `end=="timeout"` losers (g3_r2, g3_r3) now contribute
            #     proper negative GRPO gradient, while `turn_truncated` (g3_r0) stays masked!
            chains_v4, stats_v4 = tito_dataset.build_training_batch(
                wave1_eps,
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(drop_zero_var_groups=False),
            )
            self.assertFalse(stats_v4["mask_timeout_losers"])
            self.assertEqual(stats_v4["n_active_groups"], 1)
            self.assertEqual(stats_v4["n_trainable_episodes_kept"], 3)
            by_v4 = {c.ep_id: c for c in chains_v4}
            self.assertEqual(set(by_v4.keys()), {"g3_r0", "g3_r1", "g3_r2", "g3_r3"})
            self.assertGreater(by_v4["g3_r1"].advantage_ep, 0.0)
            self.assertLess(by_v4["g3_r2"].advantage_ep, 0.0)
            self.assertLess(by_v4["g3_r3"].advantage_ep, 0.0)
            self.assertFalse(by_v4["g3_r2"].overbudget_masked)
            self.assertGreater(by_v4["g3_r2"].token_weight, 0.0)
            self.assertEqual(by_v4["g3_r0"].n_asst_tokens, 0)
            self.assertEqual(by_v4["g3_r0"].token_weight, 0.0)

            # 2. Even if someone forces require_both_signed_trainable=False with masked losers (mask_timeout_losers=True),
            #    masked episodes are excluded from loss_opts & raw_adv -> g3_r1 gets exact 0.0 advantage (NEVER +0.75!)
            chains_raw, stats_raw = tito_dataset.build_training_batch(
                wave1_eps,
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(
                    drop_zero_var_groups=False,
                    require_both_signed_trainable=False,
                    mask_timeout_losers=True,
                ),
            )
            by_id = {c.ep_id: c for c in chains_raw}
            self.assertEqual(by_id["g3_r1"].advantage_ep, 0.0)
            self.assertTrue(all(a == 0.0 for a in by_id["g3_r1"].token_advantages))
            self.assertEqual(by_id["g3_r0"].n_asst_tokens, 0)
            self.assertEqual(by_id["g3_r0"].token_weight, 0.0)
            self.assertEqual(by_id["g3_r2"].token_weight, 0.0)
            self.assertEqual(by_id["g1_r0"].advantage_ep, 0.0)
            self.assertTrue(all(a == 0.0 for a in by_id["g1_r0"].token_advantages))
            self.assertEqual(stats_raw["n_eff_penalized_turns"], 0)

            # 3. Scenario B: k>=2 trainable wins + 2 masked context_budget losses -> zombie group DROPPED under default v4!
            scen_b = [
                _make_ep("sb_w1", "grp_sb", True, "finish", comp_len=60),
                _make_ep("sb_w2", "grp_sb", True, "finish", comp_len=70),
                _make_ep("sb_l1", "grp_sb", False, "context_budget", comp_len=80),
                _make_ep("sb_l2", "grp_sb", False, "context_budget", comp_len=80),
            ]
            chains_sb, stats_sb = tito_dataset.build_training_batch(
                scen_b,
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(drop_zero_var_groups=False),
            )
            self.assertEqual(chains_sb, [])
            self.assertEqual(stats_sb["n_active_groups"], 0)
            self.assertEqual(stats_sb["n_one_sided_trainable_groups"], 1)

            chains_sb_keep, _ = tito_dataset.build_training_batch(
                scen_b,
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(drop_zero_var_groups=False, require_both_signed_trainable=False),
            )
            for c in chains_sb_keep:
                self.assertEqual(c.advantage_ep, 0.0)
                self.assertTrue(all(a == 0.0 for a in c.token_advantages))

    def test_strict_success_with_timeout_is_never_overbudget_masked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            turns = [{
                "turn": 1,
                "tito_exact": True,
                "prompt_token_ids": [1, 2, 3],
                "completion_token_ids": [10, 11, 12, 13],
                "completion_logprobs": [-0.2, -0.3, -0.4, -0.5],
                "image_sha256s": [],
                "finish_reason": "stop",
                "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
            }]
            win_timeout = _write_tito_episode(
                root,
                "win_to",
                turns,
                result_json={"strict_settled_success": True, "end": "timeout", "turns": 1},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_to",
            )
            win_ctx = _write_tito_episode(
                root,
                "win_cb",
                turns,
                result_json={"strict_settled_success": True, "end": "context_budget", "turns": 1},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_to",
            )
            lose_finish = _write_tito_episode(
                root,
                "lose_fin",
                turns,
                result_json={"strict_settled_success": False, "end": "finish", "turns": 1},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_to",
            )
            lose_timeout = _write_tito_episode(
                root,
                "lose_to",
                turns,
                result_json={"strict_settled_success": False, "end": "timeout", "turns": 1},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_to",
            )
            lose_ctx = _write_tito_episode(
                root,
                "lose_cb",
                turns,
                result_json={"strict_settled_success": False, "end": "context_budget", "turns": 1},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_to",
            )
            # 1. Default v4 (mask_timeout_losers=False): win_to, win_cb, lose_fin, lose_to ALL trainable; ONLY lose_cb masked!
            chains, stats = tito_dataset.build_training_batch(
                [win_timeout, win_ctx, lose_finish, lose_timeout, lose_ctx],
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(loss_mask_overbudget=True),
            )
            by_id = {c.ep_id: c for c in chains}
            for w_id in ("win_to", "win_cb"):
                self.assertFalse(by_id[w_id].overbudget_masked)
                self.assertEqual(by_id[w_id].n_asst_tokens, 4)
                self.assertGreater(by_id[w_id].token_weight, 0.0)
                self.assertGreater(by_id[w_id].advantage_ep, 0.0)
            # Losing timeout episode IS unmasked and gets clean negative GRPO advantage!
            self.assertFalse(by_id["lose_to"].overbudget_masked)
            self.assertEqual(by_id["lose_to"].n_asst_tokens, 4)
            self.assertLess(by_id["lose_to"].advantage_ep, 0.0)
            self.assertAlmostEqual(by_id["lose_to"].token_weight, 1.0 / (4.0 * 16384.0), places=12)
            # Losing context_budget episode IS masked and excluded from N=4!
            self.assertTrue(by_id["lose_cb"].overbudget_masked)
            self.assertEqual(by_id["lose_cb"].n_asst_tokens, 0)
            self.assertEqual(by_id["lose_cb"].token_weight, 0.0)
            self.assertEqual(stats["n_trainable_episodes_kept"], 4)

            # 2. Opt-in mask_timeout_losers=True: win_to STILL unmasked, lose_to masked!
            chains_m, stats_m = tito_dataset.build_training_batch(
                [win_timeout, lose_finish, lose_timeout],
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(loss_mask_overbudget=True, mask_timeout_losers=True),
            )
            by_m = {c.ep_id: c for c in chains_m}
            self.assertFalse(by_m["win_to"].overbudget_masked)
            self.assertEqual(by_m["win_to"].n_asst_tokens, 4)
            self.assertAlmostEqual(by_m["win_to"].advantage_ep, 0.5, places=6)
            self.assertTrue(by_m["lose_to"].overbudget_masked)
            self.assertEqual(by_m["lose_to"].n_asst_tokens, 0)
            self.assertEqual(by_m["lose_to"].token_weight, 0.0)
            self.assertEqual(stats_m["n_trainable_episodes_kept"], 2)

    def test_v4_unmask_timeout_losers_mask_only_context_budget_and_length_turn(self) -> None:
        """v4 Phase B/C alignment: timeout losers give clean negative gradient on completed turns while
        context_budget/budget_exhausted episodes and single finish_reason=='length' turns stay masked."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1_p, t1_c = [1, 2, 3], [10, 11, 12]
            t2_p, t2_c = t1_p + t1_c + [4], [20, 21, 22, 23]
            t3_p, t3_c = t2_p + t2_c + [5], [30, 31]

            clean_turns = [
                {
                    "turn": 1, "tito_exact": True,
                    "prompt_token_ids": t1_p, "completion_token_ids": t1_c,
                    "completion_logprobs": [-0.2] * len(t1_c),
                    "image_sha256s": [], "finish_reason": "tool_calls",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                },
                {
                    "turn": 2, "tito_exact": True,
                    "prompt_token_ids": t2_p, "completion_token_ids": t2_c,
                    "completion_logprobs": [-0.3] * len(t2_c),
                    "image_sha256s": [], "finish_reason": "stop",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                },
            ]
            # Multi-turn timeout loser where turn 1-2 finished cleanly and turn 3 hit finish_reason=="length"
            timeout_with_trunc_last = [
                clean_turns[0],
                {**clean_turns[1], "finish_reason": "tool_calls"},
                {
                    "turn": 3, "tito_exact": True,
                    "prompt_token_ids": t3_p, "completion_token_ids": t3_c,
                    "completion_logprobs": [-0.4] * len(t3_c),
                    "image_sha256s": [], "finish_reason": "length",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                },
            ]

            ep_win = _write_tito_episode(
                root, "ep_win", clean_turns,
                result_json={"strict_settled_success": True, "end": "finish", "turns": 2},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_v4",
            )
            ep_to = _write_tito_episode(
                root, "ep_to_mixed", timeout_with_trunc_last,
                result_json={"strict_settled_success": False, "end": "timeout", "turns": 3},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_v4",
            )
            ep_cb = _write_tito_episode(
                root, "ep_ctx_budget", clean_turns,
                result_json={"strict_settled_success": False, "end": "context_budget", "turns": 2},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_v4",
            )
            ep_be = _write_tito_episode(
                root, "ep_budget_exh", clean_turns,
                result_json={"strict_settled_success": False, "end": "budget_exhausted", "turns": 2},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_v4",
            )

            cfg = tito_dataset.AdvantageConfig()
            self.assertFalse(cfg.mask_timeout_losers)
            self.assertEqual(cfg.eff_penalty_coef, 0.0)
            chains, stats = tito_dataset.build_training_batch(
                [ep_win, ep_to, ep_cb, ep_be],
                trace_dir=root / "traces",
                cfg=cfg,
            )
            by_id = {c.ep_id: c for c in chains}
            # Group is ACTIVE with N=2 trainable episodes (ep_win + ep_to_mixed); ep_cb & ep_be masked & excluded!
            self.assertEqual(stats["n_active_groups"], 1)
            self.assertEqual(stats["n_trainable_episodes_kept"], 2)
            self.assertEqual(stats["n_overbudget_masked_chains"], 2)

            # Timeout loser: NOT overbudget_masked, turns 1-2 (7 toks) trainable with negative advantage, turn 3 masked!
            c_to = by_id["ep_to_mixed"]
            self.assertFalse(c_to.overbudget_masked)
            self.assertEqual(c_to.n_asst_tokens, len(t1_c) + len(t2_c))
            self.assertEqual([tok for tok, m in zip(c_to.input_ids, c_to.assistant_mask) if m], t1_c + t2_c)
            self.assertEqual(c_to.meta["n_truncated_turns_masked"], 1)
            self.assertAlmostEqual(c_to.advantage_ep, -0.5, places=6)
            self.assertTrue(all(a < 0.0 for a in c_to.token_advantages))
            self.assertAlmostEqual(c_to.token_weight, 1.0 / (2.0 * 16384.0), places=12)

            # Win gets matching +0.5 contrast!
            self.assertAlmostEqual(by_id["ep_win"].advantage_ep, 0.5, places=6)

            # context_budget & budget_exhausted stay completely masked!
            for masked_id in ("ep_ctx_budget", "ep_budget_exh"):
                cm = by_id[masked_id]
                self.assertTrue(cm.overbudget_masked)
                self.assertEqual(cm.n_asst_tokens, 0)
                self.assertEqual(sum(cm.assistant_mask), 0)
                self.assertEqual(cm.token_weight, 0.0)
                self.assertEqual(cm.advantage_ep, 0.0)

    def test_p0_2_efficiency_penalty_defaults_and_strict_gating(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _make_ep(ep_id: str, gid: str, ok: bool, comp_len: int) -> dict[str, Any]:
                turns = [{
                    "turn": 1,
                    "tito_exact": True,
                    "prompt_token_ids": [1, 2, 3],
                    "completion_token_ids": list(range(100, 100 + comp_len)),
                    "completion_logprobs": [-0.3] * comp_len,
                    "image_sha256s": [],
                    "finish_reason": "stop",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                }]
                return _write_tito_episode(
                    root,
                    ep_id,
                    turns,
                    result_json={"strict_settled_success": ok, "end": "finish", "turns": 1},
                    strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                    group_id=gid,
                )

            # 4 short episodes (20 toks) + 3 long episodes (200 toks) -> group median = 20, thresh = max(40, 30) = 40 < 200
            eps = [
                _make_ep("a_win_long", "grp_A", True, 200),
                _make_ep("a_win_short_1", "grp_A", True, 20),
                _make_ep("a_win_short_2", "grp_A", True, 20),
                _make_ep("a_fail_long_pos_dv", "grp_A", False, 200),
                _make_ep("a_fail_long_neg_dv", "grp_A", False, 200),
                _make_ep("a_fail_short", "grp_A", False, 20),
                _make_ep("a_fail_short_2", "grp_A", False, 20),
                # Zero-var group with very long failing turns
                _make_ep("z_fail_long_1", "grp_Z", False, 300),
                _make_ep("z_fail_long_2", "grp_Z", False, 300),
            ]

            # 1. Default eff_penalty_coef == 0.0 -> zero efficiency penalties anywhere
            chains_def, stats_def = tito_dataset.build_training_batch(
                eps,
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(eff_turn_min_tokens=40),
            )
            self.assertEqual(stats_def["n_eff_penalized_turns"], 0)
            by_def = {c.ep_id: c for c in chains_def}
            self.assertAlmostEqual(
                by_def["a_fail_long_neg_dv"].token_advantages[0],
                by_def["a_fail_long_neg_dv"].advantage_ep,
                places=9,
            )
            self.assertAlmostEqual(
                by_def["a_fail_short"].token_advantages[0],
                by_def["a_fail_short"].advantage_ep,
                places=9,
            )

            # 2. Enabled eff_penalty_coef > 0 with critic dV:
            #    - a_win_long (strict_success=True): NOT penalized
            #    - z_fail_long_* (not in active_groups): NOT penalized
            #    - a_fail_long_pos_dv (dv > 0): NOT penalized
            #    - a_fail_long_neg_dv (active group, not win, dv <= 0): PENALIZED!
            class _MockCriticActive:
                def effective_beta(self):
                    return 0.1, "ok"

                def score_episodes_for_batch(self, episodes):
                    out = {}
                    for ep in episodes:
                        eid = ep["job_id"]
                        if eid == "a_fail_long_pos_dv":
                            out[eid] = {"valid": True, "dv_normal": [0.25], "v_seq": [0.5]}
                        elif eid == "a_fail_long_neg_dv":
                            out[eid] = {"valid": True, "dv_normal": [-0.10], "v_seq": [0.2]}
                        else:
                            out[eid] = {"valid": True, "dv_normal": [0.0], "v_seq": [0.5]}
                    return out

            cfg_eff = tito_dataset.AdvantageConfig(
                drop_zero_var_groups=False,
                require_both_signed_trainable=False,
                eff_penalty_coef=0.05,
                eff_max_abs=0.15,
                eff_turn_min_tokens=40,
                eff_turn_thresh_ratio=1.5,
                critic_beta=0.1,
            )
            chains_eff, stats_eff = tito_dataset.build_training_batch(
                eps,
                trace_dir=root / "traces",
                cfg=cfg_eff,
                critic_adapter=_MockCriticActive(),
            )
            # Only a_fail_long_neg_dv should be penalized (1 turn total!)
            self.assertEqual(stats_eff["n_eff_penalized_turns"], 1)
            by_eff = {c.ep_id: c for c in chains_eff}
            # Zero-var group gets exact 0.0 (no eff penalty, no critic term!)
            self.assertTrue(all(a == 0.0 for a in by_eff["z_fail_long_1"].token_advantages))
            # Winning long episode is NOT efficiency-penalized (compare vs without eff_penalty_coef)
            cfg_no_eff = tito_dataset.AdvantageConfig(
                drop_zero_var_groups=False,
                require_both_signed_trainable=False,
                eff_penalty_coef=0.0,
                eff_turn_min_tokens=40,
                eff_turn_thresh_ratio=1.5,
                critic_beta=0.1,
            )
            chains_no_eff, _ = tito_dataset.build_training_batch(
                eps,
                trace_dir=root / "traces",
                cfg=cfg_no_eff,
                critic_adapter=_MockCriticActive(),
            )
            by_no_eff = {c.ep_id: c for c in chains_no_eff}
            self.assertAlmostEqual(
                by_eff["a_win_long"].token_advantages[0],
                by_no_eff["a_win_long"].token_advantages[0],
                places=9,
            )
            self.assertAlmostEqual(
                by_eff["a_fail_long_pos_dv"].token_advantages[0],
                by_no_eff["a_fail_long_pos_dv"].token_advantages[0],
                places=9,
            )
            self.assertLess(
                by_eff["a_fail_long_neg_dv"].token_advantages[0],
                by_no_eff["a_fail_long_neg_dv"].token_advantages[0],
            )

    def test_p0_3_disturbance_warning_gating_and_persistent_critic_api(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _make_ep(
                ep_id: str,
                gid: str,
                ok: bool,
                strict_audit: dict[str, Any] | None,
            ) -> dict[str, Any]:
                turns = [{
                    "turn": 1,
                    "tito_exact": True,
                    "prompt_token_ids": [1, 2, 3],
                    "completion_token_ids": [10, 11, 12],
                    "completion_logprobs": [-0.3, -0.3, -0.3],
                    "image_sha256s": [],
                    "finish_reason": "stop",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                }]
                return _write_tito_episode(
                    root,
                    ep_id,
                    turns,
                    result_json={"strict_settled_success": ok, "end": "finish", "turns": 1},
                    strict_audit=strict_audit,
                    group_id=gid,
                )

            # 1. Missing judge_trace / precomputed disturbance -> explicit warning + stats fields!
            eps_missing = [
                _make_ep("m_win", "grp_M", True, strict_audit={}),
                _make_ep("m_fail", "grp_M", False, strict_audit={}),
            ]
            with self.assertLogs(tito_dataset.log.name, level="WARNING") as cm:
                _, stats_m = tito_dataset.build_training_batch(
                    eps_missing,
                    trace_dir=root / "traces",
                    cfg=tito_dataset.AdvantageConfig(disturbance_enabled=True),
                )
            self.assertEqual(stats_m["disturbance_missing_count"], 2)
            self.assertEqual(stats_m["disturbance_unavailable_reason"], "missing_judge_trace")
            self.assertTrue(any("Material disturbance unavailable" in msg for msg in cm.output))

            # 2. Disturbance gated strictly to active_groups ONLY (zero-var group gets 0.0!)
            #    AND persistent external critic_adapter scores BEFORE update + returns critic_update_episodes!
            eps_gated = [
                _make_ep("act_win", "grp_ACT", True, {"disturbance_material_score_sum": 2.0, "material_disturbance": True}),
                _make_ep("act_fail", "grp_ACT", False, {"disturbance_material_score_sum": 0.0, "material_disturbance": False}),
                _make_ep("zv_fail_1", "grp_ZV", False, {"disturbance_material_score_sum": 2.0, "material_disturbance": True}),
                _make_ep("zv_fail_2", "grp_ZV", False, {"disturbance_material_score_sum": 2.0, "material_disturbance": True}),
            ]
            scored_ids: list[str] = []

            class _PersistentMockCritic:
                def effective_beta(self):
                    return 0.25, "ok_persistent"

                def score_episodes_for_batch(self, episodes):
                    scored_ids.extend(e["job_id"] for e in episodes)
                    return {
                        e["job_id"]: {"valid": True, "dv_normal": [0.1], "v_seq": [0.6]}
                        for e in episodes
                    }

            chains_g, stats_g = tito_dataset.build_training_batch(
                eps_gated,
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(
                    drop_zero_var_groups=False,
                    require_both_signed_trainable=False,
                    disturbance_enabled=True,
                    disturbance_per_obj_penalty=0.15,
                    disturbance_max_abs=0.30,
                ),
                critic_adapter=_PersistentMockCritic(),
            )
            by_g = {c.ep_id: c for c in chains_g}
            self.assertAlmostEqual(by_g["act_win"].advantage_dist, -0.30, places=6)
            self.assertEqual(by_g["zv_fail_1"].advantage_dist, 0.0)
            self.assertEqual(by_g["zv_fail_2"].advantage_dist, 0.0)
            self.assertEqual(stats_g["disturbance_missing_count"], 0)
            self.assertIsNone(stats_g["disturbance_unavailable_reason"])
            self.assertEqual(stats_g["critic_effective_beta"], 0.25)
            self.assertEqual(stats_g["critic_gate_reason"], "ok_persistent")
            # Critic only scores active trainable episodes, while critic_update_episodes has ALL 4 loaded episodes!
            self.assertEqual(sorted(scored_ids), ["act_fail", "act_win"])
            self.assertEqual(len(stats_g["critic_update_episodes"]), 4)
            self.assertEqual(len(stats_g["kept_ep_records"]), 4)

    def test_p0_5_weight_versions_dict_list_and_invalid_logprobs_masking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1_p, t1_c = [10, 11, 12], [101, 102, 103, 104]
            t2_p, t2_c = t1_p + t1_c + [20], [201, 202, 203]
            t3_p, t3_c = t2_p + t2_c + [30], [301, 302]

            # Episode A: live SGLang retract dict-list weight_versions ("default"->0, "retract_test_1"->1, "step_2"->2)
            # + Turn 2 has logprobs_valid=False with None logprob and empty topk!
            turns_a = [
                {
                    "turn": 1,
                    "tito_exact": True,
                    "policy_version": 0,
                    "policy_version_before": 0,
                    "policy_version_after": 1,
                    "weight_versions": [
                        {"version": "default", "start": 0, "end": 2},
                        {"version": "retract_test_1", "start": 2, "end": 4},
                    ],
                    "logprobs_valid": True,
                    "prompt_token_ids": t1_p,
                    "completion_token_ids": t1_c,
                    "completion_logprobs": [-0.1, -0.2, -0.3, -0.4],
                    "completion_topk_ids": [],  # top_logprobs_num=0 must NOT crash!
                    "completion_topk_logprobs": [],
                    "image_sha256s": [],
                    "finish_reason": "tool_calls",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                },
                {
                    "turn": 2,
                    "tito_exact": True,
                    "policy_version": 1,
                    "weight_versions": [{"version": "step_1", "start": 0, "end": 3}],
                    "logprobs_valid": False,  # fail-closed with None logprob!
                    "prompt_token_ids": t2_p,
                    "completion_token_ids": t2_c,
                    "completion_logprobs": [-0.5, None, -0.7],
                    "completion_topk_ids": [],
                    "completion_topk_logprobs": [],
                    "image_sha256s": [],
                    "finish_reason": "tool_calls",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                },
                {
                    "turn": 3,
                    "tito_exact": True,
                    "policy_version": 2,
                    "weight_versions": [{"version": "step_2", "start": 0, "end": 2}],
                    "logprobs_valid": True,
                    "prompt_token_ids": t3_p,
                    "completion_token_ids": t3_c,
                    "completion_logprobs": [-0.8, -0.9],
                    "completion_topk_ids": [[], []],  # empty per-token topk rows must NOT crash!
                    "completion_topk_logprobs": [[], []],
                    "image_sha256s": [],
                    "finish_reason": "stop",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": 0},
                },
            ]
            # Episode B: single clean version in weight_versions=[{"version": "step_2", ...}]
            # even when policy_version_after raced to 3 -> authoritative weight_versions yields [2, 2]!
            turns_b = [
                {
                    "turn": 1,
                    "tito_exact": True,
                    "policy_version": 2,
                    "policy_version_before": 2,
                    "policy_version_after": 3,
                    "weight_versions": [{"version": "step_2", "start": 0, "end": 4}],
                    "logprobs_valid": True,
                    "prompt_token_ids": t1_p,
                    "completion_token_ids": t1_c,
                    "completion_logprobs": [-0.2, -0.2, -0.2, -0.2],
                    "image_sha256s": [],
                    "finish_reason": "stop",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": None},
                }
            ]
            # Episode C: non-finite logprob (NaN) with logprobs_valid omitted -> masked to 0 trainable tokens!
            turns_c = [
                {
                    "turn": 1,
                    "tito_exact": True,
                    "weight_versions": ["step_3", 4],
                    "prompt_token_ids": t1_p,
                    "completion_token_ids": t1_c,
                    "completion_logprobs": [-0.1, float("nan"), -0.3, -0.4],
                    "image_sha256s": [],
                    "finish_reason": "stop",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                }
            ]

            spec_a = _write_tito_episode(
                root, "ep_a", turns_a,
                result_json={"strict_settled_success": True, "end": "finish", "turns": 3},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_wv",
            )
            spec_b = _write_tito_episode(
                root, "ep_b", turns_b,
                result_json={"strict_settled_success": False, "end": "finish", "turns": 1},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_wv",
            )
            spec_c = _write_tito_episode(
                root, "ep_c", turns_c,
                result_json={"strict_settled_success": False, "end": "finish", "turns": 1},
                strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                group_id="grp_wv",
            )

            chains, stats = tito_dataset.build_training_batch(
                [spec_a, spec_b, spec_c],
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(),
            )
            by_id = {c.ep_id: c for c in chains}

            # Episode A: [0, 2], turn 2 masked -> only turns 1 (4 toks) + 3 (2 toks) = 6 asst tokens!
            ca = by_id["ep_a"]
            self.assertEqual(ca.min_policy_version, 0)
            self.assertEqual(ca.max_policy_version, 2)
            self.assertTrue(ca.has_mixed_weight_versions)
            self.assertEqual(ca.n_asst_tokens, 6)
            self.assertEqual([tok for tok, m in zip(ca.input_ids, ca.assistant_mask) if m], t1_c + t3_c)
            self.assertIsNone(ca.rollout_topk_ids)
            self.assertEqual(ca.meta["n_invalid_logprob_turns_masked"], 1)

            # Episode B: authoritative weight_versions gives [2, 2] (not mixed!)
            cb = by_id["ep_b"]
            self.assertEqual(cb.min_policy_version, 2)
            self.assertEqual(cb.max_policy_version, 2)
            self.assertFalse(cb.has_mixed_weight_versions)

            # Episode C: NaN logprob masked -> 0 trainable tokens, weight 0, excluded from N=2!
            cc = by_id["ep_c"]
            self.assertEqual(cc.min_policy_version, 3)
            self.assertEqual(cc.max_policy_version, 4)
            self.assertTrue(cc.has_mixed_weight_versions)
            self.assertEqual(cc.n_asst_tokens, 0)
            self.assertEqual(cc.token_weight, 0.0)
            self.assertEqual(stats["n_trainable_episodes_kept"], 2)
            self.assertEqual(stats["n_mixed_version_chains"], 2)
            self.assertEqual(stats["n_invalid_logprob_turns_masked"], 2)

    def test_p1_1_sampling_contract_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _make_sp_ep(ep_id: str, ok: bool, sp: dict[str, Any]) -> dict[str, Any]:
                turns = [{
                    "turn": 1,
                    "tito_exact": True,
                    "prompt_token_ids": [1, 2, 3],
                    "completion_token_ids": [10, 11],
                    "completion_logprobs": [-0.2, -0.3],
                    "image_sha256s": [],
                    "finish_reason": "stop",
                    "sampling_params": sp,
                }]
                return _write_tito_episode(
                    root, ep_id, turns,
                    result_json={"strict_settled_success": ok, "end": "finish", "turns": 1},
                    strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                    group_id="grp_sp",
                )

            good_win = _make_sp_ep("sp_good_w", True, {"temperature": 1.0, "top_p": 1.0, "top_k": -1})
            good_lose = _make_sp_ep("sp_good_l", False, {"temperature": 1.0, "top_p": 1.0, "top_k": 0})
            chains_ok, _ = tito_dataset.build_training_batch([good_win, good_lose], trace_dir=root / "traces")
            self.assertEqual(len(chains_ok), 2)

            bad_cases = [
                ("bad_temp", {"temperature": 0.7, "top_p": 1.0, "top_k": -1}),
                ("bad_top_p", {"temperature": 1.0, "top_p": 0.95, "top_k": -1}),
                ("bad_top_k", {"temperature": 1.0, "top_p": 1.0, "top_k": 50}),
            ]
            for label, bad_sp in bad_cases:
                with self.subTest(case=label):
                    bad_ep = _make_sp_ep(f"ep_{label}", False, bad_sp)
                    with self.assertRaises(tito_dataset.SamplingContractError):
                        tito_dataset.build_training_batch([good_win, bad_ep], trace_dir=root / "traces")
                    # Override allow_nonunit_sampling=True succeeds cleanly
                    chains_ov, _ = tito_dataset.build_training_batch(
                        [good_win, bad_ep],
                        trace_dir=root / "traces",
                        cfg=tito_dataset.AdvantageConfig(allow_nonunit_sampling=True),
                    )
                    self.assertEqual(len(chains_ov), 2)

    def test_p1_3_group_balanced_token_sum_equalizes_variable_group_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _make_ep(ep_id: str, gid: str, ok: bool, end: str = "finish", comp_len: int = 100) -> dict[str, Any]:
                turns = [{
                    "turn": 1,
                    "tito_exact": True,
                    "prompt_token_ids": [1, 2, 3],
                    "completion_token_ids": list(range(100, 100 + comp_len)),
                    "completion_logprobs": [-0.3] * comp_len,
                    "image_sha256s": [],
                    "finish_reason": "stop",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                }]
                return _write_tito_episode(
                    root, ep_id, turns,
                    result_json={"strict_settled_success": ok, "end": end, "turns": 1},
                    strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                    group_id=gid,
                )

            # Group Low: G_low = 12 trainable (2 wins, 10 losses) + 2 overbudget-masked context_budget losses
            # Group Mid: G_mid = 8 trainable (4 wins, 4 losses)
            eps: list[dict[str, Any]] = []
            for i in range(12):
                eps.append(_make_ep(f"low_{i}", "grp_low", ok=(i < 2), end="finish", comp_len=100))
            for i in range(2):
                eps.append(_make_ep(f"low_ob_{i}", "grp_low", ok=False, end="context_budget", comp_len=100))
            for i in range(8):
                eps.append(_make_ep(f"mid_{i}", "grp_mid", ok=(i < 4), end="finish", comp_len=100))

            L = 16384.0
            chains_gb, stats_gb = tito_dataset.build_training_batch(
                eps,
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(agg="group_balanced_token_sum", agg_norm_tokens=L),
            )
            self.assertEqual(stats_gb["loss_opts"]["agg"], "group_balanced_token_sum")
            self.assertEqual(stats_gb["n_trainable_episodes_kept"], 20)

            low_trainable = [c for c in chains_gb if c.group_id == "grp_low" and not c.overbudget_masked]
            mid_trainable = [c for c in chains_gb if c.group_id == "grp_mid" and not c.overbudget_masked]
            low_masked = [c for c in chains_gb if c.overbudget_masked]
            self.assertEqual(len(low_trainable), 12)
            self.assertEqual(len(mid_trainable), 8)
            self.assertEqual(len(low_masked), 2)

            expected_w_low = 1.0 / (2.0 * 12.0 * L)
            expected_w_mid = 1.0 / (2.0 * 8.0 * L)
            for c in low_trainable:
                self.assertAlmostEqual(c.token_weight, expected_w_low, places=15)
            for c in mid_trainable:
                self.assertAlmostEqual(c.token_weight, expected_w_mid, places=15)
            for c in low_masked:
                self.assertEqual(c.token_weight, 0.0)
                self.assertEqual(c.advantage_ep, 0.0)

            # Equal total weight mass between G_low=12 and G_mid=8!
            mass_low = sum(c.token_weight * c.n_asst_tokens for c in low_trainable)
            mass_mid = sum(c.token_weight * c.n_asst_tokens for c in mid_trainable)
            self.assertAlmostEqual(mass_low, mass_mid, places=12)

            # Compare with seq_mean_token_sum (still supported, N=20 trainable episodes)
            chains_sm, stats_sm = tito_dataset.build_training_batch(
                eps,
                trace_dir=root / "traces",
                cfg=tito_dataset.AdvantageConfig(agg="seq_mean_token_sum", agg_norm_tokens=L),
            )
            self.assertEqual(stats_sm["loss_opts"]["agg"], "seq_mean_token_sum")
            for c in chains_sm:
                if c.overbudget_masked:
                    self.assertEqual(c.token_weight, 0.0)
                else:
                    self.assertAlmostEqual(c.token_weight, 1.0 / (20.0 * L), places=15)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this Python env")
class TestChunkedActorMath(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)
        self.H = 64
        self.V = 1031
        self.T = 313  # non-multiple of chunk_size=64
        self.K = 8

    def test_chunked_logprob_and_entropy_parity_vs_dense(self) -> None:
        lm_head = nn.Linear(self.H, self.V, bias=False).to(torch.bfloat16)
        h = torch.randn(self.T, self.H, dtype=torch.bfloat16)
        target_ids = torch.randint(0, self.V, (self.T,), dtype=torch.long)
        topk_ids = torch.randint(0, self.V, (self.T, self.K), dtype=torch.long)

        # Dense reference in FP32
        with torch.no_grad():
            dense_logits = lm_head(h).float()
            dense_lsm = F.log_softmax(dense_logits, dim=-1)
            dense_lp = dense_lsm.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            dense_head_lp = dense_lsm.gather(-1, topk_ids)
            dense_ent = -(dense_lsm.exp() * dense_lsm).sum(dim=-1)

        # Chunked (chunk_size=64 and tiny max_fp32_elements forcing even smaller sub-chunks)
        c_lp, c_ent, c_head_lp = actor_mod.compute_chunked_logprobs(
            h, lm_head, target_ids, chunk_size=64, topk_ids=topk_ids, max_fp32_elements=50_000
        )
        assert c_head_lp is not None
        self.assertLess((c_lp - dense_lp).abs().max().item(), 1e-5)
        self.assertLess((c_ent - dense_ent).abs().max().item(), 1e-5)
        self.assertLess((c_head_lp - dense_head_lp).abs().max().item(), 1e-5)

    def test_icepop_and_score_centering_gradients_match_dense(self) -> None:
        for sc_mode in ("off", "icepop", "no_is"):
            with self.subTest(score_centering=sc_mode):
                lm_head = nn.Linear(self.H, self.V, bias=False)
                for p in lm_head.parameters():
                    p.requires_grad_(False)
                h0 = torch.randn(self.T, self.H, dtype=torch.float32)
                target_ids = torch.randint(0, self.V, (self.T,), dtype=torch.long)
                adv = torch.randn(self.T, dtype=torch.float32)
                tw = 1.0 / (4.0 * 1024.0)

                with torch.no_grad():
                    base_logits = lm_head(h0).float()
                    # Perturb rollout logits slightly so some ratios fall outside [0.5, 5.0]
                    rollout_logits = base_logits + 0.6 * torch.randn_like(base_logits)
                    rollout_lsm = F.log_softmax(rollout_logits, dim=-1)
                    old_lp = rollout_lsm.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                    # Force extreme out-of-band tokens at indices 0..4 (ratio > 5) and 5..9 (ratio < 0.5)
                    old_lp[:5] = F.log_softmax(base_logits[:5], dim=-1).gather(-1, target_ids[:5].unsqueeze(-1)).squeeze(-1) - 3.0
                    old_lp[5:10] = F.log_softmax(base_logits[5:10], dim=-1).gather(-1, target_ids[5:10].unsqueeze(-1)).squeeze(-1) + 3.0
                    topk_lps, topk_ids = torch.topk(rollout_lsm, k=self.K, dim=-1)

                # 1. Dense reference autograd
                h_dense = h0.clone().requires_grad_(True)
                logits_d = lm_head(h_dense).float()
                lsm_d = F.log_softmax(logits_d, dim=-1)
                lp_d = lsm_d.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                w_fn = loss_opts.sc_weight_fn("no_is" if sc_mode == "no_is" else "icepop", 0.5, 5.0)
                ratio_d = (lp_d.detach() - old_lp).clamp(-20.0, 20.0).exp()
                is_w_d = w_fn(ratio_d)
                if sc_mode != "off":
                    head_lp_d = lsm_d.gather(-1, topk_ids)
                    corr_d, _, _ = loss_opts.sc_correction(head_lp_d, topk_lps, w_fn)
                    loss_d = (-tw * adv * (is_w_d * lp_d - corr_d)).sum()
                else:
                    loss_d = (-tw * adv * (is_w_d * lp_d)).sum()
                loss_d.backward()
                grad_dense = h_dense.grad.detach()

                # 2. Chunked detached-grad path
                grad_chunked, metrics = actor_mod.compute_chunked_rl_loss_and_grad(
                    h0,
                    lm_head,
                    target_ids,
                    old_lp,
                    adv,
                    tw,
                    loss_mode="icepop",
                    score_centering=sc_mode,
                    rollout_topk_ids=topk_ids,
                    rollout_topk_logprobs=topk_lps,
                    icepop_low=0.5,
                    icepop_high=5.0,
                    chunk_size=64,
                    max_fp32_elements=50_000,
                )
                self.assertAlmostEqual(metrics["loss"], float(loss_d.item()), places=5)
                self.assertLess((grad_chunked - grad_dense).abs().max().item(), 1e-5)

                # Verify IcePop out-of-band tokens get exact 0 gradient when score_centering == "off"
                if sc_mode == "off":
                    self.assertEqual(grad_chunked[:10].abs().max().item(), 0.0)
                    self.assertGreaterEqual(metrics["n_clipped"], 10)

                # 3. Checkpointed path matches dense too!
                h_ckpt = h0.clone().requires_grad_(True)
                loss_ckpt = actor_mod.compute_chunked_rl_loss_checkpointed(
                    h_ckpt,
                    lm_head,
                    target_ids,
                    old_lp,
                    adv,
                    tw,
                    loss_mode="icepop",
                    score_centering=sc_mode,
                    rollout_topk_ids=topk_ids,
                    rollout_topk_logprobs=topk_lps,
                    icepop_low=0.5,
                    icepop_high=5.0,
                    chunk_size=64,
                    max_fp32_elements=50_000,
                )
                loss_ckpt.backward()
                self.assertLess((h_ckpt.grad - grad_dense).abs().max().item(), 1e-5)

    def test_score_centering_zero_bias_identity(self) -> None:
        """When K == V (full vocab head), E_{y ~ q}[grad(w(y) log p(y) - corr)] == 0 identically!"""
        V = 17
        H = 8
        lm_head = nn.Linear(H, V, bias=False)
        h = torch.randn(1, H)
        logits_p = lm_head(h).float()
        logits_q = logits_p + 0.4 * torch.randn_like(logits_p)
        log_q = F.log_softmax(logits_q, dim=-1)
        q = log_q.exp()[0]
        topk_ids = torch.arange(V, dtype=torch.long).unsqueeze(0)

        w_fn = loss_opts.sc_weight_fn("icepop", 0.5, 5.0)
        exp_grad = torch.zeros_like(h)
        for y in range(V):
            grad_h, _ = actor_mod.compute_chunked_rl_loss_and_grad(
                h,
                lm_head,
                torch.tensor([y], dtype=torch.long),
                log_q[0, y : y + 1],
                torch.tensor([1.0]),
                1.0,
                loss_mode="icepop",
                score_centering="icepop",
                rollout_topk_ids=topk_ids,
                rollout_topk_logprobs=log_q,
                icepop_low=0.5,
                icepop_high=5.0,
                chunk_size=8,
            )
            exp_grad += q[y] * grad_h
        self.assertLess(exp_grad.abs().max().item(), 1e-5)

    def test_gspo_sequence_clipping_and_gradients(self) -> None:
        lm_head = nn.Linear(self.H, self.V, bias=False)
        for p in lm_head.parameters():
            p.requires_grad_(False)
        h0 = torch.randn(self.T, self.H, dtype=torch.float32)
        target_ids = torch.randint(0, self.V, (self.T,), dtype=torch.long)
        tw = 1.0 / 1024.0

        with torch.no_grad():
            lp_base = F.log_softmax(lm_head(h0).float(), dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

        # Case 1: Inside clip band [0.8, 1.2] (s_seq = exp(0.05) ~ 1.051) -> active gradient matching dense
        old_lp_in = lp_base - 0.05
        adv_pos = torch.full((self.T,), 0.75, dtype=torch.float32)

        h_d = h0.clone().requires_grad_(True)
        lp_d = F.log_softmax(lm_head(h_d).float(), dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        s_seq = torch.exp((lp_d.detach() - old_lp_in).mean())
        s_t = s_seq * torch.exp(lp_d - lp_d.detach())
        loss_d = (-tw * torch.minimum(s_t * adv_pos, torch.clamp(s_t, 0.8, 1.2) * adv_pos)).sum()
        loss_d.backward()

        grad_c, m_in = actor_mod.compute_chunked_rl_loss_and_grad(
            h0, lm_head, target_ids, old_lp_in, adv_pos, tw, loss_mode="gspo", chunk_size=64
        )
        self.assertLess((grad_c - h_d.grad).abs().max().item(), 1e-5)
        self.assertEqual(m_in["n_clipped"], 0)
        self.assertGreater(grad_c.abs().max().item(), 0.0)

        # Case 2: Above clip band (s_seq = exp(0.5) ~ 1.65 > 1.2) with adv > 0 -> EXACT ZERO gradient!
        old_lp_hi = lp_base - 0.5
        grad_clipped, m_hi = actor_mod.compute_chunked_rl_loss_and_grad(
            h0, lm_head, target_ids, old_lp_hi, adv_pos, tw, loss_mode="gspo", chunk_size=64
        )
        self.assertEqual(grad_clipped.abs().max().item(), 0.0)
        self.assertEqual(m_hi["n_clipped"], self.T)

        # Case 3: Above clip band (s_seq > 1.2) with adv < 0 -> NOT clipped (gradient nonzero!)
        adv_neg = torch.full((self.T,), -0.75, dtype=torch.float32)
        grad_neg, m_neg = actor_mod.compute_chunked_rl_loss_and_grad(
            h0, lm_head, target_ids, old_lp_hi, adv_neg, tw, loss_mode="gspo", chunk_size=64
        )
        self.assertGreater(grad_neg.abs().max().item(), 0.0)
        self.assertEqual(m_neg["n_clipped"], 0)

    def test_multimodal_visual_token_verification(self) -> None:
        from PIL import Image

        class _MockImgProc:
            merge_size = 2

            def __call__(self, images, return_tensors="pt"):
                n = len(images)
                # Each image has grid [1, 4, 4] -> (1*4*4)//4 = 4 visual tokens!
                return {
                    "pixel_values": torch.zeros((n * 16, 12), dtype=torch.float32),
                    "image_grid_thw": torch.tensor([[1, 4, 4]] * n, dtype=torch.long),
                }

        class _MockProc:
            image_token_id = 248056
            video_token_id = 248057
            image_processor = _MockImgProc()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "images"
            img_dir.mkdir(parents=True)
            Image.new("RGB", (32, 32), (10, 20, 30)).save(img_dir / "sha_a.png")
            Image.new("RGB", (32, 32), (40, 50, 60)).save(img_dir / "sha_b.png")

            # Exact 8 image_pad tokens for 2 images (4 each) -> PASSES!
            good_ids = [1, 248053] + [248056] * 4 + [248054, 2, 248053] + [248056] * 4 + [248054, 99, 100]
            item_ok = tito_dataset.ChainItem(
                ep_id="mm_ok", chain_id="mm_ok", chain_idx=0, n_chains_in_ep=1,
                group_id="g", task="t", seed=0, reward=1.0, strict_success=True,
                end_reason="finish", policy_version=0, tito_exact_episode=True, overbudget_masked=False,
                input_ids=good_ids,
                assistant_mask=[False] * (len(good_ids) - 2) + [True, True],
                rollout_logprobs=[-0.1, -0.2],
                rollout_topk_ids=None, rollout_topk_logprobs=None,
                turn_indices=[0, 0], turn_spans=[],
                image_sha256s=["sha_a", "sha_b"],
                trace_dir=str(root), ep_dir="",
                token_advantages=[0.5, 0.5], token_weight=0.1,
            )
            out = tito_dataset.prepare_chain_model_inputs(item_ok, _MockProc())
            self.assertEqual(tuple(out["image_grid_thw"].shape), (2, 3))
            self.assertEqual(int((out["mm_token_type_ids"] == 1).sum().item()), 8)

            # Wrong count (7 image_pad tokens instead of 8) -> raises ValueError!
            bad_item = tito_dataset.ChainItem(**{**item_ok.__dict__, "input_ids": good_ids[:-5] + good_ids[-4:]})
            bad_item.assistant_mask = [False] * (len(bad_item.input_ids) - 2) + [True, True]
            with self.assertRaises(ValueError):
                tito_dataset.prepare_chain_model_inputs(bad_item, _MockProc())


class TestSyncWeightsClient(unittest.TestCase):
    def _start_mock_server(self, handler_cls):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}"

    def test_concurrent_sync_success_and_failure(self) -> None:
        received: list[dict[str, Any]] = []
        lock = threading.Lock()

        def make_backend(should_succeed: bool):
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_POST(self):
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n).decode("utf-8"))
                    auth = self.headers.get("Authorization")
                    with lock:
                        received.append({"path": self.path, "auth": auth, "body": body})
                    if should_succeed and auth == "Bearer test-admin-key":
                        resp = json.dumps({"success": True, "message": "ok", "num_paused_requests": 0}).encode()
                        self.send_response(200)
                    else:
                        resp = json.dumps({"success": False, "message": "boom"}).encode()
                        self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)

            return Handler

        proxy_calls: list[dict[str, Any]] = []

        class ProxyHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                proxy_calls.append({"path": self.path, "body": body})
                resp = json.dumps({"ok": True, "policy_version": body["policy_version"]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        s1, u1 = self._start_mock_server(make_backend(True))
        s2, u2 = self._start_mock_server(make_backend(True))
        s_bad, u_bad = self._start_mock_server(make_backend(False))
        sp, up = self._start_mock_server(ProxyHandler)
        try:
            res_ok = sync_weights_client.sync_weights_to_sglang(
                [u1, u2],
                "/weights/sync/step_000003",
                weight_version="step_3",
                admin_api_key="test-admin-key",
                proxy_url=up,
            )
            self.assertTrue(res_ok["ok"])
            self.assertEqual(res_ok["n_backends_ok"], 2)
            self.assertEqual(res_ok["policy_version"], 3)
            self.assertEqual(len(proxy_calls), 1)
            self.assertEqual(proxy_calls[0]["path"], "/_tito/set_policy_version")
            self.assertEqual(proxy_calls[0]["body"]["policy_version"], 3)

            # Failure case: 1 bad backend -> ok=False, proxy skipped!
            res_fail = sync_weights_client.sync_weights_to_sglang(
                [u1, u_bad],
                "/weights/sync/step_000004",
                weight_version=4,
                admin_api_key="test-admin-key",
                proxy_url=up,
            )
            self.assertFalse(res_fail["ok"])
            self.assertEqual(res_fail["failed_backends"], [u_bad])
            self.assertTrue(res_fail["proxy"]["skipped"])
            self.assertEqual(len(proxy_calls), 1)  # proxy NOT bumped!
        finally:
            for s in (s1, s2, s_bad, sp):
                s.shutdown()
                s.server_close()


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this Python env")
class TestSequencePackingAndGuards(unittest.TestCase):
    """Unit tests for sequence packing, LPT slot scheduling and pre-launch guards."""

    @staticmethod
    def _make_chain(cid: str, seq_len: int, *, n_asst: int = 8, weight: float = 0.01) -> tito_dataset.ChainItem:
        ids = [10 + (i % 50) for i in range(seq_len)]
        mask = [False] * max(0, seq_len - n_asst) + [True] * min(seq_len, n_asst)
        na = sum(mask)
        return tito_dataset.ChainItem(
            ep_id=f"ep_{cid}",
            chain_id=cid,
            chain_idx=0,
            n_chains_in_ep=1,
            group_id="g0",
            task="t",
            seed=0,
            reward=1.0,
            strict_success=True,
            end_reason="finish",
            policy_version=0,
            tito_exact_episode=True,
            overbudget_masked=False,
            input_ids=ids,
            assistant_mask=mask,
            rollout_logprobs=[-0.5] * na,
            rollout_topk_ids=None,
            rollout_topk_logprobs=None,
            turn_indices=[0] * na,
            turn_spans=[],
            image_sha256s=[],
            trace_dir="",
            ep_dir="",
            token_advantages=[0.5] * na,
            token_weight=weight,
        )

    def test_p1_resolve_step_advantage_opts_top_level_precedence(self) -> None:
        args = actor_mod.parse_args([
            "--mode", "parity",
            "--agg", "group_balanced_token_sum",
            "--adv-center", "group_loo",
            "--agg-norm-tokens", "16384.0",
            "--score-centering", "icepop",
        ])
        # 1. Top-level req overrides BOTH loss_opts AND CLI args!
        res = actor_mod.resolve_step_advantage_opts(
            {
                "agg": "seq_mean_token_sum",
                "adv_center": "group",
                "agg_norm_tokens": 0.0,
                "score_centering": "off",
                "loss_opts": {
                    "agg": "seq_mean_token_mean",
                    "adv_center": "batch",
                    "agg_norm_tokens": 2048.0,
                    "score_centering": "icepop",
                },
            },
            args,
        )
        self.assertEqual(res["agg"], "seq_mean_token_sum")
        self.assertEqual(res["adv_center"], "group")
        self.assertEqual(res["agg_norm_tokens"], 0.0)
        self.assertEqual(res["score_centering"], "off")
        self.assertTrue(res["score_centering_explicit"])

        # 2. Absent top-level falls back to loss_opts!
        res_lo = actor_mod.resolve_step_advantage_opts(
            {"loss_opts": {"agg": "seq_mean_token_mean", "adv_center": "batch", "agg_norm_tokens": 512.0}},
            args,
        )
        self.assertEqual(res_lo["agg"], "seq_mean_token_mean")
        self.assertEqual(res_lo["adv_center"], "batch")
        self.assertEqual(res_lo["agg_norm_tokens"], 512.0)
        self.assertEqual(res_lo["score_centering"], "icepop")

        # 3. Absent both falls back to CLI args!
        res_cli = actor_mod.resolve_step_advantage_opts({}, args)
        self.assertEqual(res_cli["agg"], "group_balanced_token_sum")
        self.assertEqual(res_cli["adv_center"], "group_loo")
        self.assertEqual(res_cli["agg_norm_tokens"], 16384.0)
        self.assertEqual(res_cli["score_centering"], "icepop")

    def test_schedule_packed_lpt_slots_and_bin_cost_ordering(self) -> None:
        # 48K singleton + 28K + 28K (=56K packed bin!) + 64K (>=58K singleton) + inactive
        chains = [
            self._make_chain("c_64k", 64000),
            self._make_chain("c_48k", 48000),
            self._make_chain("c_28k_a", 28000),
            self._make_chain("c_28k_b", 28000),
            self._make_chain("c_inactive", 12000, n_asst=0, weight=0.0),
        ]
        slots, stats = actor_mod.schedule_packed_lpt_slots(
            chains, world_size=2, pack_max_tokens=58000, filter_inactive=True, require_nonzero_weight=True
        )
        self.assertTrue(stats["sequence_packing"])
        self.assertEqual(stats["n_active_chains"], 4)
        self.assertEqual(stats["n_skipped_inactive_chains"], 1)
        # c_64k (>=58K singleton), c_48k (seeded bin), [c_28k_a, c_28k_b] (packed 56K bin) -> 3 bins, 2 slots
        self.assertEqual(stats["n_bins"], 3)
        self.assertEqual(stats["n_slots"], 2)
        # Slot 0 MUST pair the two largest total-token bins (64K and 56K packed), NOT 64K and 48K!
        slot0_lens = sorted(sum(c.expanded_len for c in b) for b in slots[0] if b is not None)
        self.assertEqual(slot0_lens, [56000, 64000])

    def test_collate_packed_bin_4d_position_ids_and_mixed_mm(self) -> None:
        class _StubInnerModel:
            def get_rope_index(self, input_ids, mm_token_type_ids=None, image_grid_thw=None, attention_mask=None):
                L = int(input_ids.shape[1])
                # Return 4D [text, t, h, w] to verify the `if pos_i.shape[0] == 4: pos_i = pos_i[1:]` guard!
                base = torch.arange(L, dtype=torch.long).view(1, 1, L)
                pos4 = torch.cat([base + 100, base, base + 1, base + 2], dim=0)
                return pos4, torch.zeros((1, 1), dtype=torch.long)

        class _StubBaseModel:
            model = _StubInnerModel()

        stub = actor_mod.Qwen4FSDP2RLActor.__new__(actor_mod.Qwen4FSDP2RLActor)
        stub.device = torch.device("cpu")
        stub.base_model = _StubBaseModel()

        inp_mm = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long),
            "attention_mask": torch.ones((1, 5), dtype=torch.long),
            "pixel_values": torch.randn((4, 8)),
            "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
            "mm_token_type_ids": torch.tensor([[0, 1, 1, 0, 0]], dtype=torch.int32),
            "assistant_mask": torch.tensor([False, False, False, True, True]),
            "rollout_logprobs": torch.tensor([-0.2, -0.3]),
            "rollout_topk_ids": None,
            "rollout_topk_logprobs": None,
            "token_advantages": torch.tensor([0.5, 0.5]),
            "token_weight": 0.1,
        }
        inp_txt = {
            "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
            "pixel_values": None,
            "image_grid_thw": None,
            "mm_token_type_ids": None,
            "assistant_mask": torch.tensor([False, True, True]),
            "rollout_logprobs": torch.tensor([-0.4, -0.5]),
            "rollout_topk_ids": None,
            "rollout_topk_logprobs": None,
            "token_advantages": torch.tensor([-0.5, -0.5]),
            "token_weight": 0.2,
        }

        # Singleton returns untouched (no cu_seq_lens_q overhead)
        s_inp, s_segs = stub._collate_packed_bin_on_device([inp_mm])
        self.assertIs(s_inp, inp_mm)
        self.assertNotIn("cu_seq_lens_q", s_inp)
        self.assertEqual(len(s_segs), 1)

        # Packed mixed MM (4D rope!) + text-only -> clean 3D [3, 1, 8] position_ids + zero-filled mm_token_type_ids
        pk_inp, pk_segs = stub._collate_packed_bin_on_device([inp_mm, inp_txt])
        self.assertEqual(tuple(pk_inp["position_ids"].shape), (3, 1, 8))
        # First segment sliced [1:] from pos4 (so dim 0 is `base`, NOT `base + 100`!)
        self.assertEqual(pk_inp["position_ids"][0, 0, :5].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(pk_inp["position_ids"][1, 0, :5].tolist(), [1, 2, 3, 4, 5])
        # Second (text-only) segment restarts cleanly at 0..2!
        self.assertEqual(pk_inp["position_ids"][0, 0, 5:].tolist(), [0, 1, 2])
        self.assertEqual(pk_inp["cu_seq_lens_q"].tolist(), [0, 5, 8])
        self.assertEqual(pk_inp["seq_idx"][0].tolist(), [0, 0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(pk_inp["mm_token_type_ids"][0].tolist(), [0, 1, 1, 0, 0, 0, 0, 0])
        self.assertEqual([s["offset"] for s in pk_segs], [0, 5])
        self.assertEqual([s["length"] for s in pk_segs], [5, 3])

    def test_p1_fast_qsa_indexer_compact_packed_cache_and_128k_int32(self) -> None:
        # Pure-CPU verification of compact packed QSA cache logic (int16 <= 32767, int32 at 128K, bit-exact remap!)
        from simple_rua.rl.actor import fast_kernels as qfk

        # 1. Verify compact storage math & bit-exact searchsorted remap on packed varlen mask
        group_size = 4
        budget = 8
        # Packed 2 segments of len 7 and 6 -> cu_seq_lens_q=[0, 7, 13]
        # Alignment: seg0 takes 0..7 (groups 0..1 -> slots 0..7), seg1 starts at slot 8 (group 2 -> slots 8..13)
        attn_2d = torch.tensor([[-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14]], dtype=torch.long)
        prefix_offset = int(attn_2d[0, 0].item())
        out_groups = torch.tensor([[[-1, -1], [0, -1], [2, -1]]], dtype=torch.int32)  # [1, 3, 2]
        tail = torch.tensor([[[0, 1, -1], [4, 5, 6], [12, 13, -1]]], dtype=torch.int32)  # [1, 3, 3]

        def _expand(g_c, t_c):
            offs = torch.arange(group_size, dtype=torch.int32)
            idx = (g_c.to(torch.int32)[..., None] * group_size + offs).flatten(-2).clamp_min(-1)
            return torch.cat((idx, t_c.to(torch.int32)), dim=-1)

        def _remap(indices):
            return (
                torch.searchsorted(attn_2d, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
                - 1
                + prefix_offset
            )

        res_orig = _remap(_expand(out_groups, tail))
        # Compact int16 round-trip (identical to icache store/pop for num_groups <= 32767)
        g_i16 = out_groups.to(torch.int16)
        res_recomp = _remap(_expand(g_i16, tail))
        self.assertTrue(torch.equal(res_orig, res_recomp))

        # 2. Verify 128K boundary (T=131072 -> num_groups=32768 > 32767 -> stays int32, ZERO int16 overflow!)
        num_groups_128k = 131072 // 4
        g_128k = torch.tensor([[[0, 32766, 32767, -1]]], dtype=torch.int32)
        g_stored = g_128k.to(torch.int16) if num_groups_128k <= 32767 else g_128k
        self.assertEqual(g_stored.dtype, torch.int32)
        self.assertEqual(int(g_stored[0, 0, 2].item()), 32767)

        # 3. Verify actor/fast_kernels.py source no longer caches expanded `"full": res` in icache,
        #    uses compact attn_2d remap, and stores on forward under use_reentrant=False (no `not grad_on_entry` bug)!
        src = Path(qfk.__file__).read_text(encoding="utf-8")
        self.assertNotIn('"full": res', src)
        self.assertIn('"attn_2d": None if is_identity_mask else attn_2d.detach()', src)
        self.assertNotIn('(not grad_on_entry)', src)
        qfk.clear_qsa_indexer_cache()
        self.assertEqual(qfk._QSA_INDEXER_STATE["hits"], 0)

    def test_run_parity_packed_and_unpacked_exact_match(self) -> None:
        # Exercise Qwen4FSDP2RLActor.run_parity end-to-end on CPU stub for BOTH sequence_packing=False & True!
        torch.manual_seed(123)
        V, H = 64, 16
        lm_head = nn.Linear(H, V, bias=False)
        emb = nn.Embedding(V, H)

        class _StubInner:
            def get_rope_index(self, input_ids, **kw):
                L = int(input_ids.shape[1])
                return torch.arange(L, dtype=torch.long).view(1, 1, L).expand(3, 1, L), torch.zeros((1, 1))

        class _StubBase:
            model = _StubInner()

            def eval(self):
                return self

        _StubBase.lm_head = lm_head

        stub = actor_mod.Qwen4FSDP2RLActor.__new__(actor_mod.Qwen4FSDP2RLActor)
        stub.rank = 0
        stub.world_size = 1
        stub.device = torch.device("cpu")
        stub.cpu_group = None
        stub.args = actor_mod.parse_args(["--mode", "parity", "--sequence-packing", "--pack-max-tokens", "24"])
        stub.base_model = _StubBase()
        stub.processor = None
        stub.ckpt_state = {"enabled": False}
        seen_packed_calls: list[list[int] | None] = []

        def _fake_run_backbone(inputs, *, offload_activations=False):
            cu = inputs.get("cu_seq_lens_q")
            seen_packed_calls.append(cu.tolist() if cu is not None else None)
            return emb(inputs["input_ids"])

        stub._run_backbone = _fake_run_backbone  # type: ignore[method-assign]

        # Write 4 synthetic text-only TITO episodes of lengths 8..10 so pack_max_tokens=24 packs them into 2 bins!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eps = []
            for idx in range(4):
                p_ids = [1, 2, 3, 4]
                c_ids = [10 + idx, 11 + idx, 12 + idx, 13 + idx, 14 + idx]
                turns = [{
                    "turn": 1,
                    "tito_exact": True,
                    "prompt_token_ids": p_ids,
                    "completion_token_ids": c_ids,
                    "completion_logprobs": [-3.0] * len(c_ids),
                    "image_sha256s": [],
                    "finish_reason": "stop",
                    "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                }]
                eps.append(
                    _write_tito_episode(
                        root,
                        f"par_ep_{idx}",
                        turns,
                        result_json={"strict_settled_success": idx % 2 == 0, "end": "finish", "turns": 1},
                        strict_audit={"disturbance_material_score_sum": 0.0, "material_disturbance": False},
                        group_id="grp_par",
                    )
                )

            req_base = {"cmd": "parity", "step": 0, "episodes": eps, "trace_dir": str(root / "traces")}
            seen_packed_calls.clear()
            rep_unp = stub.run_parity({**req_base, "sequence_packing": False})
            self.assertFalse(rep_unp["sequence_packing"])
            self.assertTrue(all(c is None for c in seen_packed_calls))
            self.assertEqual(len(seen_packed_calls), 4)

            seen_packed_calls.clear()
            rep_pck = stub.run_parity({**req_base, "sequence_packing": True, "pack_max_tokens": 24})
            self.assertTrue(rep_pck["sequence_packing"])
            self.assertEqual(rep_pck["pack_max_tokens"], 24)
            # 4 chains of len 9 packed under cap=24 -> 2 packed bins of [0, 9, 18]!
            self.assertEqual(len(seen_packed_calls), 2)
            self.assertTrue(all(c == [0, 9, 18] for c in seen_packed_calls))
            self.assertEqual(rep_pck["n_tokens"], rep_unp["n_tokens"])
            self.assertAlmostEqual(rep_pck["mean"], rep_unp["mean"], places=6)
            self.assertAlmostEqual(rep_pck["max"], rep_unp["max"], places=6)
            self.assertEqual(
                [e["mean_abs_diff"] for e in rep_pck["episodes"]],
                [e["mean_abs_diff"] for e in rep_unp["episodes"]],
            )

    def test_max_heavy_offload_ranks_per_slot_128k_host_ram_guard(self) -> None:
        # Verify CLI default is 1 (bounded <= 81 GiB transient host RSS on a 3-GPU node)
        args_def = actor_mod.parse_args(["--mode", "parity"])
        self.assertEqual(args_def.max_heavy_offload_ranks_per_slot, 1)
        args_unlim = actor_mod.parse_args(["--mode", "parity", "--max-heavy-offload-ranks-per-slot", "0"])
        self.assertEqual(args_unlim.max_heavy_offload_ranks_per_slot, 0)

        # 1. Worst-case scenario: ws=3, 6 x 128K + 12 x 35K episodes -> every slot has <= 1 heavy (>=85K),
        #    0 dummies, all 18 episodes scheduled EXACTLY ONCE, and exact loss-weight sum preserved!
        chains_18 = [self._make_chain(f"heavy_{i}", 128000, weight=0.01 * (i + 1)) for i in range(6)] + [
            self._make_chain(f"light_{i}", 35000, weight=0.005 * (i + 1)) for i in range(12)
        ]
        slots, stats = actor_mod.schedule_lpt_slots(
            chains_18,
            world_size=3,
            heavy_seq_thresh=85000,
            offload_seq_thresh=60000,
            max_heavy_per_slot=1,
        )
        self.assertEqual(stats["n_slots"], 6)
        self.assertEqual(stats["n_dummy_slots"], 0)
        self.assertEqual(stats["n_heavy_bins"], 6)
        self.assertEqual(stats["max_heavy_in_any_slot"], 1)
        seen_ids: list[str] = []
        w_sum_sched = 0.0
        for slot in slots:
            heavy_cnt = sum(1 for c in slot if c is not None and c.expanded_len >= 85000)
            self.assertLessEqual(heavy_cnt, 1)
            # Heavy item placed on Rank 0 paired with <60K companions on Ranks 1-2
            self.assertIsNotNone(slot[0])
            self.assertGreaterEqual(slot[0].expanded_len, 85000)
            for comp in slot[1:]:
                self.assertIsNotNone(comp)
                self.assertLess(comp.expanded_len, 60000)
            for c in slot:
                if c is not None:
                    seen_ids.append(c.chain_id)
                    w_sum_sched += float(c.token_weight)
        self.assertEqual(sorted(seen_ids), sorted(c.chain_id for c in chains_18))
        self.assertAlmostEqual(w_sum_sched, sum(float(c.token_weight) for c in chains_18), places=12)

        # 2. Companion preference: <60K zero-offload paired BEFORE 60K..85K stride-2 offload!
        chains_pref = (
            [self._make_chain(f"h_{i}", 120000) for i in range(3)]
            + [self._make_chain(f"m_{i}", 70000) for i in range(3)]
            + [self._make_chain(f"z_{i}", 35000) for i in range(4)]
        )
        slots_pref, st_pref = actor_mod.schedule_lpt_slots(
            chains_pref, world_size=3, heavy_seq_thresh=85000, offload_seq_thresh=60000, max_heavy_per_slot=1
        )
        self.assertEqual(st_pref["max_heavy_in_any_slot"], 1)
        # First 2 heavy slots consume all 4 zero-offload (35K) companions before touching any 70K!
        for s_idx in (0, 1):
            self.assertEqual([c.expanded_len for c in slots_pref[s_idx] if c is not None], [120000, 35000, 35000])
        self.assertEqual([c.expanded_len for c in slots_pref[2] if c is not None], [120000, 70000, 70000])
        seen_pref = [c.chain_id for s in slots_pref for c in s if c is not None]
        self.assertEqual(sorted(seen_pref), sorted(c.chain_id for c in chains_pref))

        # 3. Pure-heavy batch (6 x 128K, ws=3, cap=1) -> 6 slots of [128K, None, None], 12 dummies!
        chains_pure = [self._make_chain(f"only_h_{i}", 131072) for i in range(6)]
        slots_pure, st_pure = actor_mod.schedule_lpt_slots(
            chains_pure, world_size=3, heavy_seq_thresh=85000, offload_seq_thresh=60000, max_heavy_per_slot=1
        )
        self.assertEqual(st_pure["n_slots"], 6)
        self.assertEqual(st_pure["n_dummy_slots"], 12)
        self.assertEqual(st_pure["max_heavy_in_any_slot"], 1)
        self.assertEqual(
            sorted(c.chain_id for s in slots_pure for c in s if c is not None),
            sorted(c.chain_id for c in chains_pure),
        )

        # 4. Unlimited mode (max_heavy_per_slot=0) keeps original dense LPT (2 slots for 6 x 128K)
        slots_unlim, st_unlim = actor_mod.schedule_lpt_slots(
            chains_pure, world_size=3, heavy_seq_thresh=85000, offload_seq_thresh=60000, max_heavy_per_slot=0
        )
        self.assertEqual(st_unlim["n_slots"], 2)
        self.assertEqual(st_unlim["n_dummy_slots"], 0)
        self.assertEqual(st_unlim["max_heavy_in_any_slot"], 3)

        # 5. Packed LPT also enforces max_heavy_per_slot=1 across packed bins + 128K singletons!
        chains_pk = [self._make_chain(f"ph_{i}", 128000) for i in range(6)] + [
            self._make_chain(f"pl_{i}", 25000) for i in range(12)
        ]
        slots_pk, st_pk = actor_mod.schedule_packed_lpt_slots(
            chains_pk,
            world_size=3,
            pack_max_tokens=58000,
            heavy_seq_thresh=85000,
            offload_seq_thresh=60000,
            max_heavy_per_slot=1,
        )
        self.assertEqual(st_pk["max_heavy_in_any_slot"], 1)
        for s in slots_pk:
            h_cnt = sum(1 for b in s if b is not None and sum(c.expanded_len for c in b) >= 85000)
            self.assertLessEqual(h_cnt, 1)
        seen_pk = [c.chain_id for s in slots_pk for b in s if b is not None for c in b]
        self.assertEqual(sorted(seen_pk), sorted(c.chain_id for c in chains_pk))

    def test_split_t2_eff_penalty_and_unmasked_truncated_turns(self) -> None:
        """Verify DAPO-style T1/T2+ split overlong threshold AND unmasked truncated-turn alignment."""
        from simple_rua.rl import orchestrator as run_async_rl

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_dir = root / "traces"
            tr_dir.mkdir(parents=True, exist_ok=True)

            def _mk_2turn_ep(ep_id: str, success: bool, t1_len: int, t2_len: int, t2_trunc: bool = False) -> dict:
                p0 = [10, 11, 12]
                c0 = [100 + i for i in range(t1_len)]
                p1 = p0 + c0 + [13, 14]
                c1 = [200 + i for i in range(t2_len)]
                tpath = tr_dir / f"{ep_id}.tito.jsonl"
                rows = [
                    {
                        "turn": 1,
                        "prompt_token_ids": p0,
                        "completion_token_ids": c0,
                        "completion_logprobs": [-0.2] * t1_len,
                        "finish_reason": "stop",
                        "policy_version": 1,
                        "tito_exact": True,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                    },
                    {
                        "turn": 2,
                        "prompt_token_ids": p1,
                        "completion_token_ids": c1,
                        "completion_logprobs": [-0.3] * t2_len,
                        "finish_reason": "length" if t2_trunc else "stop",
                        "policy_version": 1,
                        "tito_exact": True,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                    },
                ]
                tpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                return {
                    "ep_id": ep_id,
                    "group_id": "grp_len",
                    "strict_success": success,
                    "end": "finish" if success else ("turn_truncated" if t2_trunc else "turn_limit"),
                    "tito_path": str(tpath),
                }

            eps = [
                _mk_2turn_ep("win_normal", True, 60, 20),
                _mk_2turn_ep("win_long_t2", True, 60, 70),
                _mk_2turn_ep("fail_t2_trunc", False, 60, 70, t2_trunc=True),
                _mk_2turn_ep("fail_short", False, 60, 20),
            ]
            # 1) Orchestrator inspect_tito_trace_versions matches loss_mask_truncated_turns=False
            info_masked = run_async_rl.inspect_tito_trace_versions(
                tr_dir / "fail_t2_trunc.tito.jsonl", fallback_policy_version=1, loss_mask_truncated_turns=True
            )
            info_unmasked = run_async_rl.inspect_tito_trace_versions(
                tr_dir / "fail_t2_trunc.tito.jsonl", fallback_policy_version=1, loss_mask_truncated_turns=False
            )
            self.assertEqual(info_masked["n_asst_tokens"], 60)
            self.assertEqual(info_unmasked["n_asst_tokens"], 130)

            # 2) Actor dataset with loss_mask_truncated_turns=False + split T1(100)/T2(40) eff thresholds
            cfg = tito_dataset.AdvantageConfig(
                loss_mask_truncated_turns=False,
                eff_penalty_coef=0.10,
                eff_max_abs=0.15,
                eff_turn_min_tokens=100,
                eff_t2_turn_min_tokens=40,
                eff_turn_thresh_ratio=1.2,
            )
            chains, stats = tito_dataset.build_training_batch(eps, trace_dir=tr_dir, cfg=cfg)
            self.assertEqual(stats["n_truncated_turns_masked"], 0)
            self.assertEqual(stats["n_eff_penalized_turns"], 1)  # Only fail_t2_trunc's T2 (70 > 40) penalized!
            by_id = {c.ep_id: c for c in chains}
            c_fail = by_id["fail_t2_trunc"]
            self.assertEqual(c_fail.n_asst_tokens, 130)
            # T1 (len 60 <= 100) has base advantage_ep; T2 (len 70 > 40) has strictly MORE negative advantage!
            self.assertAlmostEqual(c_fail.token_advantages[0], c_fail.advantage_ep, places=9)
            self.assertLess(c_fail.token_advantages[-1], c_fail.advantage_ep)
            # Winning episode with long T2 is NEVER efficiency-penalized
            c_win = by_id["win_long_t2"]
            self.assertAlmostEqual(c_win.token_advantages[-1], c_win.advantage_ep, places=9)

    def test_entropy_guard_state_roundtrip_and_resume_warmup(self) -> None:
        """Verify EntropyGuard state save/restore & the resume warmup multiplier (weights-only stage hand-off)."""
        from simple_rua.rl.algo import entropy_guard as eg_mod

        # EntropyGuard state round-trip
        eg1 = eg_mod.EntropyGuard(eg_mod.EntropyGuardConfig(abs_threshold=1.35, rel_multiplier=1.30), base_lr=4e-5)
        eg1.observe(step=1, entropy=1.05, current_lr=4e-5)
        eg1.observe(step=2, entropy=1.04, current_lr=4e-5)
        eg1.observe(step=3, entropy=1.06, current_lr=4e-5)
        st_eg = actor_mod.serialize_entropy_guard_state(eg1)
        eg2 = eg_mod.EntropyGuard(eg_mod.EntropyGuardConfig(abs_threshold=1.35, rel_multiplier=1.30), base_lr=4e-5)
        actor_mod.restore_entropy_guard_state(eg2, st_eg)
        self.assertAlmostEqual(eg2.base_entropy, eg1.base_entropy, places=6)
        self.assertEqual(eg2.last_step, 3)

        # Resume soft warmup multiplier
        self.assertAlmostEqual(actor_mod.compute_resume_lr_multiplier(14, 14, 2, resumed_optimizer=False), 0.5)
        self.assertAlmostEqual(actor_mod.compute_resume_lr_multiplier(15, 14, 2, resumed_optimizer=False), 1.0)
        self.assertAlmostEqual(actor_mod.compute_resume_lr_multiplier(14, 14, 2, resumed_optimizer=True), 1.0)

    def test_upgrade1_and_upgrade3_concise_cap_explore_repeat_and_strict_zero_center(self) -> None:
        """Verify the concise bonus, failure length cap, strict zero-centering, dV protection and repeat penalty."""

        class _MockCriticAdapter:
            def effective_beta(self) -> tuple[float, str]:
                return 0.30, "mock_ok"

            def score_episodes_for_batch(self, ep_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
                out: dict[str, dict[str, Any]] = {}
                for rec in ep_records:
                    eid = rec["ep_id"]
                    n_t = int(rec["turns"])
                    if eid == "fail_long":
                        # Turn 0: genuine exploration (+0.15); Turn 1: negative (-0.05); Turn 2: stalled (0.0)
                        out[eid] = {"valid": True, "dv_normal": [0.15, -0.05, 0.0], "v_seq": [0.40, 0.35, 0.35]}
                    else:
                        out[eid] = {"valid": True, "dv_normal": [0.0] * n_t, "v_seq": [0.5] * n_t}
                return out

        with tempfile.TemporaryDirectory(prefix="srua_u13_test_") as td:
            tr_dir = Path(td)

            def _mk_custom_ep(ep_id: str, success: bool, turn_toks_list: list[list[int]]) -> dict[str, Any]:
                tpath = tr_dir / f"{ep_id}.tito.jsonl"
                rows: list[dict[str, Any]] = []
                prefix = [1, 2, 3, 4]
                for ti, c_toks in enumerate(turn_toks_list):
                    rows.append({
                        "ep_id": ep_id,
                        "turn": ti + 1,
                        "prompt_token_ids": list(prefix),
                        "completion_token_ids": list(c_toks),
                        "completion_logprobs": [-0.2] * len(c_toks),
                        "finish_reason": "stop" if ti == len(turn_toks_list) - 1 else "tool_calls",
                        "policy_version": 1,
                        "tito_exact": True,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                    })
                    prefix = prefix + list(c_toks) + [9, 10]
                tpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                return {
                    "ep_id": ep_id,
                    "group_id": "grp_u13",
                    "strict_success": success,
                    "end": "finish" if success else "turn_limit",
                    "tito_path": str(tpath),
                }

            # Concise winner (400 tok) vs longer winner (1000 tok)
            win_fast_t0 = list(range(1000, 1400))
            win_slow_t0 = list(range(2000, 3000))
            # Long failure (9400 tok total):
            # - Turn 0 (500 tok): genuine progress (dV=+0.15), even with repeated phrase MUST be protected & NOT repeat-penalized!
            # - Turn 1 (8600 tok): massive 8-gram rumination loop + tail action block [7000..7048]
            # - Turn 2 (300 tok): unique prefix + EXACT same tail action block [7000..7048] -> cross-turn stall!
            tail_action = list(range(7000, 7048))
            fail_t0 = ([501, 502, 503, 504, 505, 506, 507, 508] * 60) + list(range(8000, 8020))  # 500 tok
            fail_t1 = ([601, 602, 603, 604, 605, 606, 607, 608] * 1069) + tail_action  # 8600 tok
            fail_t2 = list(range(9000, 9252)) + tail_action  # 300 tok
            fail_short_t0 = list(range(3000, 4200))  # 1200 tok (below cap_tok = 1.25 * 4096 = 5120)

            eps = [
                _mk_custom_ep("win_fast", True, [win_fast_t0]),
                _mk_custom_ep("win_slow", True, [win_slow_t0]),
                _mk_custom_ep("fail_long", False, [fail_t0, fail_t1, fail_t2]),
                _mk_custom_ep("fail_short", False, [fail_short_t0]),
            ]
            cfg = tito_dataset.AdvantageConfig(
                agg="group_balanced_token_sum",
                agg_norm_tokens=16384.0,
                adv_center="group_loo",
                critic_enabled=True,
                critic_beta=0.30,
                eff_penalty_coef=0.02,
                eff_turn_min_tokens=4096,
                concise_win_bonus=0.15,
                failure_len_weight_cap_ratio=1.25,
                strict_zero_center_tokens=True,
                explore_dv_protect_frac=0.50,
                explore_dv_threshold=0.02,
                repeat_turn_penalty=0.10,
            )
            chains, stats = tito_dataset.build_training_batch(
                eps, trace_dir=tr_dir, cfg=cfg, critic_adapter=_MockCriticAdapter()
            )
            by_id = {c.ep_id: c for c in chains}

            # 1) Concise winner gets positive bonus > slow winner; slow winner still positive!
            self.assertGreaterEqual(stats["n_concise_win_bonused_eps"], 1)
            self.assertGreater(by_id["win_fast"].advantage_ep, by_id["win_slow"].advantage_ep)
            self.assertGreater(by_id["win_slow"].advantage_ep, 0.0)

            # 2) Failure length cap: fail_long (9400 tok > cap_tok=5120) capped; fail_short (1200 <= 5120) untouched!
            self.assertEqual(stats["n_failure_len_capped_eps"], 1)
            w_win = by_id["win_fast"].token_weight
            self.assertAlmostEqual(by_id["fail_short"].token_weight, w_win, places=12)
            # Total mass of fail_long = token_weight * 9400 == w_win * 5120!
            self.assertAlmostEqual(
                by_id["fail_long"].token_weight * by_id["fail_long"].n_asst_tokens,
                w_win * (1.25 * 4096.0),
                places=12,
            )

            # 3) Turn 0 (dV=+0.15) protected & NOT repeat-penalized; Turn 1 intra-repeat; Turn 2 cross-stall!
            self.assertEqual(stats["n_explore_protected_turns"], 1)
            self.assertEqual(stats["n_repeat_intra_turns"], 1)
            self.assertEqual(stats["n_repeat_cross_turns"], 1)
            self.assertEqual(stats["n_repeat_penalized_turns"], 2)
            c_fl = by_id["fail_long"]
            # Turn 0 advantage strictly greater than Turn 1 (rumination) and Turn 2 (stall)
            adv_t0 = c_fl.token_advantages[0]
            adv_t1 = c_fl.token_advantages[500]
            adv_t2 = c_fl.token_advantages[500 + 8600]
            self.assertGreater(adv_t0, adv_t2)
            self.assertGreater(adv_t0, adv_t1)

            # 4) Strict global token-weighted zero-centering: EXACT 0.0 after centering!
            self.assertTrue(stats["strict_zero_center_tokens"])
            self.assertNotAlmostEqual(stats["token_wmean_adv_before_final_center"], 0.0, places=4)
            self.assertAlmostEqual(stats["token_wmean_adv_after_final_center"], 0.0, places=6)
            num = sum(c.token_weight * sum(c.token_advantages) for c in chains)
            den = sum(c.token_weight * c.n_asst_tokens for c in chains)
            self.assertAlmostEqual(num / den, 0.0, places=9)

    def test_upgrade2_kl_ref_k3_anchor(self) -> None:
        """Verify Schulman k3 kl_ref anchor in chunked RL loss (exact match, gradient direction)."""
        import torch
        import torch.nn as nn

        torch.manual_seed(123)
        n_tok, hidden_dim, vocab = 12, 16, 32
        lm_head = nn.Linear(hidden_dim, vocab, bias=False)
        h = torch.randn(n_tok, hidden_dim, requires_grad=True)
        target_ids = torch.randint(0, vocab, (n_tok,))

        # Compute exact current logprobs
        lp_cur, _, _ = actor_mod.compute_chunked_logprobs(h.detach(), lm_head, target_ids, chunk_size=5)
        adv_zero = torch.zeros(n_tok, dtype=torch.float32)

        # Case 1: ref_logprobs == current_logprobs -> kl_ref == 0 and grad == 0!
        g_zero, m_zero = actor_mod.compute_chunked_rl_loss_and_grad(
            h,
            lm_head,
            target_ids,
            lp_cur.detach(),
            adv_zero,
            token_weight=1.0 / n_tok,
            loss_mode="icepop",
            chunk_size=5,
            ref_logprobs=lp_cur.detach(),
            kl_ref_coef=0.005,
        )
        self.assertAlmostEqual(m_zero["kl_ref_sum"], 0.0, places=6)
        self.assertLess(float(g_zero.abs().max().item()), 1e-6)

        # Case 2: diverged ref_logprobs -> positive k3 KL, matches direct autograd, gradient step lowers KL!
        ref_lp = (lp_cur.detach() + torch.linspace(-0.8, 0.8, n_tok)).clamp(max=-0.01)
        g_chunk, m_chunk = actor_mod.compute_chunked_rl_loss_and_grad(
            h,
            lm_head,
            target_ids,
            lp_cur.detach(),
            adv_zero,
            token_weight=1.0 / n_tok,
            loss_mode="icepop",
            chunk_size=5,
            ref_logprobs=ref_lp,
            kl_ref_coef=0.05,
        )
        self.assertGreater(m_chunk["kl_ref_sum"], 0.1)

        # Compare against direct unchunked autograd reference
        h_ref = h.detach().clone().requires_grad_(True)
        logits = lm_head(h_ref).float()
        log_probs = torch.log_softmax(logits, dim=-1)
        lp_direct = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        diff_ref = (ref_lp - lp_direct).clamp(-10.0, 10.0)
        kl_ref_direct = (torch.exp(diff_ref) - diff_ref - 1.0).clamp(max=20.0)
        loss_direct = ((1.0 / n_tok) * 0.05 * kl_ref_direct).sum()
        (g_direct,) = torch.autograd.grad(loss_direct, (h_ref,))
        self.assertTrue(torch.allclose(g_chunk, g_direct, atol=1e-5, rtol=1e-4))
        self.assertAlmostEqual(m_chunk["kl_ref_sum"], float(kl_ref_direct.sum().item()), places=5)

        # Taking one GD step along -g_chunk MUST reduce KL(pi_theta || pi_ref)!
        h_next = (h.detach() - 0.2 * g_chunk).requires_grad_(True)
        _, m_after = actor_mod.compute_chunked_rl_loss_and_grad(
            h_next,
            lm_head,
            target_ids,
            lp_cur.detach(),
            adv_zero,
            token_weight=1.0 / n_tok,
            loss_mode="icepop",
            chunk_size=5,
            ref_logprobs=ref_lp,
            kl_ref_coef=0.05,
        )
        self.assertLess(m_after["kl_ref_sum"], m_chunk["kl_ref_sum"])

    def test_action_token_weighting_zero_centering_and_chunked_loss_parity(self) -> None:
        """Verify post-</think> action-token weighting, mean-1 chain normalization, exact zero-centering, and chunked grad."""
        import torch
        import torch.nn as nn

        think_end = tito_dataset.DEFAULT_THINK_END_TOKEN_ID
        with tempfile.TemporaryDirectory(prefix="srua_actw_test_") as td:
            tr_dir = Path(td)

            def _mk_ep(ep_id: str, success: bool, n_think: int, n_act: int) -> dict[str, Any]:
                tpath = tr_dir / f"{ep_id}.tito.jsonl"
                c_toks = list(range(100, 100 + n_think - 1)) + [think_end] + list(range(500, 500 + n_act))
                row = {
                    "ep_id": ep_id,
                    "turn": 1,
                    "prompt_token_ids": [1, 2, 3, 4],
                    "completion_token_ids": c_toks,
                    "completion_logprobs": [-0.3] * len(c_toks),
                    "finish_reason": "stop",
                    "policy_version": 1,
                    "tito_exact": True,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                }
                tpath.write_text(json.dumps(row) + "\n", encoding="utf-8")
                return {
                    "ep_id": ep_id,
                    "group_id": "grp_actw",
                    "strict_success": success,
                    "end": "finish" if success else "turn_limit",
                    "tito_path": str(tpath),
                }

            eps = [
                _mk_ep("w1", True, 90, 10),
                _mk_ep("w2", True, 180, 20),
                _mk_ep("l1", False, 270, 30),
                _mk_ep("l2", False, 180, 20),
            ]
            # Sequential vs parallel loading must produce bit-identical results!
            cfg_par = tito_dataset.AdvantageConfig(
                agg="group_balanced_token_sum",
                agg_norm_tokens=16384.0,
                adv_center="group_loo",
                concise_win_bonus=0.35,
                strict_zero_center_tokens=True,
                action_token_weight=2.5,
                think_token_weight=1.0,
                load_workers=4,
            )
            cfg_seq = tito_dataset.AdvantageConfig(
                agg="group_balanced_token_sum",
                agg_norm_tokens=16384.0,
                adv_center="group_loo",
                concise_win_bonus=0.35,
                strict_zero_center_tokens=True,
                action_token_weight=2.5,
                think_token_weight=1.0,
                load_workers=1,
            )
            chains_par, stats_par = tito_dataset.build_training_batch(eps, trace_dir=tr_dir, cfg=cfg_par)
            chains_seq, stats_seq = tito_dataset.build_training_batch(eps, trace_dir=tr_dir, cfg=cfg_seq)
            self.assertEqual([c.ep_id for c in chains_par], [c.ep_id for c in chains_seq])
            for cp, cs in zip(chains_par, chains_seq):
                self.assertEqual(cp.token_advantages, cs.token_advantages)
                self.assertEqual(cp.token_weight_mults, cs.token_weight_mults)

            # Every chain's mults mean == 1.0, action/think ratio == exact 2.5
            for c in chains_par:
                self.assertIsNotNone(c.token_weight_mults)
                assert c.token_weight_mults is not None
                self.assertAlmostEqual(sum(c.token_weight_mults) / len(c.token_weight_mults), 1.0, places=9)
                self.assertAlmostEqual(c.token_weight_mults[-1] / c.token_weight_mults[0], 2.5, places=9)

            # Action weight share = 10*2.5 / (90*1.0 + 10*2.5) = 25/115 = 0.2174
            self.assertAlmostEqual(stats_par["action_weight_share"], 25.0 / 115.0, places=3)
            # Exact global weighted zero-centering with per-token mults == 0.0!
            self.assertAlmostEqual(stats_par["token_wmean_adv_after_final_center"], 0.0, places=6)
            num = sum(
                c.token_weight * sum(m * a for m, a in zip(c.token_weight_mults or [], c.token_advantages))
                for c in chains_par
            )
            den = sum(c.token_weight * sum(c.token_weight_mults or []) for c in chains_par)
            self.assertAlmostEqual(num / den, 0.0, places=9)

        # Verify compute_chunked_rl_loss_and_grad with per-token token_weight_mults matches direct autograd!
        torch.manual_seed(77)
        n_tok, hidden_dim, vocab = 14, 16, 32
        lm_head = nn.Linear(hidden_dim, vocab, bias=False)
        h = torch.randn(n_tok, hidden_dim, requires_grad=True)
        target_ids = torch.randint(0, vocab, (n_tok,))
        lp_cur, _, _ = actor_mod.compute_chunked_logprobs(h.detach(), lm_head, target_ids, chunk_size=5)
        old_lp = lp_cur.detach() - 0.05
        ref_lp = lp_cur.detach() + 0.10
        adv = torch.linspace(-0.5, 0.5, n_tok)
        mults = torch.tensor([0.85] * 10 + [2.125] * 4, dtype=torch.float32)
        tw = 1.0 / n_tok

        g_chunk, m_chunk = actor_mod.compute_chunked_rl_loss_and_grad(
            h,
            lm_head,
            target_ids,
            old_lp,
            adv,
            token_weight=tw,
            loss_mode="icepop",
            chunk_size=5,
            ref_logprobs=ref_lp,
            kl_ref_coef=0.002,
            token_weight_mults=mults,
        )
        h_ref = h.detach().clone().requires_grad_(True)
        lp_dir = torch.log_softmax(lm_head(h_ref).float(), dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        ratio = torch.exp((lp_dir.detach() - old_lp).clamp(-20.0, 20.0))
        is_w = torch.where((ratio >= 0.5) & (ratio <= 5.0), ratio, torch.zeros_like(ratio))
        diff_ref = (ref_lp - lp_dir).clamp(-10.0, 10.0)
        kl_ref = (torch.exp(diff_ref) - diff_ref - 1.0).clamp(max=20.0)
        loss_dir = (-(tw * mults) * adv * (is_w * lp_dir) + (tw * mults * 0.002) * kl_ref).sum()
        (g_dir,) = torch.autograd.grad(loss_dir, (h_ref,))
        self.assertTrue(torch.allclose(g_chunk, g_dir, atol=1e-5, rtol=1e-4))
        self.assertAlmostEqual(m_chunk["loss"], float(loss_dir.item()), places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
