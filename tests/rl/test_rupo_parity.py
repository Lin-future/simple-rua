"""Regression test against the code that trained the released weights (CPU only).

``data/rupo_parity_expected.json`` holds what the ORIGINAL stage-A (``rupo_variant=stage_ab``) and stage-C
(``rupo_variant=stage_c``) modules computed on the synthetic batch of ``_rupo_synth.make_small_batch(7)``
(6 groups x 4 episodes) with the stage settings of ``configs/rupo.yaml``:

  * orchestrator side: per-episode outcome and progress reward, group admission (kept / dropped) and the
    carry buffer's ready / selected groups;
  * trainer side (``dataset.build_training_batch``): kept chains with reward, episode advantage,
    disturbance advantage, chain token weight, per-token advantages, per-token weight multipliers,
    assistant (loss) mask, turn indices and an input-id hash, plus the batch statistics; and the same
    for the trainer's logprob-parity configuration.

Stage B uses the stage-A reward and advantage settings (only optimizer / rollout knobs change).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from simple_rua.rl import config as rl_config
from simple_rua.rl import dataset as ds
from simple_rua.rl import orchestrator as arl
from simple_rua.rl.reward import progress, progress_stage_ab

import _rupo_synth  # tests/rl is on sys.path (pytest rootdir-relative import mode)

HERE = Path(__file__).resolve().parent
EXPECTED = json.loads((HERE / "data" / "rupo_parity_expected.json").read_text())
RECIPE = rl_config.load_yaml(rl_config.DEFAULT_RECIPE)
TOL = 1e-9


def _b(env: dict[str, str], k: str) -> bool:
    return str(env[k]).strip().lower() in ("1", "true", "yes")


def advantage_kwargs(env: dict[str, str], *, parity_cmd: bool = False) -> dict[str, Any]:
    """AdvantageConfig of a training step (or of the parity command) for a resolved stage env."""
    if parity_cmd:
        return dict(loss_mask_overbudget=False, mask_timeout_losers=False, loss_mask_truncated_turns=False,
                    drop_zero_var_groups=False, require_both_signed_trainable=False, allow_nonunit_sampling=False,
                    max_seq_len=int(env["MAX_SEQ_LEN"]), rupo_variant=env["RUPO_VARIANT"])
    f = lambda k: float(env[k])  # noqa: E731
    return dict(
        agg="group_balanced_token_sum", agg_norm_tokens=16384.0, adv_center="group_loo",
        score_centering="icepop" if env["LOSS_MODE"] == "icepop" else "off",
        drop_zero_var_groups=True, require_both_signed_trainable=True, allow_nonunit_sampling=False,
        loss_mask_overbudget=True, mask_timeout_losers=False,
        loss_mask_truncated_turns=not _b(env, "NO_LOSS_MASK_TRUNCATED_TURNS"),
        max_seq_len=int(env["MAX_SEQ_LEN"]), disturbance_enabled=True, critic_enabled=False,
        eff_penalty_coef=f("EFF_PENALTY_COEF"), eff_turn_min_tokens=int(env["EFF_TURN_MIN_TOKENS"]),
        eff_t2_turn_min_tokens=int(env["EFF_T2_TURN_MIN_TOKENS"]) or None,
        concise_win_bonus=f("CONCISE_WIN_BONUS"), clean_grasp_win_bonus=f("CLEAN_GRASP_WIN_BONUS"),
        failure_len_weight_cap_ratio=f("FAILURE_LEN_WEIGHT_CAP_RATIO"),
        strict_zero_center_tokens=_b(env, "STRICT_ZERO_CENTER_TOKENS"),
        explore_dv_protect_frac=f("EXPLORE_DV_PROTECT_FRAC"), explore_dv_threshold=f("EXPLORE_DV_THRESHOLD"),
        repeat_turn_penalty=f("REPEAT_TURN_PENALTY"), action_token_weight=f("ACTION_TOKEN_WEIGHT"),
        think_token_weight=f("THINK_TOKEN_WEIGHT"), think_end_token_id=ds.DEFAULT_THINK_END_TOKEN_ID,
        graded_reward=_b(env, "GRADED_REWARD"), partial_native_reward=f("PARTIAL_NATIVE_REWARD"),
        partial_subgoal_scale=f("PARTIAL_SUBGOAL_SCALE"), partial_held_reward=f("PARTIAL_HELD_REWARD"),
        finish_fp_penalty=f("FINISH_FP_PENALTY"), no_held_reward_on_turn_limit=_b(env, "NO_HELD_REWARD_ON_TURN_LIMIT"),
        zero_win_len_cap_tokens=int(env["ZERO_WIN_LEN_CAP_TOKENS"]), finish_fp_turn_penalty=f("FINISH_FP_TURN_PENALTY"),
        empty_grasp_turn_penalty=f("EMPTY_GRASP_TURN_PENALTY"), grasp_slip_turn_penalty=f("GRASP_SLIP_TURN_PENALTY"),
        wrong_grasp_turn_penalty=f("WRONG_GRASP_TURN_PENALTY"), first_grasp_clean_bonus=f("FIRST_GRASP_CLEAN_BONUS"),
        short_circuit_turn_penalty=f("SHORT_CIRCUIT_TURN_PENALTY"), causal_prev_turn_frac=f("CAUSAL_PREV_TURN_FRAC"),
        progress_reward=_b(env, "PROGRESS_REWARD"), progress_alpha_p=f("PROGRESS_ALPHA_P"), progress_alpha_e=f("PROGRESS_ALPHA_E"),
        progress_turn_budget=int(env["PROGRESS_TURN_BUDGET"]), progress_turn_lambda=f("PROGRESS_TURN_LAMBDA"),
        progress_turn_clip=f("PROGRESS_TURN_CLIP"), compact_arrays=True, rupo_variant=env["RUPO_VARIANT"],
    )


def build_cfg(kw: dict[str, Any]) -> ds.AdvantageConfig:
    valid = {f.name for f in dataclasses.fields(ds.AdvantageConfig)}
    unknown = sorted(set(kw) - valid)
    assert not unknown, f"AdvantageConfig lacks fields {unknown}"
    return ds.AdvantageConfig(**kw)


def unrle(pairs):
    if pairs is None:
        return None
    out = []
    for v, n in pairs:
        out.extend([v] * n)
    return out


def assert_close(path: str, got: Any, exp: Any) -> None:
    if isinstance(exp, float) or isinstance(got, float):
        assert got is not None and exp is not None, f"{path}: {got!r} != {exp!r}"
        assert math.isclose(float(got), float(exp), rel_tol=0.0, abs_tol=TOL), f"{path}: {got!r} != {exp!r}"
    elif isinstance(exp, list):
        assert isinstance(got, list) and len(got) == len(exp), f"{path}: length {len(got or [])} != {len(exp)}"
        for i, (g, e) in enumerate(zip(got, exp)):
            assert_close(f"{path}[{i}]", g, e)
    else:
        assert got == exp, f"{path}: {got!r} != {exp!r}"


def _tolist(x):
    if x is None:
        return None
    return x.tolist() if hasattr(x, "tolist") else list(x)


@pytest.fixture(scope="module")
def batch(tmp_path_factory) -> tuple[Path, list[dict[str, Any]]]:
    root = tmp_path_factory.mktemp("rupo_parity") / "batch_0"
    specs = _rupo_synth.make_small_batch(EXPECTED["seed"], root)
    return root, specs


@pytest.mark.parametrize("stage", ["A", "C"])
def test_orchestrator_rewards_and_admission(stage: str, batch, tmp_path: Path) -> None:
    root, specs = batch
    env = rl_config.resolve_stage(RECIPE, stage)
    exp = EXPECTED["stages"][stage]
    variant = env["RUPO_VARIANT"]
    progress_mod = progress_stage_ab if variant == "stage_ab" else progress
    orch_cfg = arl.OrchestratorConfig(
        run_dir=tmp_path / "run", trace_dir=root / "traces", handshake_dir=tmp_path / "hs",
        sim_sock_dir=tmp_path / "socks", rupo_variant=variant, progress_reward=_b(env, "PROGRESS_REWARD"),
        graded_reward=_b(env, "GRADED_REWARD"), finish_fp_penalty=float(env["FINISH_FP_PENALTY"]),
        partial_native_reward=float(env["PARTIAL_NATIVE_REWARD"]),
        partial_subgoal_scale=float(env["PARTIAL_SUBGOAL_SCALE"]),
        partial_held_reward=float(env["PARTIAL_HELD_REWARD"]),
        no_held_reward_on_turn_limit=_b(env, "NO_HELD_REWARD_ON_TURN_LIMIT"),
        loss_mask_truncated_turns=not _b(env, "NO_LOSS_MASK_TRUNCATED_TURNS"),
        max_policy_lag=int(env["MAX_POLICY_LAG"]), max_seq_len=int(env["MAX_SEQ_LEN"]),
        progress_alpha_p=float(env["PROGRESS_ALPHA_P"]), progress_alpha_e=float(env["PROGRESS_ALPHA_E"]),
        progress_turn_budget=int(env["PROGRESS_TURN_BUDGET"]), target_groups=16,
    )
    orch = arl.AsyncRLOrchestrator(orch_cfg, pool=[{"task": s["task"], "init_state": 0} for s in specs])

    # Episode outcome + reward exactly as the orchestrator computes them after an episode process exits
    recs = []
    for s, e_exp in zip(specs, exp["episodes"]):
        ep_dir = Path(s["ep_dir"])
        strict_ok, end_reason, native_ok = arl.resolve_strict_outcome(s["_stdout"], ep_dir)
        nres = progress_mod.compute_progress_trace(
            ep_dir, strict_ok=bool(strict_ok), native_ok=bool(native_ok), end_reason=end_reason,
            alpha_p=orch_cfg.progress_alpha_p, alpha_e=orch_cfg.progress_alpha_e, turn_budget=orch_cfg.progress_turn_budget,
            finish_fp_penalty=orch_cfg.finish_fp_penalty,
        )
        ti = arl.inspect_tito_trace_versions(
            Path(s["tito_path"]), fallback_policy_version=20, strict_success=bool(strict_ok), end_reason=end_reason,
            max_seq_len=orch_cfg.max_seq_len, mask_timeout_losers=False,
            loss_mask_truncated_turns=orch_cfg.loss_mask_truncated_turns,
        )
        ever_held, fsf = ds.extract_judge_progress(ep_dir)
        got = {
            "ep_id": s["ep_id"], "reward": float(nres.reward), "reward_tier": str(nres.reward_tier),
            "strict_success": bool(strict_ok), "native_success": bool(native_ok), "end": end_reason,
            "overbudget_masked": ti["overbudget_masked"], "n_asst_tokens": ti["n_asst_tokens"],
            "min_policy_version": int(ti["min_policy_version"]) if ti["has_trace_versions"] else 20,
            "max_policy_version": int(ti["max_policy_version"]) if ti["has_trace_versions"] else 20,
            "progress_p_final": float(nres.p_final), "progress_p_by_turn": [float(x) for x in nres.p_by_turn],
        }
        for k, v in e_exp.items():
            assert_close(f"{stage}.episodes.{s['ep_id']}.{k}", got[k], v)
        recs.append(dict(got, group_id=s["group_id"], task=s["task"], seed=0, replicate=0, ok=True,
                         success=bool(strict_ok), ever_held=bool(ever_held), final_subgoal_frac=float(fsf),
                         suite=s["task"].rsplit("_t", 1)[0], ep_dir=s["ep_dir"], tito_path=s["tito_path"],
                         completion_tokens=ti["completion_tokens"], all_turns_truncated=ti["all_turns_truncated"],
                         n_invalid_logprob_turns=ti["n_invalid_logprob_turns"], launch_policy_version=20))

    # Group admission through the collector / carry buffer the orchestrator built for this stage
    actions = []
    by_gid: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_gid.setdefault(r["group_id"], []).append(r)
    for gid, rs in by_gid.items():
        grp, jobs = orch.collector.open_group(
            arl.PlannedGroup(task=rs[0]["task"], init_state=0, suite=rs[0]["suite"], tier="mid", group_size=len(rs)),
            current_policy_version=20,
        )
        for j, r in zip(jobs, rs):
            res = orch.collector.on_episode_complete(dict(r, ep_id=j.ep_id, group_id=grp.group_id),
                                                     current_policy_version=20)
            if res.get("action") != "wait":
                actions.append([gid, res.get("action")])
    buf = orch.carry_buffer
    assert actions == exp["collector"]["actions"]
    assert buf.n_ready(20) == exp["collector"]["n_ready"]
    assert sorted(g.task for g in buf.ready(20)) == exp["collector"]["ready"]
    sel = buf.select(20, target=8, max_groups=16)
    assert (sorted(g.task for g in sel) if sel else None) == exp["collector"]["select"]


@pytest.mark.parametrize("stage", ["A", "B", "C"])
def test_training_batch_matches_release_code(stage: str, batch) -> None:
    root, specs = batch
    env = rl_config.resolve_stage(RECIPE, stage)
    exp = EXPECTED["stages"]["A" if stage == "B" else stage]
    clean_specs = [{k: v for k, v in s.items() if not k.startswith("_")} for s in specs]

    chains, stats = ds.build_training_batch(clean_specs, trace_dir=root / "traces", cfg=build_cfg(advantage_kwargs(env)))
    chains = sorted(chains, key=lambda c: c.chain_id)
    assert [c.chain_id for c in chains] == [c["chain_id"] for c in exp["train"]["chains"]]
    for c, e in zip(chains, exp["train"]["chains"]):
        got = {
            "chain_id": c.chain_id, "ep_id": c.ep_id, "group_id": c.group_id, "reward": c.reward,
            "advantage_ep": c.advantage_ep, "advantage_dist": c.advantage_dist, "token_weight": c.token_weight,
            "overbudget_masked": c.overbudget_masked, "policy_version": c.policy_version,
            "rollout_logprobs_n": len(c.rollout_logprobs),
        }
        for k in got:
            assert_close(f"{stage}.{c.chain_id}.{k}", got[k], e[k])
        assert_close(f"{stage}.{c.chain_id}.token_advantages", _tolist(c.token_advantages), unrle(e["token_advantages"]))
        assert_close(f"{stage}.{c.chain_id}.token_weight_mults", _tolist(c.token_weight_mults),
                     unrle(e["token_weight_mults"]))
        assert [bool(x) for x in _tolist(c.assistant_mask)] == unrle(e["assistant_mask"])
        assert _tolist(c.turn_indices) == unrle(e["turn_indices"])
        assert hashlib.sha256(json.dumps(_tolist(c.input_ids)).encode()).hexdigest() == e["input_ids_sha256"]
    for k, v in exp["train"]["stats"].items():
        assert k in stats, f"missing stat {k}"
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None:
            assert_close(f"{stage}.stats.{k}", float(stats[k]), float(v))
        else:
            assert stats[k] == v, f"{stage}.stats.{k}: {stats[k]!r} != {v!r}"

    pchains, _ = ds.build_training_batch(
        clean_specs, trace_dir=root / "traces", cfg=build_cfg(advantage_kwargs(env, parity_cmd=True))
    )
    pchains = sorted(pchains, key=lambda c: c.chain_id)
    assert [c.chain_id for c in pchains] == [c["chain_id"] for c in exp["paritycmd"]["chains"]]
    for c, e in zip(pchains, exp["paritycmd"]["chains"]):
        for k in ("reward", "advantage_ep", "advantage_dist", "token_weight", "overbudget_masked"):
            assert_close(f"{stage}.parity.{c.chain_id}.{k}", getattr(c, k), e[k])


def test_variants_differ() -> None:
    """Sanity: the stage-A and stage-C expectations are not the same numbers."""
    a = {c["chain_id"]: c["advantage_ep"] for c in EXPECTED["stages"]["A"]["train"]["chains"]}
    c = {c["chain_id"]: c["advantage_ep"] for c in EXPECTED["stages"]["C"]["train"]["chains"]}
    assert a != c
