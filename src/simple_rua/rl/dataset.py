#!/usr/bin/env python3
"""Single-chain whole-episode TITO dataset + RUPO advantage & multimodal prep.

Loads completed episodes (output dir + <trace_dir>/<ep_id>.tito.jsonl + PNG CAS
<trace_dir>/images/<sha256>.png) and produces prefix-exact single-chain training items
with ZERO redundant prefix recomputation.

Integrates simple_rua.rl.algo / simple_rua.rl.reward:
  - loss_opts.py  : Dr. GRPO constant-normalizer aggregation (seq_mean_token_sum, L=16384)
                    and advantage re-centering (group_loo / group / batch / off)
  - gdpo_critic.py: bounded raw material-only disturbance penalty, zero-neutral GAE +
                    terminal residual (R - V(s_T)), and fail-closed ValueCriticAdapter hook
  - Turn-level group-relative efficiency penalty on overly long turns (dV-gated when critic active)
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import logging
import math
import re
import statistics
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

try:
    import orjson as _orjson  # type: ignore
except ImportError:
    _orjson = None  # type: ignore

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None  # type: ignore

_NUMERIC_TYPES = frozenset({float, int})
_INT_ONLY_TYPES = frozenset({int})

log = logging.getLogger("simple_rua.rl.dataset")

from .algo import gdpo_critic  # noqa: E402
from .algo import loss_opts  # noqa: E402
from .algo import turn_credit as _turn_credit_mod  # noqa: E402
from .reward import progress as _progress_stage_c  # noqa: E402
from .reward import progress_stage_ab as _progress_stage_ab  # noqa: E402

RUPO_VARIANTS = ("stage_ab", "stage_c")


def _progress_module_for(variant: str) -> Any:
    """Progress-reward module of a recipe variant: ``stage_ab`` (stages A/B) or ``stage_c`` (stage C)."""
    return _progress_stage_ab if str(variant or "stage_c").strip().lower() == "stage_ab" else _progress_stage_c


def _get_turn_credit_module() -> Any:
    """``turn_credit`` module (kept as a function: call sites predate the package layout)."""
    return _turn_credit_mod


# Phase B/C alignment (v4): overbudget masking applies ONLY to context/budget exhaustion
# (and hard max_seq_len VRAM guard), NEVER wall-clock `timeout` unless `mask_timeout_losers=True`.
OVERBUDGET_END_REASONS = frozenset({
    "budget_exhausted",
    "context_budget",
})

TIMEOUT_END_REASONS = frozenset({
    "timeout",
    "episode_timeout",
    "wall_timeout",
})

VALID_AGG_MODES = (
    "off",
    "seq_mean_token_mean",
    "seq_mean_token_sum",
    "group_balanced_token_sum",
)

_VERSION_INT_RE = re.compile(r"(\d+)")
_DEFAULT_WEIGHT_VERSION_NAMES = frozenset({"default", "base", "init", "initial"})

DEFAULT_IMAGE_TOKEN_ID = 248056
DEFAULT_VIDEO_TOKEN_ID = 248057
DEFAULT_VISION_START_TOKEN_ID = 248053
DEFAULT_VISION_END_TOKEN_ID = 248054
DEFAULT_SPATIAL_MERGE_SIZE = 2
DEFAULT_THINK_END_TOKEN_ID = 248069  # Qwen4-35B-A3B exact </think> special token ID
SAFE_SANITIZED_TOKEN_ID = 0  # Normal non-special vocab token used to neutralize stray MM placeholders


class SamplingContractError(ValueError):
    """Raised when trace sampling_params violate the unit-sampling IS contract."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ChainItem:
    """One maximal contiguous TITO chain (for exact episodes: the entire episode)."""

    ep_id: str
    chain_id: str
    chain_idx: int
    n_chains_in_ep: int
    group_id: str
    task: str
    seed: int
    reward: float
    strict_success: bool
    end_reason: str
    policy_version: int
    tito_exact_episode: bool
    overbudget_masked: bool
    input_ids: list[int]
    assistant_mask: list[bool]
    rollout_logprobs: list[float]
    rollout_topk_ids: list[list[int]] | None
    rollout_topk_logprobs: list[list[float]] | None
    turn_indices: list[int]  # 0-based turn index in episode, aligned with assistant_mask True positions
    turn_spans: list[dict[str, Any]]  # per-turn metadata inside this chain
    image_sha256s: list[str]
    trace_dir: str
    ep_dir: str
    # Filled during advantage computation
    advantage_ep: float = 0.0
    advantage_dist: float = 0.0
    token_weight: float = 0.0
    token_advantages: list[float] = field(default_factory=list)
    token_weight_mults: list[float] | None = None  # optional per-asst-token multiplier (mean-normalized to 1.0)
    # Episode-wide policy version range parsed across all turns (incl. SGLang weight_versions spans)
    min_policy_version: int = 0
    max_policy_version: int = 0
    # Optional fields for length_balance.py compatibility
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def expanded_len(self) -> int:
        return len(self.input_ids)

    @property
    def n_asst_tokens(self) -> int:
        return len(self.rollout_logprobs)

    @property
    def has_images(self) -> bool:
        return len(self.image_sha256s) > 0

    @property
    def has_mixed_weight_versions(self) -> bool:
        return self.min_policy_version != self.max_policy_version


@dataclass
class AdvantageConfig:
    """Configuration for Dr. GRPO + loss_opts + GDPO disturbance/critic + efficiency credit."""

    # LossOpts (loss_opts.py + group_balanced_token_sum)
    agg: str = "seq_mean_token_sum"
    agg_norm_tokens: float = 16384.0
    adv_center: str = "group_loo"  # "group_loo" | "group" | "batch" | "off"
    score_centering: str = "off"   # "off" | "icepop" | "no_is"
    # DAPO zero-variance & two-sided trainable group filtering
    drop_zero_var_groups: bool = False
    require_both_signed_trainable: bool = True
    # Masking & sampling-contract guards
    loss_mask_overbudget: bool = True
    mask_timeout_losers: bool = False
    loss_mask_truncated_turns: bool = True
    allow_nonunit_sampling: bool = False
    max_seq_len: int = 131072
    # Bounded material-only disturbance penalty (gdpo_critic.py)
    disturbance_enabled: bool = True
    disturbance_per_obj_penalty: float = 0.15
    disturbance_max_abs: float = 0.30
    # Turn-level ValueCriticAdapter hook (fail-closed)
    critic_enabled: bool = False
    critic_beta: float = 0.30
    critic_ckpt_dir: str = ""
    critic_save_dir: str = ""
    critic_min_val_auroc: float = 0.80
    gae_gamma: float = 1.0
    gae_lambda: float = 0.0
    gae_clip: float = 3.0
    gae_std_floor: float = 0.03
    # Group-relative efficiency penalty on overly long turns (OFF by default; gated)
    eff_penalty_coef: float = 0.0
    eff_max_abs: float = 0.15
    eff_turn_min_tokens: int = 10240
    eff_t2_turn_min_tokens: int | None = None
    eff_turn_thresh_ratio: float = 1.5
    # Concise-win positive bonus + failure length weight cap + strict token-weighted zero-centering
    concise_win_bonus: float = 0.0
    # v21: Pure positive episode-level clean-grasp bonus on strict wins only (0 empty/slip/wrong -> +bonus, 1 empty & 0 slip/wrong -> +0.5*bonus)
    clean_grasp_win_bonus: float = 0.0
    failure_len_weight_cap_ratio: float = 0.0
    strict_zero_center_tokens: bool = False
    # Critic dV_t > 0 genuine-exploration turn protection + dV_t <= 0 repetitive-turn targeted penalty
    explore_dv_protect_frac: float = 0.0
    explore_dv_threshold: float = 0.02
    repeat_turn_penalty: float = 0.0
    # Principled action-token weighting (post-</think> tokens, mean-normalized per chain to 1.0; default OFF)
    action_token_weight: float = 1.0
    think_token_weight: float = 1.0
    think_end_token_id: int = DEFAULT_THINK_END_TOKEN_ID
    # Anti-reward-hacking graded partial terminal reward (strictly opt-in; default OFF = binary 0/1)
    graded_reward: bool = False
    partial_native_reward: float = 0.60
    partial_subgoal_scale: float = 0.35
    partial_held_reward: float = 0.10
    finish_fp_penalty: float = -0.10
    graded_min_var_span: float = 0.05
    # Anti-hacking & localized turn-level physics credit (all strictly opt-in, default OFF)
    no_held_reward_on_turn_limit: bool = False
    zero_win_len_cap_tokens: int = 0
    finish_fp_turn_penalty: float = 0.0
    empty_grasp_turn_penalty: float = 0.0
    grasp_slip_turn_penalty: float = 0.0
    # v20 Vision-Centric Causal Turn-Level Credit (all strictly opt-in, default OFF)
    wrong_grasp_turn_penalty: float = 0.0
    first_grasp_clean_bonus: float = 0.0
    short_circuit_turn_penalty: float = 0.0
    causal_prev_turn_frac: float = 0.0
    # Verifiable physical task progress + direct per-turn potential delta (opt-in, default OFF)
    progress_reward: bool = False
    progress_alpha_p: float = 0.45
    progress_alpha_e: float = 0.05
    progress_turn_budget: int = 45
    progress_turn_lambda: float = 0.45
    progress_turn_clip: float = 0.30
    progress_turn_std_floor: float = 0.01
    progress_zero_win_min_p_span: float = 0.25
    progress_max_zero_win_groups: int = 3
    # Recipe variant of the reward / group-admission / progress turn-credit rules:
    #   "stage_ab" = release stages A and B (continuous progress reward, span >= graded_min_var_span admission,
    #           group z-scored telescoping returns, finish-FP trigger on !native_success);
    #   "stage_c" = release stage C (binary reward in won groups, capped 0-win groups,
    #           direct clipped potential delta, finish-FP trigger on !strict_success + final-turn cap).
    rupo_variant: str = "stage_c"
    # Parallel episode JSONL loading on Rank 0 (<=1 = sequential; 8 = ThreadPoolExecutor(8))
    load_workers: int = 8
    # Store ChainItem token/logprob/topk arrays as compact contiguous NumPy ndarrays (int32/float32/bool)
    # for 10x faster pickling, 2x smaller Gloo scatter, and zero-copy torch.from_numpy on all FSDP2 ranks.
    compact_arrays: bool = False


# ---------------------------------------------------------------------------
# JSON / episode metadata readers
# ---------------------------------------------------------------------------


def _fast_json_loads(raw: bytes | str) -> Any:
    if _orjson is not None:
        try:
            return _orjson.loads(raw)
        except ValueError:
            pass
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    return json.loads(raw)


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        if _orjson is not None:
            obj = _fast_json_loads(path.read_bytes())
        else:
            obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    if _orjson is not None:
        with path.open("rb") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = _fast_json_loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except Exception:
                    continue
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    return rows


def extract_judge_progress(
    ep_dir: Path | None,
    *,
    judge_rows: list[dict[str, Any]] | None = None,
) -> tuple[bool, float]:
    """Read ground-truth simulator progress `(ever_held, final_subgoal_frac)` from `judge_trace.jsonl`.

    - `ever_held`: True iff any recorded turn held a physical object (`held_body is not None`).
    - `final_subgoal_frac`: fraction of `goal.predicates` satisfied on the FINAL recorded turn
      (only non-zero when `n_preds >= 2` and `0 < n_sat < n_preds`, preventing reward farming via
      intermediate-only progress).
    Fail-closed to `(False, 0.0)` when `judge_trace.jsonl` is absent or malformed.
    """
    ever_held = False
    last_row: dict[str, Any] | None = None
    if judge_rows is not None:
        for row in judge_rows:
            if isinstance(row, dict):
                if row.get("held_body") is not None:
                    ever_held = True
                last_row = row
    else:
        if ep_dir is None:
            return False, 0.0
        jt_path = ep_dir / "judge_trace.jsonl"
        if not jt_path.is_file():
            return False, 0.0
        try:
            mode = "rb" if _orjson is not None else "r"
            open_kw = {} if _orjson is not None else {"encoding": "utf-8", "errors": "replace"}
            with jt_path.open(mode, **open_kw) as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = _fast_json_loads(s) if _orjson is not None else json.loads(s)
                    except Exception:
                        continue
                    if isinstance(row, dict):
                        if row.get("held_body") is not None:
                            ever_held = True
                        last_row = row
        except OSError:
            return False, 0.0

    final_subgoal_frac = 0.0
    if last_row is not None:
        goal = last_row.get("goal")
        preds = goal.get("predicates") if isinstance(goal, dict) else None
        if isinstance(preds, list) and len(preds) >= 2:
            n_tot = sum(1 for p in preds if isinstance(p, dict))
            n_sat = sum(1 for p in preds if isinstance(p, dict) and bool(p.get("value")))
            if n_tot >= 2 and 0 < n_sat < n_tot:
                final_subgoal_frac = float(n_sat) / float(n_tot)
    return ever_held, final_subgoal_frac


_TURN_LIMIT_END_REASONS = frozenset(
    {"turn_limit", "timeout", "episode_timeout", "wall_timeout", "max_turns", "overbudget"}
)


def _safe_int_opt(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def extract_causal_physics_events(
    ep_dir: Path | None,
    *,
    verb_rows: list[dict[str, Any]] | None = None,
    judge_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract 0-based causal physical turn events from `verb_trace.jsonl` + `judge_trace.jsonl` (+ `multi_action_stats.json`).

    Returns a dict with:
      - `empty_grasp_turns`: `{t_close}` where `gripper(close)` left `post_held is None`
      - `empty_grasp_prev_move_turns`: `{t_prev_move}` positioning turn immediately preceding an empty grasp (if != t_close)
      - `wrong_grasp_turns`: `{t_grasp}` where `prev_held is None -> post_held not in goal_objs`
      - `wrong_grasp_prev_move_turns`: `{t_prev_move}` positioning turn immediately preceding a wrong grasp (if != t_grasp)
      - `grasp_slip_turns`: `{t_slip}` where held object slipped during `move_to`/`move_by`
      - `grasp_slip_origin_close_turns`: `{t_close}` originating close turn whose grasp subsequently slipped (if != t_slip)
      - `first_grasp_clean_turn`: `int | None`, strictly ONE-TIME per episode on the very first `gripper(close)` if it
        grasped a `goal_objs` member cleanly and never triggered a subsequent slip from that grasp (un-farmable!).
      - `short_circuit_turns`: `{t_sc}` where a Fail-Fast multi-action turn skipped remaining actions after a failure.
    Fail-closed to empty sets / `None` when trace files are absent or unreadable.
    """
    empty_res: dict[str, Any] = {
        "empty_grasp_turns": set(),
        "empty_grasp_prev_move_turns": set(),
        "wrong_grasp_turns": set(),
        "wrong_grasp_prev_move_turns": set(),
        "grasp_slip_turns": set(),
        "grasp_slip_origin_close_turns": set(),
        "first_grasp_clean_turn": None,
        "short_circuit_turns": set(),
    }
    if verb_rows is not None:
        vt = verb_rows
    else:
        if ep_dir is None:
            return empty_res
        vt_path = ep_dir / "verb_trace.jsonl"
        if not vt_path.is_file():
            return empty_res
        vt = _read_jsonl_safe(vt_path)
    if judge_rows is not None:
        jt = judge_rows
    else:
        if ep_dir is None:
            return empty_res
        jt_path = ep_dir / "judge_trace.jsonl"
        if not jt_path.is_file():
            return empty_res
        jt = _read_jsonl_safe(jt_path)

    short_circuit_turns: set[int] = set()
    if ep_dir is not None:
        ma_path = ep_dir / "multi_action_stats.json"
        if ma_path.is_file():
            ma_d = _read_json_safe(ma_path)
            for t_sc in ma_d.get("short_circuit_turn_ids") or ():
                ti = _safe_int_opt(t_sc)
                if ti is not None and ti >= 0:
                    short_circuit_turns.add(ti)
    if not vt or not jt:
        empty_res["short_circuit_turns"] = short_circuit_turns
        return empty_res

    goal_objs: set[str] = set()
    has_pick_pred = False
    articulation_targets: set[str] = set()
    for row in jt:
        g = row.get("goal")
        if isinstance(g, dict):
            preds = g.get("predicates") or []
            for pr in preds:
                if isinstance(pr, dict):
                    pname = str(pr.get("pred") or "").strip().lower()
                    pargs = [a for a in (pr.get("args") or ()) if isinstance(a, str) and a]
                    if pname in ("on", "in"):
                        has_pick_pred = True
                    elif pname in ("open", "close", "turnon", "turnoff"):
                        articulation_targets.update(pargs)
                    for arg in pargs:
                        goal_objs.add(arg)
            if goal_objs or has_pick_pred or articulation_targets:
                break
    is_pure_articulation_task = bool(articulation_targets) and (not has_pick_pred)

    def _joint_qpos_flat(js_map: Any) -> dict[str, list[float]]:
        out_q: dict[str, list[float]] = {}
        if not isinstance(js_map, dict):
            return out_q
        for jk, jv in js_map.items():
            raw_q = jv.get("qpos") if isinstance(jv, dict) else jv
            vals: list[float] = []
            if isinstance(raw_q, dict):
                vals = [float(x) for _, x in sorted(raw_q.items()) if isinstance(x, (int, float)) and not isinstance(x, bool)]
            elif isinstance(raw_q, (list, tuple)):
                vals = [float(x) for x in raw_q if isinstance(x, (int, float)) and not isinstance(x, bool)]
            elif isinstance(raw_q, (int, float)) and not isinstance(raw_q, bool):
                vals = [float(raw_q)]
            if vals:
                out_q[str(jk)] = vals
        return out_q

    def _is_fixture_close(prev_row: dict[str, Any] | None, post_row: dict[str, Any]) -> bool:
        if is_pure_articulation_task:
            return True
        js_post = post_row.get("joint_states")
        fixture_keys = set(articulation_targets)
        if isinstance(js_post, dict):
            fixture_keys.update(str(k) for k in js_post.keys())
        fc = post_row.get("finger_contacts")
        if isinstance(fc, dict) and fixture_keys:
            for ck in fc.keys():
                cks = str(ck)
                if any(cks == fk or cks.startswith(f"{fk}_") or fk.startswith(f"{cks}_") for fk in fixture_keys):
                    return True
        if isinstance(prev_row, dict) and isinstance(js_post, dict):
            q_prev = _joint_qpos_flat(prev_row.get("joint_states"))
            q_post = _joint_qpos_flat(js_post)
            for jk, vp in q_post.items():
                v0 = q_prev.get(jk)
                if v0 and len(v0) == len(vp):
                    if sum(abs(a - b) for a, b in zip(vp, v0)) >= 0.015:
                        return True
        return False

    jt_by_tiv: dict[tuple[int, int, str], list[int]] = collections.defaultdict(list)
    jt_by_ti: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    has_ti = any(("turn" in row and "index" in row) for row in jt)
    if has_ti:
        for idx, row in enumerate(jt):
            t = _safe_int_opt(row.get("turn"))
            ci = _safe_int_opt(row.get("index"))
            vb = str(row.get("verb") or "")
            if t is not None and ci is not None:
                jt_by_tiv[(t, ci, vb)].append(idx)
                jt_by_ti[(t, ci)].append(idx)

    empty_grasp_turns: set[int] = set()
    empty_grasp_prev_move_turns: set[int] = set()
    wrong_grasp_turns: set[int] = set()
    wrong_grasp_prev_move_turns: set[int] = set()
    grasp_slip_turns: set[int] = set()
    grasp_slip_origin_close_turns: set[int] = set()
    first_grasp_clean_turn: int | None = None
    first_close_seen = False
    last_move_turn: int | None = None
    last_close_turn: int | None = None

    last_jt_idx: int | None = None
    pos_cursor = 0
    for v_i, v in enumerate(vt):
        matched_idx: int | None = None
        if has_ti:
            t = _safe_int_opt(v.get("turn"))
            ci = _safe_int_opt(v.get("index"))
            vb = str(v.get("verb") or "")
            if t is not None and ci is not None:
                cand_list = jt_by_tiv.get((t, ci, vb)) or jt_by_ti.get((t, ci)) or []
                for c_idx in cand_list:
                    if last_jt_idx is None or c_idx > last_jt_idx:
                        matched_idx = c_idx
                        break
            elif v_i == 0 and v.get("auto") and jt and str(jt[0].get("event") or "") == "opening":
                matched_idx = 0
        else:
            if v.get("status") != "malformed" and pos_cursor < len(jt):
                matched_idx = pos_cursor
                pos_cursor += 1

        prev_j = jt[last_jt_idx] if last_jt_idx is not None else (jt[0] if jt and matched_idx and matched_idx > 0 else None)
        post_j = jt[matched_idx] if matched_idx is not None else None
        if matched_idx is not None:
            last_jt_idx = matched_idx

        if v.get("auto"):
            continue
        t_num = _safe_int_opt(v.get("turn")) or 0
        t_idx0 = max(0, t_num - 1) if t_num > 0 else 0
        verb = str(v.get("verb") or "").strip().lower()
        args = v.get("args") if isinstance(v.get("args"), dict) else {}
        status = str(v.get("status") or "").strip().lower()
        rc_obj = v.get("receipt") if isinstance(v.get("receipt"), dict) else {}
        code = str(v.get("code") or rc_obj.get("code") or "").strip().upper()
        reason_s = str(rc_obj.get("reason") or v.get("text") or "").lower()
        if status == "not_executed" and "skipped because earlier" in reason_s:
            short_circuit_turns.add(t_idx0)
            continue

        prev_held = prev_j.get("held_body") if isinstance(prev_j, dict) else None
        post_held = post_j.get("held_body") if isinstance(post_j, dict) else None

        if verb == "gripper":
            action = str(args.get("action") or "").strip().lower()
            if action == "close" and post_j is not None:
                if post_held is None:
                    if not _is_fixture_close(prev_j, post_j):
                        first_close_seen = True
                        empty_grasp_turns.add(t_idx0)
                        if last_move_turn is not None and last_move_turn != t_idx0:
                            empty_grasp_prev_move_turns.add(last_move_turn)
                else:
                    is_first_close = not first_close_seen
                    first_close_seen = True
                    last_close_turn = t_idx0
                    if goal_objs and post_held not in goal_objs:
                        wrong_grasp_turns.add(t_idx0)
                        if last_move_turn is not None and last_move_turn != t_idx0:
                            wrong_grasp_prev_move_turns.add(last_move_turn)
                    elif is_first_close and goal_objs and post_held in goal_objs:
                        first_grasp_clean_turn = t_idx0
            elif action == "open":
                last_close_turn = None
        elif verb in ("move_to", "move_by"):
            if code == "SLIPPED" or (prev_held is not None and post_j is not None and post_held is None):
                grasp_slip_turns.add(t_idx0)
                if last_close_turn is not None and last_close_turn != t_idx0:
                    grasp_slip_origin_close_turns.add(last_close_turn)
                if first_grasp_clean_turn is not None and last_close_turn == first_grasp_clean_turn:
                    first_grasp_clean_turn = None
                last_close_turn = None
            last_move_turn = t_idx0

    return {
        "empty_grasp_turns": empty_grasp_turns,
        "empty_grasp_prev_move_turns": empty_grasp_prev_move_turns,
        "wrong_grasp_turns": wrong_grasp_turns,
        "wrong_grasp_prev_move_turns": wrong_grasp_prev_move_turns,
        "grasp_slip_turns": grasp_slip_turns,
        "grasp_slip_origin_close_turns": grasp_slip_origin_close_turns,
        "first_grasp_clean_turn": first_grasp_clean_turn,
        "short_circuit_turns": short_circuit_turns,
    }


def extract_physics_error_turns(
    ep_dir: Path | None,
    *,
    verb_rows: list[dict[str, Any]] | None = None,
    judge_rows: list[dict[str, Any]] | None = None,
) -> tuple[set[int], set[int]]:
    """Extract 0-based `(empty_grasp_turns, grasp_slip_turns)` from `verb_trace.jsonl` + `judge_trace.jsonl`."""
    ev = extract_causal_physics_events(ep_dir, verb_rows=verb_rows, judge_rows=judge_rows)
    return ev["empty_grasp_turns"], ev["grasp_slip_turns"]


def compute_graded_reward(
    *,
    strict_ok: bool,
    native_ok: bool,
    end_reason: str,
    ever_held: bool = False,
    final_subgoal_frac: float = 0.0,
    partial_native_reward: float = 0.60,
    partial_subgoal_scale: float = 0.35,
    partial_held_reward: float = 0.10,
    finish_fp_penalty: float = -0.10,
    no_held_reward_on_turn_limit: bool = False,
) -> tuple[float, str]:
    """Compute non-stacking anti-reward-hacking graded terminal reward `(reward, tier)`.

    Strict separation:
      1. `strict_ok` -> `1.00` (unique ceiling; requires settled + open gripper)
      2. `native_ok and not strict_ok` -> `partial_native_reward` (default `0.60`)
      3. `end == "finish" and not native_ok` -> `finish_fp_penalty` (default `-0.10`, overrides held/subgoal!)
      4. `0 < final_subgoal_frac < 1` (multi-subgoal end state) -> `partial_subgoal_scale * final_subgoal_frac`
      5. `ever_held` -> `partial_held_reward` (default `0.10`; blocked on turn_limit/timeout when
         `no_held_reward_on_turn_limit=True` to prevent stalling-while-holding reward hacking!)
      6. otherwise -> `0.00`
    """
    if strict_ok:
        return 1.0, "strict_win"
    if native_ok:
        return float(partial_native_reward), "native_only"
    end_norm = str(end_reason or "").strip().lower()
    if end_norm == "finish":
        return float(finish_fp_penalty), "finish_fp"
    frac = max(0.0, min(1.0, float(final_subgoal_frac or 0.0)))
    if frac > 0.0 and float(partial_subgoal_scale) > 0.0:
        return round(max(float(partial_held_reward), float(partial_subgoal_scale) * frac), 4), "subgoal_partial"
    if ever_held and float(partial_held_reward) > 0.0:
        if no_held_reward_on_turn_limit and end_norm in _TURN_LIMIT_END_REASONS:
            return 0.0, "fail_tlim_held"
        return float(partial_held_reward), "ever_held"
    return 0.0, "fail"


def extract_episode_outcome(
    ep_spec: dict[str, Any],
    result_json: dict[str, Any],
    strict_audit: dict[str, Any],
    *,
    ep_dir: Path | None = None,
    judge_rows: list[dict[str, Any]] | None = None,
    graded_reward: bool = False,
    partial_native_reward: float = 0.60,
    partial_subgoal_scale: float = 0.35,
    partial_held_reward: float = 0.10,
    finish_fp_penalty: float = -0.10,
    no_held_reward_on_turn_limit: bool = False,
    diag_out: dict[str, Any] | None = None,
) -> tuple[bool, float, str]:
    """Resolve (strict_settled_success, reward_R, end_reason) with canonical priority."""
    pv = strict_audit.get("frozen_verdict_preview")
    candidates = [
        strict_audit.get("strict_settled_success"),
        pv.get("strict_success") if isinstance(pv, dict) else None,
        strict_audit.get("strict_success"),
        result_json.get("strict_settled_success"),
        result_json.get("strict_success"),
        result_json.get("native_success"),
        result_json.get("success"),
        ep_spec.get("strict_settled_success"),
        ep_spec.get("strict_success"),
        ep_spec.get("success"),
    ]
    strict_ok = False
    for val in candidates:
        if isinstance(val, bool):
            strict_ok = val
            break
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            strict_ok = bool(val > 0.5)
            break

    native_ok = bool(
        strict_ok
        or result_json.get("native_success")
        or result_json.get("success")
        or ep_spec.get("native_success")
    )

    end_reason = str(
        result_json.get("end")
        or result_json.get("end_reason")
        or (result_json.get("harness_details") or {}).get("end_reason")
        or ep_spec.get("end")
        or "unknown"
    ).strip().lower()

    if not graded_reward:
        if diag_out is not None:
            diag_out.update({
                "native_success": native_ok,
                "ever_held": bool(ep_spec.get("ever_held", False)),
                "final_subgoal_frac": float(ep_spec.get("final_subgoal_frac") or 0.0),
                "reward_tier": "strict_win" if strict_ok else "fail",
            })
        return strict_ok, (1.0 if strict_ok else 0.0), end_reason

    if ep_spec.get("ever_held") is not None and ep_spec.get("final_subgoal_frac") is not None:
        ever_held = bool(ep_spec.get("ever_held"))
        subgoal_frac = float(ep_spec.get("final_subgoal_frac") or 0.0)
    else:
        ever_held, subgoal_frac = extract_judge_progress(ep_dir, judge_rows=judge_rows)

    rew, tier = compute_graded_reward(
        strict_ok=strict_ok,
        native_ok=native_ok,
        end_reason=end_reason,
        ever_held=ever_held,
        final_subgoal_frac=subgoal_frac,
        partial_native_reward=partial_native_reward,
        partial_subgoal_scale=partial_subgoal_scale,
        partial_held_reward=partial_held_reward,
        finish_fp_penalty=finish_fp_penalty,
        no_held_reward_on_turn_limit=no_held_reward_on_turn_limit,
    )
    if diag_out is not None:
        diag_out.update({
            "native_success": native_ok,
            "ever_held": ever_held,
            "final_subgoal_frac": subgoal_frac,
            "reward_tier": tier,
        })
    return strict_ok, rew, end_reason


def parse_weight_version_int(val: Any) -> int | None:
    """Parse integer policy/weight version from int, str ('step_3', 'default'->0), or SGLang dict.

    Handles SGLang `meta_info["weight_versions"]` dict entries like
    `{"version": "step_0", "start": 0, "end": 120}` as well as raw ints/strings.
    """
    if isinstance(val, dict):
        for k in ("version", "weight_version", "policy_version"):
            if k in val and val[k] is not None:
                return parse_weight_version_int(val[k])
        return None
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.lower() in _DEFAULT_WEIGHT_VERSION_NAMES:
        return 0
    matches = _VERSION_INT_RE.findall(s)
    return int(matches[-1]) if matches else None


def extract_turn_policy_versions(turn: dict[str, Any]) -> list[int]:
    """Extract all policy/weight version integers observed for a single trace turn.

    Prefers SGLang's authoritative `weight_versions` (list of dicts/strings/ints) or
    `weight_version` when fully parsed; falls back to `policy_version_before`,
    `policy_version`, `policy_version_after` when absent or partially unparsed.
    """
    sglang_pvs: list[int] = []
    unparsed_sglang = 0

    wvs = turn.get("weight_versions")
    if isinstance(wvs, list):
        for entry in wvs:
            pv = parse_weight_version_int(entry)
            if pv is not None:
                sglang_pvs.append(pv)
            elif entry is not None:
                unparsed_sglang += 1
    elif wvs is not None:
        pv = parse_weight_version_int(wvs)
        if pv is not None:
            sglang_pvs.append(pv)
        else:
            unparsed_sglang += 1

    if not sglang_pvs and turn.get("weight_version") is not None:
        pv = parse_weight_version_int(turn.get("weight_version"))
        if pv is not None:
            sglang_pvs.append(pv)
        else:
            unparsed_sglang += 1

    if sglang_pvs and unparsed_sglang == 0:
        return sorted(set(sglang_pvs))

    fallback_pvs: list[int] = list(sglang_pvs)
    for key in ("policy_version_before", "policy_version", "policy_version_after"):
        pv = parse_weight_version_int(turn.get(key))
        if pv is not None:
            fallback_pvs.append(pv)
    return sorted(set(fallback_pvs)) if fallback_pvs else [0]


def validate_turn_sampling_params(
    turn: dict[str, Any],
    *,
    ep_id: str = "",
    allow_nonunit_sampling: bool = False,
) -> None:
    """Assert unit sampling contract (temperature==1.0, top_p==1.0, top_k in (-1, 0, None)).

    Prevents silent importance-sampling mismatch against SGLang's post-temperature,
    pre-top_p/top_k logprobs. Raises `SamplingContractError` (a `ValueError` subclass).
    """
    if allow_nonunit_sampling:
        return
    sp = turn.get("sampling_params")
    if not isinstance(sp, dict) or not sp:
        return

    turn_label = turn.get("turn", "?")
    violations: list[str] = []

    if "temperature" in sp and sp["temperature"] is not None:
        raw_t = sp["temperature"]
        if isinstance(raw_t, bool):
            violations.append(f"temperature={raw_t!r} (expected 1.0)")
        else:
            try:
                t_val = float(raw_t)
            except (TypeError, ValueError):
                t_val = float("nan")
            if not math.isfinite(t_val) or abs(t_val - 1.0) > 1e-6:
                violations.append(f"temperature={raw_t!r} (expected 1.0)")

    if "top_p" in sp and sp["top_p"] is not None:
        raw_p = sp["top_p"]
        if isinstance(raw_p, bool):
            violations.append(f"top_p={raw_p!r} (expected 1.0)")
        else:
            try:
                p_val = float(raw_p)
            except (TypeError, ValueError):
                p_val = float("nan")
            if not math.isfinite(p_val) or abs(p_val - 1.0) > 1e-6:
                violations.append(f"top_p={raw_p!r} (expected 1.0)")

    if "top_k" in sp and sp["top_k"] is not None:
        raw_k = sp["top_k"]
        if isinstance(raw_k, bool):
            violations.append(f"top_k={raw_k!r} (expected -1, 0, or None)")
        else:
            try:
                kf = float(raw_k)
                ki = int(kf)
                ok_k = math.isfinite(kf) and kf == float(ki) and ki in (-1, 0)
            except (TypeError, ValueError):
                ok_k = False
            if not ok_k:
                violations.append(f"top_k={raw_k!r} (expected -1, 0, or None)")

    if violations:
        raise SamplingContractError(
            f"Non-unit sampling_params in ep={ep_id!r} turn={turn_label}: "
            f"{', '.join(violations)} (set allow_nonunit_sampling=True to override)"
        )


def extract_disturbance_score(
    ep_spec: dict[str, Any],
    result_json: dict[str, Any],
    strict_audit: dict[str, Any],
    ep_dir: Path | None,
    *,
    judge_rows: list[dict[str, Any]] | None = None,
    diag_out: dict[str, Any] | None = None,
) -> tuple[float, bool]:
    """Extract (material_score_sum, has_material_disturbance) from strict_audit/result/judge_trace.

    Populates optional `diag_out` with {"available": bool, "source": str, "reason": str | None}
    so missing `turn_credit.py` or broken `judge_trace.jsonl` are never silently swallowed.
    """
    def _set_diag(available: bool, source: str, reason: str | None = None) -> None:
        if diag_out is not None:
            diag_out["available"] = available
            diag_out["source"] = source
            diag_out["reason"] = reason

    # 1. Explicit precomputed fields on strict_audit / result / ep_spec
    for src_name, src in (("strict_audit", strict_audit), ("result_json", result_json), ("ep_spec", ep_spec)):
        if not isinstance(src, dict):
            continue
        if src.get("disturbance_material_score_sum") is not None:
            s = float(src["disturbance_material_score_sum"])
            has_mat = bool(src.get("material_disturbance", s > 0.0))
            _set_diag(True, f"precomputed:{src_name}", None)
            return max(0.0, s), has_mat
        if src.get("disturbed_material_objects") is not None:
            n = float(src["disturbed_material_objects"])
            _set_diag(True, f"precomputed:{src_name}", None)
            return max(0.0, n), (n > 0.0)
        if src.get("has_material_disturbance") is True:
            n = float(src.get("disturbance_material_objs", 1.0) or 1.0)
            _set_diag(True, f"precomputed:{src_name}", None)
            return max(1.0, n), True

    # 2. Compute from judge_trace.jsonl via turn_credit in rl_algo_kit
    if judge_rows is None and (ep_dir is None or not (ep_dir / "judge_trace.jsonl").is_file()):
        _set_diag(False, "unavailable", "missing_judge_trace")
        return 0.0, False

    try:
        tc_mod = _get_turn_credit_module()
    except Exception as sibling_exc:
        _set_diag(
            False,
            "unavailable",
            f"turn_credit_unavailable:{type(sibling_exc).__name__}:{sibling_exc}"[:200],
        )
        return 0.0, False

    try:
        jt = judge_rows if judge_rows is not None else _read_jsonl_safe(ep_dir / "judge_trace.jsonl")
        if not jt:
            _set_diag(False, "unavailable", "empty_judge_trace")
            return 0.0, False
        s0 = tc_mod._first_valid_snap(jt)
        sl = tc_mod._last_valid_snap(jt)
        if s0 is None or sl is None:
            _set_diag(False, "unavailable", "judge_trace_no_valid_snaps")
            return 0.0, False
        s_sum, _n_objs, has_mat = tc_mod.compute_material_snapshot_disturbance(sl, s0)
        _set_diag(True, "judge_trace:turn_credit", None)
        return max(0.0, float(s_sum)), bool(has_mat)
    except Exception as exc:
        _set_diag(False, "unavailable", f"disturbance_compute_error:{type(exc).__name__}:{exc}"[:200])
        return 0.0, False


# ---------------------------------------------------------------------------
# Single-chain TITO splicing & prefix-break splitting
# ---------------------------------------------------------------------------


def _is_prefix_continuation(prev_turn: dict[str, Any], cur_turn: dict[str, Any]) -> bool:
    """True iff cur_turn is marked tito_exact AND its prompt strictly extends prev_turn's full ids."""
    if not bool(cur_turn.get("tito_exact", False)):
        return False
    prev_p = prev_turn.get("prompt_token_ids") or []
    prev_c = prev_turn.get("completion_token_ids") or []
    cur_p = cur_turn.get("prompt_token_ids") or []
    prev_len = len(prev_p) + len(prev_c)
    if len(cur_p) < prev_len:
        return False
    # Fast two-slice prefix verification (avoids allocating prev_p + prev_c)
    lp = len(prev_p)
    return cur_p[:lp] == prev_p and cur_p[lp:prev_len] == prev_c


def split_tito_turns_into_chains(turns: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split an episode's TITO turns into maximal contiguous prefix-exact chains.

    For an exact TITO episode (all turns tito_exact=True and prefix-aligned), returns
    a single list `[turns]` (1 chain covering the entire episode!).
    """
    if not turns:
        return []
    chains: list[list[dict[str, Any]]] = [[turns[0]]]
    for cur in turns[1:]:
        prev = chains[-1][-1]
        if _is_prefix_continuation(prev, cur):
            chains[-1].append(cur)
        else:
            chains.append([cur])
    return chains


def _parse_turn_completion_logprobs(
    turn: dict[str, Any], comp_len: int
) -> tuple[list[float], bool, str | None]:
    """Fail-closed parser for `completion_logprobs`.

    Returns `(logprobs, is_valid, invalid_reason)`. Any turn with `logprobs_valid is False`
    or containing `None`/bool/NaN/Inf or mismatched length fails closed to `([], False, reason)`
    so the turn is masked cleanly without crashing or substituting silent 0.0 logprobs.
    """
    if turn.get("logprobs_valid") is False:
        return [], False, "logprobs_valid_false"
    if comp_len == 0:
        return [], True, None
    raw_lps = turn.get("completion_logprobs")
    if not isinstance(raw_lps, list) or len(raw_lps) != comp_len:
        got = len(raw_lps) if isinstance(raw_lps, list) else type(raw_lps).__name__
        return [], False, f"logprobs_length_mismatch:{got}!=comp_len={comp_len}"
    out: list[float] = []
    for idx, x in enumerate(raw_lps):
        if x is None or isinstance(x, bool):
            return [], False, f"logprob_none_or_bool_at_{idx}"
        try:
            f = float(x)
        except (TypeError, ValueError):
            return [], False, f"logprob_unparseable_at_{idx}"
        if not math.isfinite(f):
            return [], False, f"logprob_nonfinite_at_{idx}"
        out.append(f)
    return out, True, None


def _extract_turn_topk(
    turn: dict[str, Any], comp_len: int
) -> tuple[list[list[int]] | None, list[list[float]] | None]:
    topk_ids = turn.get("completion_topk_ids")
    topk_lps = turn.get("completion_topk_logprobs")
    if topk_ids is None or topk_lps is None:
        return None, None
    if not isinstance(topk_ids, list) or not isinstance(topk_lps, list):
        return None, None
    # Proxy emits [] (or [[] for _ in range(n)]) when top_logprobs_num=0 or invalid
    if len(topk_ids) == 0 and len(topk_lps) == 0:
        return None, None
    if len(topk_ids) != comp_len or len(topk_lps) != comp_len:
        raise ValueError(
            f"Turn {turn.get('turn')} topk length mismatch: comp_len={comp_len}, "
            f"topk_ids={len(topk_ids)}, topk_lps={len(topk_lps)}"
        )
    if comp_len == 0:
        return [], []
    if not isinstance(topk_ids[0], list) or not isinstance(topk_lps[0], list):
        return None, None
    k = len(topk_ids[0])
    if k < 1:
        return None, None
    norm_ids: list[list[int]] = []
    norm_lps: list[list[float]] = []
    for row_i, row_lp in zip(topk_ids, topk_lps):
        if not isinstance(row_i, list) or not isinstance(row_lp, list) or len(row_i) != k or len(row_lp) != k:
            return None, None
        ids_out: list[int] = []
        lps_out: list[float] = []
        for ti, lp in zip(row_i, row_lp):
            if ti is None or lp is None or isinstance(ti, bool) or isinstance(lp, bool):
                return None, None
            try:
                f = float(lp)
            except (TypeError, ValueError):
                return None, None
            if not math.isfinite(f):
                return None, None
            ids_out.append(int(ti))
            lps_out.append(f)
        norm_ids.append(ids_out)
        norm_lps.append(lps_out)
    return norm_ids, norm_lps


def _parse_turn_completion_logprobs_compact(
    turn: dict[str, Any], comp_len: int
) -> tuple[Any, bool, str | None]:
    """Fast NumPy-backed parser matching `_parse_turn_completion_logprobs` identically."""
    assert _np is not None
    if turn.get("logprobs_valid") is False:
        return _np.empty(0, dtype=_np.float32), False, "logprobs_valid_false"
    if comp_len == 0:
        return _np.empty(0, dtype=_np.float32), True, None
    raw_lps = turn.get("completion_logprobs")
    if not isinstance(raw_lps, list) or len(raw_lps) != comp_len:
        got = len(raw_lps) if isinstance(raw_lps, list) else type(raw_lps).__name__
        return _np.empty(0, dtype=_np.float32), False, f"logprobs_length_mismatch:{got}!=comp_len={comp_len}"
    # Fast C-loop type validation (rejects None, bool, str without Python per-element loop)
    if set(map(type, raw_lps)) <= _NUMERIC_TYPES:
        arr = _np.asarray(raw_lps, dtype=_np.float32)
        if bool(_np.isfinite(arr).all()):
            return arr, True, None
    # Fallback to exact Python parser for precise error reporting / edge cases
    vals, ok, reason = _parse_turn_completion_logprobs(turn, comp_len)
    return (_np.asarray(vals, dtype=_np.float32) if ok else _np.empty(0, dtype=_np.float32)), ok, reason


def _extract_turn_topk_compact(
    turn: dict[str, Any], comp_len: int
) -> tuple[Any, Any]:
    """Fast NumPy-backed parser matching `_extract_turn_topk` identically."""
    assert _np is not None
    topk_ids = turn.get("completion_topk_ids")
    topk_lps = turn.get("completion_topk_logprobs")
    if topk_ids is None or topk_lps is None:
        return None, None
    if not isinstance(topk_ids, list) or not isinstance(topk_lps, list):
        return None, None
    if len(topk_ids) == 0 and len(topk_lps) == 0:
        return None, None
    if len(topk_ids) != comp_len or len(topk_lps) != comp_len:
        raise ValueError(
            f"Turn {turn.get('turn')} topk length mismatch: comp_len={comp_len}, "
            f"topk_ids={len(topk_ids)}, topk_lps={len(topk_lps)}"
        )
    if comp_len == 0:
        return _np.empty((0, 0), dtype=_np.int32), _np.empty((0, 0), dtype=_np.float32)
    if not isinstance(topk_ids[0], list) or not isinstance(topk_lps[0], list):
        return None, None
    k = len(topk_ids[0])
    if k < 1:
        return None, None
    try:
        arr_i = _np.asarray(topk_ids)
        arr_l = _np.asarray(topk_lps)
        if (
            arr_i.shape == (comp_len, k)
            and arr_l.shape == (comp_len, k)
            and arr_i.dtype.kind in ("i", "u")
            and arr_l.dtype.kind in ("i", "u", "f")
        ):
            # Guard against Python bool silently promoted to int/float inside ragged/synthetic lists
            if (
                not any(bool in set(map(type, r)) for r in topk_ids)
                and not any(bool in set(map(type, r)) for r in topk_lps)
            ):
                arr_lf = arr_l.astype(_np.float32, copy=False)
                if bool(_np.isfinite(arr_lf).all()):
                    return arr_i.astype(_np.int32, copy=False), arr_lf
    except Exception:
        pass
    norm_ids, norm_lps = _extract_turn_topk(turn, comp_len)
    if norm_ids is None or norm_lps is None:
        return None, None
    return _np.asarray(norm_ids, dtype=_np.int32), _np.asarray(norm_lps, dtype=_np.float32)


def build_chain_from_turns(
    chain_turns: list[dict[str, Any]],
    *,
    ep_id: str,
    chain_idx: int,
    n_chains_in_ep: int,
    group_id: str,
    task: str,
    seed: int,
    reward: float,
    strict_success: bool,
    end_reason: str,
    tito_exact_episode: bool,
    trace_dir: str,
    ep_dir: str,
    turn_index_offset: int,
    loss_mask_overbudget: bool = True,
    mask_timeout_losers: bool = False,
    loss_mask_truncated_turns: bool = True,
    allow_nonunit_sampling: bool = False,
    max_seq_len: int = 131072,
    ep_min_policy_version: int | None = None,
    ep_max_policy_version: int | None = None,
    extra_meta: dict[str, Any] | None = None,
    compact_arrays: bool = False,
) -> ChainItem:
    """Splice one contiguous chain of TITO turns into a single whole-chain training item."""
    if not chain_turns:
        raise ValueError(f"Empty chain_turns for {ep_id}")

    use_compact = bool(compact_arrays and _np is not None)
    last_turn = chain_turns[-1]
    raw_last_p = last_turn.get("prompt_token_ids") or []
    raw_last_c = last_turn.get("completion_token_ids") or []
    if use_compact:
        assert _np is not None
        full_ids_arr = _np.concatenate((
            _np.asarray(raw_last_p, dtype=_np.int32),
            _np.asarray(raw_last_c, dtype=_np.int32),
        ))
        seq_len = int(full_ids_arr.shape[0])
        full_ids: Any = full_ids_arr
    else:
        full_ids = [int(x) for x in raw_last_p] + [int(x) for x in raw_last_c]
        seq_len = len(full_ids)

    over_max_len = bool(max_seq_len > 0 and seq_len > max_seq_len)
    is_overbudget_end = end_reason in OVERBUDGET_END_REASONS
    is_timeout_end = end_reason in TIMEOUT_END_REASONS
    # Alignment with the orchestrator-side masking:
    # - NEVER overbudget-mask a winning episode (strict_success == True) for budget/timeout end_reason!
    # - Wall-clock `timeout` losers are UNMASKED by default (`mask_timeout_losers=False`) so clean
    #   completed turns contribute negative GRPO contrast; ONLY `context_budget`/`budget_exhausted`
    #   (and hard `over_max_len` VRAM safety cap) mask the full chain, while single `finish_reason=="length"`
    #   turns remain masked via `loss_mask_truncated_turns`.
    overbudget_masked = bool(
        (
            loss_mask_overbudget
            and (not strict_success)
            and (is_overbudget_end or (mask_timeout_losers and is_timeout_end))
        )
        or over_max_len
    )

    if use_compact:
        assert _np is not None
        assistant_mask: Any = _np.zeros(seq_len, dtype=_np.bool_)
        lp_parts: list[Any] = []
        tk_id_parts: list[Any] = []
        tk_lp_parts: list[Any] = []
        ti_parts: list[Any] = []
    else:
        assistant_mask = [False] * seq_len
        rollout_logprobs: Any = []
        all_topk_ids: list[list[int]] = []
        all_topk_lps: list[list[float]] = []
        turn_indices: Any = []

    topk_present = True
    topk_width: int | None = None
    turn_spans: list[dict[str, Any]] = []
    chain_pvs: list[int] = []

    prev_end = 0
    for local_i, t in enumerate(chain_turns):
        validate_turn_sampling_params(t, ep_id=ep_id, allow_nonunit_sampling=allow_nonunit_sampling)
        p_ids = t.get("prompt_token_ids") or []
        raw_c_ids = t.get("completion_token_ids") or []
        comp_len = len(raw_c_ids)
        if use_compact:
            assert _np is not None
            c_ids_arr = _np.asarray(raw_c_ids, dtype=_np.int32)
            c_lps, lp_valid, lp_invalid_reason = _parse_turn_completion_logprobs_compact(t, comp_len)
        else:
            c_ids = [int(x) for x in raw_c_ids]
            c_lps, lp_valid, lp_invalid_reason = _parse_turn_completion_logprobs(t, comp_len)

        start = len(p_ids)
        end = start + comp_len
        if start < prev_end:
            raise AssertionError(
                f"Overlapping turn spans in {ep_id} chain {chain_idx}: start={start} < prev_end={prev_end}"
            )
        if comp_len > 0 and start < 1:
            raise AssertionError(f"Completion starts at index 0 in {ep_id}; cannot shift predict from pos-1")
        # Mandatory TITO alignment assertion from CONTRACT / requirements!
        if use_compact:
            assert _np is not None
            if not bool(_np.array_equal(full_ids[start:end], c_ids_arr)):
                raise AssertionError(
                    f"TITO splice mismatch in {ep_id} chain {chain_idx} turn {local_i}: "
                    f"full_ids[{start}:{end}] != completion_token_ids"
                )
        else:
            if full_ids[start:end] != c_ids:
                raise AssertionError(
                    f"TITO splice mismatch in {ep_id} chain {chain_idx} turn {local_i}: "
                    f"full_ids[{start}:{end}] != completion_token_ids"
                )
        prev_end = end

        turn_pvs = extract_turn_policy_versions(t)
        chain_pvs.extend(turn_pvs)
        t_min_pv, t_max_pv = min(turn_pvs), max(turn_pvs)

        finish_reason = str(t.get("finish_reason") or "").strip().lower()
        turn_truncated = finish_reason == "length"
        turn_masked = (
            overbudget_masked
            or (loss_mask_truncated_turns and turn_truncated)
            or (not lp_valid)
        )
        ep_turn_idx = turn_index_offset + local_i

        if not turn_masked and comp_len > 0:
            if use_compact:
                t_topk_ids, t_topk_lps = _extract_turn_topk_compact(t, comp_len)
            else:
                t_topk_ids, t_topk_lps = _extract_turn_topk(t, comp_len)
        else:
            t_topk_ids, t_topk_lps = None, None

        turn_spans.append({
            "ep_turn_idx": ep_turn_idx,
            "trace_turn": int(t.get("turn", ep_turn_idx + 1)),
            "start": start,
            "end": end,
            "completion_len": comp_len,
            "finish_reason": finish_reason,
            "truncated_masked": bool(loss_mask_truncated_turns and turn_truncated),
            "logprobs_valid": bool(lp_valid),
            "invalid_logprobs_masked": bool(not lp_valid),
            "invalid_logprobs_reason": lp_invalid_reason,
            "masked": bool(turn_masked),
            "tito_exact": bool(t.get("tito_exact", False)),
            "policy_version": t_max_pv,
            "min_policy_version": t_min_pv,
            "max_policy_version": t_max_pv,
            "mixed_weight_versions": bool(t_min_pv != t_max_pv),
        })

        if not turn_masked and comp_len > 0:
            if use_compact:
                assert _np is not None
                assistant_mask[start:end] = True
                lp_parts.append(c_lps)
                ti_parts.append(_np.full(comp_len, ep_turn_idx, dtype=_np.int32))
                if t_topk_ids is None or t_topk_lps is None:
                    topk_present = False
                elif topk_present:
                    w = int(t_topk_ids.shape[1])
                    if topk_width is None:
                        topk_width = w
                    elif topk_width != w:
                        topk_present = False
                    if topk_present:
                        tk_id_parts.append(t_topk_ids)
                        tk_lp_parts.append(t_topk_lps)
            else:
                for pos in range(start, end):
                    assistant_mask[pos] = True
                rollout_logprobs.extend(c_lps)
                turn_indices.extend([ep_turn_idx] * comp_len)
                if t_topk_ids is None or t_topk_lps is None:
                    topk_present = False
                elif topk_present:
                    w = len(t_topk_ids[0])
                    if topk_width is None:
                        topk_width = w
                    elif topk_width != w:
                        topk_present = False
                    if topk_present:
                        all_topk_ids.extend(t_topk_ids)
                        all_topk_lps.extend(t_topk_lps)

    # Safety truncation when over_max_len so the model never OOMs (note: assistant_mask is already all False!)
    if over_max_len:
        if use_compact:
            assert _np is not None
            full_ids = _np.ascontiguousarray(full_ids[:max_seq_len], dtype=_np.int32)
            assistant_mask = _np.zeros(len(full_ids), dtype=_np.bool_)
            rollout_logprobs = _np.empty(0, dtype=_np.float32)
            turn_indices = _np.empty(0, dtype=_np.int32)
            final_topk_ids = None
            final_topk_lps = None
        else:
            full_ids = full_ids[:max_seq_len]
            assistant_mask = [False] * len(full_ids)
            rollout_logprobs = []
            turn_indices = []
            final_topk_ids = None
            final_topk_lps = None
        topk_present = False
        # Note: images in a truncated overbudget chain will not be run if masked; keep image_sha256s empty
        image_sha256s: list[str] = []
    else:
        image_sha256s = [str(h) for h in (last_turn.get("image_sha256s") or [])]
        if use_compact:
            assert _np is not None
            rollout_logprobs = _np.concatenate(lp_parts) if lp_parts else _np.empty(0, dtype=_np.float32)
            turn_indices = _np.concatenate(ti_parts) if ti_parts else _np.empty(0, dtype=_np.int32)
            if topk_present and tk_id_parts and len(rollout_logprobs) > 0:
                cand_ids = _np.concatenate(tk_id_parts, axis=0)
                cand_lps = _np.concatenate(tk_lp_parts, axis=0)
                if cand_ids.shape[0] == len(rollout_logprobs):
                    final_topk_ids = cand_ids
                    final_topk_lps = cand_lps
                else:
                    final_topk_ids = None
                    final_topk_lps = None
            else:
                final_topk_ids = None
                final_topk_lps = None
        else:
            final_topk_ids = (
                all_topk_ids if (topk_present and len(all_topk_ids) == len(rollout_logprobs) and len(all_topk_ids) > 0) else None
            )
            final_topk_lps = (
                all_topk_lps if (topk_present and len(all_topk_lps) == len(rollout_logprobs) and len(all_topk_lps) > 0) else None
            )

    n_amask = int(_np.count_nonzero(assistant_mask)) if use_compact else sum(assistant_mask)
    assert n_amask == len(rollout_logprobs) == len(turn_indices), (
        f"Assistant mask / logprob length mismatch in {ep_id}"
    )

    c_min_pv = min(chain_pvs) if chain_pvs else 0
    c_max_pv = max(chain_pvs) if chain_pvs else 0
    min_pv = c_min_pv if ep_min_policy_version is None else int(ep_min_policy_version)
    max_pv = c_max_pv if ep_max_policy_version is None else int(ep_max_policy_version)
    policy_ver = max_pv

    chain_id = ep_id if n_chains_in_ep == 1 else f"{ep_id}__c{chain_idx}"
    meta = dict(extra_meta or {})
    meta.update({
        "over_max_len": over_max_len,
        "overbudget_end": is_overbudget_end,
        "timeout_end": is_timeout_end,
        "n_turns_in_chain": len(chain_turns),
        "n_truncated_turns_masked": sum(1 for sp in turn_spans if sp["truncated_masked"]),
        "n_invalid_logprob_turns_masked": sum(1 for sp in turn_spans if sp["invalid_logprobs_masked"]),
        "chain_min_policy_version": c_min_pv,
        "chain_max_policy_version": c_max_pv,
        "min_policy_version": min_pv,
        "max_policy_version": max_pv,
        "mixed_weight_versions": bool(min_pv != max_pv),
    })

    init_tok_advs: Any = _np.zeros(len(rollout_logprobs), dtype=_np.float32) if use_compact else ([0.0] * len(rollout_logprobs))
    return ChainItem(
        ep_id=ep_id,
        chain_id=chain_id,
        chain_idx=chain_idx,
        n_chains_in_ep=n_chains_in_ep,
        group_id=group_id,
        task=task,
        seed=seed,
        reward=reward,
        strict_success=strict_success,
        end_reason=end_reason,
        policy_version=policy_ver,
        tito_exact_episode=tito_exact_episode,
        overbudget_masked=overbudget_masked,
        input_ids=full_ids,
        assistant_mask=assistant_mask,
        rollout_logprobs=rollout_logprobs,
        rollout_topk_ids=final_topk_ids,
        rollout_topk_logprobs=final_topk_lps,
        turn_indices=turn_indices,
        turn_spans=turn_spans,
        image_sha256s=image_sha256s,
        trace_dir=trace_dir,
        ep_dir=ep_dir,
        token_advantages=init_tok_advs,
        min_policy_version=min_pv,
        max_policy_version=max_pv,
        meta=meta,
    )


def load_episode_chains(
    ep_spec: dict[str, Any],
    *,
    trace_dir: str | Path,
    loss_mask_overbudget: bool = True,
    mask_timeout_losers: bool = False,
    loss_mask_truncated_turns: bool = True,
    allow_nonunit_sampling: bool = False,
    max_seq_len: int = 131072,
    graded_reward: bool = False,
    partial_native_reward: float = 0.60,
    partial_subgoal_scale: float = 0.35,
    partial_held_reward: float = 0.10,
    finish_fp_penalty: float = -0.10,
    no_held_reward_on_turn_limit: bool = False,
    extract_physics_errors: bool = False,
    progress_reward: bool = False,
    progress_alpha_p: float = 0.45,
    progress_alpha_e: float = 0.05,
    progress_turn_budget: int = 45,
    compact_arrays: bool = False,
    rupo_variant: str = "stage_c",
) -> tuple[list[ChainItem], dict[str, Any]]:
    """Load one completed episode into 1 (exact TITO) or more (prefix-broken) ChainItems."""
    trace_root = Path(trace_dir)
    ep_id = str(ep_spec.get("ep_id") or "")
    if not ep_id:
        raise ValueError(f"Episode spec missing ep_id: {ep_spec}")

    tito_path = Path(ep_spec["tito_path"]) if ep_spec.get("tito_path") else (trace_root / f"{ep_id}.tito.jsonl")
    if not tito_path.is_file():
        raise FileNotFoundError(f"Missing TITO trace for {ep_id}: {tito_path}")

    ep_dir_str = str(ep_spec.get("ep_dir") or "")
    ep_dir = Path(ep_dir_str) if ep_dir_str else None
    result_json = _read_json_safe(ep_dir / "result.json") if ep_dir else {}
    strict_audit = _read_json_safe(ep_dir / "strict_audit.json") if ep_dir else {}
    verb_trace = _read_jsonl_safe(ep_dir / "verb_trace.jsonl") if (ep_dir and (ep_dir / "verb_trace.jsonl").is_file()) else []
    # Read judge_trace.jsonl AT MOST ONCE and share across graded_reward, disturbance, and physics errors!
    judge_rows: list[dict[str, Any]] | None = None
    if ep_dir is not None and (ep_dir / "judge_trace.jsonl").is_file():
        judge_rows = _read_jsonl_safe(ep_dir / "judge_trace.jsonl")

    outcome_diag: dict[str, Any] = {}
    strict_ok, reward, end_reason = extract_episode_outcome(
        ep_spec,
        result_json,
        strict_audit,
        ep_dir=ep_dir,
        judge_rows=judge_rows,
        graded_reward=graded_reward,
        partial_native_reward=partial_native_reward,
        partial_subgoal_scale=partial_subgoal_scale,
        partial_held_reward=partial_held_reward,
        finish_fp_penalty=finish_fp_penalty,
        no_held_reward_on_turn_limit=no_held_reward_on_turn_limit,
        diag_out=outcome_diag,
    )
    turns = _read_jsonl_safe(tito_path)
    if not turns:
        raise ValueError(f"Empty TITO trace: {tito_path}")

    progress_p_start = 0.0
    progress_p_final = 1.0 if strict_ok else 0.0
    progress_p_peak = progress_p_final
    progress_p_by_turn: list[float] = []
    progress_turn_returns: list[float] = []
    if progress_reward:
        nres = _progress_module_for(rupo_variant).compute_progress_trace(
            ep_dir,
            verb_rows=verb_trace,
            judge_rows=judge_rows,
            strict_ok=strict_ok,
            native_ok=bool(outcome_diag.get("native_success", strict_ok)),
            end_reason=end_reason,
            alpha_p=float(progress_alpha_p),
            alpha_e=float(progress_alpha_e),
            turn_budget=int(progress_turn_budget),
            finish_fp_penalty=float(finish_fp_penalty),
            expected_n_turns=len(turns),
        )
        reward = float(nres.reward)
        outcome_diag["reward_tier"] = str(nres.reward_tier)
        progress_p_start = float(nres.p_start)
        progress_p_final = float(nres.p_final)
        progress_p_peak = float(nres.p_peak)
        progress_p_by_turn = [float(x) for x in nres.p_by_turn]
        progress_turn_returns = list(nres.turn_returns)
    task = str(ep_spec.get("task") or result_json.get("task") or "unknown")
    seed = int(
        ep_spec.get("seed")
        if ep_spec.get("seed") is not None
        else (result_json.get("init_state") if result_json.get("init_state") is not None else 0)
    )
    group_id = str(ep_spec.get("group_id") or f"{task}_s{seed}")

    # Parse policy/weight version range across ALL turns of the episode
    ep_all_pvs: list[int] = []
    for t in turns:
        validate_turn_sampling_params(t, ep_id=ep_id, allow_nonunit_sampling=allow_nonunit_sampling)
        ep_all_pvs.extend(extract_turn_policy_versions(t))
    ep_min_pv = min(ep_all_pvs) if ep_all_pvs else 0
    ep_max_pv = max(ep_all_pvs) if ep_all_pvs else 0

    chains_turns = split_tito_turns_into_chains(turns)
    tito_exact_ep = len(chains_turns) == 1 and all(bool(t.get("tito_exact", False)) for t in turns)

    dist_diag: dict[str, Any] = {}
    dist_sum, has_mat_dist = extract_disturbance_score(
        ep_spec, result_json, strict_audit, ep_dir, judge_rows=judge_rows, diag_out=dist_diag
    )
    empty_grasp_turns: set[int] = set()
    empty_grasp_prev_move_turns: set[int] = set()
    wrong_grasp_turns: set[int] = set()
    wrong_grasp_prev_move_turns: set[int] = set()
    grasp_slip_turns: set[int] = set()
    grasp_slip_origin_close_turns: set[int] = set()
    first_grasp_clean_turn: int | None = None
    short_circuit_turns: set[int] = set()
    if extract_physics_errors:
        has_spec_override = any(
            ep_spec.get(k) is not None
            for k in (
                "empty_grasp_turns",
                "grasp_slip_turns",
                "wrong_grasp_turns",
                "first_grasp_clean_turn",
                "short_circuit_turns",
            )
        )
        if has_spec_override:
            empty_grasp_turns = {int(x) for x in (ep_spec.get("empty_grasp_turns") or [])}
            empty_grasp_prev_move_turns = {int(x) for x in (ep_spec.get("empty_grasp_prev_move_turns") or [])}
            wrong_grasp_turns = {int(x) for x in (ep_spec.get("wrong_grasp_turns") or [])}
            wrong_grasp_prev_move_turns = {int(x) for x in (ep_spec.get("wrong_grasp_prev_move_turns") or [])}
            grasp_slip_turns = {int(x) for x in (ep_spec.get("grasp_slip_turns") or [])}
            grasp_slip_origin_close_turns = {int(x) for x in (ep_spec.get("grasp_slip_origin_close_turns") or [])}
            fg_raw = ep_spec.get("first_grasp_clean_turn")
            first_grasp_clean_turn = int(fg_raw) if fg_raw is not None else None
            short_circuit_turns = {int(x) for x in (ep_spec.get("short_circuit_turns") or [])}
        else:
            phys_ev = extract_causal_physics_events(
                ep_dir, verb_rows=verb_trace, judge_rows=judge_rows
            )
            empty_grasp_turns = phys_ev["empty_grasp_turns"]
            empty_grasp_prev_move_turns = phys_ev["empty_grasp_prev_move_turns"]
            wrong_grasp_turns = phys_ev["wrong_grasp_turns"]
            wrong_grasp_prev_move_turns = phys_ev["wrong_grasp_prev_move_turns"]
            grasp_slip_turns = phys_ev["grasp_slip_turns"]
            grasp_slip_origin_close_turns = phys_ev["grasp_slip_origin_close_turns"]
            first_grasp_clean_turn = phys_ev["first_grasp_clean_turn"]
            short_circuit_turns = phys_ev["short_circuit_turns"]
    ep_record = {
        "ep_id": ep_id,
        "job_id": ep_id,
        "group_id": group_id,
        "task": task,
        "init_state": seed,
        "step_limit": result_json.get("step_limit"),
        "episode_dir": ep_dir_str,
        "status": "valid",
        "strict_success": strict_ok,
        "native_success": bool(outcome_diag.get("native_success", strict_ok)),
        "ever_held": bool(outcome_diag.get("ever_held", False)),
        "final_subgoal_frac": float(outcome_diag.get("final_subgoal_frac", 0.0)),
        "reward_tier": str(outcome_diag.get("reward_tier", "strict_win" if strict_ok else "fail")),
        "reward": reward,
        "end": end_reason,
        "turns": len(turns),
        "n_chains": len(chains_turns),
        "tito_exact_episode": tito_exact_ep,
        "min_policy_version": ep_min_pv,
        "max_policy_version": ep_max_pv,
        "mixed_weight_versions": bool(ep_min_pv != ep_max_pv),
        "disturbance_material_score_sum": dist_sum,
        "material_disturbance": has_mat_dist,
        "disturbance_available": bool(dist_diag.get("available", False)),
        "disturbance_source": dist_diag.get("source"),
        "disturbance_unavailable_reason": dist_diag.get("reason"),
        "verb_trace_len": len(verb_trace),
        "turn_completion_lens": [len(t.get("completion_token_ids") or []) for t in turns],
        "empty_grasp_turns": sorted(empty_grasp_turns),
        "empty_grasp_prev_move_turns": sorted(empty_grasp_prev_move_turns),
        "wrong_grasp_turns": sorted(wrong_grasp_turns),
        "wrong_grasp_prev_move_turns": sorted(wrong_grasp_prev_move_turns),
        "grasp_slip_turns": sorted(grasp_slip_turns),
        "grasp_slip_origin_close_turns": sorted(grasp_slip_origin_close_turns),
        "first_grasp_clean_turn": first_grasp_clean_turn,
        "short_circuit_turns": sorted(short_circuit_turns),
        "progress_p_start": progress_p_start,
        "progress_p_final": progress_p_final,
        "progress_p_peak": progress_p_peak,
        "progress_p_by_turn": progress_p_by_turn,
        "progress_turn_returns": progress_turn_returns,
    }

    items: list[ChainItem] = []
    offset = 0
    for c_idx, c_turns in enumerate(chains_turns):
        item = build_chain_from_turns(
            c_turns,
            ep_id=ep_id,
            chain_idx=c_idx,
            n_chains_in_ep=len(chains_turns),
            group_id=group_id,
            task=task,
            seed=seed,
            reward=reward,
            strict_success=strict_ok,
            end_reason=end_reason,
            tito_exact_episode=tito_exact_ep,
            trace_dir=str(trace_root),
            ep_dir=ep_dir_str,
            turn_index_offset=offset,
            loss_mask_overbudget=loss_mask_overbudget,
            mask_timeout_losers=mask_timeout_losers,
            loss_mask_truncated_turns=loss_mask_truncated_turns,
            allow_nonunit_sampling=allow_nonunit_sampling,
            max_seq_len=max_seq_len,
            ep_min_policy_version=ep_min_pv,
            ep_max_policy_version=ep_max_pv,
            extra_meta={"disturbance_material_score_sum": dist_sum, "material_disturbance": has_mat_dist},
            compact_arrays=compact_arrays,
        )
        items.append(item)
        offset += len(c_turns)

    ep_overbudget_masked = bool(items) and all(c.overbudget_masked for c in items)
    eff_asst_tokens = 0 if ep_overbudget_masked else sum(0 if c.overbudget_masked else c.n_asst_tokens for c in items)
    ep_record["overbudget_masked"] = ep_overbudget_masked
    ep_record["eff_asst_tokens"] = eff_asst_tokens
    return items, ep_record


def _load_one_episode_worker(
    payload: tuple[dict[str, Any], str, dict[str, Any]],
) -> tuple[str, list[ChainItem] | None, dict[str, Any] | None, str | None, str | None, bool]:
    """Top-level pure-CPU picklable worker for `spawn` ProcessPoolExecutor episode loading."""
    spec, trace_dir_str, kwargs = payload
    ep_id_loc = str(spec.get("ep_id") or "")
    try:
        chains_loc, rec_loc = load_episode_chains(spec, trace_dir=trace_dir_str, **kwargs)
        return ep_id_loc, chains_loc, rec_loc, None, None, False
    except SamplingContractError as exc:
        return ep_id_loc, None, None, type(exc).__name__, str(exc), True
    except Exception as exc:
        return ep_id_loc, None, None, type(exc).__name__, str(exc), False


# ---------------------------------------------------------------------------
# Dr. GRPO + loss_opts + GDPO disturbance / ValueCritic / efficiency advantages
# ---------------------------------------------------------------------------


@dataclass
class _SubreqShim:
    """Minimal duck-typed subrequest for loss_opts.apply_reweighting."""

    job_id: str
    group_id: str
    advantage: float
    reward: float
    completion_len: int


def init_critic_adapter_fail_closed(cfg: AdvantageConfig) -> tuple[Any | None, float, str]:
    """Value-critic hook, fail-closed: returns (adapter_or_None, effective_beta, reason).

    The release recipe never enables the critic (empty ``critic_ckpt_dir`` in every stage) and the
    critic itself is not part of this package, so an enabled critic is reported and skipped.
    Pass a ready adapter to ``build_training_batch(critic_adapter=...)`` to plug one in.
    """
    if not cfg.critic_enabled or cfg.critic_beta <= 0.0:
        return None, 0.0, "critic_disabled"
    if not cfg.critic_ckpt_dir:
        return None, 0.0, "critic_ckpt_dir_empty"
    return None, 0.0, "fail_closed:critic_not_included"


_init_critic_adapter_fail_closed = init_critic_adapter_fail_closed


def _detect_repeat_turns_for_episode(
    chains_for_ep: Sequence[ChainItem],
    dv_seq: Sequence[float] | None,
    *,
    intra_min_tokens: int = 256,
    intra_ngram_n: int = 8,
    intra_dup_thresh: float = 0.35,
    cross_tail_tokens: int = 48,
    cross_ngram_n: int = 3,
    cross_jaccard_thresh: float = 0.75,
) -> tuple[set[int], set[int]]:
    """Detect degenerate rumination / repeated-action turns on a failing episode.

    Never flags turns with positive Critic progress (`dv_seq[t_idx] > 0.0`).
    Returns `(intra_repeat_turns, cross_stall_turns)` as sets of 0-based `ep_turn_idx`.
    """
    turn_toks: dict[int, list[int]] = {}
    for c in chains_for_ep:
        if c.overbudget_masked:
            continue
        ids = c.input_ids
        for sp in c.turn_spans:
            if sp.get("masked"):
                continue
            t_idx = int(sp["ep_turn_idx"])
            s = int(sp["start"])
            e = int(sp["end"])
            if 0 <= s < e <= len(ids):
                turn_toks[t_idx] = ids[s:e]

    intra_turns: set[int] = set()
    cross_turns: set[int] = set()
    prev_tail_ngrams: set[tuple[int, ...]] | None = None
    prev_t_idx: int | None = None

    for t_idx in sorted(turn_toks.keys()):
        toks_raw = turn_toks[t_idx]
        n_toks = len(toks_raw)
        is_np_toks = _np is not None and isinstance(toks_raw, _np.ndarray)
        cur_tail = toks_raw[-cross_tail_tokens:].tolist() if (is_np_toks and n_toks >= cross_ngram_n) else (
            toks_raw[-cross_tail_tokens:] if n_toks >= cross_ngram_n else []
        )
        cur_tail_ngrams: set[tuple[int, ...]] | None = (
            {tuple(cur_tail[i : i + cross_ngram_n]) for i in range(len(cur_tail) - cross_ngram_n + 1)}
            if len(cur_tail) >= 16
            else None
        )

        # Critic progress guard: never penalize turns that made positive progress (dV_t > 0)
        has_positive_dv = dv_seq is not None and 0 <= t_idx < len(dv_seq) and float(dv_seq[t_idx]) > 0.0
        if not has_positive_dv:
            # 1. Intra-turn 8-gram repetition loop
            if n_toks >= intra_min_tokens and n_toks >= intra_ngram_n:
                n_grams = n_toks - intra_ngram_n + 1
                if is_np_toks:
                    assert _np is not None
                    arr_i32 = _np.ascontiguousarray(toks_raw, dtype=_np.int32)
                    win = _np.lib.stride_tricks.sliding_window_view(arr_i32, intra_ngram_n)
                    # Copy strided view to contiguous [n_grams, intra_ngram_n] and view each row as raw bytes
                    row_view = _np.ascontiguousarray(win).view(_np.dtype((_np.void, intra_ngram_n * 4))).ravel()
                    uniq = int(_np.unique(row_view).shape[0])
                else:
                    uniq = len({tuple(toks_raw[i : i + intra_ngram_n]) for i in range(n_grams)})
                dup_ratio = 1.0 - (float(uniq) / float(n_grams))
                if dup_ratio >= intra_dup_thresh:
                    intra_turns.add(t_idx)

            # 2. Cross-turn tail action stall (adjacent turn ends with nearly identical tool call / action)
            if (
                prev_t_idx is not None
                and prev_t_idx == t_idx - 1
                and prev_tail_ngrams
                and cur_tail_ngrams
            ):
                inter = len(prev_tail_ngrams & cur_tail_ngrams)
                union = len(prev_tail_ngrams | cur_tail_ngrams)
                if union > 0 and (float(inter) / float(union)) >= cross_jaccard_thresh:
                    cross_turns.add(t_idx)

        prev_t_idx = t_idx
        prev_tail_ngrams = cur_tail_ngrams

    return intra_turns, cross_turns


def _compute_chain_action_weight_mults(
    c: ChainItem,
    *,
    think_weight: float = 1.0,
    action_weight: float = 2.5,
    think_end_token_id: int = DEFAULT_THINK_END_TOKEN_ID,
    compact_arrays: bool = False,
) -> tuple[Any, int, int]:
    """Compute per-assistant-token weight multipliers splitting each turn at `</think>`.

    Tokens up through `</think>` receive `think_weight`; tokens strictly after `</think>`
    (the `<tool_call>...</tool_call>` action span) receive `action_weight`.
    Mean-normalized across the chain to exact 1.0 so episode-level loss mass `w * T`,
    `group_loo`, and `failure_len_weight_cap_ratio` remain strictly invariant.
    Returns `(mults, n_think_tokens, n_action_tokens)`.
    """
    n_asst = c.n_asst_tokens
    use_compact = bool(compact_arrays and _np is not None)
    if n_asst == 0:
        return (_np.empty(0, dtype=_np.float32) if use_compact else []), 0, 0
    w_th = max(1e-4, float(think_weight))
    w_ac = max(1e-4, float(action_weight))
    ids = c.input_ids
    is_np_ids = _np is not None and isinstance(ids, _np.ndarray)
    end_tid = int(think_end_token_id)
    n_think = 0
    n_action = 0
    if use_compact:
        assert _np is not None
        raw_arr = _np.empty(n_asst, dtype=_np.float64)
        pos = 0
        for sp in c.turn_spans:
            if sp.get("masked"):
                continue
            s = int(sp["start"])
            e = int(sp["end"])
            if not (0 <= s < e <= len(ids)):
                continue
            tlen = e - s
            if pos + tlen > n_asst:
                pos = -1
                break
            toks = ids[s:e]
            if is_np_ids:
                hits = _np.flatnonzero(toks == end_tid)
                idx_end = int(hits[0]) if hits.size > 0 else (tlen - 1)
            else:
                try:
                    idx_end = toks.index(end_tid)
                except ValueError:
                    idx_end = tlen - 1
            t_cnt = idx_end + 1
            a_cnt = tlen - t_cnt
            n_think += t_cnt
            n_action += a_cnt
            raw_arr[pos : pos + t_cnt] = w_th
            if a_cnt > 0:
                raw_arr[pos + t_cnt : pos + tlen] = w_ac
            pos += tlen
        if pos != n_asst:
            return _np.ones(n_asst, dtype=_np.float32), n_asst, 0
        mean_raw = float(raw_arr.mean())
        if mean_raw <= 0.0:
            return _np.ones(n_asst, dtype=_np.float32), n_think, n_action
        return (raw_arr * (1.0 / mean_raw)).astype(_np.float32), n_think, n_action

    raw: list[float] = []
    for sp in c.turn_spans:
        if sp.get("masked"):
            continue
        s = int(sp["start"])
        e = int(sp["end"])
        if not (0 <= s < e <= len(ids)):
            continue
        toks = ids[s:e]
        if is_np_ids:
            assert _np is not None
            hits = _np.flatnonzero(toks == end_tid)
            idx_end = int(hits[0]) if hits.size > 0 else (len(toks) - 1)
        else:
            try:
                idx_end = toks.index(end_tid)
            except ValueError:
                idx_end = len(toks) - 1
        t_cnt = idx_end + 1
        a_cnt = len(toks) - t_cnt
        n_think += t_cnt
        n_action += a_cnt
        raw.extend([w_th] * t_cnt)
        if a_cnt > 0:
            raw.extend([w_ac] * a_cnt)

    if len(raw) != n_asst:
        # Defensive fallback if synthetic ChainItem has no matching turn_spans
        return [1.0] * n_asst, n_asst, 0
    mean_raw = sum(raw) / float(n_asst)
    if mean_raw <= 0.0:
        return [1.0] * n_asst, n_think, n_action
    inv_mean = 1.0 / mean_raw
    return [x * inv_mean for x in raw], n_think, n_action


def build_training_batch(
    episode_specs: Sequence[dict[str, Any]],
    *,
    trace_dir: str | Path,
    cfg: AdvantageConfig | None = None,
    critic_adapter: Any | None = None,
    process_pool: concurrent.futures.ProcessPoolExecutor | None = None,
) -> tuple[list[ChainItem], dict[str, Any]]:
    """Load all episodes, splice TITO chains, and compute full GDPO + Dr. GRPO advantages.

    Returns `(kept_chains, batch_stats)`. `batch_stats` also includes:
      - `kept_ep_records`: list of kept episode metadata dicts
      - `critic_update_episodes`: list of all loaded valid episode dicts (incl. zero-var groups)
        for unbiased online pure-CPU `ValueCriticAdapter.update_after_step(...)`.
    """
    acfg = cfg if cfg is not None else AdvantageConfig()
    if acfg.agg not in VALID_AGG_MODES:
        raise ValueError(f"Unsupported agg={acfg.agg!r}; expected one of {VALID_AGG_MODES}")
    if acfg.agg in ("seq_mean_token_sum", "group_balanced_token_sum"):
        l_norm_check = float(acfg.agg_norm_tokens)
        if not math.isfinite(l_norm_check) or l_norm_check <= 0.0:
            raise ValueError(
                f"agg={acfg.agg} requires finite agg_norm_tokens > 0, got {acfg.agg_norm_tokens!r}"
            )

    all_chains: list[ChainItem] = []
    ep_records: dict[str, dict[str, Any]] = {}
    ep_chains: dict[str, list[ChainItem]] = collections.defaultdict(list)
    load_errors: list[dict[str, str]] = []

    use_compact = bool(getattr(acfg, "compact_arrays", False) and _np is not None)
    load_kwargs = {
        "loss_mask_overbudget": acfg.loss_mask_overbudget,
        "mask_timeout_losers": acfg.mask_timeout_losers,
        "loss_mask_truncated_turns": acfg.loss_mask_truncated_turns,
        "allow_nonunit_sampling": acfg.allow_nonunit_sampling,
        "max_seq_len": acfg.max_seq_len,
        "graded_reward": bool(acfg.graded_reward),
        "partial_native_reward": float(acfg.partial_native_reward),
        "partial_subgoal_scale": float(acfg.partial_subgoal_scale),
        "partial_held_reward": float(acfg.partial_held_reward),
        "finish_fp_penalty": float(acfg.finish_fp_penalty),
        "no_held_reward_on_turn_limit": bool(acfg.no_held_reward_on_turn_limit),
        "extract_physics_errors": bool(
            float(acfg.empty_grasp_turn_penalty) > 0.0
            or float(acfg.grasp_slip_turn_penalty) > 0.0
            or float(getattr(acfg, "wrong_grasp_turn_penalty", 0.0) or 0.0) > 0.0
            or float(getattr(acfg, "first_grasp_clean_bonus", 0.0) or 0.0) > 0.0
            or float(getattr(acfg, "short_circuit_turn_penalty", 0.0) or 0.0) > 0.0
            or float(getattr(acfg, "clean_grasp_win_bonus", 0.0) or 0.0) > 0.0
        ),
        "progress_reward": bool(acfg.progress_reward),
        "progress_alpha_p": float(acfg.progress_alpha_p),
        "progress_alpha_e": float(acfg.progress_alpha_e),
        "progress_turn_budget": int(acfg.progress_turn_budget),
        "compact_arrays": use_compact,
        "rupo_variant": str(getattr(acfg, "rupo_variant", "stage_c")),
    }

    def _load_one(spec: dict[str, Any]) -> tuple[str, list[ChainItem] | None, dict[str, Any] | None, Exception | None]:
        ep_id_loc = str(spec.get("ep_id") or "")
        try:
            chains_loc, rec_loc = load_episode_chains(spec, trace_dir=trace_dir, **load_kwargs)
            return ep_id_loc, chains_loc, rec_loc, None
        except Exception as exc:
            return ep_id_loc, None, None, exc

    n_workers = max(1, int(getattr(acfg, "load_workers", 8) or 1))
    if process_pool is not None and len(episode_specs) >= 8:
        trace_dir_str = str(trace_dir)
        tasks = [(spec, trace_dir_str, load_kwargs) for spec in episode_specs]
        chunk_sz = max(1, min(8, len(tasks) // max(1, n_workers * 2)))
        raw_proc_res = list(process_pool.map(_load_one_episode_worker, tasks, chunksize=chunk_sz))
        loaded_results: list[tuple[str, list[ChainItem] | None, dict[str, Any] | None, Exception | None]] = []
        for ep_id_r, chains_r, rec_r, err_cls, err_msg, is_samp in raw_proc_res:
            if err_cls is not None:
                if is_samp:
                    raise SamplingContractError(err_msg or "SamplingContractError")
                loaded_results.append((ep_id_r, None, None, RuntimeError(f"{err_cls}: {err_msg}")))
            else:
                loaded_results.append((ep_id_r, chains_r, rec_r, None))
    elif n_workers > 1 and len(episode_specs) >= 4:
        # Pre-import `turn_credit` on main thread before spawning worker threads
        try:
            _get_turn_credit_module()
        except Exception:
            pass
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(n_workers, len(episode_specs)),
            thread_name_prefix="tito_load",
        ) as pool:
            loaded_results = list(pool.map(_load_one, episode_specs))
    else:
        loaded_results = [_load_one(spec) for spec in episode_specs]

    for ep_id, chains, rec, err in loaded_results:
        if err is not None:
            if isinstance(err, SamplingContractError):
                raise err
            err_s = str(err)
            if ": " not in err_s:
                err_s = f"{type(err).__name__}: {err_s}"
            load_errors.append({"ep_id": ep_id, "error": err_s})
            continue
        assert chains is not None and rec is not None
        ep_records[ep_id] = rec
        ep_chains[ep_id].extend(chains)
        all_chains.extend(chains)

    if not ep_records:
        return [], {
            "n_episodes_in": len(episode_specs),
            "n_episodes_loaded": 0,
            "n_episodes_kept": 0,
            "n_trainable_episodes_kept": 0,
            "n_chains": 0,
            "disturbance_missing_count": 0,
            "disturbance_unavailable_reason": None,
            "kept_ep_records": [],
            "critic_update_episodes": [],
            "load_errors": load_errors,
        }

    # 1. Group episodes & compute active groups strictly over trainable (eff_asst_tokens > 0) episodes
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for ep_id, rec in ep_records.items():
        groups[rec["group_id"]].append(ep_id)

    zero_var_groups: set[str] = set()
    one_sided_trainable_groups: set[str] = set()
    active_groups: set[str] = set()
    zero_win_candidate_spans: list[tuple[float, str]] = []
    n_zero_win_groups_kept = 0
    raw_adv_by_ep: dict[str, float] = {}
    adv_concise_by_ep: dict[str, float] = {eid: 0.0 for eid in ep_records}
    n_concise_win_bonused_eps = 0
    concise_win_bonuses: list[float] = []
    adv_clean_grasp_by_ep: dict[str, float] = {eid: 0.0 for eid in ep_records}
    n_clean_grasp_win_bonused_eps = 0
    clean_grasp_win_bonuses: list[float] = []

    progress_zero_win_min_r_span = float(getattr(acfg, "progress_zero_win_min_p_span", 0.25)) * float(acfg.progress_alpha_p)
    is_stage_ab = str(getattr(acfg, "rupo_variant", "stage_c")).strip().lower() == "stage_ab"

    # Pass 1a: Group admission & stage-C mixed-group binary R_base assignment
    for gid, ep_ids in groups.items():
        trainable_ids = [eid for eid in ep_ids if int(ep_records[eid]["eff_asst_tokens"]) > 0]
        trainable_strict_wins = [eid for eid in trainable_ids if bool(ep_records[eid]["strict_success"])]
        trainable_strict_losses = [eid for eid in trainable_ids if not bool(ep_records[eid]["strict_success"])]

        if acfg.progress_reward and not is_stage_ab:
            # stage C:
            #   - Mixed groups (>=1 trainable strict win): pure binary R_base = 1.0/0.0 (sharp ΔA=0.83, NO -30% compression!)
            #   - 0-win groups: admit ONLY if max(R_base) - min(R_base) >= 0.25 * alpha_p, capped to top <= 3 per batch!
            if trainable_strict_wins:
                for eid in ep_ids:
                    ep_records[eid].setdefault("progress_raw_reward", float(ep_records[eid]["reward"]))
                    r_bin = 1.0 if bool(ep_records[eid]["strict_success"]) else 0.0
                    ep_records[eid]["reward"] = r_bin
                    for c_it in ep_chains[eid]:
                        c_it.reward = r_bin
                has_both_strict = len(trainable_strict_wins) >= 1 and len(trainable_strict_losses) >= 1
                all_strict = [bool(ep_records[eid]["strict_success"]) for eid in ep_ids]
                raw_had_var = any(all_strict) and (not all(all_strict))
                if has_both_strict:
                    active_groups.add(gid)
                else:
                    zero_var_groups.add(gid)
                    if raw_had_var:
                        one_sided_trainable_groups.add(gid)
            else:
                trainable_rewards = [float(ep_records[eid]["reward"]) for eid in trainable_ids]
                all_rewards = [float(ep_records[eid]["reward"]) for eid in ep_ids]
                span_tr = (max(trainable_rewards) - min(trainable_rewards)) if len(trainable_rewards) >= 2 else 0.0
                raw_had_var = len(all_rewards) >= 2 and (max(all_rewards) - min(all_rewards)) >= progress_zero_win_min_r_span
                if len(trainable_rewards) >= 2 and span_tr >= progress_zero_win_min_r_span:
                    zero_win_candidate_spans.append((span_tr, gid))
                else:
                    zero_var_groups.add(gid)
                    if raw_had_var:
                        one_sided_trainable_groups.add(gid)
        else:
            trainable_wins = [eid for eid in trainable_ids if float(ep_records[eid]["reward"]) > 0.5]
            trainable_losses = [eid for eid in trainable_ids if float(ep_records[eid]["reward"]) <= 0.5]
            has_both_signed = len(trainable_wins) >= 1 and len(trainable_losses) >= 1
            trainable_rewards = [float(ep_records[eid]["reward"]) for eid in trainable_ids]
            # stage_ab (stages A/B): continuous progress rewards are admitted by reward span like graded rewards.
            use_continuous_var = bool(acfg.graded_reward or (acfg.progress_reward and is_stage_ab))
            min_var_span = float(acfg.graded_min_var_span) if use_continuous_var else 1e-9
            has_trainable_var = (
                len(trainable_rewards) >= 2
                and (max(trainable_rewards) - min(trainable_rewards)) >= min_var_span
            )

            all_rewards = [float(ep_records[eid]["reward"]) for eid in ep_ids]
            raw_had_var = len(all_rewards) >= 2 and (max(all_rewards) - min(all_rewards)) >= min_var_span

            is_group_active = has_trainable_var if use_continuous_var else (has_both_signed and has_trainable_var)
            if is_group_active:
                active_groups.add(gid)
            else:
                zero_var_groups.add(gid)
                if raw_had_var and not is_group_active:
                    one_sided_trainable_groups.add(gid)

    # Cap stage-C 0-win groups to top <= max_zero_win_groups (default 3) by descending reward span
    # (stage_c only: the stage_ab path never fills zero_win_candidate_spans)
    if acfg.progress_reward and zero_win_candidate_spans:
        zero_win_candidate_spans.sort(key=lambda item: (-item[0], item[1]))
        max_zw_keep = max(0, int(getattr(acfg, "progress_max_zero_win_groups", 3)))
        for idx_zw, (_sp, gid_zw) in enumerate(zero_win_candidate_spans):
            if idx_zw < max_zw_keep:
                active_groups.add(gid_zw)
                n_zero_win_groups_kept += 1
            else:
                zero_var_groups.add(gid_zw)

    # Pass 1b: Bonuses & Dr. GRPO outcome anchor over finalized active_groups
    use_continuous_targets = bool(acfg.graded_reward or acfg.progress_reward)
    for gid, ep_ids in groups.items():
        trainable_ids = [eid for eid in ep_ids if int(ep_records[eid]["eff_asst_tokens"]) > 0]
        trainable_strict_wins = [eid for eid in trainable_ids if bool(ep_records[eid]["strict_success"])]
        trainable_wins = [eid for eid in trainable_ids if float(ep_records[eid]["reward"]) > 0.5]
        trainable_rewards = [float(ep_records[eid]["reward"]) for eid in trainable_ids]

        # Concise-win positive bonus for active-group STRICT winners only (never partial/non-strict!)
        concise_targets = trainable_strict_wins if use_continuous_targets else trainable_wins
        if acfg.concise_win_bonus > 0.0 and gid in active_groups and concise_targets:
            med_group = float(statistics.median([int(ep_records[eid]["eff_asst_tokens"]) for eid in trainable_ids]))
            med_win = float(statistics.median([int(ep_records[eid]["eff_asst_tokens"]) for eid in concise_targets]))
            ref_tok = max(med_group, med_win)
            for eid in concise_targets:
                t_ep = float(ep_records[eid]["eff_asst_tokens"])
                frac = max(0.0, min(1.0, (ref_tok - t_ep) / max(ref_tok, 1.0)))
                bonus = float(acfg.concise_win_bonus) * frac
                if bonus > 0.0:
                    adv_concise_by_ep[eid] = bonus
                    n_concise_win_bonused_eps += 1
                    concise_win_bonuses.append(bonus)

        # v21: Pure positive episode-level clean-grasp bonus for active-group STRICT winners (zero dense negative turn penalties!)
        cg_bonus_max = float(getattr(acfg, "clean_grasp_win_bonus", 0.0) or 0.0)
        if cg_bonus_max > 0.0 and gid in active_groups and concise_targets:
            for eid in concise_targets:
                rec_w = ep_records[eid]
                n_slips = len(rec_w.get("grasp_slip_turns") or ())
                n_wrong = len(rec_w.get("wrong_grasp_turns") or ())
                n_eg = len(rec_w.get("empty_grasp_turns") or ())
                if n_slips == 0 and n_wrong == 0:
                    cg_bonus = cg_bonus_max if n_eg == 0 else (0.5 * cg_bonus_max if n_eg == 1 else 0.0)
                    if cg_bonus > 0.0:
                        adv_clean_grasp_by_ep[eid] = cg_bonus
                        n_clean_grasp_win_bonused_eps += 1
                        clean_grasp_win_bonuses.append(cg_bonus)

        # Compute Dr. GRPO outcome anchor ONLY over trainable episodes (eff_asst_tokens > 0)
        if trainable_ids:
            mean_r = sum(trainable_rewards) / len(trainable_rewards)
            for eid in trainable_ids:
                raw_adv_by_ep[eid] = float(ep_records[eid]["reward"]) - mean_r
        for eid in ep_ids:
            if int(ep_records[eid]["eff_asst_tokens"]) <= 0:
                raw_adv_by_ep[eid] = 0.0

    # 2. DAPO group filter: drop groups lacking both trainable winner and trainable loser
    drop_inactive = bool(acfg.require_both_signed_trainable or acfg.drop_zero_var_groups)
    kept_ep_ids: list[str] = []
    dropped_zero_var_eps = 0
    dropped_one_sided_eps = 0
    for ep_id, rec in ep_records.items():
        gid = rec["group_id"]
        if drop_inactive and gid not in active_groups:
            dropped_zero_var_eps += 1
            if gid in one_sided_trainable_groups:
                dropped_one_sided_eps += 1
            continue
        kept_ep_ids.append(ep_id)

    kept_chains = [c for eid in kept_ep_ids for c in ep_chains[eid]]
    critic_update_episodes = [ep_records[eid] for eid in ep_records]
    kept_ep_records = [ep_records[eid] for eid in kept_ep_ids]

    if not kept_chains:
        all_missing_reasons = [
            str(ep_records[eid].get("disturbance_unavailable_reason"))
            for eid in ep_records
            if not ep_records[eid].get("disturbance_available", False)
        ]
        dist_missing_cnt = len(all_missing_reasons)
        dist_unavail_reason = all_missing_reasons[0] if all_missing_reasons else None
        if acfg.disturbance_enabled and dist_missing_cnt > 0:
            log.warning(
                "Material disturbance unavailable for %d/%d loaded episodes (reason=%s).",
                dist_missing_cnt,
                len(ep_records),
                dist_unavail_reason,
            )
        return [], {
            "n_episodes_in": len(episode_specs),
            "n_episodes_loaded": len(ep_records),
            "n_episodes_kept": 0,
            "n_trainable_episodes_kept": 0,
            "n_groups_total": len(groups),
            "n_active_groups": len(active_groups),
            "n_zero_var_groups": len(zero_var_groups),
            "n_one_sided_trainable_groups": len(one_sided_trainable_groups),
            "n_dropped_zero_var_eps": dropped_zero_var_eps,
            "n_dropped_one_sided_eps": dropped_one_sided_eps,
            "n_chains": 0,
            "mask_timeout_losers": bool(acfg.mask_timeout_losers),
            "n_overbudget_masked_chains": sum(1 for c in all_chains if c.overbudget_masked),
            "n_invalid_logprob_turns_masked": sum(
                int(c.meta.get("n_invalid_logprob_turns_masked", 0)) for c in all_chains
            ),
            "n_mixed_version_chains": sum(1 for c in all_chains if c.has_mixed_weight_versions),
            "disturbance_missing_count": dist_missing_cnt,
            "disturbance_unavailable_reason": dist_unavail_reason,
            "kept_ep_records": [],
            "critic_update_episodes": critic_update_episodes,
            "load_errors": load_errors,
        }

    # 3. Integrate loss_opts.py (EXCLUDING eff_asst_tokens == 0 episodes from group_loo AND N!)
    #    Supports agg="group_balanced_token_sum": w_i = 1 / (N_groups * G_g * L) without editing frozen loss_opts.py.
    trainable_kept_ep_ids = [eid for eid in kept_ep_ids if int(ep_records[eid]["eff_asst_tokens"]) > 0]
    trainable_kept_chains = [
        c
        for eid in trainable_kept_ep_ids
        for c in ep_chains[eid]
        if (not c.overbudget_masked) and c.n_asst_tokens > 0
    ]

    # Per-group failure length weight cap so a rambling 45K failure cannot hijack >ratio*win_toks mass
    # Also cap rambling failures in 0-win graded groups via `zero_win_len_cap_tokens`!
    ep_len_cap_scale: dict[str, float] = {eid: 1.0 for eid in trainable_kept_ep_ids}
    n_failure_len_capped_eps = 0
    n_zero_win_len_capped_eps = 0
    cap_ratio = float(acfg.failure_len_weight_cap_ratio)
    zero_win_cap_tok = int(getattr(acfg, "zero_win_len_cap_tokens", 0) or 0)
    if (cap_ratio > 0.0 or zero_win_cap_tok > 0) and trainable_kept_ep_ids:
        win_toks_by_gid: dict[str, list[int]] = collections.defaultdict(list)
        for eid in trainable_kept_ep_ids:
            rec = ep_records[eid]
            if rec["group_id"] in active_groups and float(rec["reward"]) > 0.5:
                win_toks_by_gid[rec["group_id"]].append(int(rec["eff_asst_tokens"]))
        for eid in trainable_kept_ep_ids:
            rec = ep_records[eid]
            gid = rec["group_id"]
            if gid not in active_groups or float(rec["reward"]) > 0.5:
                continue
            w_toks = win_toks_by_gid.get(gid)
            t_fail = float(rec["eff_asst_tokens"])
            if w_toks and cap_ratio > 0.0:
                mean_win_tok = float(sum(w_toks)) / float(len(w_toks))
                cap_tok = cap_ratio * max(4096.0, mean_win_tok)
                if t_fail > cap_tok > 0.0:
                    ep_len_cap_scale[eid] = cap_tok / t_fail
                    n_failure_len_capped_eps += 1
            elif (not w_toks) and zero_win_cap_tok > 0:
                cap_tok = float(zero_win_cap_tok)
                if t_fail > cap_tok > 0.0:
                    ep_len_cap_scale[eid] = cap_tok / t_fail
                    n_failure_len_capped_eps += 1
                    n_zero_win_len_capped_eps += 1

    use_custom_base_weights = (
        acfg.agg == "group_balanced_token_sum"
        or ((cap_ratio > 0.0 or zero_win_cap_tok > 0) and acfg.agg == "seq_mean_token_sum")
    )
    if use_custom_base_weights:
        lo = loss_opts.LossOpts(
            agg="off",
            agg_norm_tokens=0.0,
            adv_center=acfg.adv_center,
            score_centering=acfg.score_centering,
        ).validate()
    else:
        lo = loss_opts.LossOpts(
            agg=acfg.agg,
            agg_norm_tokens=float(acfg.agg_norm_tokens),
            adv_center=acfg.adv_center,
            score_centering=acfg.score_centering,
        ).validate()

    adv_ep_by_id: dict[str, float] = {eid: 0.0 for eid in kept_ep_ids}
    weight_by_ep: dict[str, float] = {eid: 0.0 for eid in kept_ep_ids}

    if trainable_kept_chains:
        if acfg.agg == "group_balanced_token_sum":
            # Count unique trainable episodes per group (NOT chains, so prefix breaks don't double-count)
            trainable_ep_counts_by_group: dict[str, int] = collections.Counter(
                ep_records[eid]["group_id"] for eid in trainable_kept_ep_ids
            )
            n_trainable_groups = len(trainable_ep_counts_by_group)
            l_norm = float(acfg.agg_norm_tokens)
            base_weights = [
                ep_len_cap_scale[c.ep_id]
                / (float(n_trainable_groups) * float(trainable_ep_counts_by_group[c.group_id]) * l_norm)
                for c in trainable_kept_chains
            ]
        elif use_custom_base_weights and acfg.agg == "seq_mean_token_sum":
            n_tr_eps = max(1, len(trainable_kept_ep_ids))
            l_norm = float(acfg.agg_norm_tokens)
            base_weights = [
                ep_len_cap_scale[c.ep_id] / (float(n_tr_eps) * l_norm)
                for c in trainable_kept_chains
            ]
        else:
            total_asst_tokens = max(1, sum(c.n_asst_tokens for c in trainable_kept_chains))
            base_tok_w = 1.0 / float(total_asst_tokens)
            base_weights = [base_tok_w * ep_len_cap_scale[c.ep_id] for c in trainable_kept_chains]

        shims = [
            _SubreqShim(
                job_id=c.ep_id,
                group_id=c.group_id,
                advantage=raw_adv_by_ep[c.ep_id],
                reward=c.reward,
                completion_len=c.n_asst_tokens,
            )
            for c in trainable_kept_chains
        ]

        if lo.reweights or use_custom_base_weights:
            reweighted_advs, reweighted_ws, expected_w_sum, loss_opts_stats = loss_opts.apply_reweighting(
                shims, base_weights, lo
            )
        else:
            reweighted_advs = [s.advantage for s in shims]
            reweighted_ws = base_weights
            expected_w_sum = sum(s.completion_len * w for s, w in zip(shims, base_weights))
            loss_opts_stats = {"reweighted": False, "expected_weight_sum": round(expected_w_sum, 8)}

        for c, a_val, w_val in zip(trainable_kept_chains, reweighted_advs, reweighted_ws):
            adv_ep_by_id[c.ep_id] = float(a_val)
            weight_by_ep[c.ep_id] = float(w_val)
    else:
        loss_opts_stats = {"episodes": 0, "groups": 0, "expected_weight_sum": 0.0}

    loss_opts_dict = lo.to_dict()
    loss_opts_dict["agg"] = acfg.agg
    loss_opts_dict["agg_norm_tokens"] = float(acfg.agg_norm_tokens)

    # 4. Bounded raw material-only disturbance penalty (gated to active_groups ONLY + explicit warning!)
    missing_dist_reasons = [
        str(ep_records[eid].get("disturbance_unavailable_reason"))
        for eid in kept_ep_ids
        if not ep_records[eid].get("disturbance_available", False)
    ]
    disturbance_missing_count = len(missing_dist_reasons)
    disturbance_unavailable_reason = missing_dist_reasons[0] if missing_dist_reasons else None
    if acfg.disturbance_enabled and disturbance_missing_count > 0:
        log.warning(
            "Material disturbance unavailable for %d/%d kept episodes (reason=%s); "
            "falling back to 0.0 disturbance penalty for missing episodes.",
            disturbance_missing_count,
            len(kept_ep_ids),
            disturbance_unavailable_reason,
        )

    adv_dist_by_ep: dict[str, float] = {}
    n_material_disturbed = 0
    for eid in kept_ep_ids:
        rec = ep_records[eid]
        if (
            acfg.disturbance_enabled
            and rec["group_id"] in active_groups
            and int(rec["eff_asst_tokens"]) > 0
            and rec["material_disturbance"]
            and float(rec["disturbance_material_score_sum"]) > 0.0
        ):
            pen = -min(
                float(acfg.disturbance_max_abs),
                float(acfg.disturbance_per_obj_penalty) * float(rec["disturbance_material_score_sum"]),
            )
            n_material_disturbed += 1
        else:
            pen = 0.0
        adv_dist_by_ep[eid] = pen

    # 5. Optional ValueCriticAdapter turn-level credit (strictly fail-closed, score-before-update!)
    if critic_adapter is None:
        adapter, eff_beta, critic_gate_reason = init_critic_adapter_fail_closed(acfg)
    else:
        adapter = critic_adapter
        if acfg.critic_beta <= 0.0:
            eff_beta, critic_gate_reason = 0.0, "beta_zero"
        else:
            try:
                eff_beta, critic_gate_reason = adapter.effective_beta()
                eff_beta = float(eff_beta)
                critic_gate_reason = str(critic_gate_reason)
            except Exception as exc:
                eff_beta, critic_gate_reason = 0.0, f"fail_closed:{type(exc).__name__}:{exc}"[:160]

    critic_scores: dict[str, dict[str, Any]] = {}
    active_trainable_ep_ids = [
        eid for eid in trainable_kept_ep_ids if ep_records[eid]["group_id"] in active_groups
    ]
    if adapter is not None and eff_beta > 0.0 and active_trainable_ep_ids:
        try:
            critic_scores = adapter.score_episodes_for_batch([ep_records[eid] for eid in active_trainable_ep_ids])
        except Exception as exc:
            eff_beta = 0.0
            critic_gate_reason = f"score_error_fail_closed:{type(exc).__name__}:{exc}"[:160]
            critic_scores = {}

    raw_gae_by_ep: dict[str, list[float]] = {}
    dv_norm_by_ep: dict[str, list[float]] = {}
    batch_gae_vals: list[float] = []
    unmasked_turns_by_ep: dict[str, set[int]] = {}
    for eid in kept_ep_ids:
        unmasked_turns_by_ep[eid] = {
            sp["ep_turn_idx"]
            for c in ep_chains[eid]
            for sp in c.turn_spans
            if not sp["masked"]
        }

    for eid in active_trainable_ep_ids:
        sc = critic_scores.get(eid)
        rec = ep_records[eid]
        if not sc or not sc.get("valid", True) or eff_beta <= 0.0:
            continue
        dv_norm = [float(x) for x in (sc.get("dv_normal") or [])]
        v_seq = [float(x) for x in (sc.get("v_seq") or [])]
        if len(dv_norm) != int(rec["turns"]) or len(dv_norm) == 0:
            continue
        term_res = (float(rec["reward"]) - float(v_seq[-1])) if v_seq else None
        active_turns = sorted(unmasked_turns_by_ep[eid])
        term_idx = max(active_turns) if active_turns else None
        gae_seq = gdpo_critic.compute_gae_zero_neutral(
            dv_norm,
            gamma=acfg.gae_gamma,
            lam=acfg.gae_lambda,
            terminal_residual=term_res if term_idx is not None else None,
            terminal_index=term_idx,
        )
        raw_gae_by_ep[eid] = gae_seq
        dv_norm_by_ep[eid] = dv_norm
        for t_idx in active_turns:
            if 0 <= t_idx < len(gae_seq):
                batch_gae_vals.append(gae_seq[t_idx])

    sigma_gae = gdpo_critic._positive_batch_scale(batch_gae_vals, acfg.gae_std_floor) if batch_gae_vals else acfg.gae_std_floor

    # 6. Group-relative efficiency penalty on overly long turns (default OFF; gated to active_groups, non-wins, dV <= 0)
    group_turn_lens: dict[str, list[int]] = collections.defaultdict(list)
    group_t1_lens: dict[str, list[int]] = collections.defaultdict(list)
    group_t2_lens: dict[str, list[int]] = collections.defaultdict(list)
    for eid in trainable_kept_ep_ids:
        gid = ep_records[eid]["group_id"]
        for t_i, l in enumerate(ep_records[eid]["turn_completion_lens"]):
            if l > 0:
                group_turn_lens[gid].append(l)
                if t_i == 0:
                    group_t1_lens[gid].append(l)
                else:
                    group_t2_lens[gid].append(l)
    group_med_turn_len: dict[str, float] = {
        gid: float(statistics.median(lens)) if lens else 0.0
        for gid, lens in group_turn_lens.items()
    }
    group_med_t1_len: dict[str, float] = {
        gid: float(statistics.median(lens)) if lens else 0.0
        for gid, lens in group_t1_lens.items()
    }
    group_med_t2_len: dict[str, float] = {
        gid: float(statistics.median(lens)) if lens else 0.0
        for gid, lens in group_t2_lens.items()
    }
    use_split_t2_thresh = (
        acfg.eff_t2_turn_min_tokens is not None and int(acfg.eff_t2_turn_min_tokens) > 0
    )

    turn_eff_pen_by_ep: dict[str, dict[int, float]] = collections.defaultdict(dict)
    n_eff_penalized_turns = 0
    if acfg.eff_penalty_coef > 0.0 and acfg.eff_max_abs > 0.0:
        for eid in trainable_kept_ep_ids:
            rec = ep_records[eid]
            gid = rec["group_id"]
            if gid not in active_groups:
                continue
            if rec["strict_success"]:
                continue
            med_all = group_med_turn_len.get(gid, 0.0)
            med_t1 = group_med_t1_len.get(gid, 0.0)
            med_t2 = group_med_t2_len.get(gid, 0.0)
            dv_seq = dv_norm_by_ep.get(eid)
            unmasked_turns = unmasked_turns_by_ep[eid]
            for t_idx, t_len in enumerate(rec["turn_completion_lens"]):
                if t_idx not in unmasked_turns:
                    continue
                if use_split_t2_thresh:
                    if t_idx == 0:
                        thresh = max(
                            float(acfg.eff_turn_min_tokens),
                            float(acfg.eff_turn_thresh_ratio) * med_t1,
                        )
                    else:
                        thresh = max(
                            float(acfg.eff_t2_turn_min_tokens),
                            float(acfg.eff_turn_thresh_ratio) * med_t2,
                        )
                else:
                    thresh = max(
                        float(acfg.eff_turn_min_tokens),
                        float(acfg.eff_turn_thresh_ratio) * med_all,
                    )
                if t_len <= thresh:
                    continue
                # When critic is active, only penalize turns with non-positive progress (dV <= 0)
                if dv_seq is not None and t_idx < len(dv_seq) and dv_seq[t_idx] > 0.0:
                    continue
                excess = (float(t_len) - thresh) / max(thresh, 1.0)
                pen = -min(float(acfg.eff_max_abs), float(acfg.eff_penalty_coef) * excess)
                turn_eff_pen_by_ep[eid][t_idx] = pen
                n_eff_penalized_turns += 1

    # 6b. Targeted repetitive/stalled turn penalty on failing active-group episodes (gated to dV <= 0)
    turn_repeat_pen_by_ep: dict[str, dict[int, float]] = collections.defaultdict(dict)
    n_repeat_penalized_turns = 0
    n_repeat_intra_turns = 0
    n_repeat_cross_turns = 0
    if float(acfg.repeat_turn_penalty) > 0.0:
        r_pen = -abs(float(acfg.repeat_turn_penalty))
        for eid in trainable_kept_ep_ids:
            rec = ep_records[eid]
            if rec["group_id"] not in active_groups or rec["strict_success"]:
                continue
            intra_t, cross_t = _detect_repeat_turns_for_episode(ep_chains[eid], dv_norm_by_ep.get(eid))
            n_repeat_intra_turns += len(intra_t)
            n_repeat_cross_turns += len(cross_t)
            for t_idx in intra_t | cross_t:
                turn_repeat_pen_by_ep[eid][t_idx] = r_pen
                n_repeat_penalized_turns += 1

    # 6c. Localized causal turn-level visual/physics & finish_fp credit (all strictly opt-in!)
    turn_phys_pen_by_ep: dict[str, dict[int, float]] = collections.defaultdict(dict)
    finish_fp_final_turn_by_ep: dict[str, int] = {}
    n_finish_fp_penalized_turns = 0
    n_empty_grasp_penalized_turns = 0
    n_grasp_slip_penalized_turns = 0
    n_wrong_grasp_penalized_turns = 0
    n_first_grasp_clean_turns = 0
    n_short_circuit_penalized_turns = 0
    n_causal_prev_turns = 0
    fp_turn_pen = abs(float(getattr(acfg, "finish_fp_turn_penalty", 0.0) or 0.0))
    eg_turn_pen = abs(float(getattr(acfg, "empty_grasp_turn_penalty", 0.0) or 0.0))
    gs_turn_pen = abs(float(getattr(acfg, "grasp_slip_turn_penalty", 0.0) or 0.0))
    wg_turn_pen = abs(float(getattr(acfg, "wrong_grasp_turn_penalty", 0.0) or 0.0))
    fg_clean_bonus = abs(float(getattr(acfg, "first_grasp_clean_bonus", 0.0) or 0.0))
    sc_turn_pen = abs(float(getattr(acfg, "short_circuit_turn_penalty", 0.0) or 0.0))
    causal_prev_frac = max(0.0, min(1.0, float(getattr(acfg, "causal_prev_turn_frac", 0.0) or 0.0)))
    if (
        fp_turn_pen > 0.0
        or eg_turn_pen > 0.0
        or gs_turn_pen > 0.0
        or wg_turn_pen > 0.0
        or fg_clean_bonus > 0.0
        or sc_turn_pen > 0.0
    ):
        for eid in trainable_kept_ep_ids:
            rec = ep_records[eid]
            if rec["group_id"] not in active_groups:
                continue
            unmasked_turns = unmasked_turns_by_ep.get(eid) or set()
            if not unmasked_turns:
                continue
            ep_pmap = turn_phys_pen_by_ep[eid]
            # Localized finish_fp penalty strictly onto the FINAL unmasked turn (the premature `finish` call!)
            # stage_c: trigger on `finish && !strict_success` (no native_success exemption) + final-turn cap below.
            # stage_ab: trigger on `finish && !native_success` (falls back to strict_success when native is absent).
            if is_stage_ab:
                fp_failed = not bool(rec.get("native_success", rec.get("strict_success", False)))
            else:
                fp_failed = not bool(rec.get("strict_success", False))
            if (
                fp_turn_pen > 0.0
                and str(rec.get("end") or "").strip().lower() == "finish"
                and fp_failed
            ):
                fin_t = max(unmasked_turns)
                ep_pmap[fin_t] = ep_pmap.get(fin_t, 0.0) - fp_turn_pen
                if not is_stage_ab:
                    finish_fp_final_turn_by_ep[eid] = fin_t
                n_finish_fp_penalized_turns += 1
            if eg_turn_pen > 0.0:
                eg_set = set(rec.get("empty_grasp_turns") or ())
                for t_idx in eg_set:
                    if t_idx in unmasked_turns:
                        ep_pmap[t_idx] = ep_pmap.get(t_idx, 0.0) - eg_turn_pen
                        n_empty_grasp_penalized_turns += 1
                if causal_prev_frac > 0.0:
                    for t_prev in rec.get("empty_grasp_prev_move_turns") or ():
                        if t_prev in unmasked_turns and t_prev not in eg_set:
                            ep_pmap[t_prev] = ep_pmap.get(t_prev, 0.0) - causal_prev_frac * eg_turn_pen
                            n_causal_prev_turns += 1
            if wg_turn_pen > 0.0:
                wg_set = set(rec.get("wrong_grasp_turns") or ())
                for t_idx in wg_set:
                    if t_idx in unmasked_turns:
                        ep_pmap[t_idx] = ep_pmap.get(t_idx, 0.0) - wg_turn_pen
                        n_wrong_grasp_penalized_turns += 1
                if causal_prev_frac > 0.0:
                    for t_prev in rec.get("wrong_grasp_prev_move_turns") or ():
                        if t_prev in unmasked_turns and t_prev not in wg_set:
                            ep_pmap[t_prev] = ep_pmap.get(t_prev, 0.0) - causal_prev_frac * wg_turn_pen
                            n_causal_prev_turns += 1
            if gs_turn_pen > 0.0:
                gs_set = set(rec.get("grasp_slip_turns") or ())
                for t_idx in gs_set:
                    if t_idx in unmasked_turns:
                        ep_pmap[t_idx] = ep_pmap.get(t_idx, 0.0) - gs_turn_pen
                        n_grasp_slip_penalized_turns += 1
                if causal_prev_frac > 0.0:
                    for t_orig in rec.get("grasp_slip_origin_close_turns") or ():
                        if t_orig in unmasked_turns and t_orig not in gs_set:
                            ep_pmap[t_orig] = ep_pmap.get(t_orig, 0.0) - causal_prev_frac * gs_turn_pen
                            n_causal_prev_turns += 1
            if sc_turn_pen > 0.0:
                for t_idx in rec.get("short_circuit_turns") or ():
                    if t_idx in unmasked_turns:
                        ep_pmap[t_idx] = ep_pmap.get(t_idx, 0.0) - sc_turn_pen
                        n_short_circuit_penalized_turns += 1
            if fg_clean_bonus > 0.0:
                fg_t = rec.get("first_grasp_clean_turn")
                if fg_t is not None and fg_t in unmasked_turns and ep_pmap.get(fg_t, 0.0) >= 0.0:
                    ep_pmap[fg_t] = ep_pmap.get(fg_t, 0.0) + fg_clean_bonus
                    n_first_grasp_clean_turns += 1
            for t_idx in list(ep_pmap.keys()):
                if is_stage_ab:
                    ep_pmap[t_idx] = max(-0.40, ep_pmap[t_idx])
                else:
                    ep_pmap[t_idx] = max(-0.40, min(0.15, ep_pmap[t_idx]))

    # 6d. Progress turn credit.
    #     stage_c: direct per-turn potential delta clip(progress_turn_lambda * (p_t - p_{t-1}), -0.30, +0.30);
    #     no group z-score, no mean subtraction -> Delta p = 0 (perceive/locate/zoom) gets exact 0.0.
    #     stage_ab: group z-scored telescoping returns (branch below).
    progress_turn_adv_by_ep: dict[str, dict[int, float]] = collections.defaultdict(dict)
    n_progress_turn_adv_eps = 0
    progress_turn_adv_abs_vals: list[float] = []
    progress_lam = float(getattr(acfg, "progress_turn_lambda", 0.45) or 0.0)
    if is_stage_ab and bool(getattr(acfg, "progress_reward", False)) and progress_lam > 0.0:
        # stage_ab (stages A/B): group-normalized telescoping returns G_t, z-scored over all unmasked turns
        # of the group's trainable episodes, clipped to +-progress_turn_clip and scaled by progress_turn_lambda.
        trainable_kept_ep_ids_set = set(trainable_kept_ep_ids)
        n_clip = max(0.1, float(getattr(acfg, "progress_turn_clip", 2.0) or 2.0))
        n_std_floor = max(1e-4, float(getattr(acfg, "progress_turn_std_floor", 0.01) or 0.01))
        for gid in active_groups:
            g_entries: list[tuple[str, int, float]] = []
            for eid in groups.get(gid, ()):
                if eid not in trainable_kept_ep_ids_set:
                    continue
                rec = ep_records[eid]
                g_rets = rec.get("progress_turn_returns") or []
                if not g_rets:
                    continue
                unmasked_t = unmasked_turns_by_ep.get(eid) or set()
                for t_idx in sorted(unmasked_t):
                    if 0 <= t_idx < len(g_rets):
                        g_entries.append((eid, t_idx, float(g_rets[t_idx])))
            if len(g_entries) < 2:
                continue
            vals = [x[2] for x in g_entries]
            mean_g = sum(vals) / float(len(vals))
            var_g = sum((v - mean_g) ** 2 for v in vals) / float(len(vals))
            std_g = max(math.sqrt(max(0.0, var_g)), n_std_floor)
            seen_eps_in_g: set[str] = set()
            for eid, t_idx, g_val in g_entries:
                z_norm = max(-n_clip, min(n_clip, (g_val - mean_g) / std_g))
                progress_turn_adv_by_ep[eid][t_idx] = progress_lam * z_norm
                seen_eps_in_g.add(eid)
            n_progress_turn_adv_eps += len(seen_eps_in_g)
    elif bool(getattr(acfg, "progress_reward", False)) and progress_lam > 0.0:
        clip_abs = min(0.30, max(0.0, abs(float(getattr(acfg, "progress_turn_clip", 0.30) or 0.30))))
        if clip_abs <= 0.0:
            clip_abs = 0.30
        for eid in trainable_kept_ep_ids:
            rec = ep_records[eid]
            if rec["group_id"] not in active_groups:
                continue
            p_seq = rec.get("progress_p_by_turn") or []
            if not p_seq:
                continue
            p_prev = float(rec.get("progress_p_start", 0.0))
            unmasked_t = unmasked_turns_by_ep.get(eid) or set()
            had_ep = False
            for t_idx, p_t_raw in enumerate(p_seq):
                p_t = float(p_t_raw)
                delta_p = p_t - p_prev
                p_prev = p_t
                if t_idx not in unmasked_t:
                    continue
                val_t = max(-clip_abs, min(clip_abs, progress_lam * delta_p))
                progress_turn_adv_by_ep[eid][t_idx] = val_t
                progress_turn_adv_abs_vals.append(abs(val_t))
                had_ep = True
            if had_ep:
                n_progress_turn_adv_eps += 1

    # 7. Assemble per-token advantages onto each ChainItem (overbudget_masked / 0-token -> exact 0.0)
    explore_protect_frac = max(0.0, min(1.0, float(acfg.explore_dv_protect_frac)))
    explore_dv_thresh = float(acfg.explore_dv_threshold)
    protected_ep_turns: set[tuple[str, int]] = set()
    for c in kept_chains:
        eid = c.ep_id
        rec = ep_records[eid]
        is_masked_or_empty = c.overbudget_masked or c.n_asst_tokens == 0 or int(rec["eff_asst_tokens"]) <= 0
        a_ep_base = 0.0 if is_masked_or_empty else adv_ep_by_id[eid]
        a_concise = 0.0 if is_masked_or_empty else adv_concise_by_ep.get(eid, 0.0)
        a_clean_grasp = 0.0 if is_masked_or_empty else adv_clean_grasp_by_ep.get(eid, 0.0)
        a_ep = a_ep_base + a_concise + a_clean_grasp
        a_dist = 0.0 if is_masked_or_empty else adv_dist_by_ep[eid]
        c.advantage_ep = a_ep
        c.advantage_dist = a_dist
        c.token_weight = 0.0 if is_masked_or_empty else weight_by_ep[eid]

        if is_masked_or_empty:
            c.token_advantages = (
                _np.zeros(c.n_asst_tokens, dtype=_np.float32) if use_compact else ([0.0] * c.n_asst_tokens)
            )
            continue

        in_active = rec["group_id"] in active_groups
        gae_seq = raw_gae_by_ep.get(eid) if in_active else None
        dv_seq = dv_norm_by_ep.get(eid) if in_active else None
        eff_map = turn_eff_pen_by_ep.get(eid) if in_active else None
        rep_map = turn_repeat_pen_by_ep.get(eid) if in_active else None
        phys_map = turn_phys_pen_by_ep.get(eid) if in_active else None
        progress_map = progress_turn_adv_by_ep.get(eid) if in_active else None
        fin_fp_t = finish_fp_final_turn_by_ep.get(eid) if in_active else None
        can_protect_explore = (
            in_active
            and explore_protect_frac > 0.0
            and (not rec["strict_success"])
            and a_ep < 0.0
            and dv_seq is not None
        )

        def _turn_adv_val(t_idx: int) -> float:
            a_ep_turn = a_ep
            if can_protect_explore and 0 <= t_idx < len(dv_seq) and dv_seq[t_idx] > explore_dv_thresh:
                a_ep_turn = a_ep * (1.0 - explore_protect_frac)
                protected_ep_turns.add((eid, t_idx))
            critic_term = 0.0
            if gae_seq is not None and eff_beta > 0.0 and 0 <= t_idx < len(gae_seq):
                g_raw = gae_seq[t_idx]
                if g_raw != 0.0:
                    g_norm = max(-acfg.gae_clip, min(acfg.gae_clip, g_raw / sigma_gae))
                    critic_term = eff_beta * g_norm
            eff_term = eff_map.get(t_idx, 0.0) if eff_map else 0.0
            rep_term = rep_map.get(t_idx, 0.0) if rep_map else 0.0
            phys_term = phys_map.get(t_idx, 0.0) if phys_map else 0.0
            progress_term = progress_map.get(t_idx, 0.0) if progress_map else 0.0
            if rec["strict_success"] and a_ep_turn > 0.0 and phys_term < 0.0:
                # Never flip a strict-winning episode's turn negative via physics penalty
                phys_term = max(phys_term, -a_ep_turn)
            val = a_ep_turn + a_dist + critic_term + progress_term + eff_term + rep_term + phys_term
            if fp_turn_pen > 0.0 and fin_fp_t is not None and t_idx == fin_fp_t:
                val = min(val, -0.20)
            return val

        if use_compact and _np is not None and isinstance(c.turn_indices, _np.ndarray):
            ti_arr = c.turn_indices
            if ti_arr.size == 0:
                c.token_advantages = _np.empty(0, dtype=_np.float32)
            else:
                uniq_t = _np.unique(ti_arr)
                max_t = int(uniq_t[-1])
                if max_t >= 0 and int(uniq_t[0]) >= 0 and max_t < 4096:
                    lut = _np.zeros(max_t + 1, dtype=_np.float64)
                    for t_i_raw in uniq_t.tolist():
                        lut[int(t_i_raw)] = _turn_adv_val(int(t_i_raw))
                    c.token_advantages = lut[ti_arr].astype(_np.float32)
                else:
                    t_vals = {int(t_i_raw): _turn_adv_val(int(t_i_raw)) for t_i_raw in uniq_t.tolist()}
                    c.token_advantages = _np.asarray([t_vals[int(x)] for x in ti_arr.tolist()], dtype=_np.float32)
        else:
            c.token_advantages = [_turn_adv_val(int(t_idx)) for t_idx in c.turn_indices]

    # 7a. Principled per-token action weighting (post-</think> tokens, mean-normalized to 1.0 per chain)
    use_action_weights = abs(float(acfg.action_token_weight) - float(acfg.think_token_weight)) > 1e-6
    n_think_weighted_tokens = 0
    n_action_weighted_tokens = 0
    action_weight_mass = 0.0
    total_weight_mass = 0.0
    if use_action_weights:
        for c in kept_chains:
            if c.overbudget_masked or c.n_asst_tokens == 0 or float(c.token_weight) <= 0.0:
                c.token_weight_mults = None
                continue
            mults, n_th, n_ac = _compute_chain_action_weight_mults(
                c,
                think_weight=float(acfg.think_token_weight),
                action_weight=float(acfg.action_token_weight),
                think_end_token_id=int(acfg.think_end_token_id),
                compact_arrays=use_compact,
            )
            c.token_weight_mults = mults
            n_think_weighted_tokens += n_th
            n_action_weighted_tokens += n_ac
            w_c = float(c.token_weight)
            m_sum = float(_np.asarray(mults, dtype=_np.float64).sum()) if (use_compact and _np is not None) else float(sum(mults))
            total_weight_mass += w_c * m_sum
            # Track exact effective weight share of post-</think> action tokens
            if n_ac > 0:
                w_th_eff = float(acfg.think_token_weight)
                w_ac_eff = float(acfg.action_token_weight)
                denom_m = max(1e-12, n_th * w_th_eff + n_ac * w_ac_eff)
                action_weight_mass += (w_c * float(c.n_asst_tokens)) * ((n_ac * w_ac_eff) / denom_m)
    else:
        for c in kept_chains:
            c.token_weight_mults = None

    # 7b. Exact global token-weighted advantage zero-centering (accounts for per-token mults!)
    active_weighted_chains = [
        c for c in kept_chains if (not c.overbudget_masked) and c.n_asst_tokens > 0 and float(c.token_weight) > 0.0
    ]

    def _chain_w_and_wa(c: ChainItem) -> tuple[float, float]:
        w_c = float(c.token_weight)
        is_np_adv = _np is not None and isinstance(c.token_advantages, _np.ndarray)
        if c.token_weight_mults is not None and len(c.token_weight_mults) == len(c.token_advantages):
            if is_np_adv:
                assert _np is not None
                m64 = _np.asarray(c.token_weight_mults, dtype=_np.float64)
                a64 = _np.asarray(c.token_advantages, dtype=_np.float64)
                return w_c * float(m64.sum()), w_c * float(_np.dot(m64, a64))
            w_sum = w_c * float(sum(c.token_weight_mults))
            wa_sum = w_c * float(sum(m * a for m, a in zip(c.token_weight_mults, c.token_advantages)))
            return w_sum, wa_sum
        if is_np_adv:
            assert _np is not None
            return w_c * float(c.n_asst_tokens), w_c * float(_np.asarray(c.token_advantages, dtype=_np.float64).sum())
        return w_c * float(c.n_asst_tokens), w_c * float(sum(c.token_advantages))

    tot_w_toks = 0.0
    tot_wa = 0.0
    for c in active_weighted_chains:
        ws_i, was_i = _chain_w_and_wa(c)
        tot_w_toks += ws_i
        tot_wa += was_i
    wmean_adv_before_final = (tot_wa / tot_w_toks) if tot_w_toks > 0.0 else 0.0
    if acfg.strict_zero_center_tokens and tot_w_toks > 0.0:
        for c in active_weighted_chains:
            if _np is not None and isinstance(c.token_advantages, _np.ndarray):
                c.token_advantages = (c.token_advantages.astype(_np.float64) - wmean_adv_before_final).astype(_np.float32)
            else:
                c.token_advantages = [a - wmean_adv_before_final for a in c.token_advantages]
        tot_wa_after = sum(_chain_w_and_wa(c)[1] for c in active_weighted_chains)
        wmean_adv_after_final = tot_wa_after / tot_w_toks
    else:
        wmean_adv_after_final = wmean_adv_before_final

    n_exact_eps = sum(1 for eid in kept_ep_ids if ep_records[eid]["tito_exact_episode"])
    stats = {
        "n_episodes_in": len(episode_specs),
        "n_episodes_loaded": len(ep_records),
        "n_episodes_kept": len(kept_ep_ids),
        "n_trainable_episodes_kept": len(trainable_kept_ep_ids),
        "n_chains": len(kept_chains),
        "n_tito_exact_episodes": n_exact_eps,
        "tito_exact_frac": round(n_exact_eps / max(1, len(kept_ep_ids)), 4),
        "n_groups_total": len(groups),
        "n_active_groups": len(active_groups),
        "n_zero_var_groups": len(zero_var_groups),
        "n_one_sided_trainable_groups": len(one_sided_trainable_groups),
        "n_dropped_zero_var_eps": dropped_zero_var_eps,
        "n_dropped_one_sided_eps": dropped_one_sided_eps,
        "mask_timeout_losers": bool(acfg.mask_timeout_losers),
        "loss_mask_truncated_turns": bool(acfg.loss_mask_truncated_turns),
        "n_overbudget_masked_chains": sum(1 for c in kept_chains if c.overbudget_masked),
        "n_truncated_turns_masked": sum(
            int(c.meta.get("n_truncated_turns_masked", 0)) for c in kept_chains
        ),
        "n_invalid_logprob_turns_masked": sum(
            int(c.meta.get("n_invalid_logprob_turns_masked", 0)) for c in kept_chains
        ),
        "n_mixed_version_chains": sum(1 for c in kept_chains if c.has_mixed_weight_versions),
        "total_seq_tokens": sum(c.expanded_len for c in kept_chains),
        "total_asst_tokens": sum(c.n_asst_tokens for c in kept_chains),
        "n_material_disturbed_eps": n_material_disturbed,
        "disturbance_missing_count": disturbance_missing_count,
        "disturbance_unavailable_reason": disturbance_unavailable_reason,
        "critic_effective_beta": eff_beta,
        "critic_gate_reason": critic_gate_reason,
        "n_eff_penalized_turns": n_eff_penalized_turns,
        "n_concise_win_bonused_eps": n_concise_win_bonused_eps,
        "concise_win_bonus_mean": round(sum(concise_win_bonuses) / len(concise_win_bonuses), 6) if concise_win_bonuses else 0.0,
        "n_clean_grasp_win_bonused_eps": n_clean_grasp_win_bonused_eps,
        "clean_grasp_win_bonus_mean": round(sum(clean_grasp_win_bonuses) / len(clean_grasp_win_bonuses), 6) if clean_grasp_win_bonuses else 0.0,
        "graded_reward": bool(acfg.graded_reward),
        "progress_reward": bool(acfg.progress_reward),
        "progress_turn_lambda": float(acfg.progress_turn_lambda) if acfg.progress_reward else 0.0,
        "n_progress_turn_adv_eps": n_progress_turn_adv_eps,
        "progress_turn_adv_abs_mean": round(
            sum(progress_turn_adv_abs_vals) / len(progress_turn_adv_abs_vals), 6
        ) if progress_turn_adv_abs_vals else 0.0,
        "n_zero_win_groups_kept": n_zero_win_groups_kept,
        "zero_win_groups_frac": round(n_zero_win_groups_kept / max(1, len(active_groups)), 4),
        "progress_p_final_mean": round(
            sum(float(r.get("progress_p_final", 0.0)) for r in kept_ep_records) / max(1, len(kept_ep_records)), 4
        ) if acfg.progress_reward and kept_ep_records else 0.0,
        "progress_p_peak_mean": round(
            sum(float(r.get("progress_p_peak", 0.0)) for r in kept_ep_records) / max(1, len(kept_ep_records)), 4
        ) if acfg.progress_reward and kept_ep_records else 0.0,
        "graded_reward_tiers": dict(collections.Counter(str(r.get("reward_tier") or "unknown") for r in kept_ep_records)),
        "n_failure_len_capped_eps": n_failure_len_capped_eps,
        "n_zero_win_len_capped_eps": n_zero_win_len_capped_eps,
        "n_finish_fp_penalized_turns": n_finish_fp_penalized_turns,
        "n_empty_grasp_penalized_turns": n_empty_grasp_penalized_turns,
        "n_grasp_slip_penalized_turns": n_grasp_slip_penalized_turns,
        "n_wrong_grasp_penalized_turns": n_wrong_grasp_penalized_turns,
        "n_first_grasp_clean_turns": n_first_grasp_clean_turns,
        "n_short_circuit_penalized_turns": n_short_circuit_penalized_turns,
        "n_causal_prev_turns": n_causal_prev_turns,
        "n_explore_protected_turns": len(protected_ep_turns),
        "n_repeat_penalized_turns": n_repeat_penalized_turns,
        "n_repeat_intra_turns": n_repeat_intra_turns,
        "n_repeat_cross_turns": n_repeat_cross_turns,
        "strict_zero_center_tokens": bool(acfg.strict_zero_center_tokens),
        "token_wmean_adv_before_final_center": round(wmean_adv_before_final, 6),
        "token_wmean_adv_after_final_center": round(wmean_adv_after_final, 6),
        "action_token_weight": float(acfg.action_token_weight),
        "think_token_weight": float(acfg.think_token_weight),
        "n_think_weighted_tokens": n_think_weighted_tokens,
        "n_action_weighted_tokens": n_action_weighted_tokens,
        "action_weight_share": round(action_weight_mass / total_weight_mass, 4) if total_weight_mass > 0.0 else 0.0,
        "loss_opts": loss_opts_dict,
        "loss_opts_stats": loss_opts_stats,
        "kept_ep_records": kept_ep_records,
        "critic_update_episodes": critic_update_episodes,
        "load_errors": load_errors,
    }
    return kept_chains, stats


# ---------------------------------------------------------------------------
# Qwen4 multimodal input preparation (pixel_values, image_grid_thw, mm_token_type_ids)
# ---------------------------------------------------------------------------


def _find_stray_prompt_image_positions(
    ids_list: Sequence[int],
    asst_mask: Sequence[bool],
    *,
    img_tok_id: int,
    vis_start_id: int,
    vis_end_id: int,
) -> list[int]:
    """Return sequence indices of non-assistant `img_tok_id` tokens NOT bracketed by `<|vision_start|>...<|vision_end|>`."""
    n = len(ids_list)
    stray: list[int] = []
    i = 0
    while i < n:
        if ids_list[i] == img_tok_id and not asst_mask[i]:
            j = i
            while j + 1 < n and ids_list[j + 1] == img_tok_id and not asst_mask[j + 1]:
                j += 1
            bracketed = (i > 0 and ids_list[i - 1] == vis_start_id) and (j + 1 < n and ids_list[j + 1] == vis_end_id)
            if not bracketed:
                stray.extend(range(i, j + 1))
            i = j + 1
        else:
            i += 1
    return stray


def _expected_vis_tokens_for_image_size(
    size_wh: tuple[int, int],
    processor: Any | None,
    *,
    merge_size: int,
    size_cache: dict[tuple[int, int], int] | None = None,
) -> int:
    """Compute exact visual token count for an RGB image of `(width, height)`, cached by size."""
    if size_cache is not None and size_wh in size_cache:
        return size_cache[size_wh]
    from PIL import Image

    img_proc = getattr(processor, "image_processor", None) if processor is not None else None
    dummy_im = Image.new("RGB", size_wh)
    if img_proc is not None:
        vis_out = img_proc(images=[dummy_im], return_tensors="pt")
    elif processor is not None:
        vis_out = processor(images=[dummy_im], return_tensors="pt")
    else:
        raise ValueError("processor is required to compute expected visual tokens")
    grid = vis_out["image_grid_thw"].long()
    n_tok = int((grid.prod(dim=-1) // (merge_size * merge_size)).sum().item())
    if size_cache is not None:
        size_cache[size_wh] = n_tok
    return n_tok


def validate_chain_visual_integrity(
    item: ChainItem,
    processor: Any | None = None,
    *,
    size_cache: dict[tuple[int, int], int] | None = None,
    img_size_by_path_cache: dict[str, tuple[int, int]] | None = None,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
    vision_start_token_id: int | None = None,
    vision_end_token_id: int | None = None,
    spatial_merge_size: int | None = None,
) -> tuple[bool, str, int]:
    """Fast Rank-0 header-only visual integrity check matching `prepare_chain_model_inputs` sanitization.

    Returns `(ok, reason, n_stray_mm_sanitized)`.
    """
    img_tok_id = int(
        image_token_id
        if image_token_id is not None
        else getattr(processor, "image_token_id", DEFAULT_IMAGE_TOKEN_ID)
    )
    vid_tok_id = int(
        video_token_id
        if video_token_id is not None
        else getattr(processor, "video_token_id", DEFAULT_VIDEO_TOKEN_ID)
    )
    vis_start_id = int(
        vision_start_token_id
        if vision_start_token_id is not None
        else getattr(processor, "vision_start_token_id", DEFAULT_VISION_START_TOKEN_ID)
    )
    vis_end_id = int(
        vision_end_token_id
        if vision_end_token_id is not None
        else getattr(processor, "vision_end_token_id", DEFAULT_VISION_END_TOKEN_ID)
    )
    img_proc = getattr(processor, "image_processor", None) if processor is not None else None
    merge_size = int(
        spatial_merge_size
        if spatial_merge_size is not None
        else getattr(img_proc, "merge_size", DEFAULT_SPATIAL_MERGE_SIZE)
    )

    ids = item.input_ids
    amask = item.assistant_mask
    if _np is not None and isinstance(ids, _np.ndarray) and isinstance(amask, _np.ndarray):
        is_vid = ids == vid_tok_id
        is_img = ids == img_tok_id
        n_stray_asst = int(_np.count_nonzero((is_vid | is_img) & amask))
        n_stray_vid_non_asst = int(_np.count_nonzero(is_vid & ~amask))
        n_prompt_img = int(_np.count_nonzero(is_img & ~amask))
    else:
        n_stray_asst = 0
        n_stray_vid_non_asst = 0
        n_prompt_img = 0
        for tid, is_asst in zip(ids, amask):
            if tid == vid_tok_id:
                if is_asst:
                    n_stray_asst += 1
                else:
                    n_stray_vid_non_asst += 1
            elif tid == img_tok_id:
                if is_asst:
                    n_stray_asst += 1
                else:
                    n_prompt_img += 1

    expected_img_tokens = 0
    if item.image_sha256s:
        if processor is None:
            return False, "processor_is_none", n_stray_asst
        from PIL import Image

        img_dir = Path(item.trace_dir) / "images"
        for sha in item.image_sha256s:
            img_path = img_dir / f"{sha}.png"
            key_p = str(img_path)
            if img_size_by_path_cache is not None and key_p in img_size_by_path_cache:
                sz = img_size_by_path_cache[key_p]
            else:
                if not img_path.is_file():
                    return False, f"missing_cas_png:{sha}", n_stray_asst
                try:
                    with Image.open(img_path) as im:
                        sz = (int(im.width), int(im.height))
                except Exception as exc:
                    return False, f"corrupt_cas_png:{sha}:{type(exc).__name__}", n_stray_asst
                if img_size_by_path_cache is not None:
                    img_size_by_path_cache[key_p] = sz
            expected_img_tokens += _expected_vis_tokens_for_image_size(
                sz, processor, merge_size=merge_size, size_cache=size_cache
            )

    n_stray_prompt = 0
    if n_prompt_img > expected_img_tokens:
        ids_seq = ids.tolist() if (_np is not None and isinstance(ids, _np.ndarray)) else ids
        amask_seq = amask.tolist() if (_np is not None and isinstance(amask, _np.ndarray)) else amask
        stray_p = _find_stray_prompt_image_positions(
            ids_seq, amask_seq, img_tok_id=img_tok_id, vis_start_id=vis_start_id, vis_end_id=vis_end_id
        )
        n_stray_prompt = len(stray_p)
        n_prompt_img -= n_stray_prompt

    n_total_sanitized = n_stray_asst + n_stray_vid_non_asst + n_stray_prompt
    if n_prompt_img != expected_img_tokens:
        return (
            False,
            f"visual_token_mismatch:actual={n_prompt_img}!=expected={expected_img_tokens}(n_images={len(item.image_sha256s)})",
            n_total_sanitized,
        )
    return True, "ok", n_total_sanitized


def prepare_chain_model_inputs(
    item: ChainItem,
    processor: Any | None = None,
    *,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
    vision_start_token_id: int | None = None,
    vision_end_token_id: int | None = None,
    spatial_merge_size: int | None = None,
    device: Any = None,
) -> dict[str, Any]:
    """Convert a ChainItem into Qwen4-ready PyTorch tensors + verified multimodal inputs.

    Safely neutralizes stray assistant-emitted `<|image_pad|>`/`<|video_pad|>` tokens (which rare
    gibberish rollouts can sample at temp=1.0) by replacing them with `SAFE_SANITIZED_TOKEN_ID` and
    zeroing their loss/KL weight, and verifies that remaining `sum(input_ids == image_pad_id)` equals
    the exact visual token count implied by `image_grid_thw` (`sum(T*H*W // merge_size^2)`).
    """
    import torch

    img_tok_id = int(
        image_token_id
        if image_token_id is not None
        else getattr(processor, "image_token_id", DEFAULT_IMAGE_TOKEN_ID)
    )
    vid_tok_id = int(
        video_token_id
        if video_token_id is not None
        else getattr(processor, "video_token_id", DEFAULT_VIDEO_TOKEN_ID)
    )
    vis_start_id = int(
        vision_start_token_id
        if vision_start_token_id is not None
        else getattr(processor, "vision_start_token_id", DEFAULT_VISION_START_TOKEN_ID)
    )
    vis_end_id = int(
        vision_end_token_id
        if vision_end_token_id is not None
        else getattr(processor, "vision_end_token_id", DEFAULT_VISION_END_TOKEN_ID)
    )
    safe_tok_id = SAFE_SANITIZED_TOKEN_ID
    if safe_tok_id in (img_tok_id, vid_tok_id):
        safe_tok_id = 1
    img_proc = getattr(processor, "image_processor", None) if processor is not None else None
    merge_size = int(
        spatial_merge_size
        if spatial_merge_size is not None
        else getattr(img_proc, "merge_size", DEFAULT_SPATIAL_MERGE_SIZE)
    )

    def _to_tensor(val: Any, dtype: Any, *, unsqueeze0: bool = False) -> Any:
        if _np is not None and isinstance(val, _np.ndarray):
            t = torch.from_numpy(_np.ascontiguousarray(val)).to(dtype=dtype)
            return t.unsqueeze(0) if unsqueeze0 else t
        return torch.tensor([val] if unsqueeze0 else val, dtype=dtype)

    input_ids = _to_tensor(item.input_ids, torch.long, unsqueeze0=True)  # [1, L]
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)  # [1, L]
    assistant_mask = _to_tensor(item.assistant_mask, torch.bool)  # [L]
    rollout_logprobs = _to_tensor(item.rollout_logprobs, torch.float32)  # [T_asst]
    token_advantages = _to_tensor(item.token_advantages, torch.float32)  # [T_asst]
    token_weight_mults = (
        _to_tensor(item.token_weight_mults, torch.float32)
        if item.token_weight_mults is not None
        else None
    )
    turn_indices = _to_tensor(item.turn_indices, torch.long)  # [T_asst]

    rollout_topk_ids = (
        _to_tensor(item.rollout_topk_ids, torch.long)
        if item.rollout_topk_ids is not None
        else None
    )
    rollout_topk_logprobs = (
        _to_tensor(item.rollout_topk_logprobs, torch.float32)
        if item.rollout_topk_logprobs is not None
        else None
    )

    # Neutralize stray assistant-emitted <|image_pad|> / <|video_pad|> tokens so Qwen4
    # `get_placeholder_mask` & `compute_3d_position_ids` never crash on gibberish rollouts.
    # Zero both `token_advantages` and `token_weight_mults` at sanitized indices -> 0 policy & 0 KL grad!
    n_sanitized_mm = 0
    asst_positions = assistant_mask.nonzero(as_tuple=False).squeeze(-1)
    if asst_positions.numel() > 0:
        asst_tok_ids = input_ids[0, asst_positions]
        stray_in_asst = (asst_tok_ids == img_tok_id) | (asst_tok_ids == vid_tok_id)
        n_asst_stray = int(stray_in_asst.sum().item())
        if n_asst_stray > 0:
            bad_seq_pos = asst_positions[stray_in_asst]
            if input_ids.data_ptr() == (item.input_ids.ctypes.data if (_np is not None and isinstance(item.input_ids, _np.ndarray)) else -1):
                input_ids = input_ids.clone()
            input_ids[0, bad_seq_pos] = safe_tok_id
            token_advantages = token_advantages.clone()
            token_advantages[stray_in_asst] = 0.0
            if token_weight_mults is None:
                token_weight_mults = torch.ones_like(token_advantages)
            else:
                token_weight_mults = token_weight_mults.clone()
            token_weight_mults[stray_in_asst] = 0.0
            n_sanitized_mm += n_asst_stray

    # No video features are supplied in LIBERO episodes; neutralize any remaining stray video placeholder tokens.
    stray_vid_mask = input_ids == vid_tok_id
    n_vid_stray = int(stray_vid_mask.sum().item())
    if n_vid_stray > 0:
        input_ids[stray_vid_mask] = safe_tok_id
        n_sanitized_mm += n_vid_stray

    pixel_values = None
    image_grid_thw = None
    expected_img_tokens = 0

    if item.image_sha256s:
        if processor is None:
            raise ValueError(
                f"Chain {item.chain_id} has {len(item.image_sha256s)} images but processor is None"
            )
        from PIL import Image

        img_dir = Path(item.trace_dir) / "images"
        pil_images = []
        for sha in item.image_sha256s:
            img_path = img_dir / f"{sha}.png"
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing CAS PNG for {item.chain_id}: {img_path}")
            with Image.open(img_path) as im:
                pil_images.append(im.convert("RGB"))

        if img_proc is not None:
            vis_out = img_proc(images=pil_images, return_tensors="pt")
        else:
            vis_out = processor(images=pil_images, return_tensors="pt")
        pixel_values = vis_out["pixel_values"]
        image_grid_thw = vis_out["image_grid_thw"].long()
        expected_img_tokens = int((image_grid_thw.prod(dim=-1) // (merge_size * merge_size)).sum().item())

    actual_img_tokens = int((input_ids == img_tok_id).sum().item())
    if actual_img_tokens > expected_img_tokens:
        # Defensive: strip unbracketed stray `<|image_pad|>` tokens in non-assistant text spans
        # (e.g. if an earlier assistant gibberish token or tool output echoed `<|image_pad|>`).
        amask_seq = (
            item.assistant_mask.tolist()
            if (_np is not None and isinstance(item.assistant_mask, _np.ndarray))
            else item.assistant_mask
        )
        stray_prompt_pos = _find_stray_prompt_image_positions(
            input_ids[0].tolist(),
            amask_seq,
            img_tok_id=img_tok_id,
            vis_start_id=vis_start_id,
            vis_end_id=vis_end_id,
        )
        if stray_prompt_pos:
            input_ids[0, torch.tensor(stray_prompt_pos, dtype=torch.long)] = safe_tok_id
            n_sanitized_mm += len(stray_prompt_pos)
            actual_img_tokens = int((input_ids == img_tok_id).sum().item())

    if item.image_sha256s:
        if actual_img_tokens != expected_img_tokens:
            raise ValueError(
                f"Visual token count mismatch for {item.chain_id}: "
                f"sum(full_ids == {img_tok_id}) == {actual_img_tokens} != "
                f"image_grid_thw visual tokens {expected_img_tokens} "
                f"(n_images={len(item.image_sha256s)}, grid_thw={image_grid_thw.tolist()}, merge_size={merge_size})"
            )
    elif actual_img_tokens > 0:
        raise ValueError(
            f"Chain {item.chain_id} contains {actual_img_tokens} <|image_pad|> tokens "
            f"(id={img_tok_id}) but image_sha256s is empty!"
        )

    # Build mm_token_type_ids AFTER stray-MM sanitization so only genuine image placeholders get type=1
    mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
    mm_token_type_ids[input_ids == img_tok_id] = 1
    mm_token_type_ids[input_ids == vid_tok_id] = 2

    out: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mm_token_type_ids": mm_token_type_ids if image_grid_thw is not None else None,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "assistant_mask": assistant_mask,
        "rollout_logprobs": rollout_logprobs,
        "rollout_topk_ids": rollout_topk_ids,
        "rollout_topk_logprobs": rollout_topk_logprobs,
        "token_advantages": token_advantages,
        "token_weight_mults": token_weight_mults,
        "turn_indices": turn_indices,
        "token_weight": float(item.token_weight),
        "sanitized_stray_mm_tokens": int(n_sanitized_mm),
    }

    if device is not None:
        for k in (
            "input_ids",
            "attention_mask",
            "mm_token_type_ids",
            "pixel_values",
            "image_grid_thw",
            "assistant_mask",
            "rollout_logprobs",
            "rollout_topk_ids",
            "rollout_topk_logprobs",
            "token_advantages",
            "token_weight_mults",
            "turn_indices",
        ):
            if out[k] is not None:
                out[k] = out[k].to(device, non_blocking=True)
    return out
