"""loss_opts.py: opt-in advantage / aggregation / score-centering options for the trainer.

Every option defaults to "off".  With all options off the trainer never calls into this module for the loss (the
per-subrequest advantages and token weights are the batch's own, the head function gets no new keyword), so the
loss and gradients are byte-identical to a trainer without it.

Options (actor CLI flag = default; a batch's optional "loss_opts" dict overrides key by key; the batch may also carry
kl_cov_frac in [0, 0.01] / kl_cov_mode in {auto, kl_only, clip_only} to override --kl-cov-frac / --kl-cov-mode for that
batch only, see resolve_kl_cov):
  adv_center        off | group | group_loo | batch
                    group:     A'_i = A_i - b_g,  b_g = sum_{j in g} u_j A_j / sum_{j in g} u_j      (u_j = w_j T_j)
                    batch:     A'_i = A_i - b,    b   = same sum over the whole batch
                    group_loo: A'_i = (n-1)/n * (R_i - sum_{j in g, j != i} u_j R_j / sum_{j != i} u_j)
                    (w_j = per-token loss weight of episode j after `agg`, T_j = its completion tokens in the batch;
                    group/batch make the loss-weighted mean advantage exactly 0, group_loo approximately 0 but keeps
                    the estimator unbiased)
  agg               off | seq_mean_token_mean | seq_mean_token_sum
                    off: the batch's token weights (coordinator loss_agg_mode token_mean = 1/C_tot, traj_mean = ...)
                    seq_mean_token_mean: w_i = 1 / (N T_i)       (each episode weight 1; = coordinator traj_mean)
                    seq_mean_token_sum:  w_i = 1 / (N L)         (Dr. GRPO: constant normalizer L = agg_norm_tokens)
  agg_norm_tokens   L for seq_mean_token_sum (tokens per episode; required > 0 there)
  score_centering   off | icepop | no_is   (PEAR / verl patch 0011 "score centering on the sampler's top-k heads")
                    icepop: our IcePop loss + centering term with the IcePop band as the weight rule
                    no_is:  PEAR's own recipe (bypass-mode REINFORCE): sampled-token IS weight 1 + centering, w = 1
                    needs per-token sampler top-k ids + log-probs on each subrequest (rollout_topk_ids /
                    rollout_topk_logprobs); subrequests without them get no centering term (coverage reported)

This module imports torch lazily: the coordinator imports it (config validation) from an env without torch.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Sequence

ADV_CENTER_MODES = ("off", "group", "group_loo", "batch")
AGG_MODES = ("off", "seq_mean_token_mean", "seq_mean_token_sum")
SC_MODES = ("off", "icepop", "no_is")
OVERRIDE_KEYS = ("adv_center", "agg", "agg_norm_tokens", "score_centering")
# phaseB_clip_cov_trigger (2026-11-30): per-batch Clip-Cov override (absent = the actor's CLI --kl-cov-frac/--kl-cov-mode)
KL_COV_OVERRIDE_KEYS = ("kl_cov_frac", "kl_cov_mode")
KL_COV_MODES = ("auto", "kl_only", "clip_only")
KL_COV_FRAC_MAX = 0.01


@dataclass(frozen=True)
class LossOpts:
    adv_center: str = "off"
    agg: str = "off"
    agg_norm_tokens: float = 0.0
    score_centering: str = "off"

    def validate(self, loss_mode: str | None = None) -> "LossOpts":
        if self.adv_center not in ADV_CENTER_MODES:
            raise ValueError(f"adv_center must be one of {ADV_CENTER_MODES}, got {self.adv_center!r}")
        if self.agg not in AGG_MODES:
            raise ValueError(f"agg must be one of {AGG_MODES}, got {self.agg!r}")
        if self.score_centering not in SC_MODES:
            raise ValueError(f"score_centering must be one of {SC_MODES}, got {self.score_centering!r}")
        n = float(self.agg_norm_tokens)
        if not math.isfinite(n) or n < 0.0:
            raise ValueError(f"agg_norm_tokens must be a finite number >= 0, got {self.agg_norm_tokens!r}")
        if self.agg == "seq_mean_token_sum" and n <= 0.0:
            raise ValueError("agg=seq_mean_token_sum needs agg_norm_tokens > 0 (the constant tokens-per-episode L)")
        if self.score_centering != "off" and loss_mode is not None and loss_mode != "icepop":
            # verl/PEAR: score centering needs bypass-mode REINFORCE (an IS-weighted or unweighted score); PPO-clip's
            # surrogate has no per-token score to center
            raise ValueError(f"score_centering needs --loss-mode icepop (got {loss_mode!r})")
        return self

    @property
    def reweights(self) -> bool:
        return self.adv_center != "off" or self.agg != "off"

    @property
    def active(self) -> bool:
        return self.reweights or self.score_centering != "off"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_override(raw: Any) -> dict[str, Any]:
    """Validate a batch / coordinator-config ``loss_opts`` dict (None or {} = no override)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"loss_opts must be a dict, got {type(raw).__name__}")
    unknown = sorted(set(raw) - set(OVERRIDE_KEYS) - set(KL_COV_OVERRIDE_KEYS))
    if unknown:
        raise ValueError(f"unknown loss_opts keys {unknown}; known: {list(OVERRIDE_KEYS + KL_COV_OVERRIDE_KEYS)}")
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in ("agg_norm_tokens", "kl_cov_frac"):
            out[k] = float(v)
        else:
            out[k] = str(v).strip().lower().replace("-", "_")
    if "kl_cov_frac" in out and not (math.isfinite(out["kl_cov_frac"]) and 0.0 <= out["kl_cov_frac"] <= KL_COV_FRAC_MAX):
        raise ValueError(f"loss_opts kl_cov_frac must be in [0, {KL_COV_FRAC_MAX}], got {raw['kl_cov_frac']!r}")
    if "kl_cov_mode" in out and out["kl_cov_mode"] not in KL_COV_MODES:
        raise ValueError(f"loss_opts kl_cov_mode must be one of {KL_COV_MODES}, got {raw['kl_cov_mode']!r}")
    # value check (score_centering's loss-mode check happens in resolve)
    LossOpts(**{k: v for k, v in out.items() if k in OVERRIDE_KEYS}).validate()
    return out


def resolve(cli: LossOpts | None, override: Any = None, *, loss_mode: str | None = None) -> LossOpts:
    base = cli if cli is not None else LossOpts()
    ov = {k: v for k, v in parse_override(override).items() if k in OVERRIDE_KEYS}  # kl_cov_*: resolve_kl_cov
    return (replace(base, **ov) if ov else base).validate(loss_mode)


def resolve_kl_cov(cli_frac: float, cli_mode: str, override: Any = None) -> tuple[float, str, str]:
    """This batch's Clip-Cov setting: (kl_cov_frac, kl_cov_mode, source).  The batch's optional loss_opts
    kl_cov_frac / kl_cov_mode override the CLI values key by key (source "batch"); without either key the CLI values
    are returned unchanged (source "cli")."""
    ov = parse_override(override)
    if not any(k in ov for k in KL_COV_OVERRIDE_KEYS):
        return cli_frac, cli_mode, "cli"
    return float(ov.get("kl_cov_frac", cli_frac)), str(ov.get("kl_cov_mode", cli_mode)), "batch"


# ------------------------------------------------------------------------------------------------ re-weighting
def _episode_table(subrequests: Sequence[Any], weights: Sequence[float]) -> "OrderedDict[str, dict[str, Any]]":
    eps: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
    for sr, w in zip(subrequests, weights):
        e = eps.get(sr.job_id)
        a, w = float(sr.advantage), float(w)
        if e is None:
            eps[sr.job_id] = {"A": a, "R": float(getattr(sr, "reward", 0.0)), "g": str(sr.group_id or sr.job_id),
                              "T": int(sr.completion_len), "w": w}
            continue
        if abs(e["A"] - a) > 1e-9 or abs(e["w"] - w) > 1e-9 * max(abs(w), 1e-30):
            raise ValueError(f"episode {sr.job_id}: subrequests disagree on advantage / token weight "
                             f"({e['A']} vs {a}, {e['w']} vs {w}); loss_opts need per-episode values")
        e["T"] += int(sr.completion_len)
    return eps


def _wmean(pairs: list[tuple[float, float]]) -> float:
    s = sum(u for u, _ in pairs)
    return sum(u * x for u, x in pairs) / s if s > 0 else 0.0


def apply_reweighting(
    subrequests: Sequence[Any], weights: Sequence[float], opts: LossOpts
) -> tuple[list[float], list[float], float, dict[str, Any]]:
    """Per-subrequest (advantage, token weight) after `opts.agg` then `opts.adv_center`.

    Returns (advantages, weights, expected sum_sr completion_len * weight, stats).  Deterministic pure-Python math
    in batch order, so every rank computes the same values from the same broadcast batch.
    """
    eps = _episode_table(subrequests, weights)
    n = len(eps)
    if n == 0:
        return [float(sr.advantage) for sr in subrequests], [float(w) for w in weights], 0.0, {}
    # 1. aggregation: per-token weight of each episode
    if opts.agg == "seq_mean_token_mean":
        for e in eps.values():
            e["w2"] = 1.0 / (n * max(1, e["T"]))
    elif opts.agg == "seq_mean_token_sum":
        L = float(opts.agg_norm_tokens)
        for e in eps.values():
            e["w2"] = 1.0 / (n * L)
    else:
        for e in eps.values():
            e["w2"] = e["w"]
    for e in eps.values():
        e["u"] = e["w2"] * e["T"]  # this episode's share of the loss weight
    before = _wmean([(e["u"], e["A"]) for e in eps.values()])
    # 2. advantage re-centering
    groups: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict()
    for e in eps.values():
        groups.setdefault(e["g"], []).append(e)
    shifts: list[float] = []
    if opts.adv_center == "batch":
        b = before
        for e in eps.values():
            e["A2"] = e["A"] - b
        shifts.append(b)
    elif opts.adv_center == "group":
        for grp in groups.values():
            b = _wmean([(e["u"], e["A"]) for e in grp])
            for e in grp:
                e["A2"] = e["A"] - b
            shifts.append(b)
    elif opts.adv_center == "group_loo":
        for grp in groups.values():
            m = len(grp)
            u_tot = sum(e["u"] for e in grp)
            ur_tot = sum(e["u"] * e["R"] for e in grp)
            for e in grp:
                if m < 2:
                    e["A2"] = 0.0
                    continue
                u_o = u_tot - e["u"]
                base = (ur_tot - e["u"] * e["R"]) / u_o if u_o > 0 else 0.0
                e["A2"] = (m - 1) / m * (e["R"] - base)
                shifts.append(e["A"] - e["A2"])
    else:
        for e in eps.values():
            e["A2"] = e["A"]
    after = _wmean([(e["u"], e["A2"]) for e in eps.values()])
    adv = [eps[sr.job_id]["A2"] for sr in subrequests]
    w_out = [eps[sr.job_id]["w2"] for sr in subrequests]
    expected = sum(int(sr.completion_len) * w for sr, w in zip(subrequests, w_out))
    succ = [e for e in eps.values() if e["R"] > 0.5]
    fail = [e for e in eps.values() if e["R"] <= 0.5]
    stats = {
        "episodes": n, "groups": len(groups),
        "wmean_adv_before": round(before, 6), "wmean_adv_after": round(after, 6),
        "shift_mean": round(sum(shifts) / len(shifts), 6) if shifts else 0.0,
        "shift_min": round(min(shifts), 6) if shifts else 0.0, "shift_max": round(max(shifts), 6) if shifts else 0.0,
        "loss_share_success": round(sum(e["u"] for e in succ) / max(1e-30, sum(e["u"] for e in eps.values())), 4),
        "mean_adv_success_after": round(sum(e["A2"] for e in succ) / len(succ), 6) if succ else None,
        "mean_adv_failure_after": round(sum(e["A2"] for e in fail) / len(fail), 6) if fail else None,
        "expected_weight_sum": round(expected, 8),
    }
    return adv, w_out, expected, stats


# ------------------------------------------------------------------------------------------------ score centering
def sc_weight_fn(mode: str, icepop_low: float, icepop_high: float) -> Callable[[Any], Any]:
    """The IS rule applied to a ratio p/q, shared by the sampled token and the head (PEAR score_centering_weight_fn:
    rollout_is None -> 1; token IcePop "low_high" -> ratio inside [low, high], else 0)."""
    import torch

    if mode == "no_is":
        return torch.ones_like
    if mode == "icepop":
        lo, hi = float(icepop_low), float(icepop_high)
        return lambda r: torch.where((r >= lo) & (r <= hi), r, torch.zeros_like(r))
    raise ValueError(f"score centering mode {mode!r}")


def sc_correction(train_head_lp: Any, sampler_head_lp: Any, weight_fn: Callable[[Any], Any], eps: float = 1e-6):
    """Per-token centering term sum_H sg[q w - alpha p] log p (PEAR / verl score_centering_correction, same math).

    train_head_lp: [N, k] trainer log-probs (full-vocab normalized) at the sampler's head ids, with grad.
    sampler_head_lp: [N, k] the sampler's log-probs at the same ids.  Tail outside the head: the sampler's tail is
    modeled as the trainer's tail rescaled to the sampler's tail mass, rho = (1 - q_H) / (1 - p_H), weight
    alpha = rho * w(1 / rho).  d(correction)/d(logits) = m - (sum m) p with m = q w on the head and alpha p on the
    tail, i.e. the expected IS-weighted score under the modeled sampler.  Returns (correction [N], q_H [N], p_H [N]).
    """
    import torch

    train_head_lp = train_head_lp.float()
    with torch.no_grad():
        p = train_head_lp.exp()
        q = sampler_head_lp.float().exp()
        p_mass, q_mass = p.sum(-1), q.sum(-1)
        rho = (1 - q_mass).clamp_min(eps) / (1 - p_mass).clamp_min(eps)
        alpha = rho * weight_fn(1.0 / rho)
        head_w = weight_fn((train_head_lp - sampler_head_lp.float()).exp())
        residual = q * head_w - alpha.unsqueeze(-1) * p
    return (residual * train_head_lp).sum(-1), q_mass, p_mass


def topk_from_raw(raw_subrequests: Sequence[dict[str, Any]] | None) -> dict[str, tuple[list, list]]:
    """{subreq_id: (ids [C][k], logprobs [C][k])} for the batch subrequests that carry a sampler top-k head."""
    out: dict[str, tuple[list, list]] = {}
    for idx, item in enumerate(raw_subrequests or []):
        if not isinstance(item, dict) or item.get("rollout_topk_ids") is None:
            continue
        job = str(item.get("job_id"))
        sid = str(item.get("subreq_id") or f"{job}_r{int(item.get('subreq_idx', item.get('turn_index', idx))):03d}")
        out[sid] = (item["rollout_topk_ids"], item["rollout_topk_logprobs"])
    return out


def topk_tensors(ids: Any, lps: Any, n_tokens: int):
    import torch

    t_ids = torch.as_tensor(ids, dtype=torch.long)
    t_lps = torch.as_tensor(lps, dtype=torch.float32)
    if t_ids.dim() != 2 or t_ids.shape != t_lps.shape or t_ids.shape[0] != n_tokens or t_ids.shape[1] < 1:
        raise ValueError(f"sampler top-k head must be [completion_len={n_tokens}, k] ids + logprobs, got "
                         f"{tuple(t_ids.shape)} / {tuple(t_lps.shape)}")
    if not torch.isfinite(t_lps).all():
        raise ValueError("non-finite sampler top-k log-prob")
    return t_ids, t_lps
