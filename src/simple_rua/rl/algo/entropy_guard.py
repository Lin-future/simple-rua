#!/usr/bin/env python3
"""entropy_guard.py: Standalone entropy early-warning, auto-mitigation & LR schedule module.

Zero external dependencies; Python 3.8+ compatible.

Tracks training batch entropy relative to an early-run baseline (median of the first
``baseline_steps`` steps, or an explicit ``baseline_override``) and triggers an
early-warning mitigation when entropy exceeds:

    eff_thresh = max(abs_threshold, rel_multiplier * base_entropy)

for ``consecutive_steps`` consecutive steps (subject to ``cooldown_steps``).

On trigger:
  - Emits ``warn_code = "WARN_ENTROPY_GUARD_TRIGGERED"``
  - Auto-decays LR: ``current_lr = max(lr_min, current_lr * lr_decay_factor)``
    (up to ``max_lr_reductions`` reductions)
  - Optionally tightens carry policy lag:
    ``current_max_lag = max(min_policy_lag, current_max_lag - 1)``

Supports lossless JSON serialization via ``to_state()`` / ``from_state()`` for
coordinator ``--resume`` continuity, and exposes a pure ``scheduled_lr(...)`` helper
for ``constant``, ``linear``, and ``cosine`` learning-rate schedules.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any

STATE_SCHEMA = "simple_rua.entropy_guard_state/v1"
WARN_ENTROPY_GUARD_TRIGGERED = "WARN_ENTROPY_GUARD_TRIGGERED"
VALID_LR_MODES = ("constant", "linear", "cosine")


def scheduled_lr(
    step: int,
    base_lr: float,
    mode: str = "constant",
    lr_min: float = 0.0,
    decay_steps: int = 0,
    warmup_steps: int = 0,
    decay_start_step: int = 0,
) -> float:
    """Compute step LR for 'constant' | 'linear' | 'cosine' modes with optional warmup and hold.

    Pure helper that combines cleanly with ``EntropyGuard.lr_multiplier`` via
    ``EntropyGuard.effective_lr(...)``.
    """
    norm_mode = str(mode or "constant").strip().lower().replace("-", "_")
    if norm_mode not in VALID_LR_MODES:
        raise ValueError(f"Unsupported lr schedule mode {mode!r}; expected one of {VALID_LR_MODES}")
    b_lr = float(base_lr)
    m_lr = float(lr_min)
    if not math.isfinite(b_lr) or b_lr < 0.0:
        raise ValueError(f"base_lr must be finite and >= 0, got {base_lr!r}")
    if not math.isfinite(m_lr) or m_lr < 0.0:
        raise ValueError(f"lr_min must be finite and >= 0, got {lr_min!r}")
    if norm_mode != "constant" and m_lr > b_lr:
        raise ValueError(f"lr_min ({m_lr}) must be <= base_lr ({b_lr}) for mode={norm_mode!r}")

    w_steps = max(0, int(warmup_steps))
    if w_steps > 0 and int(step) < w_steps:
        return float(b_lr * float(int(step) + 1) / float(w_steps))
    if norm_mode == "constant" or int(decay_steps) <= 0:
        return b_lr
    d_start = max(0, int(decay_start_step))
    if int(step) <= d_start:
        return b_lr
    frac = min(1.0, max(0.0, float(int(step) - d_start) / float(decay_steps)))
    if norm_mode == "linear":
        return float(m_lr + (b_lr - m_lr) * (1.0 - frac))
    return float(m_lr + 0.5 * (b_lr - m_lr) * (1.0 + math.cos(math.pi * frac)))


@dataclass
class EntropyGuardConfig:
    """Configuration for ``EntropyGuard`` early-warning and auto-mitigation."""

    enabled: bool = True
    baseline_steps: int = 3
    baseline_override: float | None = None
    abs_threshold: float = 1.2
    rel_multiplier: float = 2.0
    consecutive_steps: int = 3
    cooldown_steps: int = 5
    lr_decay_factor: float = 0.5
    lr_min: float = 5e-6
    max_lr_reductions: int = 3
    tighten_lag: bool = True
    min_policy_lag: int = 2

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.baseline_steps = int(self.baseline_steps)
        if self.baseline_steps < 1:
            raise ValueError(f"baseline_steps must be >= 1, got {self.baseline_steps}")
        if self.baseline_override is not None:
            bo = float(self.baseline_override)
            if not math.isfinite(bo) or bo <= 0.0:
                raise ValueError(f"baseline_override must be finite and > 0, got {self.baseline_override!r}")
            self.baseline_override = bo
        self.abs_threshold = float(self.abs_threshold)
        if not math.isfinite(self.abs_threshold) or self.abs_threshold <= 0.0:
            raise ValueError(f"abs_threshold must be finite and > 0, got {self.abs_threshold!r}")
        self.rel_multiplier = float(self.rel_multiplier)
        if not math.isfinite(self.rel_multiplier) or self.rel_multiplier <= 0.0:
            raise ValueError(f"rel_multiplier must be finite and > 0, got {self.rel_multiplier!r}")
        self.consecutive_steps = int(self.consecutive_steps)
        if self.consecutive_steps < 1:
            raise ValueError(f"consecutive_steps must be >= 1, got {self.consecutive_steps}")
        self.cooldown_steps = int(self.cooldown_steps)
        if self.cooldown_steps < 0:
            raise ValueError(f"cooldown_steps must be >= 0, got {self.cooldown_steps}")
        self.lr_decay_factor = float(self.lr_decay_factor)
        if not math.isfinite(self.lr_decay_factor) or not (0.0 < self.lr_decay_factor <= 1.0):
            raise ValueError(f"lr_decay_factor must be in (0, 1], got {self.lr_decay_factor!r}")
        self.lr_min = float(self.lr_min)
        if not math.isfinite(self.lr_min) or self.lr_min < 0.0:
            raise ValueError(f"lr_min must be finite and >= 0, got {self.lr_min!r}")
        self.max_lr_reductions = int(self.max_lr_reductions)
        if self.max_lr_reductions < 0:
            raise ValueError(f"max_lr_reductions must be >= 0, got {self.max_lr_reductions}")
        self.tighten_lag = bool(self.tighten_lag)
        self.min_policy_lag = int(self.min_policy_lag)
        if self.min_policy_lag < 0:
            raise ValueError(f"min_policy_lag must be >= 0, got {self.min_policy_lag}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "EntropyGuardConfig":
        if not raw:
            return cls()
        known = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in raw.items() if k in known})


class EntropyGuard:
    """Stateful training-entropy early-warning and auto-mitigation guard.

    Usage in coordinator loop:
      1. Before actor step, compute step LR via ``guard.effective_lr(step, base_lr, ...)``.
      2. After actor step returns ``actor_metrics``, call:
           ``res = guard.observe(step=step, entropy=actor_metrics.get("entropy"),
                                 current_lr=step_lr, current_max_lag=cfg.carry_max_policy_lag)``
      3. If ``res["triggered"]``: append ``res["warning"]`` to warnings and apply
         ``res["new_max_lag"]`` when ``res["lag_tightened"]`` is True.
      4. Persist ``guard.to_state()`` inside ``coordinator_state.json`` and restore on
         ``--resume`` via ``EntropyGuard.from_state(st["entropy_guard"])``.
    """

    def __init__(
        self,
        config: EntropyGuardConfig | None = None,
        *,
        base_lr: float | None = None,
        initial_max_lag: int | None = None,
    ) -> None:
        self.cfg: EntropyGuardConfig = config if config is not None else EntropyGuardConfig()
        self.base_lr: float | None = float(base_lr) if base_lr is not None else None
        self.current_lr: float | None = float(base_lr) if base_lr is not None else None
        self.initial_max_lag: int | None = int(initial_max_lag) if initial_max_lag is not None else None
        self.current_max_lag: int | None = int(initial_max_lag) if initial_max_lag is not None else None

        self.baseline_samples: list[float] = []
        self.base_entropy: float | None = (
            float(self.cfg.baseline_override) if self.cfg.baseline_override is not None else None
        )
        self.streak: int = 0
        self.raw_streak: int = 0
        self.lr_multiplier: float = 1.0
        self.lr_reductions: int = 0
        self.lag_override: int | None = None
        self.lag_reductions: int = 0
        self.last_trigger_step: int | None = None
        self.last_step: int | None = None
        self.trigger_history: list[dict[str, Any]] = []

    @property
    def effective_threshold(self) -> float | None:
        if self.base_entropy is None:
            return None
        return max(self.cfg.abs_threshold, self.cfg.rel_multiplier * self.base_entropy)

    def effective_lr(
        self,
        step: int,
        base_lr: float | None = None,
        mode: str = "constant",
        schedule_lr_min: float = 0.0,
        decay_steps: int = 0,
        warmup_steps: int = 0,
        decay_start_step: int = 0,
    ) -> float:
        """Combine ``scheduled_lr(...)`` with this guard's cumulative ``lr_multiplier``."""
        ref_lr = float(base_lr) if base_lr is not None else self.base_lr
        if ref_lr is None:
            raise ValueError("base_lr must be provided either at EntropyGuard init or to effective_lr()")
        sched = scheduled_lr(
            step=step,
            base_lr=ref_lr,
            mode=mode,
            lr_min=schedule_lr_min,
            decay_steps=decay_steps,
            warmup_steps=warmup_steps,
            decay_start_step=decay_start_step,
        )
        if not self.cfg.enabled or self.lr_multiplier >= 1.0:
            return float(sched)
        # Enforce guard lr_min floor without ever raising LR above the unmitigated schedule.
        floor = min(float(sched), float(self.cfg.lr_min))
        return max(floor, float(sched) * float(self.lr_multiplier))

    def observe(
        self,
        step: int,
        entropy: float | None,
        *,
        current_lr: float | None = None,
        current_max_lag: int | None = None,
    ) -> dict[str, Any]:
        """Record one training step's entropy and evaluate mitigation triggers."""
        step_i = int(step)
        lr_before = float(current_lr) if current_lr is not None else self.current_lr
        lag_before = int(current_max_lag) if current_max_lag is not None else self.current_max_lag
        if self.base_lr is None and lr_before is not None:
            self.base_lr = lr_before
        if self.initial_max_lag is None and lag_before is not None:
            self.initial_max_lag = lag_before

        if not self.cfg.enabled or entropy is None or not math.isfinite(float(entropy)):
            return {
                "step": step_i,
                "entropy": None,
                "base_entropy": self.base_entropy,
                "eff_thresh": self.effective_threshold,
                "above_threshold": False,
                "streak": self.streak,
                "raw_streak": self.raw_streak,
                "in_cooldown": False,
                "triggered": False,
                "warn_code": None,
                "warning": None,
                "lr_before": lr_before,
                "new_lr": lr_before,
                "lr_multiplier": self.lr_multiplier,
                "lr_reduced": False,
                "lr_reductions": self.lr_reductions,
                "max_lag_before": lag_before,
                "new_max_lag": lag_before,
                "lag_tightened": False,
                "lag_override": self.lag_override,
            }

        ent = float(entropy)
        self.last_step = step_i

        # 1. Baseline estimation from first baseline_steps observations (unless overridden)
        if self.base_entropy is None:
            self.baseline_samples.append(ent)
            if len(self.baseline_samples) >= self.cfg.baseline_steps:
                self.base_entropy = float(statistics.median(self.baseline_samples))
            else:
                return {
                    "step": step_i,
                    "entropy": ent,
                    "base_entropy": None,
                    "eff_thresh": None,
                    "above_threshold": False,
                    "streak": 0,
                    "raw_streak": 0,
                    "in_cooldown": False,
                    "triggered": False,
                    "warn_code": None,
                    "warning": None,
                    "lr_before": lr_before,
                    "new_lr": lr_before,
                    "lr_multiplier": self.lr_multiplier,
                    "lr_reduced": False,
                    "lr_reductions": self.lr_reductions,
                    "max_lag_before": lag_before,
                    "new_max_lag": lag_before,
                    "lag_tightened": False,
                    "lag_override": self.lag_override,
                }

        eff_thresh = max(self.cfg.abs_threshold, self.cfg.rel_multiplier * self.base_entropy)
        above = ent > eff_thresh
        if above:
            self.streak += 1
            self.raw_streak += 1
        else:
            self.streak = 0
            self.raw_streak = 0

        in_cooldown = (
            self.last_trigger_step is not None
            and self.cfg.cooldown_steps > 0
            and (step_i - self.last_trigger_step) < self.cfg.cooldown_steps
        )
        triggered = above and (self.streak >= self.cfg.consecutive_steps) and not in_cooldown

        new_lr = lr_before
        lr_reduced = False
        new_max_lag = lag_before
        lag_tightened = False
        warn_code: str | None = None
        warning_msg: str | None = None
        streak_at_eval = self.streak

        if triggered:
            warn_code = WARN_ENTROPY_GUARD_TRIGGERED
            self.last_trigger_step = step_i
            self.streak = 0  # require fresh consecutive_steps after trigger

            # Auto LR decay (respecting both lr_min floor and max_lr_reductions cap)
            if self.lr_reductions < self.cfg.max_lr_reductions:
                if lr_before is not None:
                    candidate_lr = max(self.cfg.lr_min, lr_before * self.cfg.lr_decay_factor)
                    if candidate_lr < lr_before:
                        new_lr = candidate_lr
                        self.current_lr = new_lr
                        self.lr_reductions += 1
                        lr_reduced = True
                        if lr_before > 0.0:
                            self.lr_multiplier *= new_lr / lr_before
                        else:
                            self.lr_multiplier *= self.cfg.lr_decay_factor
                else:
                    self.lr_multiplier *= self.cfg.lr_decay_factor
                    self.lr_reductions += 1
                    lr_reduced = True

            # Auto policy-lag tighten (optional)
            if self.cfg.tighten_lag and lag_before is not None:
                candidate_lag = max(self.cfg.min_policy_lag, lag_before - 1)
                if candidate_lag < lag_before:
                    new_max_lag = candidate_lag
                    self.current_max_lag = new_max_lag
                    self.lag_override = new_max_lag
                    self.lag_reductions += 1
                    lag_tightened = True

            parts = [
                f"{warn_code}: step={step_i} entropy={ent:.4f} > thresh={eff_thresh:.4f} "
                f"(base={self.base_entropy:.4f}, streak={streak_at_eval})"
            ]
            if lr_reduced and lr_before is not None and new_lr is not None:
                parts.append(f"lr {lr_before:.3e}->{new_lr:.3e} (mult={self.lr_multiplier:.4f}, #{self.lr_reductions})")
            elif lr_reduced:
                parts.append(f"lr_mult={self.lr_multiplier:.4f} (#{self.lr_reductions})")
            else:
                parts.append(f"lr unchanged (reductions={self.lr_reductions}/{self.cfg.max_lr_reductions})")
            if lag_tightened and lag_before is not None and new_max_lag is not None:
                parts.append(f"max_lag {lag_before}->{new_max_lag}")
            warning_msg = "; ".join(parts)

            self.trigger_history.append({
                "step": step_i,
                "entropy": round(ent, 6),
                "base_entropy": round(self.base_entropy, 6),
                "eff_thresh": round(eff_thresh, 6),
                "streak": streak_at_eval,
                "raw_streak": self.raw_streak,
                "lr_before": lr_before,
                "lr_after": new_lr,
                "lr_multiplier": round(self.lr_multiplier, 8),
                "lr_reduced": lr_reduced,
                "lr_reductions": self.lr_reductions,
                "max_lag_before": lag_before,
                "max_lag_after": new_max_lag,
                "lag_tightened": lag_tightened,
                "warn_code": warn_code,
            })

        return {
            "step": step_i,
            "entropy": ent,
            "base_entropy": self.base_entropy,
            "eff_thresh": eff_thresh,
            "above_threshold": above,
            "streak": self.streak,
            "raw_streak": self.raw_streak,
            "in_cooldown": in_cooldown,
            "triggered": triggered,
            "warn_code": warn_code,
            "warning": warning_msg,
            "lr_before": lr_before,
            "new_lr": new_lr,
            "lr_multiplier": self.lr_multiplier,
            "lr_reduced": lr_reduced,
            "lr_reductions": self.lr_reductions,
            "max_lag_before": lag_before,
            "new_max_lag": new_max_lag,
            "lag_tightened": lag_tightened,
            "lag_override": self.lag_override,
        }

    def to_state(self) -> dict[str, Any]:
        """Serialize full guard state to a JSON-safe dict for coordinator ``--resume``."""
        return {
            "schema": STATE_SCHEMA,
            "config": self.cfg.to_dict(),
            "base_lr": self.base_lr,
            "current_lr": self.current_lr,
            "initial_max_lag": self.initial_max_lag,
            "current_max_lag": self.current_max_lag,
            "baseline_samples": [float(x) for x in self.baseline_samples],
            "base_entropy": self.base_entropy,
            "streak": int(self.streak),
            "raw_streak": int(self.raw_streak),
            "lr_multiplier": float(self.lr_multiplier),
            "lr_reductions": int(self.lr_reductions),
            "lag_override": int(self.lag_override) if self.lag_override is not None else None,
            "lag_reductions": int(self.lag_reductions),
            "last_trigger_step": int(self.last_trigger_step) if self.last_trigger_step is not None else None,
            "last_step": int(self.last_step) if self.last_step is not None else None,
            "trigger_history": [dict(rec) for rec in self.trigger_history],
        }

    @classmethod
    def from_state(
        cls,
        state: dict[str, Any],
        config: EntropyGuardConfig | None = None,
    ) -> "EntropyGuard":
        """Restore an ``EntropyGuard`` instance from ``to_state()`` output."""
        if not isinstance(state, dict):
            raise ValueError(f"Expected dict state, got {type(state).__name__}")
        cfg = config if config is not None else EntropyGuardConfig.from_dict(state.get("config"))
        guard = cls(
            config=cfg,
            base_lr=state.get("base_lr"),
            initial_max_lag=state.get("initial_max_lag"),
        )
        if state.get("current_lr") is not None:
            guard.current_lr = float(state["current_lr"])
        if state.get("current_max_lag") is not None:
            guard.current_max_lag = int(state["current_max_lag"])
        guard.baseline_samples = [float(x) for x in (state.get("baseline_samples") or [])]
        if state.get("base_entropy") is not None:
            guard.base_entropy = float(state["base_entropy"])
        elif cfg.baseline_override is not None:
            guard.base_entropy = float(cfg.baseline_override)
        guard.streak = int(state.get("streak", 0))
        guard.raw_streak = int(state.get("raw_streak", guard.streak))
        guard.lr_multiplier = float(state.get("lr_multiplier", 1.0))
        guard.lr_reductions = int(state.get("lr_reductions", 0))
        guard.lag_override = int(state["lag_override"]) if state.get("lag_override") is not None else None
        guard.lag_reductions = int(state.get("lag_reductions", 0))
        guard.last_trigger_step = (
            int(state["last_trigger_step"]) if state.get("last_trigger_step") is not None else None
        )
        guard.last_step = int(state["last_step"]) if state.get("last_step") is not None else None
        guard.trigger_history = [dict(rec) for rec in (state.get("trigger_history") or [])]
        return guard
