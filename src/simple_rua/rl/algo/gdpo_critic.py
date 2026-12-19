"""GAE helpers for the optional value-critic turn credit.

The release recipe runs with the value critic disabled (``critic_ckpt_dir`` empty in every stage), so
``simple_rua.rl.dataset`` only reaches these through its disabled critic hook. Trimmed from the
earlier RL code's ``gdpo_critic.py``; the bodies are unchanged.
"""
from __future__ import annotations

import math
from typing import Iterable


def compute_gae_zero_neutral(
    deltas: Iterable[float],
    *,
    gamma: float = 1.0,
    lam: float = 0.0,
    terminal_residual: float | None = None,
    terminal_index: int | None = None,
) -> list[float]:
    """Compute backward GAE `g_t = delta_t + (gamma * lam) * g_{t+1}` WITHOUT mean subtraction,
    and optionally add `terminal_residual = R - V(s_T)` DIRECTLY to the target terminal turn ONLY
    (defaults to the last turn `n - 1`, or `terminal_index` when turn `T - 1` is overlong-masked;
    WITHOUT propagating backwards).

    Mathematical guarantees:
      - NEVER subtracts the per-episode mean.
      - At default `lam = 0.0`:
          * Non-terminal turns with `dv_normal[t] == 0.0` stay EXACT `0.0`!
          * Sum over all turns equals `sum(dv_normal) + (R - V(s_T)) == R - V(s_0)` (when no gate):
            so a failed episode (`R=0`) that rose to `V(s_T)=0.9` ALWAYS sums to `-V(s_0) < 0`!
    """
    ds = [float(x) for x in deltas]
    n = len(ds)
    if n == 0:
        return []
    decay = float(gamma) * float(lam)
    out = [0.0] * n
    acc = 0.0
    for t in range(n - 1, -1, -1):
        acc = ds[t] + decay * acc
        out[t] = acc
    if terminal_residual is not None and math.isfinite(float(terminal_residual)):
        idx = (n - 1) if terminal_index is None else int(terminal_index)
        if 0 <= idx < n:
            out[idx] = out[idx] + float(terminal_residual)
    return out


def _positive_batch_scale(vals: list[float], floor: float) -> float:
    """Compute a strictly positive scalar scale from `vals` (batch std floored at `floor`)."""
    fl = max(float(floor), 1e-12)
    if not vals:
        return fl
    n = len(vals)
    rms = math.sqrt(sum(v * v for v in vals) / n)
    if n < 2:
        return max(rms, fl)
    mu = sum(vals) / n
    var = sum((v - mu) ** 2 for v in vals) / n
    sd = math.sqrt(max(0.0, var))
    return max(sd, fl)
