"""Markdown tables from ``score_run`` results."""

from __future__ import annotations

from typing import Any

from simple_rua.eval.scoring import MULTS


def _pct(v: Any) -> str:
    return "-" if v is None else f"{float(v):.2f}"


def _row(label: str, d: dict[str, Any]) -> str:
    curve = d.get("curve") or {}
    cost = (d.get("cost_valid_eps") or {}).get("completion_tokens") or {}
    turns = (d.get("cost_valid_eps") or {}).get("turns") or {}
    cells = [label, f"{d.get('valid', 0)}/{d.get('n', 0)}", _pct(d.get("settled_10x_pct")), _pct(d.get("native_10x_pct"))]
    cells += [_pct((curve.get(f"{m}x") or {}).get("snr_pct")) for m in MULTS if m != 10]
    cells += [_pct(d.get("strict_full_release_pct")), _pct(cost.get("mean")), _pct(turns.get("mean"))]
    return "| " + " | ".join(cells) + " |"


def markdown_table(scored: dict[str, Any], *, by: str = "auto") -> str:
    """One row per base suite (or per perturbation for LIBERO-PRO), then the overall row.  Success in %."""
    if by == "auto":
        perts = [p for p in scored.get("by_perturbation", {}) if p != "none"]
        by = "perturbation" if perts else "base_suite"
    groups = scored.get(f"by_{by}") or {}
    head = ["Slice", "valid/n", "Settled 10x", "Native 10x"] + [f"Settled {m}x" for m in MULTS if m != 10]
    head += ["Strict full-release (as run)", "Completion tokens / ep", "Turns / ep"]
    lines = [f"### {scored.get('label') or scored.get('run_dir', '')}", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, d in groups.items():
        if d.get("n"):
            lines.append(_row(f"`{name}`", d))
    lines.append(_row("**overall**", scored["overall"]))
    return "\n".join(lines)
