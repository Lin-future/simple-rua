"""Training recipe files (``configs/rupo_*.yaml``) -> environment for the node launch scripts.

A recipe has a ``shared`` block and one block per stage; both are grouped in sections
(``trainer``, ``reward``, ``rollout``, ``serving``, ``systems``) whose keys are the environment
variables read by ``scripts/train/train_node.sh`` and ``scripts/train/rollout_node.sh``. The value a
stage uses is the stage's own value if it sets the key, else the shared one. A topology file
(``configs/topology/*.yaml``) adds the cluster shape: its ``env`` block, then its ``role_env.<role>``
block (``train`` or ``rollout``), win over the recipe for the keys they set; ``KEY=VALUE`` overrides on
the command line win over everything.

    python -m simple_rua.rl.config env  --stage C [--topology configs/topology/4node_32gpu.yaml] [--role train] [KEY=VALUE ...]
    python -m simple_rua.rl.config get  --stage B init.step
    python -m simple_rua.rl.config diff               # stage-by-stage table of every key
"""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECIPE = REPO_ROOT / "configs" / "rupo.yaml"
SECTIONS = ("trainer", "reward", "rollout", "serving", "systems")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _flatten(block: dict[str, Any] | None, where: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for section, entries in (block or {}).items():
        if section not in SECTIONS:
            continue
        if not isinstance(entries, dict):
            raise ValueError(f"{where}.{section} must be a mapping")
        for key, value in entries.items():
            if key in out:
                raise ValueError(f"{where}: key {key} appears in more than one section")
            out[str(key)] = value
    return out


def stage_names(recipe: dict[str, Any]) -> list[str]:
    order = recipe.get("stage_order") or list((recipe.get("stages") or {}).keys())
    return [str(s) for s in order]


def stage_block(recipe: dict[str, Any], stage: str) -> dict[str, Any]:
    stages = recipe.get("stages") or {}
    if stage not in stages:
        raise KeyError(f"unknown stage {stage!r}; recipe has {sorted(stages)}")
    return stages[stage] or {}


def resolve_stage(
    recipe: dict[str, Any],
    stage: str,
    *,
    topology: dict[str, Any] | None = None,
    role: str = "",
    overrides: Iterable[str] = (),
) -> dict[str, str]:
    """Merged environment of one stage: shared < stage < topology env < topology role env < overrides."""
    shared = _flatten(recipe.get("shared"), "shared")
    own = _flatten(stage_block(recipe, stage), f"stages.{stage}")
    unknown = sorted(set(own) - set(shared))
    if unknown:
        raise ValueError(f"stages.{stage} sets keys missing from the shared block: {unknown}")
    env = {k: _fmt(v) for k, v in shared.items()}
    env.update({k: _fmt(v) for k, v in own.items()})
    if topology:
        env.update({str(k): _fmt(v) for k, v in (topology.get("env") or {}).items()})
        if role:
            role_env = (topology.get("role_env") or {}).get(role) or {}
            env.update({str(k): _fmt(v) for k, v in role_env.items()})
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not KEY=VALUE")
        k, v = item.split("=", 1)
        env[k.strip()] = v
    return env


def stage_field(recipe: dict[str, Any], stage: str, dotted: str) -> Any:
    cur: Any = stage_block(recipe, stage)
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def export_lines(env: dict[str, str]) -> list[str]:
    return [f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items())]


def diff_table(recipe: dict[str, Any]) -> list[str]:
    names = stage_names(recipe)
    envs = {s: resolve_stage(recipe, s) for s in names}
    keys = sorted(envs[names[0]])
    width = max(len(k) for k in keys)
    lines = [f"{'key':<{width}}  " + "  ".join(f"{s:<14}" for s in names)]
    for k in keys:
        vals = [envs[s].get(k, "") for s in names]
        mark = "" if len(set(vals)) == 1 else "  *"
        lines.append(f"{k:<{width}}  " + "  ".join(f"{v:<14}" for v in vals) + mark)
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m simple_rua.rl.config", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_env = sub.add_parser("env", help="print `export KEY=VALUE` lines for one stage")
    p_get = sub.add_parser("get", help="print one field of a stage block (dotted path, e.g. init.step)")
    p_diff = sub.add_parser("diff", help="print every key per stage; '*' marks keys that change")
    p_stages = sub.add_parser("stages", help="print the stage names in order")
    for p in (p_env, p_get, p_diff, p_stages):
        p.add_argument("--recipe", default=str(DEFAULT_RECIPE))
    for p in (p_env, p_get):
        p.add_argument("--stage", required=True)
    p_env.add_argument("--topology", default="")
    p_env.add_argument("--role", default="", choices=["", "train", "rollout"])
    p_env.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    p_get.add_argument("field")
    args = ap.parse_args(argv)

    recipe = load_yaml(args.recipe)
    if args.cmd == "env":
        topo = load_yaml(args.topology) if args.topology else None
        env = resolve_stage(recipe, args.stage, topology=topo, role=args.role, overrides=args.overrides)
        print("\n".join(export_lines(env)))
    elif args.cmd == "get":
        val = stage_field(recipe, args.stage, args.field)
        if val is None:
            print(f"stage {args.stage} has no field {args.field!r}", file=sys.stderr)
            return 1
        print(val if not isinstance(val, (dict, list)) else yaml.safe_dump(val, default_flow_style=True).strip())
    elif args.cmd == "diff":
        print("\n".join(diff_table(recipe)))
    elif args.cmd == "stages":
        print(" ".join(stage_names(recipe)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
