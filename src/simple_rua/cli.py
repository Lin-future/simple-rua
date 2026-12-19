"""``simple-rua``: run one episode, run a manifest, score a run, check the environment.

  simple-rua run --task libero_goal_t3 --seed 11              one episode with the released settings
  simple-rua eval episodes/libero2000.jsonl --out runs/l2k    a manifest, resumable, N episodes at a time
  simple-rua score episodes/libero2000.jsonl runs/l2k         native / strict / Settled / budget curve
  simple-rua check-env                                        packages, LIBERO, model endpoint, SAM3, tokenizer

Endpoints come from SIMPLE_RUA_LLM_URL, SIMPLE_RUA_MODEL, SIMPLE_RUA_SAM3_URL (see ``simple_rua.config``).
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from simple_rua import __version__, config, presets

BENCHMARK_NAMES = tuple(presets.BENCHMARKS)


def _split_urls(values: list[str] | None, default: list[str]) -> list[str]:
    out: list[str] = []
    for v in values or []:
        out += [u.strip().rstrip("/") for u in str(v).split(",") if u.strip()]
    return out or list(default)


def _guess_benchmark(manifest: Path) -> str | None:
    stem = manifest.name.split(".")[0].lower()
    for name in BENCHMARK_NAMES:
        if stem.startswith(name):
            return name
    return None


# --------------------------------------------------------------------------------------------------- run
def cmd_run(a: argparse.Namespace) -> int:
    from simple_rua.eval.runner import EPISODE_MODULE, episode_env

    preset = presets.BENCHMARKS.get(a.benchmark or "", {})
    out = Path(a.out or (config.home() / "runs" / "single")).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    argv = presets.release_episode_argv(
        task=a.task, init_state=a.seed, replicate=a.replicate, out=out,
        vllm_url=(a.llm_url or config.llm_url()).rstrip("/"), model=a.model or config.model_name(),
        sam3_url=(a.sam3_url or config.sam3_urls()[0]).rstrip("/"),
        max_turns=a.max_turns or preset.get("max_turns", presets.DEFAULT_MAX_TURNS),
        budget_s=a.budget_s or preset.get("budget_s", presets.DEFAULT_BUDGET_S),
        step_budget=a.step_budget, sim_socket=a.sim_socket, save_pictures=int(a.save_pictures),
    )
    cmd = [sys.executable, "-u", "-m", EPISODE_MODULE, *argv]
    if a.print_command:
        print(" ".join(cmd))
        return 0
    return subprocess.run(cmd, env=episode_env(), check=False).returncode


# -------------------------------------------------------------------------------------------------- eval
def cmd_eval(a: argparse.Namespace) -> int:
    from simple_rua.eval.runner import load_manifest, run_manifest

    eps = load_manifest(a.manifest)
    if a.limit:
        eps = eps[: a.limit]
    benchmark = a.benchmark or _guess_benchmark(Path(a.manifest))
    run_manifest(
        eps, a.out,
        llm_urls=_split_urls(a.llm_url, [config.llm_url()]),
        sam3_urls=_split_urls(a.sam3_url, config.sam3_urls()),
        model=a.model or config.model_name(),
        workers=a.workers, sim_workers=a.sim_workers,
        max_turns=a.max_turns, budget_s=a.budget_s, benchmark=benchmark,
        resume=not a.no_resume,
    )
    return 0


# ------------------------------------------------------------------------------------------------- score
def cmd_score(a: argparse.Namespace) -> int:
    from simple_rua.eval.aggregate import markdown_table
    from simple_rua.eval.runner import load_manifest
    from simple_rua.eval.scoring import score_run

    eps = load_manifest(a.manifest)
    res = score_run(eps, a.run_dir, spatial_cap=a.spatial_cap, label=a.label or Path(a.run_dir).name)
    out = Path(a.out) if a.out else Path(a.run_dir) / "scored.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(markdown_table(res))
    h = res["headline"]
    print(f"\nSettled (10x): {h['settled_10x_pct']}%   native (10x): {h['native_10x_pct']}%   "
          f"valid {h['valid']}/{h['n']}   missing results: {res['n_missing_result']}   -> {out}")
    return 0


# --------------------------------------------------------------------------------------------- check-env
def _check_import(name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(name)
        return True, str(getattr(mod, "__version__", "") or "ok")
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"[:160]


def _http_get(url: str, timeout: float = 5.0) -> tuple[int | None, Any]:
    import httpx

    try:
        r = httpx.get(url, timeout=timeout, trust_env=False)
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, r.text[:200]
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"[:160]


def cmd_check_env(a: argparse.Namespace) -> int:
    rows: list[tuple[str, bool, str, bool]] = []  # (check, ok, detail, required)
    rows.append(("python >= 3.10", sys.version_info >= (3, 10), sys.version.split()[0], True))
    for mod in ("numpy", "scipy", "cv2", "PIL", "httpx"):
        ok, detail = _check_import(mod)
        rows.append((f"import {mod}", ok, detail, True))
    for mod in ("mujoco", "robosuite", "liberopro"):
        ok, detail = _check_import(mod)
        rows.append((f"import {mod} (simulator)", ok, detail, not a.no_sim))
    try:
        from simple_rua.harness.contract import SCHEMA_JSON_PATH, contract_hashes
        from simple_rua.harness.types import PANDA_LIBERO_PROFILE

        hashes = contract_hashes(PANDA_LIBERO_PROFILE, "I0", path=SCHEMA_JSON_PATH)
        rows.append(("Tool contract", True, f"tools_sha16={hashes['tools_sha16']} prompt_sha16={hashes['prompt_sha16']}", True))
    except Exception as exc:  # noqa: BLE001
        rows.append(("Tool contract", False, f"{type(exc).__name__}: {exc}"[:160], True))
    root = config.libero_plus_root()
    if root is None:
        rows.append(("LIBERO-Plus root", False, "SIMPLE_RUA_LIBERO_PLUS_ROOT unset (only *_plus tasks need it)", False))
    else:
        ok = (root / "libero" / "libero" / "__init__.py").is_file()
        rows.append(("LIBERO-Plus root", ok, str(root), False))
    try:
        from simple_rua.harness.contract import _tokenizer

        tok = _tokenizer()
        rows.append(("tokenizer", True, f"{config.tokenizer_spec()} ({tok.get_vocab_size()} tokens)", False))
    except Exception as exc:  # noqa: BLE001
        rows.append(("tokenizer", False, str(exc)[:160], False))
    if not a.no_network:
        url = config.llm_url().rstrip("/")
        status, body = _http_get(url + "/models")
        served = [m.get("id") for m in (body.get("data") or [])] if isinstance(body, dict) else []
        ok = status == 200
        detail = f"{url}: HTTP {status}; served {served}" if ok else f"{url}: {body}"
        rows.append(("model endpoint", ok, detail[:200], True))
        if ok and served and config.model_name() not in served:
            rows.append(("model name", False, f"SIMPLE_RUA_MODEL={config.model_name()} is not served ({served})", True))
        for s in config.sam3_urls():
            status, body = _http_get(s + "/health")
            ok = status == 200 and isinstance(body, dict) and bool(body.get("ok"))
            rows.append((f"SAM3 {s}", ok, json.dumps(body)[:160] if isinstance(body, dict) else str(body), True))
    width = max(len(r[0]) for r in rows)
    bad = 0
    for name, ok, detail, required in rows:
        mark = "ok  " if ok else ("FAIL" if required else "warn")
        bad += int(not ok and required)
        print(f"{mark}  {name.ljust(width)}  {detail}")
    print(f"\n{'all required checks passed' if not bad else f'{bad} required check(s) failed'}")
    return 1 if bad else 0


# --------------------------------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="simple-rua", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"simple-rua {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one episode with the released settings")
    r.add_argument("--task", required=True, help="e.g. libero_goal_t3, libero_10_swap_t1, libero_goal_plus_t7")
    r.add_argument("--seed", type=int, default=0, help="initial state index")
    r.add_argument("--replicate", type=int, default=0)
    r.add_argument("--out", default=None, help="parent folder of the episode folder (default $SIMPLE_RUA_HOME/runs/single)")
    r.add_argument("--benchmark", choices=BENCHMARK_NAMES, default=None,
                   help="take max turns / wall-clock budget of this benchmark (default 60 turns, 1800 s)")
    r.add_argument("--max-turns", type=int, default=None)
    r.add_argument("--budget-s", type=float, default=None)
    r.add_argument("--step-budget", type=int, default=None, help="default: 10 x the suite's step limit")
    r.add_argument("--llm-url", default=None)
    r.add_argument("--model", default=None)
    r.add_argument("--sam3-url", default=None)
    r.add_argument("--sim-socket", default=None, help="a warm simulator server's socket (optional)")
    r.add_argument("--save-pictures", type=int, choices=(0, 1), default=1, help="keep the pictures the model saw")
    r.add_argument("--print-command", action="store_true", help="print the episode command and exit")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("eval", help="run a manifest of episodes (resumable)")
    e.add_argument("manifest", help="episodes/*.jsonl")
    e.add_argument("--out", required=True)
    e.add_argument("--workers", type=int, default=8, help="episodes at a time")
    e.add_argument("--sim-workers", type=int, default=0, help="warm simulator servers (0: in-process simulators)")
    e.add_argument("--benchmark", choices=BENCHMARK_NAMES, default=None, help="default: from the manifest's name")
    e.add_argument("--max-turns", type=int, default=None)
    e.add_argument("--budget-s", type=float, default=None)
    e.add_argument("--llm-url", action="append", default=None, help="model endpoint(s), round-robin (repeat or comma)")
    e.add_argument("--sam3-url", action="append", default=None, help="SAM3 server(s), round-robin")
    e.add_argument("--model", default=None)
    e.add_argument("--limit", type=int, default=0, help="only the first N episodes")
    e.add_argument("--no-resume", action="store_true", help="rerun episodes that already have a result")
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("score", help="score a run folder against its manifest")
    s.add_argument("manifest")
    s.add_argument("run_dir")
    s.add_argument("--out", default=None, help="scored JSON (default <run_dir>/scored.json)")
    s.add_argument("--label", default="")
    s.add_argument("--spatial-cap", type=int, default=2200, help="libero_spatial steps counted at 10x (10 x 220)")
    s.set_defaults(func=cmd_score)

    c = sub.add_parser("check-env", help="check packages, LIBERO, endpoints and tokenizer")
    c.add_argument("--no-network", action="store_true", help="skip the model endpoint and SAM3 checks")
    c.add_argument("--no-sim", action="store_true", help="do not require the simulator packages")
    c.set_defaults(func=cmd_check_env)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.func(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
