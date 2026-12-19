"""Checkpoints written by the RUPO trainer and the weights-only hand-off between recipe stages.

The trainer (``simple_rua.rl.actor.fsdp2_actor``) saves a full-parameter checkpoint every
``SAVE_CKPT_EVERY`` steps to ``<FULL_CKPT_DIR>/step_NNNNNN/``: the exported safetensors shards
(BF16, except the MoE expert weights of layers 4..35, which are 128x128 block FP8 + ``*_scale_inv``;
the same files the rollout servers load) and ``trainer_state.json``. The trainer resumes from such a directory with
``--resume-weights-dir`` (it only reads ``*.safetensors``).

The release recipe chains its stages weights-only: stage B starts from stage A's step-90 shards and
stage C from stage B's step-10 shards, with a fresh optimizer, ``RESUME_STEP=0`` and a 4-step
resume warm-up. :func:`export_checkpoint` makes such a hand-off directory, optionally standalone
(model config and tokenizer files copied from the base model so SGLang / Transformers can load it).

CLI::

    python -m simple_rua.rl.ckpt latest <ckpt_root>
    python -m simple_rua.rl.ckpt export <step_dir> <dst_dir> [--base-model <dir>] [--with-trainer-state]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

# Files copied from the base model folder so an exported checkpoint loads on its own.
SUPPORT_FILES = (
    "config.json",
    "configuration.json",
    "encoding_qwen4.py",
    "generation_config.json",
    "preprocessor_config.json",
    "processing_qwen4.py",
    "processor_config.json",
    "qwen4_detector.py",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
)

_STEP_RE = re.compile(r"^step_(\d+)$")


def parse_step_num(name: str) -> int | None:
    m = _STEP_RE.match(str(name))
    return int(m.group(1)) if m else None


def list_checkpoints(ckpt_root: str | Path) -> list[Path]:
    """Completed ``step_NNNNNN`` directories (with at least one shard), oldest first."""
    root = Path(ckpt_root)
    if not root.is_dir():
        return []
    out = []
    for p in root.iterdir():
        if p.is_dir() and parse_step_num(p.name) is not None and any(p.glob("*.safetensors")):
            out.append(p)
    return sorted(out, key=lambda p: parse_step_num(p.name) or 0)


def latest_checkpoint(ckpt_root: str | Path) -> Path | None:
    cks = list_checkpoints(ckpt_root)
    return cks[-1] if cks else None


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def export_checkpoint(
    step_dir: str | Path,
    dst_dir: str | Path,
    *,
    base_model_dir: str | Path | None = None,
    with_trainer_state: bool = False,
    link: bool = False,
) -> dict[str, Any]:
    """Copy (or hard-link with ``link=True``) the shards of ``step_dir`` into ``dst_dir``.

    Without ``with_trainer_state`` the result is the weights-only hand-off the release recipe used
    between stages. With ``base_model_dir`` the model config / tokenizer files are added as well.
    """
    src = Path(step_dir)
    dst = Path(dst_dir)
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no *.safetensors in {src}")
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    n_bytes = 0
    for sf in shards:
        target = tmp / sf.name
        if link:
            os.link(sf, target)
        else:
            shutil.copy2(sf, target)
        n_bytes += sf.stat().st_size
    copied_support: list[str] = []
    if base_model_dir:
        base = Path(base_model_dir)
        for name in SUPPORT_FILES:
            f = base / name
            if f.is_file():
                shutil.copy2(f, tmp / name)
                copied_support.append(name)
    if with_trainer_state and (src / "trainer_state.json").is_file():
        shutil.copy2(src / "trainer_state.json", tmp / "trainer_state.json")
    manifest = {
        "source": str(src),
        "step": parse_step_num(src.name),
        "n_shards": len(shards),
        "total_bytes": n_bytes,
        "support_files": copied_support,
        "trainer_state": bool(with_trainer_state and (tmp / "trainer_state.json").is_file()),
    }
    _atomic_write_json(tmp / "export_manifest.json", manifest)
    if dst.exists():
        shutil.rmtree(dst)
    os.replace(tmp, dst)
    return manifest


def write_step_record(
    records_root: str | Path,
    step_num: int,
    *,
    step_done_payload: dict[str, Any],
    greso_state_payload: dict[str, Any] | None = None,
) -> Path:
    """Write ``<records_root>/step_NNNNNN/{step_done.json,greso_state.json}`` for one completed step."""
    d = Path(records_root) / f"step_{int(step_num):06d}"
    d.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(d / "step_done.json", step_done_payload)
    if greso_state_payload is not None:
        _atomic_write_json(d / "greso_state.json", greso_state_payload)
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_latest = sub.add_parser("latest", help="print the newest completed step_NNNNNN directory")
    p_latest.add_argument("ckpt_root", type=Path)
    p_exp = sub.add_parser("export", help="weights-only hand-off / standalone export of one checkpoint")
    p_exp.add_argument("step_dir", type=Path)
    p_exp.add_argument("dst_dir", type=Path)
    p_exp.add_argument("--base-model", type=Path, default=None, help="copy config/tokenizer files from here")
    p_exp.add_argument("--with-trainer-state", action="store_true")
    p_exp.add_argument("--link", action="store_true", help="hard-link shards instead of copying")
    args = ap.parse_args(argv)
    if args.cmd == "latest":
        p = latest_checkpoint(args.ckpt_root)
        if p is None:
            print(f"no checkpoint under {args.ckpt_root}", file=sys.stderr)
            return 1
        print(p)
        return 0
    man = export_checkpoint(
        args.step_dir,
        args.dst_dir,
        base_model_dir=args.base_model,
        with_trainer_state=bool(args.with_trainer_state),
        link=bool(args.link),
    )
    print(json.dumps(man, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
