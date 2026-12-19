#!/usr/bin/env python3
"""Make a folder that SGLang <= 1.0.0 can serve Simple-RUA from.

SGLang 1.0.0 (PyPI) knows the Qwen4 architecture only under its older name
``Qwen4ExpForConditionalGeneration`` (model_type ``qwen4_exp``), while the released config.json uses
the public name ``Qwen4MoeForConditionalGeneration`` (``qwen4_moe``). The two describe the same
weights. This script writes a "view" of a downloaded model folder: every file is a symlink to the
original except config.json, which is a copy with the older names. Nothing is copied or converted.

    python serving/sglang/qwen4exp_view.py MODEL_DIR VIEW_DIR
    serving/sglang/launch.sh --qwen4exp --model VIEW_DIR --tp 2 ...   # (launch.sh --qwen4exp calls this itself)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

RENAMES = {
    ("architectures",): ["Qwen4ExpForConditionalGeneration"],
    ("model_type",): "qwen4_exp",
    ("text_config", "model_type"): "qwen4_exp_text",
    ("vision_config", "model_type"): "qwen4_exp",
}


def make_view(model_dir: Path, view_dir: Path) -> Path:
    model_dir, view_dir = model_dir.resolve(), view_dir.absolute()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") not in ("qwen4_moe", "qwen4_exp"):
        raise SystemExit(f"{model_dir}/config.json: model_type {cfg.get('model_type')!r} is not a Qwen4 model")
    view_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(model_dir.iterdir()):
        if src.name == "config.json":
            continue
        dst = view_dir / src.name
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() and os.readlink(dst) == str(src):
                continue
            dst.unlink()
        dst.symlink_to(src)
    for path, value in RENAMES.items():
        node = cfg
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    tmp = view_dir / "config.json.tmp"
    tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tmp.replace(view_dir / "config.json")
    return view_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model_dir", type=Path, help="downloaded Simple-RUA folder (holds config.json)")
    ap.add_argument("view_dir", type=Path, help="folder to create or update")
    a = ap.parse_args()
    print(make_view(a.model_dir, a.view_dir))


if __name__ == "__main__":
    main()
