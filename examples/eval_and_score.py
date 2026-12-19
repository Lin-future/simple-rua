"""Run a few LIBERO-2000 episodes from Python and score them.

    python examples/eval_and_score.py --n 4 --out runs/l2k_first4

Same as ``simple-rua eval episodes/libero2000.jsonl --out runs/l2k_first4 --limit 4`` followed by
``simple-rua score episodes/libero2000.jsonl runs/l2k_first4``.  Endpoints come from SIMPLE_RUA_LLM_URL,
SIMPLE_RUA_MODEL and SIMPLE_RUA_SAM3_URL.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from simple_rua import config
from simple_rua.eval.aggregate import markdown_table
from simple_rua.eval.runner import load_manifest, run_manifest
from simple_rua.eval.scoring import score_run

EPISODES = Path(__file__).resolve().parents[1] / "episodes"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(EPISODES / "libero2000.jsonl"))
    ap.add_argument("--n", type=int, default=4, help="first N episodes")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="runs/example_eval")
    a = ap.parse_args()

    episodes = load_manifest(a.manifest)[: a.n]
    run_manifest(episodes, a.out, llm_urls=[config.llm_url()], sam3_urls=config.sam3_urls(),
                 model=config.model_name(), workers=a.workers, benchmark="libero2000")
    scored = score_run(episodes, a.out, label=f"first {a.n} of {Path(a.manifest).name}")
    print(markdown_table(scored))
    print("Settled (10x):", scored["headline"]["settled_10x_pct"], "%")


if __name__ == "__main__":
    main()
