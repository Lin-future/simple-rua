#!/usr/bin/env bash
# One LIBERO episode with the released settings.
#
# Needs: the model served behind an OpenAI-compatible endpoint (see serving/), one SAM3 server (see services/),
# and LIBERO-PRO + MuJoCo + robosuite installed (pip install -e ".[libero]", then see install/).
#
#   bash examples/run_one_episode.sh [task] [init_state]
set -euo pipefail

TASK="${1:-libero_goal_t3}"
INIT="${2:-11}"

export SIMPLE_RUA_LLM_URL="${SIMPLE_RUA_LLM_URL:-http://127.0.0.1:30000/v1}"
export SIMPLE_RUA_MODEL="${SIMPLE_RUA_MODEL:-OneTN/Simple-RUA}"
export SIMPLE_RUA_SAM3_URL="${SIMPLE_RUA_SAM3_URL:-http://127.0.0.1:8100}"
OUT="${OUT:-runs/example}"

simple-rua check-env
simple-rua run --task "$TASK" --seed "$INIT" --out "$OUT"

# The episode folder holds result.json (end, success, turns, tokens), strict_audit.json (the settled check),
# transcript.json (what the model saw and said) and the pictures it was shown.
ls -d "$OUT"/*/
