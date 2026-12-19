#!/usr/bin/env bash
# Start one node of a RUPO training stage with the recipe's values.
#
#   scripts/train/train.sh --stage {A,B,C} --role {train,rollout} --node-rank N --hosts HOSTS \
#       --run-root DIR [--run-id ID] [--topology FILE] [--recipe FILE] [--resume-weights DIR] \
#       [--max-steps N] [--dry-run] [KEY=VALUE ...]
#
# HOSTS has one "<role> <address>" line per node ("#" comments allowed), e.g.
#     rollout rollout-0      # first rollout line = rollout master (proxy + orchestrator)
#     rollout rollout-1
#     train   train-0        # first train line   = train rank 0
#     train   train-1
# --node-rank is the node's index among the lines of its role. Start the rollout workers, then the rollout
# master, then the train nodes. The stage's values come from
#     python -m simple_rua.rl.config env --stage S --topology T --role R [KEY=VALUE ...]
# and every node of a run must use the same recipe, topology, run root and overrides.
#
# Required in the environment: TRAIN_MODEL_PATH, ROLLOUT_MODEL_PATH, SIMPLE_RUA_SGLANG_ADMIN_KEY, and on the
# rollout master EXTERNAL_SAM3_URLS (or SIMPLE_RUA_SAM3_URL). Optional: PYTHON (for this script, needs
# pyyaml), SGLANG_PYTHON, SIM_PYTHON, TORCHRUN, NODE_LOCAL_DIR, PLE_CACHE_DIR, LIBERO_CONFIG_PATH.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
RECIPE="${REPO_ROOT}/configs/rupo.yaml"
TOPOLOGY="${REPO_ROOT}/configs/topology/4node_32gpu.yaml"
STAGE=""
ROLE=""
NODE_RANK_ARG=""
HOSTS=""
RUN_ROOT_ARG=""
RUN_ID_ARG=""
RESUME_WEIGHTS=""
MAX_STEPS=""
DRY_RUN=0
declare -a OVERRIDES=()

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-2}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --role) ROLE="$2"; shift 2 ;;
    --node-rank) NODE_RANK_ARG="$2"; shift 2 ;;
    --hosts) HOSTS="$2"; shift 2 ;;
    --run-root) RUN_ROOT_ARG="$2"; shift 2 ;;
    --run-id) RUN_ID_ARG="$2"; shift 2 ;;
    --topology) TOPOLOGY="$2"; shift 2 ;;
    --recipe) RECIPE="$2"; shift 2 ;;
    --resume-weights) RESUME_WEIGHTS="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage 0 ;;
    *=*) OVERRIDES+=("$1"); shift ;;
    *) echo "unknown argument: $1" >&2; usage 2 ;;
  esac
done
[[ -n "${STAGE}" && -n "${ROLE}" && -n "${NODE_RANK_ARG}" && -n "${HOSTS}" && -n "${RUN_ROOT_ARG}" ]] || usage 2
case "${ROLE}" in train|rollout) ;; *) echo "--role must be train or rollout" >&2; exit 2 ;; esac
[[ -f "${HOSTS}" ]] || { echo "hosts file not found: ${HOSTS}" >&2; exit 2; }

# 1. Recipe + topology values for this stage and role
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
STAGE_ENV="$("${PYTHON}" -m simple_rua.rl.config env --recipe "${RECIPE}" --stage "${STAGE}" \
  --topology "${TOPOLOGY}" --role "${ROLE}" ${OVERRIDES[@]+"${OVERRIDES[@]}"})"
eval "${STAGE_ENV}"

# 2. Node addresses
declare -a TRAIN_HOSTS=() ROLLOUT_HOSTS=()
while read -r role addr _; do
  case "${role}" in
    train) TRAIN_HOSTS+=("${addr}") ;;
    rollout) ROLLOUT_HOSTS+=("${addr}") ;;
    ""|\#*) ;;
    *) echo "bad hosts line: ${role} ${addr}" >&2; exit 2 ;;
  esac
done < <(sed 's/#.*//' "${HOSTS}")
[[ ${#TRAIN_HOSTS[@]} -ge 1 && ${#ROLLOUT_HOSTS[@]} -ge 1 ]] || { echo "hosts file needs train and rollout lines" >&2; exit 2; }
if [[ "${#TRAIN_HOSTS[@]}" != "${NNODES}" ]]; then
  echo "topology says NNODES=${NNODES} train nodes, hosts file lists ${#TRAIN_HOSTS[@]}" >&2
  exit 2
fi
join_csv() { local IFS=','; echo "$*"; }

export RUN_ROOT="${RUN_ROOT_ARG}"
export RUN_ID="${RUN_ID_ARG:-rupo_stage_${STAGE}}"
export TRAIN_MASTER_IP="${TRAIN_HOSTS[0]}"
export TRAIN_MASTER_HOST="${TRAIN_HOSTS[0]}"
export ROLLOUT_MASTER_IP="${ROLLOUT_HOSTS[0]}"
export ROLLOUT_WORKER_IPS="$(join_csv "${ROLLOUT_HOSTS[@]:1}")"
export TRAIN_WORKER_HOSTS="$(join_csv "${TRAIN_HOSTS[@]:1}")"
if [[ "${TRAIN_SIM_WORKERS:-0}" -gt 0 ]]; then
  declare -a EP_URLS=()
  for h in "${TRAIN_HOSTS[@]}"; do EP_URLS+=("http://${h}:${TRAIN_REMOTE_EP_PORT:-18980}"); done
  export EXTRA_REMOTE_EP_WORKERS="$(join_csv "${EP_URLS[@]}")"
fi
if [[ -n "${RESUME_WEIGHTS}" ]]; then
  export RESUME_WEIGHTS_DIR="${RESUME_WEIGHTS}" RESUME_STEP=0   # weights-only: fresh optimizer, steps restart at 1
fi
if [[ -n "${MAX_STEPS}" ]]; then
  export EXTRA_ORCH_ARGS="${EXTRA_ORCH_ARGS:-} --max-steps ${MAX_STEPS}"
fi

if [[ "${ROLE}" == "train" ]]; then
  export NODE_RANK="${NODE_RANK_ARG}"
  NODE_SCRIPT="${REPO_ROOT}/scripts/train/train_node.sh"
else
  if [[ "${NODE_RANK_ARG}" == "0" ]]; then export ROLLOUT_ROLE=master; else export ROLLOUT_ROLE=worker; fi
  NODE_SCRIPT="${REPO_ROOT}/scripts/train/rollout_node.sh"
fi

echo "[train.sh] stage=${STAGE} role=${ROLE} rank=${NODE_RANK_ARG} run_id=${RUN_ID} run_root=${RUN_ROOT} variant=${RUPO_VARIANT}" \
     "resume=${RESUME_WEIGHTS:-base} max_steps=${MAX_STEPS:-none} transport=${TRANSPORT}" >&2
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "${STAGE_ENV}"
  env | grep -E '^(RUN_ID|RUN_ROOT|TRAIN_MASTER_IP|ROLLOUT_MASTER_IP|ROLLOUT_WORKER_IPS|TRAIN_WORKER_HOSTS|EXTRA_REMOTE_EP_WORKERS|RESUME_WEIGHTS_DIR|RESUME_STEP|EXTRA_ORCH_ARGS|NODE_RANK|ROLLOUT_ROLE)=' | sort
  echo "exec ${NODE_SCRIPT}"
  exit 0
fi
exec bash "${NODE_SCRIPT}"
