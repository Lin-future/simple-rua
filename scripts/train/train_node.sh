#!/usr/bin/env bash
# RUPO training: one train node (NODE_RANK 0..NNODES-1) of the FSDP2 full-parameter trainer.
#   All NPROC_PER_NODE GPUs run the trainer (no SGLang). Optionally (TRAIN_SIM_WORKERS > 0) the node also
#   hosts a nice'd CPU warm simulator pool + HTTP episode worker daemon on its idle host RAM, started only
#   after the trainer is ready (actor_ready.json) so the start-up memory peak stays low.
# Start the rollout nodes (scripts/train/rollout_node.sh) first.
#
# Every knob is read from an environment variable; `python -m simple_rua.rl.config` exports the fully
# resolved values of each stage of the release recipe (configs/rupo.yaml). The defaults below are NOT the
# recipe: start nodes through scripts/train/train.sh or run_release_recipe.sh, which export it. See rollout_node.sh for RUN_ROOT / TRANSPORT / SYNC_DIR / NODE_LOCAL_DIR.
set -euo pipefail
ulimit -c 0 2>/dev/null || true

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export NO_PROXY="*" no_proxy="*"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

RUN_ID="${RUN_ID:?RUN_ID is required}"
RUN_ROOT="${RUN_ROOT:?RUN_ROOT (run directory, same path on every node) is required}"
TRANSPORT="${TRANSPORT:-shared_fs}"                  # shared_fs | ssh
TRAIN_MASTER_IP="${TRAIN_MASTER_IP:-${MASTER_ADDR:-}}"
TRAIN_MASTER_IP="${TRAIN_MASTER_IP:?TRAIN_MASTER_IP (or MASTER_ADDR: address of train node rank 0) is required}"
NODE_RANK="${NODE_RANK:?NODE_RANK (0..NNODES-1) is required}"
NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
TRAIN_WORKER_HOSTS="${TRAIN_WORKER_HOSTS:-}"          # ssh transport only: the other train nodes (trace image copies)
SGLANG_ADMIN_KEY="${SIMPLE_RUA_SGLANG_ADMIN_KEY:?SIMPLE_RUA_SGLANG_ADMIN_KEY (same key as the rollout nodes) is required}"

# Rollout cluster endpoints (rollout nodes x ROLLOUT_PER_NODE SGLang servers)
ROLLOUT_MASTER_IP="${ROLLOUT_MASTER_IP:?ROLLOUT_MASTER_IP (address of the rollout master node) is required}"
ROLLOUT_WORKER_IP="${ROLLOUT_WORKER_IP:-}"
ROLLOUT_WORKER_IPS="${ROLLOUT_WORKER_IPS:-${ROLLOUT_WORKER_IP}}"
ROLLOUT_SYNC_HOSTS="${ROLLOUT_SYNC_HOSTS:-${ROLLOUT_MASTER_IP}${ROLLOUT_WORKER_IPS:+,${ROLLOUT_WORKER_IPS}}}"  # ssh transport only
ROLLOUT_BASE_PORT="${ROLLOUT_BASE_PORT:-18900}"
ROLLOUT_PER_NODE="${ROLLOUT_PER_NODE:-8}"
PROXY_PORT="${PROXY_PORT:-18970}"
PROXY_URL="http://${ROLLOUT_MASTER_IP}:${PROXY_PORT}"

# Full-param MoE scope & optimizer
TRAIN_SCOPE="${TRAIN_SCOPE:-bf16_plus_ends8}"       # the release recipe uses full_moe
OPTIMIZER_MODE="${OPTIMIZER_MODE:-adamw_fp32}"      # adamw_fp32 (for <=9B) | adamw_cpu_fp32 (for 35B full_moe)
ADAM_BETA2="${ADAM_BETA2:-0.99}"
CPU_OPT_THREADS="${CPU_OPT_THREADS:-8}"
LR="${LR:-2.5e-6}"
LR_MIN="${LR_MIN:-5e-7}"
LR_SCHEDULE="${LR_SCHEDULE:-cosine}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-5}"
LR_DECAY_STEPS="${LR_DECAY_STEPS:-120}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
ROUTER_LR_MULT="${ROUTER_LR_MULT:-0.3}"
VISUAL_LR_MULT="${VISUAL_LR_MULT:-0.5}"
VISUAL_PATCH_LR_MULT="${VISUAL_PATCH_LR_MULT:--1.0}"
VISUAL_EARLY_LR_MULT="${VISUAL_EARLY_LR_MULT:--1.0}"
VISUAL_UPPER_LR_MULT="${VISUAL_UPPER_LR_MULT:--1.0}"
FREEZE_ROUTER="${FREEZE_ROUTER:-}"                  # "1" to force freeze, "0" to force unfreeze, "" = scope default
FREEZE_VISUAL="${FREEZE_VISUAL:-0}"
UNFREEZE_HYPER_CONNECTION="${UNFREEZE_HYPER_CONNECTION:-0}"
RUPO_VARIANT="${RUPO_VARIANT:-stage_c}"              # reward/advantage variant: stage_ab (stages A, B) | stage_c (stage C)

# RL loss, stability, long-context memory & kernels
LOSS_MODE="${LOSS_MODE:-icepop}"
ICEPOP_HIGH="${ICEPOP_HIGH:-2.0}"
KL_REF_COEF="${KL_REF_COEF:-0.0}"                   # Full-param RL uses 0.0 (low LR + IcePop + EntropyGuard)
ENTROPY_ABS_THRESH="${ENTROPY_ABS_THRESH:-1.55}"
ENTROPY_REL_MULT="${ENTROPY_REL_MULT:-1.45}"
ENTROPY_CONSECUTIVE_STEPS="${ENTROPY_CONSECUTIVE_STEPS:-3}"
ENTROPY_LR_DECAY_FACTOR="${ENTROPY_LR_DECAY_FACTOR:-0.5}"
NO_LOSS_MASK_TRUNCATED_TURNS="${NO_LOSS_MASK_TRUNCATED_TURNS:-1}"
ATTN_IMPL="${ATTN_IMPL:-qsa_sparse_triton}"
FAST_KERNELS="${FAST_KERNELS:-1}"
SEQUENCE_PACKING="${SEQUENCE_PACKING:-1}"
PACK_MAX_TOKENS="${PACK_MAX_TOKENS:-79000}"
OFFLOAD_SEQ_THRESH="${OFFLOAD_SEQ_THRESH:-80000}"
OFFLOAD_MID_SEQ_THRESH="${OFFLOAD_MID_SEQ_THRESH:-96000}"
OFFLOAD_MID_STRIDE="${OFFLOAD_MID_STRIDE:-4}"
OFFLOAD_LAYER_STRIDE="${OFFLOAD_LAYER_STRIDE:-2}"
OFFLOAD_FULL_SEQ_THRESH="${OFFLOAD_FULL_SEQ_THRESH:-112000}"
MAX_HEAVY_OFFLOAD_RANKS_PER_SLOT="${MAX_HEAVY_OFFLOAD_RANKS_PER_SLOT:-16}"
CKPT_SKIP_EVERY="${CKPT_SKIP_EVERY:-0}"
CKPT_SKIP_MAX_SEQ="${CKPT_SKIP_MAX_SEQ:-50000}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-106000}"
LOAD_WORKERS="${LOAD_WORKERS:-12}"
REMOTE_PUSH_STREAMS="${REMOTE_PUSH_STREAMS:-4}"
KEEP_SYNC_DIRS="${KEEP_SYNC_DIRS:-2}"
SAVE_CKPT_EVERY="${SAVE_CKPT_EVERY:-10}"
PRESERVE_HANDSHAKE="${PRESERVE_HANDSHAKE:-0}"
SKIP_STARTUP_SYNC="${SKIP_STARTUP_SYNC:-0}"
# Optional CPU-only warm simulator pool + episode worker hosted on the train node's idle RAM
TRAIN_SIM_WORKERS="${TRAIN_SIM_WORKERS:-0}"
TRAIN_SIM_MAX_EPISODES="${TRAIN_SIM_MAX_EPISODES:-100}"
TRAIN_REMOTE_EP_PORT="${TRAIN_REMOTE_EP_PORT:-18980}"
TRAIN_SIM_NICE="${TRAIN_SIM_NICE:-10}"
RESUME_WEIGHTS_DIR="${RESUME_WEIGHTS_DIR:-}"
RESUME_STEP="${RESUME_STEP:-0}"
RESUME_WARMUP_STEPS="${RESUME_WARMUP_STEPS:-3}"
EXTRA_ACTOR_ARGS="${EXTRA_ACTOR_ARGS:-}"

# Reward & credit assignment
EFF_PENALTY_COEF="${EFF_PENALTY_COEF:-0.02}"
EFF_TURN_MIN_TOKENS="${EFF_TURN_MIN_TOKENS:-8192}"
EFF_T2_TURN_MIN_TOKENS="${EFF_T2_TURN_MIN_TOKENS:-4096}"
CONCISE_WIN_BONUS="${CONCISE_WIN_BONUS:-0.25}"
CLEAN_GRASP_WIN_BONUS="${CLEAN_GRASP_WIN_BONUS:-0.0}"
FAILURE_LEN_WEIGHT_CAP_RATIO="${FAILURE_LEN_WEIGHT_CAP_RATIO:-1.25}"
ZERO_WIN_LEN_CAP_TOKENS="${ZERO_WIN_LEN_CAP_TOKENS:-24576}"
STRICT_ZERO_CENTER_TOKENS="${STRICT_ZERO_CENTER_TOKENS:-1}"
EXPLORE_DV_PROTECT_FRAC="${EXPLORE_DV_PROTECT_FRAC:-0.50}"
EXPLORE_DV_THRESHOLD="${EXPLORE_DV_THRESHOLD:-0.02}"
REPEAT_TURN_PENALTY="${REPEAT_TURN_PENALTY:-0.10}"
ACTION_TOKEN_WEIGHT="${ACTION_TOKEN_WEIGHT:-1.5}"
THINK_TOKEN_WEIGHT="${THINK_TOKEN_WEIGHT:-1.0}"
GRADED_REWARD="${GRADED_REWARD:-1}"
PARTIAL_NATIVE_REWARD="${PARTIAL_NATIVE_REWARD:-0.60}"
PARTIAL_SUBGOAL_SCALE="${PARTIAL_SUBGOAL_SCALE:-0.35}"
PARTIAL_HELD_REWARD="${PARTIAL_HELD_REWARD:-0.05}"
FINISH_FP_PENALTY="${FINISH_FP_PENALTY:--0.10}"
NO_HELD_REWARD_ON_TURN_LIMIT="${NO_HELD_REWARD_ON_TURN_LIMIT:-1}"
FINISH_FP_TURN_PENALTY="${FINISH_FP_TURN_PENALTY:-0.25}"
EMPTY_GRASP_TURN_PENALTY="${EMPTY_GRASP_TURN_PENALTY:-0.10}"
GRASP_SLIP_TURN_PENALTY="${GRASP_SLIP_TURN_PENALTY:-0.10}"
WRONG_GRASP_TURN_PENALTY="${WRONG_GRASP_TURN_PENALTY:-0.0}"
FIRST_GRASP_CLEAN_BONUS="${FIRST_GRASP_CLEAN_BONUS:-0.0}"
SHORT_CIRCUIT_TURN_PENALTY="${SHORT_CIRCUIT_TURN_PENALTY:-0.0}"
CAUSAL_PREV_TURN_FRAC="${CAUSAL_PREV_TURN_FRAC:-0.0}"
PROGRESS_REWARD="${PROGRESS_REWARD:-0}"
PROGRESS_ALPHA_P="${PROGRESS_ALPHA_P:-0.45}"
PROGRESS_ALPHA_E="${PROGRESS_ALPHA_E:-0.05}"
PROGRESS_TURN_BUDGET="${PROGRESS_TURN_BUDGET:-45}"
PROGRESS_TURN_LAMBDA="${PROGRESS_TURN_LAMBDA:-0.30}"
PROGRESS_TURN_CLIP="${PROGRESS_TURN_CLIP:-2.0}"

MASTER_PORT="${MASTER_PORT:-29555}"
TRAIN_MODEL_PATH="${TRAIN_MODEL_PATH:?TRAIN_MODEL_PATH (BF16 Hugging Face checkpoint the trainer starts from) is required}"
TORCHRUN="${TORCHRUN:-torchrun}"
SIM_PYTHON="${SIM_PYTHON:-python3}"                  # Python with LIBERO/MuJoCo (train-hosted simulator pool + episodes)

case "${TRANSPORT}" in
  shared_fs|ssh) ;;
  *) echo "TRANSPORT must be shared_fs or ssh (got '${TRANSPORT}')" >&2; exit 2 ;;
esac

NODE_LOCAL_DIR="${NODE_LOCAL_DIR:-/tmp/simple_rua/${RUN_ID}}"
LOG_DIR="${RUN_ROOT}/logs/train_r${NODE_RANK}"
RUN_DIR="${RUN_ROOT}"
TRACE_DIR="${TRACE_DIR:-${RUN_ROOT}/traces}"
HANDSHAKE_DIR="${HANDSHAKE_DIR:-${RUN_ROOT}/handshake}"
FULL_CKPT_DIR="${FULL_CKPT_DIR:-${RUN_ROOT}/ckpts}"
if [[ "${TRANSPORT}" == "ssh" ]]; then
  SYNC_DIR="${SYNC_DIR:-${NODE_LOCAL_DIR}/sync}"
else
  SYNC_DIR="${SYNC_DIR:-${RUN_ROOT}/sync}"
fi
PID_DIR="${NODE_LOCAL_DIR}/pids_train_r${NODE_RANK}"
TRAIN_SIM_SOCK_DIR="${NODE_LOCAL_DIR}/sim_socks_train_r${NODE_RANK}"
TRAIN_EP_WORK_DIR="${NODE_LOCAL_DIR}/ep_work_train_r${NODE_RANK}"
# Shared read-only copy of the frozen 41 GiB per-layer embedding table for the local ranks (memory only;
# values unchanged). Point it at a RAM-backed (tmpfs) directory, as the release did; empty = every rank
# keeps its own copy (needs ~8 x 41 GiB host RAM).
PLE_CACHE_DIR="${PLE_CACHE_DIR-${NODE_LOCAL_DIR}/ple_cache}"

mkdir -p "${LOG_DIR}" "${RUN_DIR}/episodes" "${TRACE_DIR}/images" "${HANDSHAKE_DIR}" "${FULL_CKPT_DIR}" "${SYNC_DIR}" "${PID_DIR}"
if [[ "${NODE_RANK}" == "0" ]]; then
  if [[ "${PRESERVE_HANDSHAKE}" == "1" ]]; then
    rm -f "${HANDSHAKE_DIR}/actor_ready.json"
  else
    rm -rf "${HANDSHAKE_DIR:?}"/*
  fi
fi

log() { echo "[$(date '+%F %T')] [TRAIN-N${NODE_RANK}:${RUN_ID}@$(hostname -s 2>/dev/null || hostname)] $*"; }

# Canonical SGLang URL list (rollout master + every rollout worker)
declare -a ALL_SGLANG_URLS=()
for ((i=0; i<ROLLOUT_PER_NODE; i++)); do
  ALL_SGLANG_URLS+=("http://${ROLLOUT_MASTER_IP}:$((ROLLOUT_BASE_PORT + i))")
done
if [[ -n "${ROLLOUT_WORKER_IPS}" ]]; then
  IFS=',' read -r -a _WIPS <<< "${ROLLOUT_WORKER_IPS}"
  for wip in "${_WIPS[@]}"; do
    wip="${wip// /}"
    [[ -z "$wip" ]] && continue
    for ((i=0; i<ROLLOUT_PER_NODE; i++)); do
      ALL_SGLANG_URLS+=("http://${wip}:$((ROLLOUT_BASE_PORT + i))")
    done
  done
fi
SGLANG_BACKENDS="$(IFS=','; echo "${ALL_SGLANG_URLS[*]}")"

ACTOR_PID=""
TRAIN_SIM_PID=""
TRAIN_EPW_PID=""
TRAIN_SIM_WAIT_PID=""

descendants() {
  local p
  for p in $(pgrep -P "$1" 2>/dev/null || true); do
    echo "$p"
    descendants "$p"
  done
}

cleanup() {
  log "Shutting down train node ${NODE_RANK} (${RUN_ID})..."
  local -a all_pids=()
  local p
  for p in "${TRAIN_SIM_WAIT_PID}" "${TRAIN_EPW_PID}" "${TRAIN_SIM_PID}" "${ACTOR_PID}"; do
    [[ -z "$p" ]] && continue
    all_pids+=("$p")
    while read -r d; do [[ -n "$d" ]] && all_pids+=("$d"); done < <(descendants "$p")
  done
  for p in "${TRAIN_SIM_WAIT_PID}" "${TRAIN_EPW_PID}" "${TRAIN_SIM_PID}" "${ACTOR_PID}"; do
    [[ -n "$p" ]] && kill -TERM "$p" 2>/dev/null || true
  done
  sleep 2
  for p in "${all_pids[@]}"; do
    kill -KILL "$p" 2>/dev/null || true
  done
  rm -rf "${TRAIN_SIM_SOCK_DIR}" "${TRAIN_EP_WORK_DIR}" || true
  # The exported weights are node-local with ssh; on a shared filesystem only rank 0 owns them.
  if [[ "${TRANSPORT}" == "ssh" || "${NODE_RANK}" == "0" ]]; then
    rm -rf "${SYNC_DIR}" || true
  fi
}
trap cleanup EXIT INT TERM

heartbeat_seq() {
  "${SIM_PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("seq", ""))' "$1" 2>/dev/null || true
}

start_train_warm_sim_worker() {
  [[ "${TRAIN_SIM_WORKERS}" -gt 0 ]] || return 0
  mkdir -p "${TRAIN_SIM_SOCK_DIR}" "${TRAIN_EP_WORK_DIR}"
  rm -rf "${TRAIN_SIM_SOCK_DIR:?}"/*
  log "Launching nice=${TRAIN_SIM_NICE} train-hosted warm simulator pool (${TRAIN_SIM_WORKERS} workers) + episode worker (:${TRAIN_REMOTE_EP_PORT})..."
  local sim_log="${LOG_DIR}/train_warm_sim_pool.log"
  CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=1 \
  nice -n "${TRAIN_SIM_NICE}" \
  "${SIM_PYTHON}" -u -m simple_rua.envs.libero.warm_sim_pool \
    --num-workers "${TRAIN_SIM_WORKERS}" \
    --sock-dir "${TRAIN_SIM_SOCK_DIR}" \
    --lp-num-threads 1 \
    --max-episodes "${TRAIN_SIM_MAX_EPISODES}" \
    --idle-s 7200.0 \
    --status-file "${LOG_DIR}/train_warm_sim_pool.status.json" \
    --pid-file "${PID_DIR}/train_warm_sim_pool.pid" >"${sim_log}" 2>&1 </dev/null &
  TRAIN_SIM_PID=$!
  for ((wi=1; wi<=240; wi++)); do
    local nsocks
    nsocks="$(find "${TRAIN_SIM_SOCK_DIR}" -maxdepth 1 -name 'sim_w*.sock' 2>/dev/null | wc -l)"
    if [[ "$nsocks" -ge "${TRAIN_SIM_WORKERS}" ]]; then
      log "READY: train-hosted warm simulator pool (${nsocks}/${TRAIN_SIM_WORKERS}) in ${wi}s"
      break
    fi
    if ! kill -0 "${TRAIN_SIM_PID}" 2>/dev/null; then
      log "WARN: train-hosted warm simulator pool exited early (continuing training without it); tail:"
      tail -n 20 "${sim_log}" || true
      return 0
    fi
    sleep 1
  done
  local epw_log="${LOG_DIR}/train_ep_worker_daemon.log"
  CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=1 \
  nice -n "${TRAIN_SIM_NICE}" \
  "${SIM_PYTHON}" -u -m simple_rua.rl.rollout.ep_worker_daemon \
    --host 0.0.0.0 \
    --port "${TRAIN_REMOTE_EP_PORT}" \
    --sim-sock-dir "${TRAIN_SIM_SOCK_DIR}" \
    --work-root "${TRAIN_EP_WORK_DIR}" >"${epw_log}" 2>&1 </dev/null &
  TRAIN_EPW_PID=$!
  echo "${TRAIN_EPW_PID}" > "${PID_DIR}/train_ep_worker_daemon.pid"
  for ((wi=1; wi<=60; wi++)); do
    if curl -sf --max-time 2 "http://127.0.0.1:${TRAIN_REMOTE_EP_PORT}/health" >/dev/null 2>&1; then
      log "READY: train-hosted episode worker :${TRAIN_REMOTE_EP_PORT} in ${wi}s!"
      return 0
    fi
    sleep 1
  done
  log "WARN: train-hosted episode worker :${TRAIN_REMOTE_EP_PORT} slow to start (training unaffected)"
}

wait_url_ready() {
  local name="$1" url="$2" timeout_s="$3"
  for ((t=1; t<=timeout_s; t++)); do
    if curl -sf --max-time 2 "$url" >/dev/null 2>&1; then
      log "READY: ${name} in ${t}s"
      return 0
    fi
    sleep 1
  done
  log "FATAL: Timed out waiting for ${name} (${url})"
  exit 1
}

declare -a ACTOR_EXTRA_FLAGS=()
[[ -n "${ATTN_IMPL}" ]] && ACTOR_EXTRA_FLAGS+=(--attn-implementation "${ATTN_IMPL}")
[[ "${FAST_KERNELS}" == "1" ]] && ACTOR_EXTRA_FLAGS+=(--fast-kernels)
[[ "${SEQUENCE_PACKING}" == "1" ]] && ACTOR_EXTRA_FLAGS+=(--sequence-packing --pack-max-tokens "${PACK_MAX_TOKENS}")
[[ "${NO_LOSS_MASK_TRUNCATED_TURNS}" == "1" ]] && ACTOR_EXTRA_FLAGS+=(--no-loss-mask-truncated-turns)
[[ "${STRICT_ZERO_CENTER_TOKENS}" == "1" ]] && ACTOR_EXTRA_FLAGS+=(--strict-zero-center-tokens)
[[ "${FREEZE_ROUTER}" == "1" ]] && ACTOR_EXTRA_FLAGS+=(--freeze-router)
[[ "${FREEZE_ROUTER}" == "0" ]] && ACTOR_EXTRA_FLAGS+=(--unfreeze-router)
[[ "${FREEZE_VISUAL}" == "1" ]] && ACTOR_EXTRA_FLAGS+=(--freeze-visual)
[[ "${UNFREEZE_HYPER_CONNECTION}" == "1" ]] && ACTOR_EXTRA_FLAGS+=(--unfreeze-hyper-connection)
if [[ "${TRANSPORT}" == "ssh" ]]; then
  [[ -n "${TRAIN_WORKER_HOSTS}" ]] && ACTOR_EXTRA_FLAGS+=(--train-worker-hosts "${TRAIN_WORKER_HOSTS}")
  ACTOR_EXTRA_FLAGS+=(--remote-sync-hosts "${ROLLOUT_SYNC_HOSTS}")
fi

if [[ "${GRADED_REWARD}" == "1" ]]; then
  ACTOR_EXTRA_FLAGS+=(
    --graded-reward
    --partial-native-reward "${PARTIAL_NATIVE_REWARD}"
    --partial-subgoal-scale "${PARTIAL_SUBGOAL_SCALE}"
    --partial-held-reward "${PARTIAL_HELD_REWARD}"
    --finish-fp-penalty "${FINISH_FP_PENALTY}"
  )
fi
[[ "${NO_HELD_REWARD_ON_TURN_LIMIT}" == "1" ]] && ACTOR_EXTRA_FLAGS+=(--no-held-reward-on-turn-limit)
ACTOR_EXTRA_FLAGS+=(
  --zero-win-len-cap-tokens "${ZERO_WIN_LEN_CAP_TOKENS}"
  --finish-fp-turn-penalty "${FINISH_FP_TURN_PENALTY}"
  --empty-grasp-turn-penalty "${EMPTY_GRASP_TURN_PENALTY}"
  --grasp-slip-turn-penalty "${GRASP_SLIP_TURN_PENALTY}"
  --wrong-grasp-turn-penalty "${WRONG_GRASP_TURN_PENALTY}"
  --first-grasp-clean-bonus "${FIRST_GRASP_CLEAN_BONUS}"
  --short-circuit-turn-penalty "${SHORT_CIRCUIT_TURN_PENALTY}"
  --causal-prev-turn-frac "${CAUSAL_PREV_TURN_FRAC}"
  --clean-grasp-win-bonus "${CLEAN_GRASP_WIN_BONUS}"
  --visual-patch-lr-mult "${VISUAL_PATCH_LR_MULT}"
  --visual-early-lr-mult "${VISUAL_EARLY_LR_MULT}"
  --visual-upper-lr-mult "${VISUAL_UPPER_LR_MULT}"
)
if [[ "${PROGRESS_REWARD}" == "1" ]]; then
  ACTOR_EXTRA_FLAGS+=(
    --progress-reward
    --progress-alpha-p "${PROGRESS_ALPHA_P}"
    --progress-alpha-e "${PROGRESS_ALPHA_E}"
    --progress-turn-budget "${PROGRESS_TURN_BUDGET}"
    --progress-turn-lambda "${PROGRESS_TURN_LAMBDA}"
    --progress-turn-clip "${PROGRESS_TURN_CLIP}"
    --finish-fp-penalty "${FINISH_FP_PENALTY}"
  )
fi

if [[ -n "${RESUME_WEIGHTS_DIR}" ]]; then
  wait_url_ready "TITO-Proxy(${PROXY_URL})" "${PROXY_URL}/_tito/stats" 900
  ACTOR_EXTRA_FLAGS+=(--resume-weights-dir "${RESUME_WEIGHTS_DIR}")
  ACTOR_EXTRA_FLAGS+=(--resume-step "${RESUME_STEP}" --resume-warmup-steps "${RESUME_WARMUP_STEPS}")
fi
[[ "${SKIP_STARTUP_SYNC}" == "1" ]] && ACTOR_EXTRA_FLAGS+=(--skip-startup-sync)

ACTOR_LOG="${LOG_DIR}/fsdp2_actor.log"
log "Launching ${NNODES}x${NPROC_PER_NODE} FSDP2 trainer (node_rank=${NODE_RANK}, master=${TRAIN_MASTER_IP}:${MASTER_PORT}, transport=${TRANSPORT}, scope=${TRAIN_SCOPE}, opt=${OPTIMIZER_MODE}, lr=${LR}, beta2=${ADAM_BETA2}, variant=${RUPO_VARIANT})..."

# Network interfaces for NCCL/Gloo are taken from the caller's environment (NCCL_SOCKET_IFNAME,
# GLOO_SOCKET_IFNAME, NCCL_IB_HCA, ...); nothing cluster-specific is set here.
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}" \
OMP_NUM_THREADS=4 \
MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 \
TORCH_NUM_THREADS=4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"${TORCHRUN}" \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --rdzv_backend=static \
  --master_addr="${TRAIN_MASTER_IP}" \
  --master_port="${MASTER_PORT}" \
  --node_rank="${NODE_RANK}" \
  --module simple_rua.rl.actor.fsdp2_actor \
  --mode resident \
  --transport "${TRANSPORT}" \
  --rupo-variant "${RUPO_VARIANT}" \
  --model-path "${TRAIN_MODEL_PATH}" \
  --train-scope "${TRAIN_SCOPE}" \
  --optimizer-mode "${OPTIMIZER_MODE}" \
  --adam-beta2 "${ADAM_BETA2}" \
  --cpu-opt-threads "${CPU_OPT_THREADS}" \
  --router-lr-mult "${ROUTER_LR_MULT}" \
  --visual-lr-mult "${VISUAL_LR_MULT}" \
  --trace-dir "${TRACE_DIR}" \
  --handshake-dir "${HANDSHAKE_DIR}" \
  --poll-interval-s 0.5 \
  --resident-heartbeat-s 30.0 \
  --sync-dir "${SYNC_DIR}" \
  --keep-sync-dirs "${KEEP_SYNC_DIRS}" \
  --ple-shared-cache-dir "${PLE_CACHE_DIR}" \
  --remote-push-streams "${REMOTE_PUSH_STREAMS}" \
  --full-ckpt-dir "${FULL_CKPT_DIR}" \
  --save-ckpt-every "${SAVE_CKPT_EVERY}" \
  --sglang-backends "${SGLANG_BACKENDS}" \
  --proxy-url "${PROXY_URL}" \
  --admin-api-key "${SGLANG_ADMIN_KEY}" \
  --sync-mode retract \
  --max-seq-len "${MAX_SEQ_LEN}" \
  --load-workers "${LOAD_WORKERS}" \
  --cpu-offload-activations \
  --offload-seq-thresh "${OFFLOAD_SEQ_THRESH}" \
  --offload-mid-seq-thresh "${OFFLOAD_MID_SEQ_THRESH}" \
  --offload-mid-stride "${OFFLOAD_MID_STRIDE}" \
  --offload-layer-stride "${OFFLOAD_LAYER_STRIDE}" \
  --offload-full-seq-thresh "${OFFLOAD_FULL_SEQ_THRESH}" \
  --max-heavy-offload-ranks-per-slot "${MAX_HEAVY_OFFLOAD_RANKS_PER_SLOT}" \
  --ckpt-skip-every "${CKPT_SKIP_EVERY}" \
  --ckpt-skip-max-seq "${CKPT_SKIP_MAX_SEQ}" \
  --lr "${LR}" \
  --lr-min "${LR_MIN}" \
  --lr-schedule "${LR_SCHEDULE}" \
  --lr-warmup-steps "${LR_WARMUP_STEPS}" \
  --lr-decay-steps "${LR_DECAY_STEPS}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --max-grad-norm "${MAX_GRAD_NORM}" \
  --loss-mode "${LOSS_MODE}" \
  --icepop-high "${ICEPOP_HIGH}" \
  --agg group_balanced_token_sum \
  --adv-center group_loo \
  --eff-penalty-coef "${EFF_PENALTY_COEF}" \
  --eff-turn-min-tokens "${EFF_TURN_MIN_TOKENS}" \
  --eff-t2-turn-min-tokens "${EFF_T2_TURN_MIN_TOKENS}" \
  --kl-ref-coef "${KL_REF_COEF}" \
  --concise-win-bonus "${CONCISE_WIN_BONUS}" \
  --failure-len-weight-cap-ratio "${FAILURE_LEN_WEIGHT_CAP_RATIO}" \
  --explore-dv-protect-frac "${EXPLORE_DV_PROTECT_FRAC}" \
  --explore-dv-threshold "${EXPLORE_DV_THRESHOLD}" \
  --repeat-turn-penalty "${REPEAT_TURN_PENALTY}" \
  --action-token-weight "${ACTION_TOKEN_WEIGHT}" \
  --think-token-weight "${THINK_TOKEN_WEIGHT}" \
  --entropy-abs-thresh "${ENTROPY_ABS_THRESH}" \
  --entropy-rel-mult "${ENTROPY_REL_MULT}" \
  --entropy-consecutive-steps "${ENTROPY_CONSECUTIVE_STEPS}" \
  --entropy-lr-decay-factor "${ENTROPY_LR_DECAY_FACTOR}" \
  ${ACTOR_EXTRA_FLAGS[@]+"${ACTOR_EXTRA_FLAGS[@]}"} ${EXTRA_ACTOR_ARGS} >"${ACTOR_LOG}" 2>&1 </dev/null &
ACTOR_PID=$!
echo "$ACTOR_PID" > "${PID_DIR}/fsdp2_actor.pid"

ACTOR_READY_TIMEOUT_S="${ACTOR_READY_TIMEOUT_S:-1200}"
if [[ "${NODE_RANK}" == "0" ]]; then
  for ((i=1; i<=ACTOR_READY_TIMEOUT_S; i++)); do
    if [[ -f "${HANDSHAKE_DIR}/actor_ready.json" ]]; then
      log "READY: ${NNODES}x${NPROC_PER_NODE} FSDP2 trainer (scope=${TRAIN_SCOPE}) in ${i}s! Staying resident..."
      break
    fi
    if ! kill -0 "$ACTOR_PID" 2>/dev/null; then
      log "FATAL: FSDP2 trainer died before ready! Tail:"
      tail -n 60 "$ACTOR_LOG" || true
      exit 1
    fi
    sleep 1
  done
  [[ -f "${HANDSHAKE_DIR}/actor_ready.json" ]] || { log "FATAL: trainer ready timeout (${ACTOR_READY_TIMEOUT_S}s)"; tail -n 40 "$ACTOR_LOG" || true; exit 1; }
  start_train_warm_sim_worker
elif [[ "${TRAIN_SIM_WORKERS}" -gt 0 ]]; then
  # Other train nodes: wait until rank 0 writes actor_ready.json (FSDP2 sharding done) before starting simulators.
  (
    first_seq=""
    for ((wi=1; wi<=ACTOR_READY_TIMEOUT_S; wi+=3)); do
      kill -0 "${ACTOR_PID}" 2>/dev/null || exit 0
      ready=0
      if [[ "${TRANSPORT}" == "ssh" ]]; then
        if ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=5 "${TRAIN_MASTER_IP}" "test -f '${HANDSHAKE_DIR}/actor_ready.json'" 2>/dev/null; then
          ready=1
        fi
      elif [[ -f "${HANDSHAKE_DIR}/actor_ready.json" ]]; then
        # Shared folder: ignore a leftover actor_ready.json whose heartbeat is not advancing.
        if [[ ! -f "${HANDSHAKE_DIR}/actor_heartbeat.json" ]]; then
          ready=1
        else
          cur_seq="$(heartbeat_seq "${HANDSHAKE_DIR}/actor_heartbeat.json")"
          if [[ -z "${first_seq}" ]]; then
            first_seq="${cur_seq:-?}"
          elif [[ -n "${cur_seq}" && "${cur_seq}" != "${first_seq}" ]]; then
            ready=1
          fi
        fi
      else
        first_seq=""
      fi
      if [[ "${ready}" == "1" ]]; then
        start_train_warm_sim_worker
        wait || true
        exit 0
      fi
      sleep 3
    done
  ) &
  TRAIN_SIM_WAIT_PID=$!
fi

wait "$ACTOR_PID"
