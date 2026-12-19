#!/usr/bin/env bash
# RUPO training: one rollout node.
#   ROLLOUT_ROLE=worker: N x SGLang (one per GPU, 0.0.0.0:LOCAL_ROLLOUT_BASE_PORT+i) + warm simulator pool
#                        + HTTP episode worker daemon (:REMOTE_EP_WORKER_PORT)
#   ROLLOUT_ROLE=master: N x SGLang + warm simulator pool + sharded TITO proxy (one shard per rollout node)
#                        + async RL orchestrator
# Start every rollout worker, then the rollout master, then the train nodes (scripts/train/train_node.sh).
#
# Every training/rollout knob is read from an environment variable; `python -m simple_rua.rl.config`
# exports the fully resolved values of each stage of the release recipe (configs/rupo.yaml). The
# defaults below are NOT the recipe: start nodes through scripts/train/train.sh or run_release_recipe.sh.
#
# Paths (RUN_ROOT must be the same absolute path on every node):
#   TRANSPORT=shared_fs (default): RUN_ROOT is on a filesystem mounted by every node (traces, episodes,
#       handshake, exported weights in SYNC_DIR=${RUN_ROOT}/sync).
#   TRANSPORT=ssh: no shared filesystem; the orchestrator copies step inputs to the trainer over ssh and the
#       trainer streams exported weights to SYNC_DIR on every rollout node (default: node-local
#       ${NODE_LOCAL_DIR}/sync; any node-local path, e.g. a tmpfs, that is identical on all nodes).
#   NODE_LOCAL_DIR (default /tmp/simple_rua/${RUN_ID}) holds sockets, PID files and per-node scratch.
set -euo pipefail
ulimit -n 65536 2>/dev/null || true
ulimit -c 0 2>/dev/null || true

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export NO_PROXY="*" no_proxy="*"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
USER_PYTHONPATH="${PYTHONPATH:-}"
export PYTHONPATH="${REPO_ROOT}/src${USER_PYTHONPATH:+:${USER_PYTHONPATH}}"

RUN_ID="${RUN_ID:?RUN_ID is required}"
RUN_ROOT="${RUN_ROOT:?RUN_ROOT (run directory, same path on every node) is required}"
TRANSPORT="${TRANSPORT:-shared_fs}"                  # shared_fs | ssh
ROLLOUT_ROLE="${ROLLOUT_ROLE:-master}"                # master | worker
ROLLOUT_MASTER_IP="${ROLLOUT_MASTER_IP:?ROLLOUT_MASTER_IP (address of the rollout master node) is required}"
ROLLOUT_WORKER_IP="${ROLLOUT_WORKER_IP:-}"            # Single worker address (backwards compat)
ROLLOUT_WORKER_IPS="${ROLLOUT_WORKER_IPS:-${ROLLOUT_WORKER_IP}}"  # Comma-separated rollout worker addresses
TRAIN_MASTER_HOST="${TRAIN_MASTER_HOST:-}"            # ssh transport only: ssh target of train node rank 0
EXTERNAL_SAM3_URLS="${EXTERNAL_SAM3_URLS:-${SIMPLE_RUA_SAM3_URL:-}}"  # Required for master role (comma-separated)
SGLANG_ADMIN_KEY="${SIMPLE_RUA_SGLANG_ADMIN_KEY:?SIMPLE_RUA_SGLANG_ADMIN_KEY (shared secret for SGLang admin endpoints) is required}"

LOCAL_ROLLOUT_BASE_PORT="${LOCAL_ROLLOUT_BASE_PORT:-18900}"
ROLLOUT_PER_NODE="${ROLLOUT_PER_NODE:-8}"
PROXY_PORT="${PROXY_PORT:-18970}"
REMOTE_EP_WORKER_PORT="${REMOTE_EP_WORKER_PORT:-18980}"
ENABLE_REMOTE_EP_WORKER="${ENABLE_REMOTE_EP_WORKER:-1}"
EXTRA_REMOTE_EP_WORKERS="${EXTRA_REMOTE_EP_WORKERS:-}"   # Optional comma-separated extra episode workers (e.g. train nodes http://<train0>:18980,...)
SHARED_PLE_SHM="${SHARED_PLE_SHM:-1}"
CPU_MM_PREPROCESS="${CPU_MM_PREPROCESS:-1}"
# MM_SERVING_OPTS=0 reproduces the SGLang command of stages A and B, which predates the multimodal serving
# options (no --mm-* flags, no --trust-mm-content-hashes, no --mm-feature-transport, no --nccl-port, and no
# SGLANG_H6_SHARED_PLE_SHM / SGLANG_H6_CPU_MM_PREPROCESS / SGLANG_H6_PLE_MODEL_PATH in the environment;
# these three names are read by the Qwen4 SGLang build of the training run, so they keep its spelling).
MM_SERVING_OPTS="${MM_SERVING_OPTS:-1}"
PROXY_URL="http://${ROLLOUT_MASTER_IP}:${PROXY_PORT}"

DURATION_S="${DURATION_S:-604800}"
TOP_LOGPROBS="${TOP_LOGPROBS:-8}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_e4m3}"
QSA_INDEXER_DTYPE="${QSA_INDEXER_DTYPE:-bfloat16}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.87}"
MAMBA_MEM_RATIO="${MAMBA_MEM_RATIO:-0.75}"
SPEC_ALGO="${SPEC_ALGO:-NEXTN}"
SPEC_NUM_STEPS="${SPEC_NUM_STEPS:-1}"
SPEC_EAGLE_TOPK="${SPEC_EAGLE_TOPK:-1}"
SPEC_NUM_DRAFT_TOKENS="${SPEC_NUM_DRAFT_TOKENS:-2}"
SGLANG_LOG_LEVEL="${SGLANG_LOG_LEVEL:-warning}"
MM_PREPROCESS_CACHE_MB="${MM_PREPROCESS_CACHE_MB:-4096}"
MM_PROCESSOR_WORKERS="${MM_PROCESSOR_WORKERS:-4}"
MM_IO_WORKERS="${MM_IO_WORKERS:-16}"
SGLANG_EXTRA_ARGS="${SGLANG_EXTRA_ARGS:-}"

# Rollout scale (per node: SIM_WORKERS warm simulators; CONCURRENCY = episodes in flight over all nodes)
SIM_WORKERS="${SIM_WORKERS:-80}"
SIM_MAX_EPISODES="${SIM_MAX_EPISODES:-100}"
CONCURRENCY="${CONCURRENCY:-256}"
TARGET_GROUPS="${TARGET_GROUPS:-20}"
SUPPLY_BATCHES="${SUPPLY_BATCHES:-1.6}"
SUPPLY_CAP="${SUPPLY_CAP:-32}"
SUPPLY_CAP_MODE="${SUPPLY_CAP_MODE:-work}"
MIN_WORKER_FILL="${MIN_WORKER_FILL:-0.65}"
MAX_POLICY_LAG="${MAX_POLICY_LAG:-5}"
EPISODE_TIMEOUT_S="${EPISODE_TIMEOUT_S:-1800}"
TRAIN_STEP_TIMEOUT_S="${TRAIN_STEP_TIMEOUT_S:-3600}"
MAX_TURNS="${MAX_TURNS:-54}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
MAX_IMAGES="${MAX_IMAGES:-64}"
EFFORT="${EFFORT:-xhigh}"
TURN1_MAX_TOKENS="${TURN1_MAX_TOKENS:-16384}"
TURN2_MAX_TOKENS="${TURN2_MAX_TOKENS:-8192}"
EPISODE_MAX_COMP_TOKENS="${EPISODE_MAX_COMP_TOKENS:-65536}"
CONTEXT_BUDGET="${CONTEXT_BUDGET:-102000}"
CONTEXT_RESERVE="${CONTEXT_RESERVE:-0}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-0}"
PROXY_MAX_STATE_MB="${PROXY_MAX_STATE_MB:-1024}"
PROXY_EP_TTL="${PROXY_EP_TTL:-3600.0}"
EPISODE_MODULE="${EPISODE_MODULE:-simple_rua.harness.episode}"
RUPO_VARIANT="${RUPO_VARIANT:-stage_c}"              # reward/advantage variant: stage_ab (stages A, B) | stage_c (stage C)
EXTRA_EPISODE_ARGS="${EXTRA_EPISODE_ARGS:-}"
SENSOR_MODE="${SENSOR_MODE:-R}"
NO_WRIST_D405="${NO_WRIST_D405:-0}"
POOL_MANIFEST="${POOL_MANIFEST:-${REPO_ROOT}/configs/train_pool_libero40.json}"

TIERED_BUDGET="${TIERED_BUDGET:-1}"
BUDGET_STD_COMP_TOKENS="${BUDGET_STD_COMP_TOKENS:-65536}"
BUDGET_STD_MAX_TURNS="${BUDGET_STD_MAX_TURNS:-54}"
BUDGET_STD_TIMEOUT_S="${BUDGET_STD_TIMEOUT_S:-1800}"
BUDGET_DEEP_COMP_TOKENS="${BUDGET_DEEP_COMP_TOKENS:-84000}"
BUDGET_DEEP_MAX_TURNS="${BUDGET_DEEP_MAX_TURNS:-70}"
BUDGET_DEEP_TIMEOUT_S="${BUDGET_DEEP_TIMEOUT_S:-2100}"
BUDGET_UNSEEN_DEEP_SLOTS="${BUDGET_UNSEEN_DEEP_SLOTS:-0}"
BUDGET_DEEP_SUITES="${BUDGET_DEEP_SUITES:-libero_10}"
ICEPOP_HIGH="${ICEPOP_HIGH:-2.0}"
NO_LOSS_MASK_TRUNCATED_TURNS="${NO_LOSS_MASK_TRUNCATED_TURNS:-1}"
SYNC_RETRY_MAX_ATTEMPTS="${SYNC_RETRY_MAX_ATTEMPTS:-2}"
PARITY_EPISODES="${PARITY_EPISODES:-4}"
RESUME_STEP="${RESUME_STEP:-0}"
SUITE_PRIORITY_MULT="${SUITE_PRIORITY_MULT:-libero_10=1.8,libero_spatial=1.4}"
GRESO_MAX_L10_FRAC="${GRESO_MAX_L10_FRAC:-0.35}"
EXTRA_ORCH_ARGS="${EXTRA_ORCH_ARGS:-}"

# Reward shaping & progress reward
GRADED_REWARD="${GRADED_REWARD:-1}"
PARTIAL_NATIVE_REWARD="${PARTIAL_NATIVE_REWARD:-0.60}"
PARTIAL_SUBGOAL_SCALE="${PARTIAL_SUBGOAL_SCALE:-0.35}"
PARTIAL_HELD_REWARD="${PARTIAL_HELD_REWARD:-0.05}"
FINISH_FP_PENALTY="${FINISH_FP_PENALTY:--0.10}"
NO_HELD_REWARD_ON_TURN_LIMIT="${NO_HELD_REWARD_ON_TURN_LIMIT:-1}"
PROGRESS_REWARD="${PROGRESS_REWARD:-0}"
PROGRESS_ALPHA_P="${PROGRESS_ALPHA_P:-0.45}"
PROGRESS_ALPHA_E="${PROGRESS_ALPHA_E:-0.05}"
PROGRESS_TURN_BUDGET="${PROGRESS_TURN_BUDGET:-45}"
PROGRESS_TURN_LAMBDA="${PROGRESS_TURN_LAMBDA:-0.30}"
PROGRESS_TURN_CLIP="${PROGRESS_TURN_CLIP:-2.0}"
ACTION_TOKEN_WEIGHT="${ACTION_TOKEN_WEIGHT:-1.0}"
THINK_TOKEN_WEIGHT="${THINK_TOKEN_WEIGHT:-1.0}"

TRAIN_MODEL_PATH="${TRAIN_MODEL_PATH:?TRAIN_MODEL_PATH (BF16 Hugging Face checkpoint; tokenizer/processor of the proxy) is required}"
ROLLOUT_MODEL_PATH="${ROLLOUT_MODEL_PATH:?ROLLOUT_MODEL_PATH (rollout checkpoint served by SGLang) is required}"
SGLANG_PYTHON="${SGLANG_PYTHON:-python3}"            # Python with the Qwen4-capable SGLang build (servers, proxy, orchestrator)
SIM_PYTHON="${SIM_PYTHON:-python3}"                  # Python with LIBERO/MuJoCo (simulator pool, episodes, episode daemon)
SGLANG_PATCH_DIR="${SGLANG_PATCH_DIR:-${REPO_ROOT}/src/simple_rua/rl/sglang_patches}"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-}"
LIBERO_PRO_ASSET_PATH="${LIBERO_PRO_ASSET_PATH:-}"

NODE_LOCAL_DIR="${NODE_LOCAL_DIR:-/tmp/simple_rua/${RUN_ID}}"
NODE_TAG="$(hostname -s 2>/dev/null || hostname)"
LOG_DIR="${RUN_ROOT}/logs/roll_${ROLLOUT_ROLE}_${NODE_TAG}"
RUN_DIR="${RUN_ROOT}"
TRACE_DIR="${TRACE_DIR:-${RUN_ROOT}/traces}"
HANDSHAKE_DIR="${HANDSHAKE_DIR:-${RUN_ROOT}/handshake}"
SIM_SOCK_DIR="${SIM_SOCK_DIR:-${NODE_LOCAL_DIR}/sim_socks_roll}"
if [[ "${TRANSPORT}" == "ssh" ]]; then
  SYNC_DIR="${SYNC_DIR:-${NODE_LOCAL_DIR}/sync}"
else
  SYNC_DIR="${SYNC_DIR:-${RUN_ROOT}/sync}"
fi
PID_DIR="${NODE_LOCAL_DIR}/pids_roll_${ROLLOUT_ROLE}"
EP_WORK_DIR="${NODE_LOCAL_DIR}/ep_work_roll"

case "${TRANSPORT}" in
  shared_fs|ssh) ;;
  *) echo "TRANSPORT must be shared_fs or ssh (got '${TRANSPORT}')" >&2; exit 2 ;;
esac

CLEAN_FRESH="${CLEAN_FRESH:-1}"
mkdir -p "${LOG_DIR}" "${SYNC_DIR}" "${PID_DIR}" "${RUN_DIR}" "${SIM_SOCK_DIR}"
rm -rf "${SIM_SOCK_DIR:?}"/*
if [[ "${ROLLOUT_ROLE}" == "master" ]]; then
  mkdir -p "${TRACE_DIR}" "${HANDSHAKE_DIR}"
  if [[ "${TRANSPORT}" == "ssh" ]]; then
    rm -rf "${HANDSHAKE_DIR:?}"/*
  else
    # Shared handshake folder: train node rank 0 owns actor_ready.json / actor_heartbeat.json.
    rm -f "${HANDSHAKE_DIR:?}"/step_*.json
  fi
  if [[ "${CLEAN_FRESH}" == "1" ]]; then
    rm -rf "${TRACE_DIR:?}/episodes" "${RUN_DIR:?}/episodes"
    rm -f "${TRACE_DIR:?}"/*.jsonl
    mkdir -p "${TRACE_DIR}/episodes" "${RUN_DIR}/episodes"
    if [[ "${TRANSPORT}" == "ssh" && -n "${TRAIN_MASTER_HOST}" ]]; then
      ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=10 "${TRAIN_MASTER_HOST}" \
        "rm -f '${HANDSHAKE_DIR}'/step_*.json '${TRACE_DIR}'/episodes/* '${TRACE_DIR}'/*.jsonl" 2>/dev/null || true
    fi
  fi
fi

log() { echo "[$(date '+%F %T')] [ROLLOUT-${ROLLOUT_ROLE^^}:${RUN_ID}@${NODE_TAG}] $*"; }

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
declare -a CHILD_PIDS=()

descendants() {
  local p
  for p in $(pgrep -P "$1" 2>/dev/null || true); do
    echo "$p"
    descendants "$p"
  done
}

cleanup() {
  log "Shutting down Rollout ${ROLLOUT_ROLE} (${RUN_ID})..."
  local -a all_pids=()
  local pid
  for pid in "${CHILD_PIDS[@]}"; do
    all_pids+=("$pid")
    while read -r d; do [[ -n "$d" ]] && all_pids+=("$d"); done < <(descendants "$pid")
  done
  for pid in "${CHILD_PIDS[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in "${all_pids[@]}"; do
    kill -KILL "$pid" 2>/dev/null || true
  done
  rm -rf "${SIM_SOCK_DIR}" "${EP_WORK_DIR}" || true
  if [[ "${TRANSPORT}" == "ssh" ]]; then
    rm -rf "${SYNC_DIR}" || true
  fi
}
trap cleanup EXIT INT TERM

wait_url_ready() {
  local name="$1" url="$2" pid="$3" timeout_s="$4" logf="$5"
  for ((t=1; t<=timeout_s; t++)); do
    if curl -sf --max-time 2 "$url" >/dev/null 2>&1; then
      log "READY: ${name} in ${t}s"
      return 0
    fi
    if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
      log "FATAL: ${name} (PID=${pid}) died early! Tail:"
      [[ -n "$logf" && -f "$logf" ]] && tail -n 30 "$logf" || true
      exit 1
    fi
    sleep 1
  done
  log "FATAL: Timed out waiting for ${name} (${url})"
  [[ -n "$logf" && -f "$logf" ]] && tail -n 30 "$logf" || true
  exit 1
}

start_warm_sim_pool() {
  log "Launching warm simulator pool (${SIM_WORKERS} workers)..."
  SIM_LOG="${LOG_DIR}/warm_sim_pool.log"
  CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=1 \
  "${SIM_PYTHON}" -u -m simple_rua.envs.libero.warm_sim_pool \
    --num-workers "${SIM_WORKERS}" \
    --sock-dir "${SIM_SOCK_DIR}" \
    --lp-num-threads 1 \
    --max-episodes "${SIM_MAX_EPISODES}" \
    --idle-s 7200.0 \
    --status-file "${LOG_DIR}/warm_sim_pool.status.json" \
    --pid-file "${PID_DIR}/warm_sim_pool.pid" >"${SIM_LOG}" 2>&1 </dev/null &
  SIM_PID=$!
  CHILD_PIDS+=("$SIM_PID")
}

wait_warm_sim_pool() {
  for ((i=1; i<=300; i++)); do
    n_socks="$(find "${SIM_SOCK_DIR}" -maxdepth 1 -name 'sim_w*.sock' 2>/dev/null | wc -l)"
    if [[ "$n_socks" -ge "$SIM_WORKERS" ]]; then
      log "READY: warm simulator pool (${n_socks}/${SIM_WORKERS}) in ${i}s"
      break
    fi
    if ! kill -0 "$SIM_PID" 2>/dev/null; then
      log "FATAL: warm simulator pool died!"
      tail -n 30 "$SIM_LOG" || true
      exit 1
    fi
    sleep 1
  done
}

# 1. Start one SGLang server per local GPU bound to 0.0.0.0:LOCAL_ROLLOUT_BASE_PORT+i
declare -a SPEC_ARGS=()
if [[ -n "${SPEC_ALGO}" && "${SPEC_ALGO}" != "none" ]]; then
  SPEC_ARGS=(
    --speculative-algorithm "${SPEC_ALGO}"
    --speculative-num-steps "${SPEC_NUM_STEPS}"
    --speculative-eagle-topk "${SPEC_EAGLE_TOPK}"
    --speculative-num-draft-tokens "${SPEC_NUM_DRAFT_TOKENS}"
  )
fi
declare -a LOCAL_SGLANG_PORTS=()
declare -a LOCAL_SGLANG_PIDS=()
for idx in "${!GPUS[@]}"; do
  LOCAL_SGLANG_PORTS+=("$((LOCAL_ROLLOUT_BASE_PORT + idx))")
done
log "Launching ${#GPUS[@]}x SGLang on GPUs [${GPUS[*]}] ports ${LOCAL_SGLANG_PORTS[*]}..."
for idx in "${!GPUS[@]}"; do
  gpu="${GPUS[$idx]}"
  port="${LOCAL_SGLANG_PORTS[$idx]}"
  nccl_port="$((24200 + idx * 10))"
  sgl_log="${LOG_DIR}/sglang_${port}_gpu${gpu}.log"
  declare -a MM_ARGS=()
  declare -a MM_ENV=()
  declare -a NCCL_PORT_ARGS=()
  if [[ "${MM_SERVING_OPTS}" == "1" ]]; then
    NCCL_PORT_ARGS=(--nccl-port "${nccl_port}")
    MM_ARGS=(
      --mm-preprocess-cache-size-mb "${MM_PREPROCESS_CACHE_MB}"
      --trust-mm-content-hashes
      --mm-processor-worker-num "${MM_PROCESSOR_WORKERS}"
      --mm-io-worker-num "${MM_IO_WORKERS}"
    )
    if [[ "${CPU_MM_PREPROCESS}" == "1" ]]; then
      MM_ARGS+=(--mm-feature-transport cpu)
    fi
    MM_ENV=(
      "SGLANG_H6_SHARED_PLE_SHM=${SHARED_PLE_SHM}"
      "SGLANG_H6_CPU_MM_PREPROCESS=${CPU_MM_PREPROCESS}"
      "SGLANG_H6_PLE_MODEL_PATH=${ROLLOUT_MODEL_PATH}"
    )
  fi
  # shellcheck disable=SC2086
  env \
  CUDA_VISIBLE_DEVICES="${gpu}" \
  PYTHONPATH="${SGLANG_PATCH_DIR}${USER_PYTHONPATH:+:${USER_PYTHONPATH}}" \
  SIMPLE_RUA_MM_PREFIX_SHARE=1 \
  SIMPLE_RUA_KEEP_PLE_BF16=1 \
  SIMPLE_RUA_FP8_RELOAD_SAFE=1 \
  ${MM_ENV[@]+"${MM_ENV[@]}"} \
  SGLANG_VLM_CACHE_SIZE_MB=0 \
  "${SGLANG_PYTHON}" -B -u -m sglang.launch_server \
    --model-path "${ROLLOUT_MODEL_PATH}" \
    --served-model-name qwen4-35b-a3b \
    --trust-remote-code \
    --tp 1 \
    --context-length 131072 \
    --mem-fraction-static "${MEM_FRACTION_STATIC}" \
    --kv-cache-dtype "${KV_CACHE_DTYPE}" \
    --qsa-indexer-dtype "${QSA_INDEXER_DTYPE}" \
    --mamba-ssm-dtype float32 \
    --mamba-full-memory-ratio "${MAMBA_MEM_RATIO}" \
    --enable-deterministic-inference \
    --linear-attn-prefill-backend triton \
    --linear-attn-decode-backend triton \
    --reasoning-parser qwen4 \
    --tool-call-parser qwen4 \
    --enable-metrics \
    --admin-api-key "${SGLANG_ADMIN_KEY}" \
    --log-level "${SGLANG_LOG_LEVEL}" \
    ${MM_ARGS[@]+"${MM_ARGS[@]}"} \
    --host 0.0.0.0 \
    --port "${port}" \
    ${NCCL_PORT_ARGS[@]+"${NCCL_PORT_ARGS[@]}"} \
    ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} ${SGLANG_EXTRA_ARGS} >"${sgl_log}" 2>&1 </dev/null &
  pid=$!
  echo "$pid" > "${PID_DIR}/sglang_${port}.pid"
  LOCAL_SGLANG_PIDS+=("$pid")
  CHILD_PIDS+=("$pid")
  sleep 0.3
done

for idx in "${!LOCAL_SGLANG_PORTS[@]}"; do
  port="${LOCAL_SGLANG_PORTS[$idx]}"
  wait_url_ready "Local-SGLang:${port}" "http://127.0.0.1:${port}/health" "${LOCAL_SGLANG_PIDS[$idx]}" 660 "${LOG_DIR}/sglang_${port}_gpu${GPUS[$idx]}.log"
done

# Worker role: also launch a local warm simulator pool + HTTP episode worker daemon so that episodes
# are spread over the rollout nodes.
if [[ "${ROLLOUT_ROLE}" == "worker" ]]; then
  if [[ "${ENABLE_REMOTE_EP_WORKER}" == "1" ]]; then
    start_warm_sim_pool
    wait_warm_sim_pool
    EPW_LOG="${LOG_DIR}/ep_worker_daemon.log"
    CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=1 \
    "${SIM_PYTHON}" -u -m simple_rua.rl.rollout.ep_worker_daemon \
      --host 0.0.0.0 \
      --port "${REMOTE_EP_WORKER_PORT}" \
      --sim-sock-dir "${SIM_SOCK_DIR}" \
      --work-root "${EP_WORK_DIR}" >"${EPW_LOG}" 2>&1 </dev/null &
    EPW_PID=$!
    echo "$EPW_PID" > "${PID_DIR}/ep_worker_daemon.pid"
    CHILD_PIDS+=("$EPW_PID")
    wait_url_ready "Ep-Worker-Daemon:${REMOTE_EP_WORKER_PORT}" "http://127.0.0.1:${REMOTE_EP_WORKER_PORT}/health" "$EPW_PID" 60 "$EPW_LOG"
  fi
  log "ALL ${#LOCAL_SGLANG_PORTS[@]}x SGLang worker backends + episode worker READY! Staying resident..."
  wait
  exit 0
fi

# === MASTER ROLE ONLY ===
: "${EXTERNAL_SAM3_URLS:?EXTERNAL_SAM3_URLS (or SIMPLE_RUA_SAM3_URL) is required for master role}"
if [[ "${TRANSPORT}" == "ssh" ]]; then
  : "${TRAIN_MASTER_HOST:?TRAIN_MASTER_HOST (ssh target of train node rank 0) is required for TRANSPORT=ssh}"
fi

# Build canonical backend list (master node first, then every worker node)
declare -a ALL_SGLANG_URLS=()
declare -a REMOTE_SGLANG_URLS=()
declare -a WORKER_IP_ARR=()
for ((i=0; i<ROLLOUT_PER_NODE; i++)); do
  ALL_SGLANG_URLS+=("http://${ROLLOUT_MASTER_IP}:$((LOCAL_ROLLOUT_BASE_PORT + i))")
done
if [[ -n "${ROLLOUT_WORKER_IPS}" ]]; then
  IFS=',' read -r -a WORKER_IP_ARR <<< "${ROLLOUT_WORKER_IPS}"
  for wip in "${WORKER_IP_ARR[@]}"; do
    wip="${wip// /}"
    [[ -z "$wip" ]] && continue
    for ((i=0; i<ROLLOUT_PER_NODE; i++)); do
      u="http://${wip}:$((LOCAL_ROLLOUT_BASE_PORT + i))"
      REMOTE_SGLANG_URLS+=("$u")
      ALL_SGLANG_URLS+=("$u")
    done
  done
fi
SGLANG_BACKENDS="$(IFS=','; echo "${ALL_SGLANG_URLS[*]}")"

# 2. Start the CPU (OSMesa) warm simulator pool on the rollout master
start_warm_sim_pool

# 3. Wait for SAM3, the worker nodes' SGLang servers and episode daemons, and the warm simulator pool
IFS=',' read -r -a SAM3_ARR <<< "${EXTERNAL_SAM3_URLS}"
for su in "${SAM3_ARR[@]}"; do
  wait_url_ready "SAM3(${su})" "${su}/health" "" 120 ""
done
for ru in "${REMOTE_SGLANG_URLS[@]}"; do
  wait_url_ready "Rollout-Worker-SGLang(${ru})" "${ru}/health" "" 720 ""
done
REMOTE_EP_WORKERS_CSV=""
if [[ "${#WORKER_IP_ARR[@]}" -gt 0 && "${ENABLE_REMOTE_EP_WORKER}" == "1" ]]; then
  declare -a REMOTE_EP_URLS=()
  for wip in "${WORKER_IP_ARR[@]}"; do
    wip="${wip// /}"
    [[ -z "$wip" ]] && continue
    u="http://${wip}:${REMOTE_EP_WORKER_PORT}"
    wait_url_ready "Rollout-Worker-EpDaemon(${u})" "${u}/health" "" 420 ""
    REMOTE_EP_URLS+=("$u")
  done
  REMOTE_EP_WORKERS_CSV="$(IFS=','; echo "${REMOTE_EP_URLS[*]}")"
fi
wait_warm_sim_pool

# 4. Launch the sharded TITO proxy (one process per rollout node's SGLang servers).
# Prevents single-GIL saturation and pins OpenMP/BLAS/Rayon/Tokenizers to 1 thread.
# Shard 0 (:PROXY_PORT) fans out /_tito/set_policy_version synchronously to sibling shards via --peer-proxies.
declare -a NODE_IPS=("${ROLLOUT_MASTER_IP}")
for wip in "${WORKER_IP_ARR[@]}"; do
  wip="${wip// /}"
  [[ -n "$wip" ]] && NODE_IPS+=("$wip")
done
N_PROXY_SHARDS="${#NODE_IPS[@]}"
declare -a PROXY_URL_LIST=()
declare -a PEER_PROXY_URLS=()
for ((si=0; si<N_PROXY_SHARDS; si++)); do
  sp=$((PROXY_PORT + si))
  PROXY_URL_LIST+=("http://${ROLLOUT_MASTER_IP}:${sp}")
  if [[ "$si" -gt 0 ]]; then
    PEER_PROXY_URLS+=("http://127.0.0.1:${sp}")
  fi
done
PROXY_URLS="$(IFS=','; echo "${PROXY_URL_LIST[*]}")"
PEER_PROXIES_CSV="$(IFS=','; echo "${PEER_PROXY_URLS[*]}")"

log "Launching ${N_PROXY_SHARDS}x sharded TITO proxies (${PROXY_URLS}) -> ${#ALL_SGLANG_URLS[@]} backends..."
declare -a PROXY_PIDS=()
for ((si=0; si<N_PROXY_SHARDS; si++)); do
  sp=$((PROXY_PORT + si))
  nip="${NODE_IPS[$si]}"
  declare -a SHARD_BACKENDS=()
  for ((gi=0; gi<ROLLOUT_PER_NODE; gi++)); do
    SHARD_BACKENDS+=("http://${nip}:$((LOCAL_ROLLOUT_BASE_PORT + gi))")
  done
  SHARD_BACKENDS_CSV="$(IFS=','; echo "${SHARD_BACKENDS[*]}")"
  SHARD_LOG="${LOG_DIR}/tito_proxy_shard${si}_${sp}.log"
  [[ "$si" -eq 0 ]] && SHARD_LOG="${LOG_DIR}/tito_proxy.log"
  declare -a PEER_FLAG=()
  if [[ "$si" -eq 0 && -n "${PEER_PROXIES_CSV}" ]]; then
    PEER_FLAG=(--peer-proxies "${PEER_PROXIES_CSV}")
  fi
  CUDA_VISIBLE_DEVICES="" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  RAYON_NUM_THREADS=1 TORCH_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  "${SGLANG_PYTHON}" -u -m simple_rua.rl.rollout.tito_proxy \
    --host 0.0.0.0 \
    --port "${sp}" \
    --backends "${SHARD_BACKENDS_CSV}" \
    --model-path "${TRAIN_MODEL_PATH}" \
    --trace-dir "${TRACE_DIR}" \
    --context-length 131072 \
    --generate-input-mode collapsed_ids \
    --top-logprobs-num "${TOP_LOGPROBS}" \
    --turn1-max-tokens "${TURN1_MAX_TOKENS}" \
    --turn2-max-tokens "${TURN2_MAX_TOKENS}" \
    --episode-max-comp-tokens "${EPISODE_MAX_COMP_TOKENS}" \
    --max-state-mb "${PROXY_MAX_STATE_MB}" \
    --ep-ttl "${PROXY_EP_TTL}" \
    --admin-api-key "${SGLANG_ADMIN_KEY}" \
    ${PEER_FLAG[@]+"${PEER_FLAG[@]}"} >"${SHARD_LOG}" 2>&1 </dev/null &
  ppid=$!
  echo "$ppid" > "${PID_DIR}/tito_proxy_${sp}.pid"
  PROXY_PIDS+=("$ppid")
  CHILD_PIDS+=("$ppid")
done
for ((si=0; si<N_PROXY_SHARDS; si++)); do
  sp=$((PROXY_PORT + si))
  SHARD_LOG="${LOG_DIR}/tito_proxy_shard${si}_${sp}.log"
  [[ "$si" -eq 0 ]] && SHARD_LOG="${LOG_DIR}/tito_proxy.log"
  wait_url_ready "TITO-Proxy-Shard${si}:${sp}" "http://127.0.0.1:${sp}/_tito/stats" "${PROXY_PIDS[$si]}" 120 "$SHARD_LOG"
done

# Wait for the trainer (train node rank 0 writes actor_ready.json once the model is sharded).
heartbeat_seq() {
  "${SIM_PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("seq", ""))' "$1" 2>/dev/null || true
}
if [[ "${TRANSPORT}" == "ssh" ]]; then
  for ((i=1; i<=720; i++)); do
    if ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=5 "${TRAIN_MASTER_HOST}" "test -f '${HANDSHAKE_DIR}/actor_ready.json'" 2>/dev/null; then
      scp -q -o StrictHostKeyChecking=no -o BatchMode=yes "${TRAIN_MASTER_HOST}:${HANDSHAKE_DIR}/actor_ready.json" "${HANDSHAKE_DIR}/actor_ready.json" || true
      log "READY: trainer on ${TRAIN_MASTER_HOST} in ${i}s"
      break
    fi
    sleep 2
  done
else
  # A leftover actor_ready.json from an earlier run is ignored while its heartbeat is not advancing.
  first_seq=""
  for ((i=1; i<=720; i++)); do
    if [[ -f "${HANDSHAKE_DIR}/actor_ready.json" ]]; then
      if [[ ! -f "${HANDSHAKE_DIR}/actor_heartbeat.json" ]]; then
        log "READY: trainer in ${i}s (no heartbeat file)"
        break
      fi
      cur_seq="$(heartbeat_seq "${HANDSHAKE_DIR}/actor_heartbeat.json")"
      if [[ -z "${first_seq}" ]]; then
        first_seq="${cur_seq:-?}"
      elif [[ -n "${cur_seq}" && "${cur_seq}" != "${first_seq}" ]]; then
        log "READY: trainer in ${i}s (heartbeat advancing)"
        break
      fi
    else
      first_seq=""
    fi
    sleep 2
  done
fi
[[ -f "${HANDSHAKE_DIR}/actor_ready.json" ]] || { log "FATAL: trainer ready timeout (${HANDSHAKE_DIR}/actor_ready.json)"; exit 1; }

# Soft-wait for optional extra episode workers (e.g. train-node simulator pools started after actor_ready.json)
if [[ -n "${EXTRA_REMOTE_EP_WORKERS}" ]]; then
  IFS=',' read -r -a EXTRA_EP_ARR <<< "${EXTRA_REMOTE_EP_WORKERS}"
  for eu in "${EXTRA_EP_ARR[@]}"; do
    eu="${eu// /}"
    [[ -z "$eu" ]] && continue
    eu_ready=0
    for ((et=1; et<=180; et++)); do
      if curl -sf --max-time 2 "${eu%/}/health" >/dev/null 2>&1; then
        log "READY: Extra-Ep-Worker(${eu}) in ${et}s"
        eu_ready=1
        break
      fi
      sleep 1
    done
    if [[ "$eu_ready" != "1" ]]; then
      log "WARN: Extra-Ep-Worker(${eu}) not ready after 180s; registering anyway (dynamic health routing will activate it once ready)"
    fi
    if [[ -n "${REMOTE_EP_WORKERS_CSV}" ]]; then
      REMOTE_EP_WORKERS_CSV="${REMOTE_EP_WORKERS_CSV},${eu}"
    else
      REMOTE_EP_WORKERS_CSV="${eu}"
    fi
  done
fi

# 5. Launch the async RL orchestrator
ORCH_LOG="${LOG_DIR}/orchestrator.log"
declare -a ORCH_EXTRA=()
if [[ "${TRANSPORT}" == "ssh" ]]; then
  ORCH_EXTRA+=(--remote-actor-host "${TRAIN_MASTER_HOST}")
fi
if [[ "${TIERED_BUDGET}" == "1" ]]; then
  ORCH_EXTRA+=(
    --tiered-budget
    --budget-std-comp-tokens "${BUDGET_STD_COMP_TOKENS}"
    --budget-std-max-turns "${BUDGET_STD_MAX_TURNS}"
    --budget-std-timeout-s "${BUDGET_STD_TIMEOUT_S}"
    --budget-deep-comp-tokens "${BUDGET_DEEP_COMP_TOKENS}"
    --budget-deep-max-turns "${BUDGET_DEEP_MAX_TURNS}"
    --budget-deep-timeout-s "${BUDGET_DEEP_TIMEOUT_S}"
    --budget-unseen-deep-slots "${BUDGET_UNSEEN_DEEP_SLOTS}"
  )
  [[ -n "${BUDGET_DEEP_SUITES}" ]] && ORCH_EXTRA+=(--budget-deep-suites "${BUDGET_DEEP_SUITES}")
fi
[[ "${NO_LOSS_MASK_TRUNCATED_TURNS}" == "1" ]] && ORCH_EXTRA+=(--no-loss-mask-truncated-turns)
if [[ "${GRADED_REWARD}" == "1" ]]; then
  ORCH_EXTRA+=(
    --graded-reward
    --partial-native-reward "${PARTIAL_NATIVE_REWARD}"
    --partial-subgoal-scale "${PARTIAL_SUBGOAL_SCALE}"
    --partial-held-reward "${PARTIAL_HELD_REWARD}"
    --finish-fp-penalty "${FINISH_FP_PENALTY}"
  )
fi
[[ "${NO_HELD_REWARD_ON_TURN_LIMIT}" == "1" ]] && ORCH_EXTRA+=(--no-held-reward-on-turn-limit)
if [[ "${PROGRESS_REWARD}" == "1" ]]; then
  ORCH_EXTRA+=(
    --progress-reward
    --progress-alpha-p "${PROGRESS_ALPHA_P}"
    --progress-alpha-e "${PROGRESS_ALPHA_E}"
    --progress-turn-budget "${PROGRESS_TURN_BUDGET}"
    --progress-turn-lambda "${PROGRESS_TURN_LAMBDA}"
    --progress-turn-clip "${PROGRESS_TURN_CLIP}"
    --finish-fp-penalty "${FINISH_FP_PENALTY}"
  )
fi
ORCH_EXTRA+=(
  --action-token-weight "${ACTION_TOKEN_WEIGHT}"
  --think-token-weight "${THINK_TOKEN_WEIGHT}"
  --max-tokens "${MAX_TOKENS}"
  --max-images "${MAX_IMAGES}"
  --effort "${EFFORT}"
)
ORCH_EXTRA+=(--episode-module "${EPISODE_MODULE}")
[[ -n "${EXTRA_EPISODE_ARGS}" ]] && ORCH_EXTRA+=(--extra-episode-args "${EXTRA_EPISODE_ARGS}")
ORCH_EXTRA+=(--sensor-mode "${SENSOR_MODE}")
[[ "${NO_WRIST_D405}" == "1" ]] && ORCH_EXTRA+=(--no-wrist-d405)
[[ "${RESUME_STEP}" -gt 0 ]] && ORCH_EXTRA+=(--initial-policy-version "${RESUME_STEP}")
[[ -n "${SUITE_PRIORITY_MULT}" ]] && ORCH_EXTRA+=(--suite-priority-mult "${SUITE_PRIORITY_MULT}")
ORCH_EXTRA+=(--greso-max-l10-frac "${GRESO_MAX_L10_FRAC}")
[[ -n "${REMOTE_EP_WORKERS_CSV}" ]] && ORCH_EXTRA+=(--remote-ep-workers "${REMOTE_EP_WORKERS_CSV}")
[[ -n "${LIBERO_CONFIG_PATH}" ]] && ORCH_EXTRA+=(--libero-config-path "${LIBERO_CONFIG_PATH}")
[[ -n "${LIBERO_PRO_ASSET_PATH}" ]] && ORCH_EXTRA+=(--libero-pro-asset-path "${LIBERO_PRO_ASSET_PATH}")

log "Launching orchestrator (transport=${TRANSPORT}, target_groups=${TARGET_GROUPS}, supply_cap=${SUPPLY_CAP}, conc=${CONCURRENCY}, lag=${MAX_POLICY_LAG}, deep_suites=${BUDGET_DEEP_SUITES})..."
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=1 \
"${SGLANG_PYTHON}" -u -m simple_rua.rl.orchestrator \
  --run-id "${RUN_ID}" \
  --run-dir "${RUN_DIR}" \
  --trace-dir "${TRACE_DIR}" \
  --handshake-dir "${HANDSHAKE_DIR}" \
  --transport "${TRANSPORT}" \
  --rupo-variant "${RUPO_VARIANT}" \
  --admin-api-key "${SGLANG_ADMIN_KEY}" \
  --sync-retry-max-attempts "${SYNC_RETRY_MAX_ATTEMPTS}" \
  --proxy-url "${PROXY_URLS}" \
  --sglang-backends "${SGLANG_BACKENDS}" \
  --sam3-urls "${EXTERNAL_SAM3_URLS}" \
  --train-gpus "" \
  --rollout-gpus "$(IFS=','; echo "${GPUS[*]}")" \
  --sim-sock-dir "${SIM_SOCK_DIR}" \
  --sim-share-mode hybrid \
  --sim-python "${SIM_PYTHON}" \
  --pool-manifest "${POOL_MANIFEST}" \
  --concurrency "${CONCURRENCY}" \
  --target-groups "${TARGET_GROUPS}" \
  --supply-batches "${SUPPLY_BATCHES}" \
  --supply-cap "${SUPPLY_CAP}" \
  --supply-cap-mode "${SUPPLY_CAP_MODE}" \
  --min-worker-fill "${MIN_WORKER_FILL}" \
  --max-policy-lag "${MAX_POLICY_LAG}" \
  --episode-timeout-s "${EPISODE_TIMEOUT_S}" \
  --train-step-timeout-s "${TRAIN_STEP_TIMEOUT_S}" \
  --max-turns "${MAX_TURNS}" \
  --context-budget "${CONTEXT_BUDGET}" \
  --context-reserve "${CONTEXT_RESERVE}" \
  --max-seq-len "${MAX_SEQ_LEN}" \
  --icepop-high "${ICEPOP_HIGH}" \
  --agg group_balanced_token_sum \
  --parity-episodes "${PARITY_EPISODES}" \
  --duration-s "${DURATION_S}" \
  ${ORCH_EXTRA[@]+"${ORCH_EXTRA[@]}"} ${EXTRA_ORCH_ARGS} > >(tee "${ORCH_LOG}") 2>&1 &
ORCH_PID=$!
echo "$ORCH_PID" > "${PID_DIR}/orchestrator.pid"
CHILD_PIDS+=("$ORCH_PID")
wait "$ORCH_PID"
