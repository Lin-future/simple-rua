#!/usr/bin/env bash
# Run the full release recipe (stages A -> B -> C of configs/rupo.yaml) on this node.
#
#   scripts/train/run_release_recipe.sh --role {train,rollout} --node-rank N --hosts HOSTS --root DIR \
#       [--topology FILE] [--recipe FILE] [--stages "A B C"] [KEY=VALUE ...]
#
# Start it on every node (same arguments apart from --role / --node-rank; rollout workers first, then the
# rollout master, then the train nodes). DIR must be on a filesystem every node mounts (TRANSPORT=shared_fs).
# For each stage S:
#   DIR/stage_S/                       run directory (logs, episodes, traces, handshake, ckpts, sync)
#   DIR/handoff/stage_S_step_NNNNNN/   weights-only hand-off to the next stage (no optimizer / trainer state)
#   DIR/stage_S/STAGE_DONE             written by train rank 0 once the hand-off is complete
# Stage A starts from TRAIN_MODEL_PATH; B and C start from the previous stage's hand-off with a fresh
# optimizer and a fresh step counter (RESUME_STEP=0, linear LR warm-up over RESUME_WARMUP_STEPS). The
# orchestrator stops after the stage's step count (--max-steps); train rank 0 then waits for that step's
# checkpoint, stops the trainer (shutdown request in the handshake directory), exports the hand-off and
# marks the stage done; the other nodes stop their services when they see the mark.
# A stage that already has STAGE_DONE is skipped, so the script can be restarted after a failure (the
# failed stage restarts from its own starting weights).
# The released weights are DIR/handoff/stage_C_step_000020 (also exported with the base model's config
# and tokenizer files to DIR/final when TRAIN_MODEL_PATH is set on train rank 0).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
RECIPE="${REPO_ROOT}/configs/rupo.yaml"
TOPOLOGY="${REPO_ROOT}/configs/topology/4node_32gpu.yaml"
ROLE=""
NODE_RANK=""
HOSTS=""
ROOT=""
STAGES=""
POLL_S="${POLL_S:-20}"
SHUTDOWN_TIMEOUT_S="${SHUTDOWN_TIMEOUT_S:-1800}"
declare -a OVERRIDES=()

usage() { sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-2}"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --role) ROLE="$2"; shift 2 ;;
    --node-rank) NODE_RANK="$2"; shift 2 ;;
    --hosts) HOSTS="$2"; shift 2 ;;
    --root) ROOT="$2"; shift 2 ;;
    --topology) TOPOLOGY="$2"; shift 2 ;;
    --recipe) RECIPE="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *=*) OVERRIDES+=("$1"); shift ;;
    *) echo "unknown argument: $1" >&2; usage 2 ;;
  esac
done
[[ -n "${ROLE}" && -n "${NODE_RANK}" && -n "${HOSTS}" && -n "${ROOT}" ]] || usage 2

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
cfg() { "${PYTHON}" -m simple_rua.rl.config "$@" --recipe "${RECIPE}"; }
TRANSPORT_EFF="$(cfg env --stage A --topology "${TOPOLOGY}" ${OVERRIDES[@]+"${OVERRIDES[@]}"} | sed -n "s/^export TRANSPORT=//p" | tr -d "'")"
if [[ "${TRANSPORT_EFF:-shared_fs}" != "shared_fs" ]]; then
  echo "run_release_recipe.sh needs TRANSPORT=shared_fs (a run root every node sees); with ssh run each stage with train.sh" >&2
  exit 2
fi
[[ -n "${STAGES}" ]] || STAGES="$(cfg stages)"
IS_LEADER=0
[[ "${ROLE}" == "train" && "${NODE_RANK}" == "0" ]] && IS_LEADER=1

log() { echo "[recipe $(date -u +%H:%M:%S) ${ROLE}/${NODE_RANK}] $*" >&2; }
NODE_PID=""
stop_node() {
  if [[ -n "${NODE_PID}" ]] && kill -0 "${NODE_PID}" 2>/dev/null; then
    kill -TERM "${NODE_PID}" 2>/dev/null || true   # the node script's trap stops its own children
    wait "${NODE_PID}" 2>/dev/null || true
  fi
  NODE_PID=""
}
trap stop_node EXIT INT TERM

for S in ${STAGES}; do
  steps="$(cfg get --stage "${S}" steps)"
  ckpt_step="$(cfg get --stage "${S}" keep_checkpoint)"
  init_stage="$(cfg get --stage "${S}" init.stage 2>/dev/null || true)"
  init_step="$(cfg get --stage "${S}" init.step 2>/dev/null || true)"
  run_root="${ROOT}/stage_${S}"
  ckpt_name="$(printf 'step_%06d' "${ckpt_step}")"
  handoff="${ROOT}/handoff/stage_${S}_${ckpt_name}"
  if [[ -f "${run_root}/STAGE_DONE" ]]; then
    log "stage ${S}: already done, skipping"
    continue
  fi

  declare -a RESUME_ARGS=()
  if [[ -n "${init_stage}" ]]; then
    src="${ROOT}/handoff/stage_${init_stage}_$(printf 'step_%06d' "${init_step}")"
    log "stage ${S}: waiting for hand-off ${src}"
    until [[ -f "${src}/export_manifest.json" ]]; do sleep "${POLL_S}"; done
    RESUME_ARGS=(--resume-weights "${src}")
  fi

  mkdir -p "${run_root}"
  log "stage ${S}: starting (${steps} steps, keep ${ckpt_name})"
  bash "${REPO_ROOT}/scripts/train/train.sh" --stage "${S}" --role "${ROLE}" --node-rank "${NODE_RANK}" \
    --hosts "${HOSTS}" --run-root "${run_root}" --recipe "${RECIPE}" --topology "${TOPOLOGY}" \
    --max-steps "${steps}" ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} ${OVERRIDES[@]+"${OVERRIDES[@]}"} &
  NODE_PID=$!

  if [[ "${IS_LEADER}" == "1" ]]; then
    ck="${run_root}/ckpts/${ckpt_name}"
    until [[ -d "${ck}" ]]; do
      kill -0 "${NODE_PID}" 2>/dev/null || { log "stage ${S}: trainer exited before ${ckpt_name}"; exit 1; }
      sleep "${POLL_S}"
    done
    log "stage ${S}: ${ckpt_name} saved; stopping the trainer"
    hs="${run_root}/handshake"
    printf '{"cmd": "shutdown"}\n' > "${hs}/.step_999999_batch.json.tmp"
    mv "${hs}/.step_999999_batch.json.tmp" "${hs}/step_999999_batch.json"
    for ((i = 0; i < SHUTDOWN_TIMEOUT_S; i += 5)); do
      [[ -f "${hs}/step_999999_done.json" ]] && break
      kill -0 "${NODE_PID}" 2>/dev/null || break
      sleep 5
    done
    stop_node
    "${PYTHON}" -m simple_rua.rl.ckpt export "${ck}" "${handoff}"
    if [[ "${S}" == "${STAGES##* }" && -n "${TRAIN_MODEL_PATH:-}" ]]; then
      "${PYTHON}" -m simple_rua.rl.ckpt export "${ck}" "${ROOT}/final" --base-model "${TRAIN_MODEL_PATH}"
    fi
    date -u +%FT%TZ > "${run_root}/STAGE_DONE"
    log "stage ${S}: done, hand-off ${handoff}"
  else
    until [[ -f "${run_root}/STAGE_DONE" ]]; do
      if ! kill -0 "${NODE_PID}" 2>/dev/null; then
        # the rollout master exits by itself after the last step; train ranks > 0 after the shutdown
        wait "${NODE_PID}" 2>/dev/null || true
        NODE_PID=""
        until [[ -f "${run_root}/STAGE_DONE" ]]; do sleep "${POLL_S}"; done
        break
      fi
      sleep "${POLL_S}"
    done
    stop_node
    log "stage ${S}: done"
  fi
done
log "recipe finished (stages: ${STAGES})"
