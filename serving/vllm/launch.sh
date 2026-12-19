#!/usr/bin/env bash
# Serve Simple-RUA with vLLM on one node: an OpenAI-compatible endpoint at http://HOST:PORT/v1
# with reasoning and tool-call parsing, model name OneTN/Simple-RUA.
# Needs a vLLM build with Qwen4 support: vLLM >= 0.36 (nightly wheels until it is released) or the
# vllm/vllm-openai:qwen4 image (--docker). The reported Simple-RUA runs were served with SGLang;
# this vLLM path follows vLLM's Qwen4 recipe and has not been checked against them (serving/README.md).
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: serving/vllm/launch.sh [options] [-- extra `vllm serve` arguments]

Options:
  --model PATH|ID      model folder or Hugging Face id (default: OneTN/Simple-RUA, BF16)
  --tp N               tensor-parallel size (default: 1). BF16 needs ~73 GB of GPU memory for weights
                       plus ~41 GB of host RAM for the n-gram table: use --tp 2 on 80 GB GPUs.
  --gpus LIST          GPU ids to use, e.g. 0,1 (default: all visible)
  --port P             default 30000
  --host ADDR          default 127.0.0.1
  --served-name NAME   default OneTN/Simple-RUA (what SIMPLE_RUA_MODEL must match)
  --max-model-len N    default 131072
  --gpu-mem F          --gpu-memory-utilization (default 0.90)
  --kv-dtype D         --kv-cache-dtype, e.g. fp8 (default: auto = model dtype)
  --mtp N              MTP speculative decoding with N tokens (default 0 = off)
  --docker             run inside the vllm/vllm-openai:qwen4 image instead of a local vllm
  --image IMG          docker image (default vllm/vllm-openai:qwen4)
  --vllm BIN           vllm executable (default: vllm)
  --dry-run            print the command and exit
  -h, --help           this help

Environment: HF_TOKEN / HF_HOME are passed through; the first start can take long (kernel
compilation): VLLM_ENGINE_READY_TIMEOUT_S defaults to 3600 here.
Check it:  curl http://127.0.0.1:30000/v1/models
EOF
}

MODEL="OneTN/Simple-RUA" TP=1 GPUS="" PORT=30000 HOST="127.0.0.1" NAME="OneTN/Simple-RUA"
CTX=131072 GPUMEM=0.90 KVD="" MTP=0 DOCKER=0 IMAGE="vllm/vllm-openai:qwen4" VLLM="vllm" DRY=0
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2;;
        --tp) TP="$2"; shift 2;;
        --gpus) GPUS="$2"; shift 2;;
        --port) PORT="$2"; shift 2;;
        --host) HOST="$2"; shift 2;;
        --served-name) NAME="$2"; shift 2;;
        --max-model-len) CTX="$2"; shift 2;;
        --gpu-mem) GPUMEM="$2"; shift 2;;
        --kv-dtype) KVD="$2"; shift 2;;
        --mtp) MTP="$2"; shift 2;;
        --docker) DOCKER=1; shift;;
        --image) IMAGE="$2"; shift 2;;
        --vllm) VLLM="$2"; shift 2;;
        --dry-run) DRY=1; shift;;
        -h|--help) usage; exit 0;;
        --) shift; EXTRA=("$@"); break;;
        *) usage >&2; echo "unknown option: $1" >&2; exit 2;;
    esac
done
[[ "$TP" =~ ^[1-9][0-9]*$ ]] || { echo "--tp must be a positive integer" >&2; exit 2; }
[[ "$MTP" =~ ^[0-9]+$ ]] || { echo "--mtp must be a non-negative integer" >&2; exit 2; }
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"

BIND="$HOST"
[[ "$DOCKER" == "1" ]] && BIND="0.0.0.0"   # inside the container; the port is published on $HOST
ARGS=(
    "$MODEL"
    --served-model-name "$NAME"
    --trust-remote-code
    --tensor-parallel-size "$TP"
    --host "$BIND" --port "$PORT"
    --max-model-len "$CTX"
    --gpu-memory-utilization "$GPUMEM"
    --enable-prefix-caching
    # parsers: reasoning into message.reasoning_content, Qwen4 XML tool calls into message.tool_calls
    --enable-auto-tool-choice
    --tool-call-parser qwen4
    --reasoning-parser qwen4
)
[[ -n "$KVD" ]] && ARGS+=(--kv-cache-dtype "$KVD")
if (( MTP > 0 )); then
    ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}")
fi
ARGS+=(${EXTRA[@]+"${EXTRA[@]}"})

if [[ "$DOCKER" == "1" ]]; then
    GPU_SPEC="all"
    [[ -n "$GPUS" ]] && GPU_SPEC="\"device=$GPUS\""
    CMD=(docker run --rm --gpus "$GPU_SPEC" --ipc host
         -p "$HOST:$PORT:$PORT" -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface"
         -e HF_TOKEN -e VLLM_ENGINE_READY_TIMEOUT_S)
    if [[ -e "$MODEL" ]]; then
        MODEL_ABS="$(realpath "$MODEL")"
        CMD+=(-v "$MODEL_ABS:$MODEL_ABS:ro")
        ARGS[0]="$MODEL_ABS"
    fi
    CMD+=(--entrypoint vllm "$IMAGE" serve "${ARGS[@]}")
else
    CMD=("$VLLM" serve "${ARGS[@]}")
    [[ -n "$GPUS" ]] && export CUDA_VISIBLE_DEVICES="$GPUS"
fi

if [[ "$DRY" == "1" ]]; then
    [[ "$DOCKER" == "0" && -n "$GPUS" ]] && printf 'CUDA_VISIBLE_DEVICES=%s ' "$GPUS"
    printf '%q ' "${CMD[@]}"; printf '\n'
    exit 0
fi
echo "serving $MODEL as '$NAME' on http://$HOST:$PORT/v1 (tp $TP, kv ${KVD:-auto}, mtp $MTP)" >&2
exec "${CMD[@]}"
