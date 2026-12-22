#!/usr/bin/env bash
# Serve Simple-RUA with SGLang on one node: an OpenAI-compatible endpoint at
# http://HOST:PORT/v1 with reasoning and tool-call parsing, model name OneTN/Simple-RUA.
# Needs an SGLang build with Qwen4 support (see serving/README.md): the lmsysorg/sglang:qwen4
# image (--docker) or SGLang built from source at or after the commit named there.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: serving/sglang/launch.sh [options] [-- extra sglang.launch_server arguments]

Options:
  --model PATH|ID      model folder or Hugging Face id (default: OneTN/Simple-RUA, BF16)
  --tp N               tensor-parallel size (default: 1). BF16 keeps ~68 GiB of weights on the GPUs
                       (the 38 GiB PLE table stays in CPU memory): use --tp 2 on 80 GB GPUs.
  --gpus LIST          GPU ids to use, e.g. 0,1 (default: all visible)
  --port P             default 30000
  --host ADDR          default 127.0.0.1
  --served-name NAME   default OneTN/Simple-RUA (what SIMPLE_RUA_MODEL must match)
  --context-length N   default 131072
  --mem-fraction F     --mem-fraction-static (default 0.80; 0.86 ran out of memory with BF16 --tp 2)
  --kv-fp8             FP8 (e4m3) KV cache, as in the reported runs
  --mtp N              MTP speculative decoding with N steps (NEXTN, top-k 1, N+1 draft tokens);
                       the reported runs used 1. Default 0 = off
  --deterministic      --enable-deterministic-inference, as in the reported runs (slower)
  --as-evaluated       all server settings of the reported evaluations: --kv-fp8 --mtp 1
                       --deterministic --mem-fraction 0.87 and --mamba-full-memory-ratio 0.75
                       (they served the FP8 conversion, serving/fp8, with --tp 1; see serving/README.md)
  --qwen4exp           for SGLang <= 1.0.0 (PyPI), which knows the model only as
                       Qwen4ExpForConditionalGeneration and has no qwen4 parsers: serve a view of the
                       --model folder whose config.json uses that name (qwen4exp_view.py; weights are
                       symlinked) with the qwen3-thinking / qwen3_coder parsers. Needs a local --model folder.
  --no-patches         do not load the repo's SGLang patches (src/simple_rua/rl/sglang_patches). By
                       default they are loaded, as on the reported evaluation servers:
                       SIMPLE_RUA_MM_PREFIX_SHARE=1 keeps the prefix cache across turns when a new image
                       is appended (without it about 1% of prompt tokens hit the cache instead of ~95%,
                       and an episode runs several times slower), SIMPLE_RUA_KEEP_PLE_BF16=1 keeps the
                       PLE table in BF16 on the FP8 checkpoint, SGLANG_VLM_CACHE_SIZE_MB=0.
  --docker             run inside the lmsysorg/sglang:qwen4 image instead of a local python
  --image IMG          docker image (default lmsysorg/sglang:qwen4)
  --python BIN         python with SGLang installed (default: python3)
  --dry-run            print the command and exit
  -h, --help           this help

Environment: HF_TOKEN / HF_HOME are passed through; --docker mounts ~/.cache/huggingface.
Check it:  curl http://127.0.0.1:30000/v1/models
EOF
}

MODEL="OneTN/Simple-RUA" TP=1 GPUS="" PORT=30000 HOST="127.0.0.1" NAME="OneTN/Simple-RUA"
CTX=131072 MEMF=0.80 KV_FP8=0 MTP=0 DET=0 MAMBA_RATIO="" QWEN4EXP=0 PATCHES=1 DOCKER=0 IMAGE="lmsysorg/sglang:qwen4" PY="python3" DRY=0
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2;;
        --tp) TP="$2"; shift 2;;
        --gpus) GPUS="$2"; shift 2;;
        --port) PORT="$2"; shift 2;;
        --host) HOST="$2"; shift 2;;
        --served-name) NAME="$2"; shift 2;;
        --context-length) CTX="$2"; shift 2;;
        --mem-fraction) MEMF="$2"; shift 2;;
        --kv-fp8) KV_FP8=1; shift;;
        --mtp) MTP="$2"; shift 2;;
        --deterministic) DET=1; shift;;
        --as-evaluated) KV_FP8=1; MTP=1; DET=1; MEMF=0.87; MAMBA_RATIO=0.75; shift;;
        --qwen4exp) QWEN4EXP=1; shift;;
        --no-patches) PATCHES=0; shift;;
        --docker) DOCKER=1; shift;;
        --image) IMAGE="$2"; shift 2;;
        --python) PY="$2"; shift 2;;
        --dry-run) DRY=1; shift;;
        -h|--help) usage; exit 0;;
        --) shift; EXTRA=("$@"); break;;
        *) usage >&2; echo "unknown option: $1" >&2; exit 2;;
    esac
done
[[ "$TP" =~ ^[1-9][0-9]*$ ]] || { echo "--tp must be a positive integer" >&2; exit 2; }
[[ "$MTP" =~ ^[0-9]+$ ]] || { echo "--mtp must be a non-negative integer" >&2; exit 2; }

REASONING_PARSER=qwen4 TOOL_PARSER=qwen4
[[ "$QWEN4EXP" == "1" && "$DOCKER" == "1" ]] && { echo "--qwen4exp is for a local SGLang <= 1.0.0, not --docker (the image has the qwen4 parsers)" >&2; exit 2; }
if [[ "$QWEN4EXP" == "1" ]]; then
    [[ -f "$MODEL/config.json" ]] || { echo "--qwen4exp needs --model set to a downloaded model folder" >&2; exit 2; }
    VIEW="${SIMPLE_RUA_HOME:-$HOME/.cache/simple_rua}/model_views/$(basename "$(realpath "$MODEL")")-qwen4exp"
    if [[ "$DRY" == "1" ]]; then echo "# would write the view $VIEW" >&2
    else "$PY" "$(dirname "${BASH_SOURCE[0]}")/qwen4exp_view.py" "$MODEL" "$VIEW" >/dev/null; fi
    MODEL="$VIEW"
    # with tools (as the evaluation always sends) these split thinking and tool calls correctly; a reply
    # without a tool call lands in reasoning_content, because </think> is a special token
    REASONING_PARSER=qwen3-thinking TOOL_PARSER=qwen3_coder
fi

BIND="$HOST"
[[ "$DOCKER" == "1" ]] && BIND="0.0.0.0"   # inside the container; the port is published on $HOST
ARGS=(
    --model-path "$MODEL"
    --served-model-name "$NAME"
    --trust-remote-code
    --tp "$TP"
    --host "$BIND" --port "$PORT"
    --context-length "$CTX"
    --mem-fraction-static "$MEMF"
    # parsers: reasoning into message.reasoning_content, Qwen4 XML tool calls into message.tool_calls
    --reasoning-parser "$REASONING_PARSER"
    --tool-call-parser "$TOOL_PARSER"
    # numerics of the reported runs (recurrent state in fp32, Triton GDN kernels, bf16 QSA indexer)
    --mamba-ssm-dtype float32
    --linear-attn-prefill-backend triton
    --linear-attn-decode-backend triton
    --qsa-indexer-dtype bfloat16
)
[[ "$KV_FP8" == "1" ]] && ARGS+=(--kv-cache-dtype fp8_e4m3)
if (( MTP > 0 )); then
    ARGS+=(--speculative-algorithm NEXTN --speculative-num-steps "$MTP"
           --speculative-eagle-topk 1 --speculative-num-draft-tokens "$((MTP + 1))")
fi
[[ "$DET" == "1" ]] && ARGS+=(--enable-deterministic-inference)
[[ -n "$MAMBA_RATIO" ]] && ARGS+=(--mamba-full-memory-ratio "$MAMBA_RATIO")
ARGS+=(${EXTRA[@]+"${EXTRA[@]}"})

# the repo's SGLang patches load through Python's sitecustomize hook; each does nothing when the
# SGLang symbol it patches does not exist
PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/src/simple_rua/rl/sglang_patches"
PATCH_ENV=(SIMPLE_RUA_MM_PREFIX_SHARE=1 SIMPLE_RUA_KEEP_PLE_BF16=1 SGLANG_VLM_CACHE_SIZE_MB=0)

if [[ "$DOCKER" == "1" ]]; then
    GPU_SPEC="all"
    [[ -n "$GPUS" ]] && GPU_SPEC="\"device=$GPUS\""
    CMD=(docker run --rm --gpus "$GPU_SPEC" --shm-size 32g
         -p "$HOST:$PORT:$PORT" -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface"
         -e HF_TOKEN)
    if [[ "$PATCHES" == "1" ]]; then
        CMD+=(-v "$PATCH_DIR:/opt/simple_rua_sglang_patches:ro" -e PYTHONPATH=/opt/simple_rua_sglang_patches)
        for kv in "${PATCH_ENV[@]}"; do CMD+=(-e "$kv"); done
    fi
    if [[ -e "$MODEL" ]]; then
        MODEL_ABS="$(realpath "$MODEL")"
        CMD+=(-v "$MODEL_ABS:$MODEL_ABS:ro")
        ARGS[1]="$MODEL_ABS"
    fi
    CMD+=("$IMAGE" python3 -m sglang.launch_server "${ARGS[@]}")
else
    CMD=("$PY" -m sglang.launch_server "${ARGS[@]}")
    [[ -n "$GPUS" ]] && export CUDA_VISIBLE_DEVICES="$GPUS"
    if [[ "$PATCHES" == "1" ]]; then
        CMD=(env "PYTHONPATH=$PATCH_DIR${PYTHONPATH:+:$PYTHONPATH}" "${PATCH_ENV[@]}" "${CMD[@]}")
    fi
fi

if [[ "$DRY" == "1" ]]; then
    [[ "$DOCKER" == "0" && -n "$GPUS" ]] && printf 'CUDA_VISIBLE_DEVICES=%s ' "$GPUS"
    printf '%q ' "${CMD[@]}"; printf '\n'
    exit 0
fi
echo "serving $MODEL as '$NAME' on http://$HOST:$PORT/v1 (tp $TP, kv_fp8 $KV_FP8, mtp $MTP, patches $PATCHES)" >&2
exec "${CMD[@]}"
