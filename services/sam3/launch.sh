#!/usr/bin/env bash
# Start N SAM 3 workers (services/sam3/sam3_server.py) on the given GPUs, one port each:
# the first worker listens on --base-port (8100), the next on 8101, and so on. Workers are spread
# over the GPUs in turn (8100 -> 1st GPU, 8101 -> 2nd GPU, ...). Waits until all are healthy,
# prints the SIMPLE_RUA_SAM3_URL to use, then restarts any worker that dies until Ctrl-C / SIGTERM,
# which stops them all.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIMPLE_RUA_HOME="${SIMPLE_RUA_HOME:-$HOME/.cache/simple_rua}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --gpus LIST            GPU ids, comma-separated (default: \$CUDA_VISIBLE_DEVICES, else 0)
  --workers-per-gpu N    workers on each GPU (default: 1; each needs about 4-7 GB of GPU memory,
                         more with a bigger --fpn-cache-size)
  --base-port P          port of the first worker (default: 8100)
  --host ADDR            bind address (default: 127.0.0.1; 0.0.0.0 exposes the unauthenticated
                         service to the network)
  --checkpoint FILE      sam3.pt (default: \$SIMPLE_RUA_HOME/sam3/sam3.pt; see download_checkpoint.sh)
  --python BIN           python with the service installed (default: \$SIMPLE_RUA_HOME/venvs/sam3/bin/python,
                         where install.sh puts it, else the active venv's python)
  --log-dir DIR          worker logs and pid files (default: \$SIMPLE_RUA_HOME/logs/sam3)
  --fpn-cache-size N     GPU feature states kept per worker, ~170 MB each (default: 16)
  --cache-images N       encoded pictures kept per worker, 16 MB of pinned CPU memory each (default: 128)
  --slack-mb MB          GPU allocator slack per worker before memory is handed back (default: 1024)
  --health-timeout S     seconds to wait for each worker's /health (default: 240)
  --detach               start, wait until healthy, print the URLs and exit, leaving the workers
                         running (stop them with: kill \$(cat LOG_DIR/sam3_*.pid))
  --dry-run              print the worker commands and exit
  -h, --help             this help

Example: 2 GPUs x 4 workers -> ports 8100..8107
  $(basename "$0") --gpus 0,1 --workers-per-gpu 4
  export SIMPLE_RUA_SAM3_URL=http://127.0.0.1:8100,http://127.0.0.1:8101,...   (printed when ready)
EOF
}

GPUS_ARG="${CUDA_VISIBLE_DEVICES:-0}" WPG=1 BASE_PORT=8100 HOST="127.0.0.1"
CKPT="$SIMPLE_RUA_HOME/sam3/sam3.pt" PY="" LOG_DIR="$SIMPLE_RUA_HOME/logs/sam3"
FPN=16 CACHE_IMAGES=128 SLACK_MB=1024 HEALTH_TIMEOUT=240 DETACH=0 DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus) GPUS_ARG="$2"; shift 2;;
        --workers-per-gpu) WPG="$2"; shift 2;;
        --base-port) BASE_PORT="$2"; shift 2;;
        --host) HOST="$2"; shift 2;;
        --checkpoint) CKPT="$2"; shift 2;;
        --python) PY="$2"; shift 2;;
        --log-dir) LOG_DIR="$2"; shift 2;;
        --fpn-cache-size) FPN="$2"; shift 2;;
        --cache-images) CACHE_IMAGES="$2"; shift 2;;
        --slack-mb) SLACK_MB="$2"; shift 2;;
        --health-timeout) HEALTH_TIMEOUT="$2"; shift 2;;
        --detach) DETACH=1; shift;;
        --dry-run) DRY=1; shift;;
        -h|--help) usage; exit 0;;
        *) usage >&2; echo "unknown option: $1" >&2; exit 2;;
    esac
done

log() { printf '[sam3 %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

if [[ -z "$PY" ]]; then
    # the SAM 3 venv first: the active venv is usually the LIBERO one, whose torch may be CPU-only
    if [[ -x "$SIMPLE_RUA_HOME/venvs/sam3/bin/python" || -z "${VIRTUAL_ENV:-}" ]]; then PY="$SIMPLE_RUA_HOME/venvs/sam3/bin/python"
    else PY="$VIRTUAL_ENV/bin/python"; fi
fi
IFS=',' read -r -a GPUS <<< "$GPUS_ARG"
(( ${#GPUS[@]} >= 1 )) || die "no GPUs given"
[[ "$WPG" =~ ^[1-9][0-9]*$ ]] || die "--workers-per-gpu must be a positive integer"
N=$(( ${#GPUS[@]} * WPG ))
case "$HOST" in 0.0.0.0|127.0.0.1|localhost) PROBE_HOST="127.0.0.1";; *) PROBE_HOST="$HOST";; esac
URL_HOST="$PROBE_HOST"
# bound to all interfaces: print an address other machines can use
if [[ "$HOST" == "0.0.0.0" ]]; then URL_HOST="$(hostname -I 2>/dev/null | awk '{print $1}')"; URL_HOST="${URL_HOST:-$(hostname)}"; fi

declare -a PORTS=() PIDS=()
for ((i = 0; i < N; i++)); do PORTS+=("$((BASE_PORT + i))"); done
gpu_of() { echo "${GPUS[$(( $1 % ${#GPUS[@]} ))]}"; }

worker_cmd() {
    local i="$1"
    printf '%s\n' "$PY" -u "$HERE/sam3_server.py" --host "$HOST" --port "${PORTS[$i]}" \
        --checkpoint "$CKPT" --cache-images "$CACHE_IMAGES" --fpn-cache-size "$FPN" \
        --slack-mb "$SLACK_MB" --pid-file "$LOG_DIR/sam3_${PORTS[$i]}.pid"
}

if [[ "$DRY" == "1" ]]; then
    for ((i = 0; i < N; i++)); do
        printf 'CUDA_VISIBLE_DEVICES=%s' "$(gpu_of "$i")"
        mapfile -t cmd < <(worker_cmd "$i"); printf ' %q' "${cmd[@]}"
        printf ' > %q 2>&1 &\n' "$LOG_DIR/sam3_${PORTS[$i]}.log"
    done
    exit 0
fi

[[ -x "$PY" ]] || die "no python at $PY (run services/sam3/install.sh or pass --python)"
[[ -f "$CKPT" ]] || die "no checkpoint at $CKPT (run services/sam3/download_checkpoint.sh)"
command -v curl >/dev/null || die "curl is required"
for p in "${PORTS[@]}"; do
    if curl -s --noproxy '*' --max-time 1 "http://$PROBE_HOST:$p/health" >/dev/null 2>&1; then
        die "port $p already answers; stop that service or pick another --base-port"
    fi
done
mkdir -p "$LOG_DIR"

start_worker() {
    local i="$1" cmd
    mapfile -t cmd < <(worker_cmd "$i")
    # --detach: own session, so the workers outlive this shell and its terminal
    if [[ "$DETACH" == "1" ]]; then cmd=(setsid "${cmd[@]}"); fi
    CUDA_VISIBLE_DEVICES="$(gpu_of "$i")" "${cmd[@]}" >> "$LOG_DIR/sam3_${PORTS[$i]}.log" 2>&1 < /dev/null &
    PIDS[i]=$!
}

stop_all() {
    trap - EXIT INT TERM
    log "stopping ${#PIDS[@]} workers"
    local pid
    for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        local alive=0
        for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
        (( alive )) || break
        sleep 1
    done
    for pid in "${PIDS[@]}"; do kill -KILL "$pid" 2>/dev/null || true; done
}
trap stop_all EXIT
trap 'exit 130' INT TERM

log "starting $N workers on GPUs ${GPUS[*]} (ports ${PORTS[0]}..${PORTS[N-1]}), logs in $LOG_DIR"
for ((i = 0; i < N; i++)); do
    start_worker "$i"
    log "  :${PORTS[$i]} GPU $(gpu_of "$i") pid ${PIDS[$i]}"
    # one new worker per GPU at a time: loading the model briefly needs several GB of CPU memory
    if (( (i + 1) % ${#GPUS[@]} == 0 )); then sleep 2; fi
done

for ((i = 0; i < N; i++)); do
    p="${PORTS[$i]}"
    for ((t = 0; ; t++)); do
        if curl -sf --noproxy '*' --max-time 2 "http://$PROBE_HOST:$p/health" >/dev/null 2>&1; then break; fi
        if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
            log "worker :$p exited during start-up; last log lines:"
            tail -n 25 "$LOG_DIR/sam3_$p.log" >&2 || true
            exit 1
        fi
        (( t < HEALTH_TIMEOUT )) || die "worker :$p not healthy after ${HEALTH_TIMEOUT}s (see $LOG_DIR/sam3_$p.log)"
        sleep 1
    done
done

URLS=""
for p in "${PORTS[@]}"; do URLS+="${URLS:+,}http://$URL_HOST:$p"; done
log "all $N workers healthy"
echo "export SIMPLE_RUA_SAM3_URL=$URLS"

if [[ "$DETACH" == "1" ]]; then
    trap - EXIT
    log "detached; stop with: kill \$(cat $LOG_DIR/sam3_*.pid)"
    exit 0
fi

log "supervising (Ctrl-C stops all workers)"
while true; do
    sleep 10 & wait $! || true   # wait, unlike sleep, lets Ctrl-C / SIGTERM through at once
    for ((i = 0; i < N; i++)); do
        if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
            log "worker :${PORTS[$i]} (pid ${PIDS[$i]}) died; restarting"
            start_worker "$i"
        fi
    done
done
