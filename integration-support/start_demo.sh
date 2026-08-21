#!/usr/bin/env bash
set -euo pipefail

SUPPORT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${INTEGRATION_CONFIG:-$SUPPORT_DIR/integration.env}"
[[ -f "$CONFIG" ]] || { printf 'Missing config: %s\nCopy integration.env.example to integration.env and edit it.\n' "$CONFIG" >&2; exit 1; }
set -a
source "$CONFIG"
set +a

: "${SUBMISSION_ROOT:?}"
: "${SOURCE_DIR:?}"
: "${RUNTIME_DIR:?}"
: "${DEMO_DIR:?}"
: "${MODEL_DIR:?}"
: "${HOST_MOUNT:?}"
: "${DEVICE_IDS:?}"
BACKEND_PORT="${BACKEND_PORT:-28100}"
WORKER_PORT="${WORKER_PORT:-22400}"
GATEWAY_PORT="${GATEWAY_PORT:-8006}"
INTERNAL_PORT="${INTERNAL_PORT:-8007}"
PYTHON="${PYTHON:-python3}"
WORKER_ID="${WORKER_ID:-ascend-cpp-worker}"
GPU_GROUP="${GPU_GROUP:-ascend-dual-npu}"
MODEL_FILE="$MODEL_DIR/MiniCPM-o-4_5-F16.gguf"
RUN_DIR="$DEMO_DIR/.integration-run"
mkdir -p "$RUN_DIR" "$RUNTIME_DIR"

health() {
    if [[ "$1" == https://* ]]; then
        curl -kfsS --max-time 2 "$1" >/dev/null 2>&1
    else
        curl -fsS --max-time 2 "$1" >/dev/null 2>&1
    fi
}

port_busy() {
    ss -ltn 2>/dev/null | grep -q ":$1 "
}

wait_ready() {
    local name="$1" url="$2" pid="$3" log="$4" limit="$5" elapsed=0
    while (( elapsed < limit )); do
        if health "$url"; then
            printf '%s ready: %s\n' "$name" "$url"
            return
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            printf '%s exited; see %s\n' "$name" "$log" >&2
            tail -80 "$log" >&2 || true
            exit 1
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done
    printf '%s timed out; see %s\n' "$name" "$log" >&2
    exit 1
}

require_file() {
    [[ -f "$1" ]] || { printf 'Missing: %s\n' "$1" >&2; exit 1; }
}

command -v curl >/dev/null
command -v ss >/dev/null
command -v "$PYTHON" >/dev/null
require_file "$SUBMISSION_ROOT/reproduce_910b2.sh"
require_file "$SOURCE_DIR/build/bin/llama-omni-server"
require_file "$MODEL_FILE"
require_file "$DEMO_DIR/worker.py"
require_file "$DEMO_DIR/gateway.py"
require_file "$DEMO_DIR/certs/cert.pem"
require_file "$DEMO_DIR/certs/key.pem"
grep -q 'ping_interval=None' "$DEMO_DIR/runtime/backend_client.py" || {
    printf 'Demo keepalive patch is not applied. See integration-support/README.md.\n' >&2
    exit 1
}

if [[ ! -x "$RUNTIME_DIR/bin/omni-server-wrapper" ]]; then
    env ROOT_DIR="$SUBMISSION_ROOT" SOURCE_DIR="$SOURCE_DIR" RUNTIME_DIR="$RUNTIME_DIR" \
        HOST_MOUNT="$HOST_MOUNT" MODEL_DIR="$MODEL_DIR" DEVICE_IDS="$DEVICE_IDS" \
        "$SUBMISSION_ROOT/reproduce_910b2.sh" prepare
fi

backend_url="http://127.0.0.1:$BACKEND_PORT/health"
if health "$backend_url"; then
    printf 'Backend already running.\n'
else
    port_busy "$BACKEND_PORT" && { printf 'Port %s is occupied.\n' "$BACKEND_PORT" >&2; exit 1; }
    : > "$RUN_DIR/backend.log"
    nohup "$RUNTIME_DIR/bin/omni-server-wrapper" -m "$MODEL_FILE" -ngl 99 \
        --host 0.0.0.0 --port "$BACKEND_PORT" > "$RUN_DIR/backend.log" 2>&1 &
    backend_pid=$!
    printf '%s\n' "$backend_pid" > "$RUN_DIR/backend.pid"
    wait_ready Backend "$backend_url" "$backend_pid" "$RUN_DIR/backend.log" 300
fi

worker_url="http://127.0.0.1:$WORKER_PORT/health"
if health "$worker_url"; then
    printf 'Worker already running.\n'
else
    port_busy "$WORKER_PORT" && { printf 'Port %s is occupied.\n' "$WORKER_PORT" >&2; exit 1; }
    : > "$RUN_DIR/worker.log"
    nohup env PYTHONPATH="$DEMO_DIR" "$PYTHON" "$DEMO_DIR/worker.py" \
        --host 0.0.0.0 --port "$WORKER_PORT" --gpu-id 0 \
        --backend-server-url "http://127.0.0.1:$BACKEND_PORT" > "$RUN_DIR/worker.log" 2>&1 &
    worker_pid=$!
    printf '%s\n' "$worker_pid" > "$RUN_DIR/worker.pid"
    wait_ready Worker "$worker_url" "$worker_pid" "$RUN_DIR/worker.log" 60
fi

gateway_url="https://127.0.0.1:$GATEWAY_PORT/health"
if health "$gateway_url"; then
    printf 'Gateway already running.\n'
else
    { port_busy "$GATEWAY_PORT" || port_busy "$INTERNAL_PORT"; } && {
        printf 'Gateway port %s or %s is occupied.\n' "$GATEWAY_PORT" "$INTERNAL_PORT" >&2
        exit 1
    }
    : > "$RUN_DIR/gateway.log"
    nohup env PYTHONPATH="$DEMO_DIR" "$PYTHON" "$DEMO_DIR/gateway.py" \
        --host 0.0.0.0 --port "$GATEWAY_PORT" --internal-port "$INTERNAL_PORT" \
        --https --lang zh --ssl-certfile "$DEMO_DIR/certs/cert.pem" \
        --ssl-keyfile "$DEMO_DIR/certs/key.pem" > "$RUN_DIR/gateway.log" 2>&1 &
    gateway_pid=$!
    printf '%s\n' "$gateway_pid" > "$RUN_DIR/gateway.pid"
    wait_ready Gateway "$gateway_url" "$gateway_pid" "$RUN_DIR/gateway.log" 60
fi

curl -fsS -X PUT "http://127.0.0.1:$INTERNAL_PORT/internal/workers/$WORKER_ID" \
    -H 'content-type: application/json' \
    --data "{\"endpoint\":\"127.0.0.1:$WORKER_PORT\",\"gpu_group\":\"$GPU_GROUP\"}" >/dev/null

printf '\nMiniCPM-o Demo ready\n'
printf 'URL: https://127.0.0.1:%s/omni\n' "$GATEWAY_PORT"
printf 'Audio duplex: https://127.0.0.1:%s/audio_duplex\n' "$GATEWAY_PORT"
printf 'Worker status: https://127.0.0.1:%s/workers\n' "$GATEWAY_PORT"
printf 'Logs: %s\n' "$RUN_DIR"
printf 'Accept the self-signed certificate warning on first access.\n'
