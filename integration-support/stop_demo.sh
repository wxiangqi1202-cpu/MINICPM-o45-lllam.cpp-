#!/usr/bin/env bash
set -euo pipefail

SUPPORT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${INTEGRATION_CONFIG:-$SUPPORT_DIR/integration.env}"
[[ -f "$CONFIG" ]] || { printf 'Missing config: %s\n' "$CONFIG" >&2; exit 1; }
set -a
source "$CONFIG"
set +a

RUN_DIR="$DEMO_DIR/.integration-run"
FAILED=0

stop_one() {
    local name="$1" file="$2" expected="$3"
    [[ -f "$file" ]] || { printf '%s: no PID file.\n' "$name"; return; }
    local pid cmd
    pid="$(tr -d '[:space:]' < "$file")"
    [[ "$pid" =~ ^[0-9]+$ ]] || { printf '%s: invalid PID file.\n' "$name" >&2; return 1; }
    if ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$file"
        printf '%s: already stopped.\n' "$name"
        return
    fi
    cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    [[ "$cmd" == *"$expected"* ]] || {
        printf '%s: PID %s belongs to another process; refusing to kill.\n' "$name" "$pid" >&2
        return 1
    }
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        kill -0 "$pid" 2>/dev/null || { rm -f "$file"; printf '%s stopped.\n' "$name"; return; }
        sleep 0.5
    done
    printf '%s did not stop in 15 seconds.\n' "$name" >&2
    return 1
}

stop_one Gateway "$RUN_DIR/gateway.pid" gateway.py || FAILED=1
stop_one Worker "$RUN_DIR/worker.pid" worker.py || FAILED=1
stop_one Backend "$RUN_DIR/backend.pid" omni-server-wrapper || FAILED=1

remaining="$(ss -ltnp 2>/dev/null | grep -E ':(${GATEWAY_PORT:-8006}|${INTERNAL_PORT:-8007}|${WORKER_PORT:-22400}|${BACKEND_PORT:-28100}) ' || true)"
if [[ -n "$remaining" ]]; then
    printf 'Ports still occupied:\n%s\n' "$remaining" >&2
    FAILED=1
fi

(( FAILED == 0 )) || exit 1
printf 'MiniCPM-o Demo stopped.\n'
