#!/bin/bash
set -uo pipefail

# Start the adapter when the app is ready to accept private API and authorization requests.
start_bridge() {
    while ! curl -fsS --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1; do
        sleep 1
    done
    exec gosu 10001:10001 /usr/local/bin/wechat-kf
}

# Forward container shutdown to both processes before the shared data mounts are released.
stop_children() {
    kill -TERM "$app_pid" "$bridge_pid" 2>/dev/null || true
    wait "$app_pid" 2>/dev/null || true
    wait "$bridge_pid" 2>/dev/null || true
}

./scripts/docker-entrypoint.sh "$@" &
app_pid=$!
start_bridge &
bridge_pid=$!
trap 'stop_children; exit 143' TERM INT

# The original app remains available if customer service cannot start.
wait "$app_pid"
status=$?
stop_children
exit "$status"
