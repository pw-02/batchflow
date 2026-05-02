#!/usr/bin/env bash
set -euo pipefail

BATCHFLOW_HOST="${BATCHFLOW_HOST:-127.0.0.1}"
BATCHFLOW_PORT="${BATCHFLOW_PORT:-50051}"
BATCHFLOW_ADDR="${BATCHFLOW_HOST}:${BATCHFLOW_PORT}"

LOG_DIR="${LOG_DIR:-logs/experiment_runtime}"
mkdir -p "${LOG_DIR}"

echo "Starting BatchFlow..."
python -m batchflow.deployment.launch_batchflow \
  > "${LOG_DIR}/batchflow.out" \
  2> "${LOG_DIR}/batchflow.err" &

BATCHFLOW_PID=$!

cleanup() {
  echo "Stopping BatchFlow..."
  kill "${BATCHFLOW_PID}" 2>/dev/null || true
  wait "${BATCHFLOW_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Waiting for BatchFlow coordinator at ${BATCHFLOW_ADDR}..."

python - <<PY
import socket
import time
import sys

host = "${BATCHFLOW_HOST}"
port = int("${BATCHFLOW_PORT}")
deadline = time.time() + 60

while time.time() < deadline:
    try:
        with socket.create_connection((host, port), timeout=1):
            print("Coordinator is ready")
            sys.exit(0)
    except OSError:
        time.sleep(0.5)

print(f"Timed out waiting for {host}:{port}", file=sys.stderr)
sys.exit(1)
PY

echo "Running experiment..."
python -m experiments.run_experiment \
  system=batchflow \
  system.client.coordinator_address="${BATCHFLOW_ADDR}" \
  "$@"

  #e.g. bash scripts/run_batchflow_experiment.sh workload=imagenet_4_models_single_node_simulated