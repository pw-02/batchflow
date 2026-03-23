#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PROTO_DIR="${ROOT_DIR}/batchflow/proto"
OUT_DIR="${ROOT_DIR}/batchflow/generated"

mkdir -p "${OUT_DIR}"

python -m grpc_tools.protoc \
  -I"${PROTO_DIR}" \
  --python_out="${OUT_DIR}" \
  --grpc_python_out="${OUT_DIR}" \
  "${PROTO_DIR}/batchflow.proto"

touch "${OUT_DIR}/__init__.py"

echo "Generated into ${OUT_DIR}"