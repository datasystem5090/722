#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-cmpt764:rtx5090}"
CONTAINER_NAME="${CONTAINER_NAME:-cmpt764-dev}"
HOST_PORT="${HOST_PORT:-8888}"

exec sudo docker run --rm -it \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  -p "127.0.0.1:${HOST_PORT}:8888" \
  -v "$PWD:/workspace" \
  -w /workspace \
  "${IMAGE}" \
  bash -lc 'jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root'
