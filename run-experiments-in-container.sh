#!/usr/bin/env bash

set -euo pipefail

IMAGE="${IMAGE:-cmpt764:rtx5090}"
CONTAINER_NAME="${CONTAINER_NAME:-cmpt764-experiments}"
USE_SUDO="${USE_SUDO:-1}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

docker_cmd() {
  if [[ "$USE_SUDO" == "1" ]]; then
    sudo docker "$@"
  else
    docker "$@"
  fi
}

usage() {
  cat <<EOF
Usage:
  $0 <experiment_name> [<experiment_name> ...]

Environment:
  IMAGE           Docker image tag to run (default: cmpt764:rtx5090)
  CONTAINER_NAME  Container name to use (default: cmpt764-experiments)
  USE_SUDO        Set to 0 to use docker without sudo (default: 1)

Examples:
  $0 all
  $0 baseline_run
  $0 baseline_run high_density_run
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || "${1:-}" == "help" ]]; then
  usage
  exit 0
fi

if [[ "$#" -lt 1 ]]; then
  usage
  exit 2
fi

if ! docker_cmd image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Docker image '$IMAGE' not found." >&2
  echo "Build it first with ./build-container.sh" >&2
  exit 1
fi

docker_cmd run --rm -it \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  -e SKEL_BIN=/usr/local/bin/skel \
  -v "${REPO_ROOT}:/workspace" \
  -w /workspace \
  "${IMAGE}" \
  bash -lc 'cd /workspace && ./experiment_runner.py "$@"' bash "$@"
