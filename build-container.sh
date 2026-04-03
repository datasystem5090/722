#!/usr/bin/env bash

set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-cmpt764:rtx5090}"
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
  $0 [docker-build-args...]

Environment:
  IMAGE_TAG   Docker image tag to build (default: cmpt764:rtx5090)
  USE_SUDO    Set to 0 to use docker without sudo (default: 1)

Examples:
  $0
  $0 --build-arg KAOLIN_BUILD_FROM_SOURCE=1
EOF
}

case "${1:-}" in
  -h|--help|help)
    usage
    exit 0
    ;;
esac

docker_cmd build "$@" -f "$REPO_ROOT/env/env.dockerfile" -t "$IMAGE_TAG" "$REPO_ROOT"
