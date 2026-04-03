#!/usr/bin/env bash

set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-cmpt764:rtx5090}"
USE_SUDO="${USE_SUDO:-1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HOST_UID="${HOST_UID:-$(id -u)}"
HOST_GID="${HOST_GID:-$(id -g)}"
CONTAINER_REPO_ROOT="/workspace"
CONTAINER_WORKDIR="/work"
CONTAINER_SKEL_BINARY="/usr/local/bin/skel"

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
  $0 run input_mesh.{obj,stl,off,ply,ts,vtp} [output.{obj,ply}] [--format obj|ply] [--stride N]
  $0 batch directory regex [--format obj|ply] [--stride N]
  $0 shell

Environment:
  IMAGE_TAG   Shared Docker image tag to use (default: cmpt764:rtx5090)
  USE_SUDO    Set to 0 to use docker without sudo (default: 1)
  HOST_UID    UID to run inside the container (default: current user)
  HOST_GID    GID to run inside the container (default: current user)

Examples:
  $0 run bunny.obj
  $0 batch ./meshes '.*\.(obj|stl|off|ply)$'
  $0 run bunny.obj bunny.skeleton.ply --format ply --stride 4
  $0 shell

Notes:
  The run command defaults to PLY output unless you provide --format
  or an output filename ending in .obj or .ply.
  The batch command matches the regex against filenames in the target
  directory and writes outputs next to each source mesh.
  If the shared image is missing, build it first with ../build-container.sh.
EOF
}

ensure_image() {
  if ! docker_cmd image inspect "$IMAGE_TAG" >/dev/null 2>&1; then
    echo "Docker image '$IMAGE_TAG' not found." >&2
    echo "Build it first with $REPO_ROOT/build-container.sh" >&2
    exit 1
  fi
}

docker_run_with_mounts() {
  local host_workdir="$1"
  shift

  docker_cmd run \
    --rm \
    --user "${HOST_UID}:${HOST_GID}" \
    -e HOME=/tmp \
    -v "$REPO_ROOT:$CONTAINER_REPO_ROOT" \
    -v "$host_workdir:$CONTAINER_WORKDIR" \
    -w "$CONTAINER_WORKDIR" \
    "$IMAGE_TAG" \
    "$@"
}

prepare_run_args() {
  RUN_ARGS=("$@")

  local has_format=0
  local output_path=""
  local i
  for ((i = 1; i < ${#RUN_ARGS[@]}; ++i)); do
    case "${RUN_ARGS[i]}" in
      --format|--format=*)
        has_format=1
        if [[ "${RUN_ARGS[i]}" == "--format" ]]; then
          ((++i))
        fi
        ;;
      --stride)
        ((++i))
        ;;
      --stride=*)
        ;;
      -*)
        ;;
      *)
        if [[ -z "$output_path" ]]; then
          output_path="${RUN_ARGS[i]}"
        fi
        ;;
    esac
  done

  if [[ "$has_format" == "0" ]]; then
    case "$output_path" in
      *.obj|*.ply)
        ;;
      *)
        RUN_ARGS+=(--format ply)
        ;;
    esac
  fi
}

run_skeleton() {
  if [[ $# -lt 1 ]]; then
    usage
    exit 1
  fi

  ensure_image
  run_skeleton_in_dir "$PWD" "$@"
}

run_skeleton_in_dir() {
  local dir="$1"
  shift

  prepare_run_args "$@"
  (
    cd "$dir"
    docker_run_with_mounts "$PWD" "$CONTAINER_SKEL_BINARY" "${RUN_ARGS[@]}"
  )
}

batch_skeletons() {
  if [[ $# -lt 2 ]]; then
    usage
    exit 1
  fi

  local dir="$1"
  local regex="$2"
  shift 2

  if [[ ! -d "$dir" ]]; then
    echo "Directory not found: $dir" >&2
    exit 1
  fi

  local -a files=()
  local path
  local name
  while IFS= read -r -d '' path; do
    name="${path##*/}"
    if [[ "$name" =~ $regex ]]; then
      files+=("$path")
    fi
  done < <(find "$dir" -maxdepth 1 -type f -print0)

  if [[ ${#files[@]} -eq 0 ]]; then
    echo "No files in '$dir' matched regex: $regex" >&2
    exit 1
  fi

  ensure_image

  local total=0
  local failures=0
  for path in "${files[@]}"; do
    ((++total))
    echo "[$total/${#files[@]}] Processing ${path##*/}"
    if ! run_skeleton_in_dir "$dir" "${path##*/}" "$@"; then
      ((++failures))
      echo "Failed: ${path##*/}" >&2
    fi
  done

  if [[ "$failures" -gt 0 ]]; then
    echo "Completed with $failures failure(s) out of ${#files[@]} file(s)." >&2
    exit 1
  fi

  echo "Completed ${#files[@]} file(s)."
}

open_shell() {
  ensure_image
  docker_cmd run \
    --rm \
    -it \
    --user "${HOST_UID}:${HOST_GID}" \
    -e HOME=/tmp \
    -e SKEL_BIN="$CONTAINER_SKEL_BINARY" \
    -v "$REPO_ROOT:$CONTAINER_REPO_ROOT" \
    -v "$PWD:$CONTAINER_WORKDIR" \
    -w "$CONTAINER_WORKDIR" \
    "$IMAGE_TAG" \
    bash
}

case "${1:-}" in
  run)
    shift
    run_skeleton "$@"
    ;;
  batch)
    shift
    batch_skeletons "$@"
    ;;
  shell)
    shift
    open_shell "$@"
    ;;
  -h|--help|help|"")
    usage
    ;;
  *)
    run_skeleton "$@"
    ;;
esac
