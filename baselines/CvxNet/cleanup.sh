#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

FREEZE_FILE="${SCRIPT_DIR}/venv-freeze.txt"

show_size() {
  local path="$1"
  if [[ -e "${path}" ]]; then
    du -sh "${path}"
  fi
}

remove_path() {
  local path="$1"
  if [[ -e "${path}" ]]; then
    rm -rf "${path}"
    printf 'Removed %s\n' "${path}"
  else
    printf 'Skipped %s (not found)\n' "${path}"
  fi
}

printf 'Cleanup target sizes:\n'
show_size ".venv"
show_size "tmp_ngc"

if [[ -x ".venv/bin/pip" ]]; then
  printf '\nSaving installed packages to %s\n' "${FREEZE_FILE}"
  ".venv/bin/pip" freeze > "${FREEZE_FILE}"
fi

printf '\nRemoving local artifacts...\n'
remove_path ".venv"
remove_path "tmp_ngc"

printf '\nCleanup complete.\n'
if [[ -f "${FREEZE_FILE}" ]]; then
  printf 'Saved environment snapshot to %s\n' "${FREEZE_FILE}"
fi
