#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_BIN="${HF_BIN:-$(command -v hf || true)}"
if [[ -z "${HF_BIN}" || ! -x "${HF_BIN}" ]]; then
  echo "Error: hf CLI not found or not executable. Install it or set HF_BIN=/path/to/hf." >&2
  exit 1
fi
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs}"
LOG_FILE="${LOG_DIR}/qwen35_download.log"
mkdir -p "${LOG_DIR}"

REPOS=(
  "Qwen/Qwen3.5-4B-Base"
  "Qwen/Qwen3.5-4B"
)

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "${LOG_FILE}"
}

download_repo() {
  local repo="$1"
  log "START downloading ${repo} via https://hf-mirror.com"
  if HF_ENDPOINT="https://hf-mirror.com" "${HF_BIN}" download "${repo}" --max-workers 4 >>"${LOG_FILE}" 2>&1; then
    log "SUCCESS downloading ${repo} via hf-mirror.com"
    return 0
  fi

  log "MIRROR FAILED for ${repo}; falling back to official Hugging Face"
  if env -u HF_ENDPOINT "${HF_BIN}" download "${repo}" --max-workers 4 >>"${LOG_FILE}" 2>&1; then
    log "SUCCESS downloading ${repo} via official Hugging Face"
    return 0
  fi

  log "FAILED downloading ${repo} from both mirror and official endpoint"
  return 1
}

overall_status=0
for repo in "${REPOS[@]}"; do
  if ! download_repo "${repo}"; then
    overall_status=1
  fi
done

log "ALL DONE (exit=${overall_status})"
exit "${overall_status}"
