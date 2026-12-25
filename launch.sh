#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_PORT="${BACKEND_PORT:-18420}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
VENV_UVICORN="${ROOT_DIR}/.venv/bin/uvicorn"

if [[ ! -x "${VENV_UVICORN}" ]]; then
  echo "Error: ${VENV_UVICORN} not found. Run: uv pip install --python .venv/bin/python -e \".[hf,web]\"" >&2
  exit 1
fi

if [[ ! -d "${ROOT_DIR}/web/node_modules" ]]; then
  echo "Error: web/node_modules not found. Run: pnpm --dir web install" >&2
  exit 1
fi

if ! command -v pnpm >/dev/null 2>&1; then
  echo "Error: pnpm not found in PATH." >&2
  exit 1
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  local exit_code=$?
  trap - INT TERM EXIT
  if [[ -n "${FRONTEND_PID}" ]] && kill -0 "${FRONTEND_PID}" 2>/dev/null; then
    kill -TERM -"${FRONTEND_PID}" 2>/dev/null || kill -TERM "${FRONTEND_PID}" 2>/dev/null || true
  fi
  if [[ -n "${BACKEND_PID}" ]] && kill -0 "${BACKEND_PID}" 2>/dev/null; then
    kill -TERM "${BACKEND_PID}" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
  exit "${exit_code}"
}

trap cleanup INT TERM EXIT

echo "Starting AIGC Detection local web app..."
echo "  Backend : http://127.0.0.1:${BACKEND_PORT}  (loads available local model in background)"
echo "  Frontend: http://127.0.0.1:${FRONTEND_PORT}"
echo "Press Ctrl+C to stop both services."
echo

set -m
(
  cd "${ROOT_DIR}"
  export HF_HUB_DISABLE_PROGRESS_BARS=1
  export TOKENIZERS_PARALLELISM=false
  exec "${VENV_UVICORN}" aigc_detect.web.server:app \
    --host 127.0.0.1 \
    --port "${BACKEND_PORT}"
) &
BACKEND_PID=$!

(
  cd "${ROOT_DIR}"
  export BACKEND_PORT="${BACKEND_PORT}"
  exec pnpm --dir web dev --host 127.0.0.1 --port "${FRONTEND_PORT}"
) &
FRONTEND_PID=$!
set +m

while kill -0 "${BACKEND_PID}" 2>/dev/null && kill -0 "${FRONTEND_PID}" 2>/dev/null; do
  sleep 1
done
