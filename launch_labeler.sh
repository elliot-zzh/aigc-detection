#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LABELER_BACKEND_PORT="${LABELER_BACKEND_PORT:-18421}"
LABELER_FRONTEND_PORT="${LABELER_FRONTEND_PORT:-5174}"
LABELER_INPUT_DIR="${LABELER_INPUT_DIR:-}"
LABELER_OUTPUT_DIR="${LABELER_OUTPUT_DIR:-data/human_labels}"
VENV_UVICORN="${ROOT_DIR}/.venv/bin/uvicorn"

if [[ ! -x "${VENV_UVICORN}" ]]; then
  echo "Error: ${VENV_UVICORN} not found. Run: uv pip install --python .venv/bin/python -e \".[hf,web]\"" >&2
  exit 1
fi

if [[ ! -d "${ROOT_DIR}/web_labeler/node_modules" ]]; then
  echo "Error: web_labeler/node_modules not found. Run: pnpm --dir web_labeler install --offline" >&2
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

echo "Starting AIGC Human Labeler web app..."
echo "  Backend   : http://127.0.0.1:${LABELER_BACKEND_PORT}  (lightweight, no ML models)"
echo "  Frontend  : http://127.0.0.1:${LABELER_FRONTEND_PORT}"
echo "  Input dir : ${LABELER_INPUT_DIR:-<not set — configure in UI or export LABELER_INPUT_DIR>}"
echo "  Output dir: ${LABELER_OUTPUT_DIR}"
echo "Press Ctrl+C to stop both services."
echo

set -m
(
  cd "${ROOT_DIR}"
  export LABELER_INPUT_DIR="${LABELER_INPUT_DIR}"
  export LABELER_OUTPUT_DIR="${LABELER_OUTPUT_DIR}"
  exec "${VENV_UVICORN}" aigc_detect.labeler.server:app \
    --host 127.0.0.1 \
    --port "${LABELER_BACKEND_PORT}"
) &
BACKEND_PID=$!

(
  cd "${ROOT_DIR}"
  export LABELER_BACKEND_PORT="${LABELER_BACKEND_PORT}"
  exec pnpm --dir web_labeler dev --host 127.0.0.1 --port "${LABELER_FRONTEND_PORT}"
) &
FRONTEND_PID=$!
set +m

while kill -0 "${BACKEND_PID}" 2>/dev/null && kill -0 "${FRONTEND_PID}" 2>/dev/null; do
  sleep 1
done
