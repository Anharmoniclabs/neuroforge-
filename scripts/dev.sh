#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="$ROOT/backend"
VENV="$BACKEND/.venv"
PYTHON="${PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "ERROR: Python 3 is required but was not found." >&2
  exit 1
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "Creating backend virtual environment..."
  "$PYTHON" -m venv "$VENV"
fi

echo "Checking/installing NEUROFORGE backend dependencies..."
"$VENV/bin/python" -m pip install -r "$BACKEND/requirements.txt"

if [[ "${1:-}" == "--check" ]]; then
  "$VENV/bin/python" -m compileall -q "$BACKEND/app.py"
  echo "Backend Python compile check passed."
  exit 0
fi

cd "$BACKEND"
echo
echo "NEUROFORGE starting on one origin:"
echo "  Workbench: http://127.0.0.1:8000/"
echo "  API:       http://127.0.0.1:8000/api/health"
echo "  API docs:  http://127.0.0.1:8000/docs"
echo "Open forwarded port 8000 in Codespaces. Port 8080 is no longer needed."
echo "Press Ctrl+C to stop."
echo

exec "$VENV/bin/uvicorn" app:app --host 0.0.0.0 --port 8000 --reload
