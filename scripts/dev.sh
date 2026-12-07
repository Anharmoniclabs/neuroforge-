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
echo "NEUROFORGE services starting:"
echo "  API:      http://127.0.0.1:8000  (Codespaces port 8000)"
echo "  Frontend: http://127.0.0.1:8080  (open port 8080 in Codespaces)"
echo "  API docs: http://127.0.0.1:8000/docs"
echo "Press Ctrl+C to stop both services."
echo

"$VENV/bin/uvicorn" app:app --host 0.0.0.0 --port 8000 --reload &
API_PID=$!
"$VENV/bin/python" -m http.server 8080 --bind 0.0.0.0 --directory "$ROOT/frontend" &
WEB_PID=$!

cleanup() {
  echo
  echo "Stopping NEUROFORGE services..."
  kill "$API_PID" "$WEB_PID" 2>/dev/null || true
  wait "$API_PID" "$WEB_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

while kill -0 "$API_PID" 2>/dev/null && kill -0 "$WEB_PID" 2>/dev/null; do
  sleep 1
done

echo "ERROR: One of the NEUROFORGE services exited. Check the output above." >&2
exit 1
