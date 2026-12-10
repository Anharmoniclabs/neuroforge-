#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cache="${XDG_CACHE_HOME:-$HOME/.cache}/neuroforge/openhermes"
if command -v uv >/dev/null; then
    runner=uv
else
    runner="$cache/bootstrap/bin/uv"
    if [[ ! -x "$runner" ]]; then
        mkdir -p "$cache"
        python3 -m venv "$cache/bootstrap"
        "$cache/bootstrap/bin/python" -m pip install uv
    fi
fi
# Use a separate CPU-only environment even when the Codespace uses Python 3.14.
export UV_PROJECT_ENVIRONMENT="$cache/env"
interpreter=3.11
for candidate in python3.11 python3.12; do
    if command -v "$candidate" >/dev/null; then
        interpreter="$(command -v "$candidate")"
        break
    fi
done
if [[ $# -eq 0 ]]; then set -- train; fi
if [[ "$1" == test ]]; then
    exec "$runner" run --project "$root/experiments/openhermes" --python "$interpreter" \
        python -m unittest discover -s "$root/experiments/openhermes"
fi
exec "$runner" run --project "$root/experiments/openhermes" --python "$interpreter" \
    python "$root/experiments/openhermes/chat.py" "$@"
