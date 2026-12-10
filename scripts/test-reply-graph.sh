#!/usr/bin/env bash
# Run from any directory in a Codespace. Keep optional packages out of the server environment.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x "$root/backend/.venv/bin/python" ]]; then
    python_bin="$root/backend/.venv/bin/python"
fi
if ! "$python_bin" -c 'import numpy' >/dev/null 2>&1; then
    env_dir="${XDG_CACHE_HOME:-$HOME/.cache}/neuroforge/reply-graph/$("$python_bin" -c 'import sys; print(sys.implementation.cache_tag)')"
    if [[ ! -x "$env_dir/bin/python" ]]; then
        "$python_bin" -m venv "$env_dir"
    fi
    python_bin="$env_dir/bin/python"
    if ! "$python_bin" -c 'import numpy' >/dev/null 2>&1; then
        "$python_bin" -m pip install 'numpy>=1.24,<3'
    fi
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$python_bin" "$root/experiments/reply_graph/benchmark.py" "$@"
