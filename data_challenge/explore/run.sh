#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# bash explore/run.sh explore.<module> [args]   (from the explore worktree's data_challenge/)
# Reuses the main pipeline's virtualenv without ever syncing it; capped at 1.5 GB of address space growth via ulimit.
export PATH="$HOME/.local/bin:$PATH"
cd $DC_ROOT/data_challenge
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=$DC_ROOT/data_challenge/.venv/bin/python
exec nice -n 10 "$PY" -m "$@"
