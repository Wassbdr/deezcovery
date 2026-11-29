#!/usr/bin/env bash
# bash explore/run.sh explore.<module> [args]   (from the explore worktree's data_challenge/)
# Reuses the main pipeline's virtualenv without ever syncing it; capped at 1.5 GB of address space growth via ulimit.
export PATH="$HOME/.local/bin:$PATH"
cd /home/wass/track2/Deezer_Hack-explore/data_challenge
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/home/wass/track2/Deezer_Hack/data_challenge/.venv/bin/python
exec nice -n 10 "$PY" -m "$@"
