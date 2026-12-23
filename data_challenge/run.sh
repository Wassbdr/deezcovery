#!/usr/bin/env bash
# Run a command from the repo root with uv on PATH and PYTHONPATH set.
#   bash data_challenge/run.sh <cmd...>            plain
#   LOG=name bash data_challenge/run.sh <cmd...>   also tee to data/logs/name.log
#   (first arg "log:<name>" is a Windows-friendly way to set LOG)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export UV_PROJECT="$ROOT/data_challenge"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/data_challenge"
cd "$ROOT" || exit 1
if [[ "$1" == log:* ]]; then LOG="${1#log:}"; shift; fi
if [[ -n "$LOG" ]]; then
  mkdir -p data/logs
  "$@" 2>&1 | tee "data/logs/$LOG.log"
  exit "${PIPESTATUS[0]}"
fi
exec "$@"
