#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Laptop helper for the exploration branch's Modal app.
#   bash explore/mx.sh deploy                         (re)deploy dc-explore with the current code
#   bash explore/mx.sh run <name> "<command>" [big]   spawn a job on the deployed app (detached)
#   bash explore/mx.sh log <name> [lines]             tail of /explore/logs/<name>.log
#   bash explore/mx.sh put <local> <remote under /explore>
#   bash explore/mx.sh ls [path]
export PATH="$HOME/.local/bin:$PATH"
cd $DC_ROOT/data_challenge
M="uv run --no-project --with modal modal"
case "$1" in
  deploy) $M deploy explore/modal_x.py 2>&1 | grep -iE "error|deployed" | tail -2; sleep 20 ;;
  run) uv run --no-project --with modal python explore/mspawn.py "$2" "$3" "${4:-}" ;;
  log) T=$(mktemp -d); timeout 90 $M volume get --force deezcovery-dc "/explore/logs/$2.log" "$T/" >/dev/null 2>&1; tail -n "${3:-25}" "$T/$2.log"; rm -rf "$T" ;;
  put) $M volume put --force deezcovery-dc "$2" "/explore/$3" 2>&1 | tail -1 ;;
  ls) $M volume ls deezcovery-dc "${2:-/explore}" ;;
esac
