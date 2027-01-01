#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Launch a command fully detached (survives the end of the calling session). Output: data/logs/<name>.log
#   bash scripts/bg.sh <name> <cmd...>
name="$1"; shift
mkdir -p $DC_ROOT/data/logs
setsid nohup bash $DC_ROOT/data_challenge/run.sh "$@" > "$DC_ROOT/data/logs/$name.log" 2>&1 < /dev/null &
disown
echo "started $name (pid $!)"
