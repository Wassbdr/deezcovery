#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# bash explore/mwait.sh <max minutes> <name> [<name> ...]   wait until every job log has its "exit" line, then print the [bench] lines
export PATH="$HOME/.local/bin:$PATH"
cd $DC_ROOT/data_challenge
MAX=$1; shift
T=$(mktemp -d)
for i in $(seq 1 $((MAX * 2))); do
  done_all=1
  for n in "$@"; do
    if ! grep -q "^===== $n exit" "$T/$n.log" 2>/dev/null; then
      timeout 60 uv run --no-project --with modal modal volume get --force deezcovery-dc "/explore/logs/$n.log" "$T/" >/dev/null 2>&1
      grep -q "^===== $n exit" "$T/$n.log" 2>/dev/null || done_all=0
    fi
  done
  [ $done_all = 1 ] && break
  sleep 30
done
for n in "$@"; do echo "--- $n"; grep -E "bench\]|gain of new|exit|Error|Traceback|\[H1|\[full|\[first|\[last3|tm_|own top" "$T/$n.log" | cut -c1-900 | tail -${LINES_PER:-14}; done
rm -rf "$T"
