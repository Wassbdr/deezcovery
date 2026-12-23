#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Full-size continuation-neighbourhood candidates for every set, then its real ceiling on dev.
set -e
R="bash $DC_ROOT/data_challenge/run.sh"
touch $DC_ROOT/data/.heavy.lock
trap 'rm -f $DC_ROOT/data/.heavy.lock' EXIT
$R env DC_PROCS=5 uv run python -m dc.gen_knn_next
$R uv run python -m dc.harness ceiling knn_ref knn_next --sets dev
