#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Train the v6 re-ranker (v5 + prefix-alignment features), compare with lgb_lr_v5.
set -e
R="bash $DC_ROOT/data_challenge/run.sh"
touch $DC_ROOT/data/.heavy.lock
trap 'rm -f $DC_ROOT/data/.heavy.lock' EXIT
while pgrep -f 'dc.feats6' > /dev/null; do sleep 5; done
$R uv run python -m dc.rerank lgb_lr_v6 --ver v6 --objective lambdarank --n-train 22000 --n-valid 3000 --predict dev dev_uniform holdout test
$R uv run python -m dc.harness score lgb_lr_v6 --vs lgb_lr_v5
