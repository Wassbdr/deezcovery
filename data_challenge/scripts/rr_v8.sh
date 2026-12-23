#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Features v8 (v6 + track-to-track co-occurrence), train, compare with lgb_lr_v6.
set -e
R="bash $DC_ROOT/data_challenge/run.sh"
touch $DC_ROOT/data/.heavy.lock
trap 'rm -f $DC_ROOT/data/.heavy.lock' EXIT
$R env DC_PROCS=4 uv run python -m dc.feats8 rr_train dev dev_uniform holdout test
$R uv run python -m dc.rerank lgb_lr_v8 --ver v8 --objective lambdarank --n-train 22000 --n-valid 3000 --predict dev dev_uniform holdout test
$R uv run python -m dc.harness score lgb_lr_v8 --vs lgb_lr_v6
