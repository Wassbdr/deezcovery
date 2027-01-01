#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Features v5 (v4 + near-duplicates, normalised transitions, cosine with last 3), train, compare with lgb_lr_v3.
set -e
R="bash $DC_ROOT/data_challenge/run.sh"
touch $DC_ROOT/data/.heavy.lock
trap 'rm -f $DC_ROOT/data/.heavy.lock' EXIT
$R uv run python -m dc.feats5 rr_train dev dev_uniform holdout test
$R uv run python -m dc.rerank lgb_lr_v5 --ver v5 --objective lambdarank --n-train 27000 --n-valid 3000 --predict dev dev_uniform holdout test
$R uv run python -m dc.harness score lgb_lr_v5 --vs lgb_lr_v3
