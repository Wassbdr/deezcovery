#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Re-ranker v2 on the top 800 neighbourhood candidates (instead of 500); 16,000 rr_train queries to fit in RAM.
set -e
R="bash $DC_ROOT/data_challenge/run.sh"
touch $DC_ROOT/data/.heavy.lock
trap 'rm -f $DC_ROOT/data/.heavy.lock' EXIT
$R env N_CAND=800 VER=v1c800 MAX_Q=16000 uv run python -m dc.feats rr_train
$R env N_CAND=800 VER=v1c800 uv run python -m dc.feats dev dev_uniform
$R env SRC=v1c800 DST=v2c800 uv run python -m dc.feats2 rr_train dev dev_uniform
$R uv run python -m dc.rerank lgb_lr_v2c800 --ver v2c800 --objective lambdarank --n-train 13500 --n-valid 2500
$R uv run python -m dc.harness score lgb_lr_v2c800 --vs lgb_lr_v2
