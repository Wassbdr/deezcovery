#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Candidate for the 20 h slot: wider blend, compared with f8b (submitted) on dev.
set -e
R="bash $DC_ROOT/data_challenge/run.sh"
S="dev dev_uniform holdout test"
$R uv run python -m dc.ens ens9 --ver v8 --models lgb_lr_v8:2 lgb_lr_v8h:2 lgb_lr_v7:1 lgb_lr_v6:1 lgb_lr_v5:1 --sets $S > /dev/null
$R uv run python -m dc.compose_run f9 ens9 ref_v0 title_only --sets $S > /dev/null
$R uv run python -m dc.harness score f9 --vs f8b | grep -E 'ALL|bootstrap'
