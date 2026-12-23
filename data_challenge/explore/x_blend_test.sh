#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Local smoke test of dc/x_blend_class.py (main repo) with two existing local models; dev and dev_uniform only.
cd $DC_ROOT/data_challenge
export OMP_NUM_THREADS=2
nice .venv/bin/python -m dc.x_blend_class x_blend_smoke --models m_lgb_v8 lgb_lr_v5 --step 0.25 --sets dev dev_uniform 2>&1 | tail -22
rm -rf ../data/preds/x_blend_smoke
