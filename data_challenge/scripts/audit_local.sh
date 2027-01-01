#!/usr/bin/env bash
DC_ROOT="${DC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"   # repository root
# Laptop: the audits that need the raw metadata and the official evaluate.py, plus the feature shift of the local tree.
R="bash $DC_ROOT/data_challenge/run.sh"
$R uv run python -m dc.audit truth 2>&1 | grep -v -i warn
$R uv run python -m dc.audit emb 2>&1 | grep -v -i warn
$R uv run python -m dc.audit shift v8 2>&1 | grep -E 'flag|<--|rows'
date +%H:%M:%S
