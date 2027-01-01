#!/usr/bin/env bash
# End-to-end smoke test of the synthetic data path, in a throwaway copy outside the repo (never touches the real data/).
# Larger than demo.sh (100,000 playlists, full validation sets), candidates only, no re-ranker.
#   bash data_challenge/scripts/synth_test.sh
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
T="$WORK/data_challenge"
mkdir -p "$T/submissions"
cp -r "$SRC/dc" "$SRC/evaluate.py" "$SRC/validate_submission.py" "$T/"
cd "$T"
export PYTHONPATH="$T" PYTHONUNBUFFERED=1
py() { uv run --frozen --project "$SRC" python "$@"; }
export SYN_PLAYLISTS=${SYN_PLAYLISTS:-100000} SYN_TRACKS=${SYN_TRACKS:-120000}
py -m dc.synth
py -m dc.split
py -m dc.build_inv
py -m dc.build_meta
py -m dc.gen_title dev dev_uniform test
py -m dc.gen_knn ref dev dev_uniform test
py -m dc.make_run ref_v0 knn_ref --sets dev dev_uniform test
py -m dc.harness score ref_v0 --sets dev
py -m dc.harness ceiling knn_ref title_exact --sets dev
py -m dc.make_csv ref_v0 "$T/submissions/synth.csv"
py validate_submission.py "$T/submissions/synth.csv"
