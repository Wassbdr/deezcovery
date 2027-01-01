#!/usr/bin/env bash
# Reduced but real run of the short chain of docs/reproduire.md on SYNTHETIC data (no Deezer data), on CPU:
# synth data -> split -> candidates -> features v8 -> LightGBM lambdarank -> CSV -> official checks and score.
# The score says nothing about the quality of the model on real playlists.
#
#   bash data_challenge/demo.sh                             works in a temporary folder, removed at the end
#   DEMO_DIR=/path/to/folder bash data_challenge/demo.sh    keeps the folder (it must not exist yet)
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The chain writes to <parent of data_challenge>/data, so it runs from a copy: a real data/ folder is never touched.
if [[ -n "${DEMO_DIR:-}" ]]; then
  [[ -e "$DEMO_DIR" ]] && { echo "DEMO_DIR already exists: $DEMO_DIR" >&2; exit 1; }
  mkdir -p "$DEMO_DIR"
  WORK="$(cd "$DEMO_DIR" && pwd)"
else
  WORK="$(mktemp -d)"
  trap 'rm -rf "$WORK"' EXIT
fi
mkdir -p "$WORK/data_challenge"
cp -r "$PROJECT/dc" "$PROJECT/evaluate.py" "$PROJECT/validate_submission.py" "$PROJECT/demo_eval.py" "$WORK/data_challenge/"
cd "$WORK/data_challenge"

export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export SYN_PLAYLISTS=${SYN_PLAYLISTS:-10000} SYN_TRACKS=${SYN_TRACKS:-15000}
export SYN_TEST=${SYN_TEST:-700}                        # test playlists (7,000 in the challenge)
export SPLIT_SCALE=${SPLIT_SCALE:-0.05}                 # 1,500 training queries and 500 dev queries
export N_CAND=${N_CAND:-100}                            # candidates re-ranked per playlist (500 in the real chain)
export DC_PROCS=${DC_PROCS:-2} LGB_THREADS=${LGB_THREADS:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-1}        # one thread per process: the demo uses about 2 cores

run() { uv run --frozen --project "$PROJECT" python "$@"; }
step() { echo; echo "== $1"; }
SETS="rr_train dev test"

step "1/6 synthetic data"
run -m dc.synth
step "2/6 split, inverted index, metadata"
run -m dc.split
run -m dc.build_inv
run -m dc.build_meta
step "3/6 candidates (title, playlist neighbourhood, prefix)"
run -m dc.gen_title $SETS
run -m dc.gen_knn ref $SETS
run -m dc.gen_knn_next $SETS
run -m dc.gen_prefix $SETS
run -m dc.make_run ref_v0 knn_ref --sets $SETS
step "4/6 features"
run -m dc.feats $SETS
run -m dc.feats2 $SETS
SRC=v2 DST=v3 run -m dc.feats3 $SETS
SRC=v3 DST=v4 run -m dc.feats3 $SETS
run -m dc.feats5 $SETS
run -m dc.feats6 $SETS
run -m dc.feats8 $SETS
step "5/6 LightGBM re-ranker"
run -m dc.rerank m_lgb_v8 --ver v8 --objective lambdarank --n-train 1200 --n-valid 300 \
    --lr 0.05 --leaves 63 --min-leaf 50 --rounds 100 --predict dev test
run -m dc.compose_run m8 m_lgb_v8 ref_v0 title_only --sets dev test
run -m dc.harness score m8 --vs ref_v0 --sets dev
step "6/6 submission CSV, format check, score of the dev split with evaluate.py"
mkdir -p submissions
run -m dc.make_csv m8 submissions/demo.csv
run validate_submission.py submissions/demo.csv
run demo_eval.py m8

echo
echo "Synthetic data: this score only shows that the chain runs end to end."
[[ -n "${DEMO_DIR:-}" ]] && echo "Outputs kept in $WORK"
exit 0
