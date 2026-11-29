# Machine 2: last candidate of the challenge (decided at 11:28): the refitted networks and their
# non-refitted counterparts together in one rank-position mix, holdout and test only, title-only from tb_v3x.
#   mx_last = s2_g4dA12R x1 + s2_g4dA18 x1 + (refitted v9h4 family if it exists) x1 + s2_g4bC12 x1
#             + s2_m1n_cR x2 + s2_m1n_c2 x2        -> run f24Rz, sent to the hub
# Judged once on holdout against f24Rx (scripts/finalist_refit.sh f24Rz f24Rx).
set -e
cd /data/t2/Deezer_Hack/data_challenge; export PYTHONPATH=$PWD OMP_NUM_THREADS=8
S="holdout test"
B=""; [ -f ../data/preds/ant_g4bCR/test.npy ] && [ -f ../data/preds/ant_g4bCR/holdout.npy ] && B="ant_g4bCR:1"
echo "refitted v9h4 family: ${B:-absent}"
python -m dc.s2_mix mx_last s2_g4dA12R:1 s2_g4dA18:1 $B s2_g4bC12:1 s2_m1n_cR:2 s2_m1n_c2:2 --sets $S > /dev/null
python -m dc.ens ens_f24Rz --ver v8 --models mx_last:1 --sets $S > /dev/null
python -m dc.compose_run f24Rz ens_f24Rz tb_v3x title_only --sets $S > /dev/null
for i in 1 2 3; do rsync -a ../data/runs/f24Rz relay:/vol/out/aws/runs/ && break; sleep 10; done
echo "F24RZ SENT $(date -u +%H:%M:%S)"
