# Machine 2: the complete final refit, now that the six v9h4 networks are all refitted (job ant_rk):
#   mx_full = s2_g4dA12R x1 + s2_g4bCR6 (every refitted s2_g4k256_s60xCR present) x1 + s2_m1n_cR x2
# -> run f24Rw (holdout and test only, title-only tb_v3x), sent to the hub; judged once on holdout against f24Rx.
set -e
cd /data/t2/Deezer_Hack/data_challenge; export PYTHONPATH=$PWD OMP_NUM_THREADS=8
S="holdout test"
N=""; for i in 600 601 602 603 604 605; do [ -f ../data/preds/s2_g4k256_s${i}CR/test.npy ] && [ -f ../data/preds/s2_g4k256_s${i}CR/holdout.npy ] && N="$N s2_g4k256_s${i}CR"; done
echo "refitted v9h4 networks: $(echo $N | wc -w)"
python -m dc.s2_avg s2_g4bCR6 $N --sets $S > /dev/null
python -m dc.s2_mix mx_full s2_g4dA12R:1 s2_g4bCR6:1 s2_m1n_cR:2 --sets $S > /dev/null
python -m dc.ens ens_f24Rw --ver v8 --models mx_full:1 --sets $S > /dev/null
python -m dc.compose_run f24Rw ens_f24Rw tb_v3x title_only --sets $S > /dev/null
for i in 1 2 3; do rsync -a ../data/runs/f24Rw relay:/vol/out/aws/runs/ && break; sleep 10; done
echo "F24RW SENT $(date -u +%H:%M:%S)"
