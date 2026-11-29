"""« Titre seul » : le re-ranker (avec ou sans les nouveaux blocs) contre le simple comptage du titre exact, sur les
requêtes « titre seul » et « titre + 1 » du grand banc.     python -m explore.title_only_cmp
"""
import numpy as np

from dc.common import SCEN_NAMES, hm, log, paired_bootstrap
from dc.feats8 import FEATURES
from explore.bench import OUT, Bench

b = Bench()
scen = b.q.scen[b.na:]
ref = b.evaluate(b.X[b.n_tr:, FEATURES.index("knn_score")].astype(np.float64))      # order of the first-stage score
runs = {"count / first-stage order": ref}
for n in ("base", "title_tok", "pack_first", "pack_second", "pack_all", "pack_all_q1", "stack_prf"):
    if (OUT / f"{n}.npz").exists():
        z = np.load(OUT / f"{n}.npz")
        runs[n] = (z["ndcg"], z["recall"])
for sc in (0, 1):
    m = scen == sc
    log(f"--- {SCEN_NAMES[sc]} ({m.sum()} queries)")
    for n, (nd, rc) in runs.items():
        obs, lo, hi, _ = paired_bootstrap((ref[0][m], ref[1][m]), (nd[m], rc[m]), scen[m])
        log(f"   {n:28s} score {hm(nd[m].mean(), rc[m].mean()):.4f} (ndcg {nd[m].mean():.4f}, recall {rc[m].mean():.4f})  Δ vs count {obs:+.4f} [{lo:+.4f}, {hi:+.4f}]")
