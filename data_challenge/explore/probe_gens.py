"""O4: do the other existing generators hold PRECISE candidates that the re-ranker never sees (it only scores knn_ref@500)?
For each generator and depth K: its top-K tracks absent from knn_ref@500 -> count per query and hit rate, to compare
with the model's marginal precision (ranks 41-50: 0.114 on bench_b).   bash explore/run.sh explore.probe_gens
"""
import numpy as np

from dc.common import KEY, SCEN_NAMES, log
from explore.bench import Bench
from explore.xc import cands_for

b = Bench(load_x=False)
nb = len(b.sel) - b.na
pos = {int(v): i for i, v in enumerate(b.qb)}
scen = b.q.scen[b.na:]
hq = np.repeat(np.arange(nb), b.nh[b.na:])
hk = hq * KEY + b.htid[b.hptr[b.na]:]
ckey = (b.qi[b.n_tr:] - b.na) * KEY + b.tid[b.n_tr:]
for g in ("knn_ref", "prefix", "knn_next", "title_exact", "cf", "knn_K1000_a2"):
    cq, ct, cr = cands_for(g, "rr_train", b.qb, 1000)
    ci = np.fromiter((pos[int(v)] for v in cq), np.int64, len(cq))
    k = ci * KEY + ct
    hit = np.isin(k, hk)
    out = ~np.isin(k, ckey)
    w = 1.0 / b.nh[b.na + ci]
    for lo, hi in ((0, 20), (20, 50), (50, 100), (100, 200), (200, 500), (500, 1000)):
        m = (cr >= lo) & (cr < hi) & out
        if m.sum() < 50:
            continue
        log(f"[{g}] ranks {lo + 1}-{hi} outside knn_ref@500: {m.sum() / nb:6.1f} per query, hit rate {hit[m].mean():.4f}, mass {np.sum(w * hit * m) / nb:.4f} | "
            + " ".join(f"{SCEN_NAMES[s][:8]} {hit[m & (scen[ci] == s)].mean() if (m & (scen[ci] == s)).sum() > 20 else float('nan'):.3f}" for s in range(6)))
