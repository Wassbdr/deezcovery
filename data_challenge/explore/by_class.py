"""Gain of each tested block by richness of the neighbourhood (max number of visible tracks shared with one base
playlist: <= 2, 3-4, 5-7, >= 8) on the up-to-date bench. Reads the per-query results saved by every run; light.
  BENCH9=1 python -m explore.by_class [run ...]
"""
import sys

import numpy as np

from dc.common import Base, hm, log, paired_bootstrap
from explore.bench import OUT, Bench

b = Bench(load_x=False)
base = Base("val")
iptr, irow, _ = base.inv()
nb = len(b.sel) - b.na
mo = np.zeros(nb, np.int64)
for j in range(nb):
    s = b.q.seeds(b.na + j)
    if len(s) == 0:
        continue
    rows = np.concatenate([irow[iptr[t]:iptr[t + 1]] for t in s])
    if len(rows):
        mo[j] = np.unique(rows, return_counts=True)[1].max()
np.save(OUT / "max_overlap.npy", mo)
scen = b.q.scen[b.na:]
classes = (("<= 2", mo <= 2), ("3-4", (mo >= 3) & (mo <= 4)), ("5-7", (mo >= 5) & (mo <= 7)), (">= 8", mo >= 8))
ref = np.load(OUT / "base.npz")
log("class shares of the queries: " + ", ".join(f"{n}: {m.mean():.3f}" for n, m in classes))
log("base (v9p + first pass + list block): " + ", ".join(f"{n}: score {hm(ref['ndcg'][m].mean(), ref['recall'][m].mean()):.4f} (recall {ref['recall'][m].mean():.4f})" for n, m in classes))
for name in (sys.argv[1:] or ["v9p_no_second_pass", "cknn", "cknn2", "cknn2_d512", "cknn3_hybrid", "b9_tk", "b9_ver", "b9_h1", "b9_all", "cknn_both", "cknn2_plus_tk"]):
    f = OUT / f"{name}.npz"
    if not f.exists():
        continue
    z = np.load(f)
    line = f"{name:22s}"
    for n, m in classes:
        obs, lo, hi, _ = paired_bootstrap((ref["ndcg"][m], ref["recall"][m]), (z["ndcg"][m], z["recall"][m]), scen[m])
        line += f" | {n}: {obs:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    obs, lo, hi, _ = paired_bootstrap((ref["ndcg"], ref["recall"]), (z["ndcg"], z["recall"]), scen)
    log(line + f" | all: {obs:+.4f}")
