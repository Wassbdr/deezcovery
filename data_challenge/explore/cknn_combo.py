"""E3: which diversified contrastive encoders add something ON TOP of the transmitted one (x_cknn_vote / x_cknn_item)?
  BENCH9=1 python -m explore.cknn_combo <tag> [<tag> ...]      e.g. _n10 _last _noid _n10l ; "all" = every tag together
"""
import sys

import numpy as np

from explore.bench import Bench
from explore.stfeats import rank_in_query
from explore.xc import X

b = Bench()
nq = len(b.sel)


def cols(tag):
    out = {}
    for name in (f"x_cknn_vote{tag}", f"x_cknn_item{tag}"):
        s = np.load(X / "nn" / name / "rr_train.npy", mmap_mode="r")[b.rows].astype(np.float64)
        best = np.zeros(nq); np.maximum.at(best, b.qi, s)
        out[name] = s; out[name + "_rank"] = rank_in_query(s, b.qi, b.ptr).astype(np.float32); out[name + "_gap"] = best[b.qi] - s
    return out


ref = cols("")
tags = [t for t in sys.argv[1:] if t != "all"]
every = dict(ref)
for t in tags:
    c = cols(t)
    every.update(c)
    b.run(f"cknn2_plus{t}", extra={**ref, **c}, vs="cknn2")
if "all" in sys.argv[1:]:
    b.run("cknn2_plus_all", extra=every, vs="cknn2")
