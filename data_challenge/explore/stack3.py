"""O6c: second pass, list coherence in the embedding space (the "cluster hypothesis"): a candidate surrounded, among
the 500 candidates, by tracks with a high first-pass probability is more likely to belong to the playlist.
  st_dens4 / st_dens16   sum over the other candidates j of p1_j * max(cos(c, j), 0)^4 (resp. ^16), divided by the sum of p1
  st_nn_p               largest p1_j * cos(c, j) over the other candidates
  st_nn5_p              mean first-pass probability of the 5 nearest candidates
Needs bench/stack_feats.npz (explore.stack).     python -m explore.stack3
"""
import numpy as np

from dc.common import DATA, log
from explore.bench import Bench
from explore.xc import X


def coherence(ptr, tid, p1, cf, cfn):
    names = ("st_dens4", "st_dens16", "st_nn_p", "st_nn5_p")
    out = {k: np.full(len(tid), np.nan, np.float32) for k in names}
    for i in range(len(ptr) - 1):
        a, e = ptr[i], ptr[i + 1]
        t = tid[a:e]
        has = np.where(cfn[t] > 0)[0]
        if len(has) < 8:
            continue
        o = np.argsort(t[has])
        V = np.empty((len(has), 128), np.float32)
        V[o] = cf[t[has][o]].astype(np.float32)
        V /= cfn[t[has]][:, None]
        C = V @ V.T
        np.fill_diagonal(C, 0.0)
        p = p1[a:e][has].astype(np.float32)
        Cp = np.maximum(C, 0)
        tot = max(p.sum(), 1e-9)
        idx = has + a
        out["st_dens4"][idx] = (Cp ** 4) @ p / tot
        out["st_dens16"][idx] = (Cp ** 16) @ p / tot
        out["st_nn_p"][idx] = (C * p[None, :]).max(1)
        nn = np.argpartition(-C, 5, axis=1)[:, :5]
        out["st_nn5_p"][idx] = p[nn].mean(1)
    return out


if __name__ == "__main__":
    b = Bench()
    st = dict(np.load(X / "bench" / "stack_feats.npz"))
    cf = np.load(DATA / "meta" / "cf.npy")
    cfn = np.load(DATA / "meta" / "cf_norm.npy")
    new = coherence(b.ptr, b.tid, st["st_p1"], cf, cfn)
    log("coherence features done")
    np.savez(X / "bench" / "stack3_feats.npz", **new)
    b.run("stack_coh", extra={**st, **new}, vs="stack_all")
