"""H3: trajectory of the playlist in the collaborative embedding space, as re-ranker features (the generator form is
ruled out by the general result: nothing outside the 500 candidates is precise enough).
  cos(candidate, last + g * (last - centroid)), g in {0.5, 1}; cos with the linear regression of the embedding on the
  position, extrapolated to n+5, n+15, n+30; drift = cos(candidate, centroid of the second half) - cos(first half).
  python -m explore.h3_traj      (bench rows)
"""
import numpy as np

from dc.common import DATA, log
from explore.bench import Bench
from explore.xc import X

b = Bench()
cf = np.load(DATA / "meta" / "cf.npy", mmap_mode="r")
cfn = np.load(DATA / "meta" / "cf_norm.npy")
names = ("h3_g05", "h3_g1", "h3_reg5", "h3_reg15", "h3_reg30", "h3_drift", "h3_speed")
extra = {k: np.full(len(b.tid), np.nan, np.float32) for k in names}


def unit(t):
    o = np.argsort(t)
    v = np.empty((len(t), 128), np.float32)
    v[o] = cf[t[o]].astype(np.float32)
    return v / np.maximum(cfn[t], 1e-9)[:, None]


def nz(v):
    return v / max(np.linalg.norm(v), 1e-9)


for i in range(len(b.sel)):
    s = b.q.seeds(i)
    keep = cfn[s] > 0
    if keep.sum() < 4 or b.q.scen[i] == 5:                 # needs an ordered prefix
        continue
    pos = np.where(keep)[0].astype(np.float32)
    U = unit(s[keep])
    a, e = b.ptr[i], b.ptr[i + 1]
    c = b.tid[a:e]
    has = cfn[c] > 0
    if not has.any():
        continue
    C = unit(c[has])
    idx = np.where(has)[0] + a
    cen, last = nz(U.mean(0)), U[-1]
    extra["h3_g05"][idx] = C @ nz(last + 0.5 * (last - cen))
    extra["h3_g1"][idx] = C @ nz(last + 1.0 * (last - cen))
    pm = pos.mean()
    slope = ((pos - pm)[:, None] * (U - U.mean(0))).sum(0) / max(((pos - pm) ** 2).sum(), 1e-9)
    icpt = U.mean(0) - slope * pm
    n = len(s)
    for k, d in (("h3_reg5", 5), ("h3_reg15", 15), ("h3_reg30", 30)):
        extra[k][idx] = C @ nz(icpt + slope * (n - 1 + d))
    h = len(U) // 2
    extra["h3_drift"][idx] = C @ nz(U[h:].mean(0)) - C @ nz(U[:h].mean(0))
    extra["h3_speed"][a:e] = float(np.linalg.norm(slope))
np.savez(X / "bench" / "h3_feats.npz", **extra)
log("features done")
b.run("h3_traj", extra=extra)
