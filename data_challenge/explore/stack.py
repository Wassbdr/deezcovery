"""O6: second pass with list-context features. A first-pass model scores the 500 candidates (out-of-fold on bench_a,
2 folds; the bench_a model on bench_b). Second-pass features describe each candidate inside the predicted list:
mass of first-pass probability carried by its artist / album / work, its rank inside them, the cosine between the
candidate and the probability-weighted centroid of the 20 best predictions (pseudo-continuation), list entropy.
  bash explore/run.sh explore.stack
"""
import lightgbm as lgb
import numpy as np

from dc.common import DATA, log
from explore.bench import PARAMS, ROUNDS, Bench
from explore.xc import X

b = Bench()
md = DATA / "meta"
artist, album = np.load(md / "artist.npy"), np.load(md / "album.npy")
work = np.load(X / "meta" / "work.npy")
cf = np.load(md / "cf.npy", mmap_mode="r")
cfn = np.load(md / "cf_norm.npy")

# ---- first pass
p1 = np.zeros(len(b.tid), np.float32)
fold = (np.arange(b.na) % 2)[b.qi[:b.n_tr]]
for f in (0, 1):
    tr = fold != f
    m = lgb.train(PARAMS, lgb.Dataset(b.X[:b.n_tr][tr], b.label[:b.n_tr][tr]), ROUNDS)
    p1[:b.n_tr][~tr] = m.predict(b.X[:b.n_tr][~tr])
m = lgb.train(PARAMS, lgb.Dataset(b.X[:b.n_tr], b.label[:b.n_tr]), ROUNDS)
p1[b.n_tr:] = m.predict(b.X[b.n_tr:])
log("first pass done")

nq = len(b.sel)
qi = b.qi
o = np.lexsort((-p1, qi))
rank = np.empty(len(p1), np.int64)
rank[o] = np.arange(len(p1)) - b.ptr[qi[o]]
G = np.int64(1) << 32


def group_feats(code, name):
    c = code[b.tid].astype(np.int64)
    c = np.where(c < 0, -(b.tid.astype(np.int64) + 2), c)
    g = qi * G + (c + (np.int64(1) << 30))
    u, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, weights=p1)
    n = np.bincount(inv)
    mx = np.zeros(len(u)); np.maximum.at(mx, inv, p1)
    top = np.bincount(inv, weights=(rank < 50).astype(np.float64))
    # rank of the candidate inside its group by first-pass score
    oo = np.lexsort((-p1, inv))
    first = np.r_[0, np.flatnonzero(np.diff(inv[oo])) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(oo)]))
    rin = np.empty(len(p1), np.int64)
    rin[oo] = np.arange(len(oo)) - start
    return {f"st_{name}_mass_others": s[inv] - p1, f"st_{name}_n": n[inv], f"st_{name}_max": mx[inv], f"st_{name}_top50": top[inv],
            f"st_{name}_rank_in": rin}


extra = {"st_p1": p1, "st_rank": rank}
for code, name in ((artist, "art"), (album, "alb"), (work, "work")):
    extra.update(group_feats(code, name))
# query level: expected hits in the top 50, score at rank 50
exp50 = np.bincount(qi, weights=p1 * (rank < 50), minlength=nq)
p50 = np.zeros(nq)
m50 = rank == 49
p50[qi[m50]] = p1[m50]
extra["st_exp50"] = exp50[qi]
extra["st_rel50"] = p1 / np.maximum(p50[qi], 1e-6)
# pseudo-continuation centroid: probability-weighted mean embedding of the 20 best predictions
cos = np.full(len(p1), np.nan, np.float32)
for i in range(nq):
    a, e = b.ptr[i], b.ptr[i + 1]
    t = b.tid[a:e]
    top = np.where((rank[a:e] < 20) & (cfn[t] > 0))[0]
    if len(top) == 0:
        continue
    ts = np.sort(np.unique(t))
    V = cf[ts].astype(np.float32) / np.maximum(cfn[ts], 1e-9)[:, None]
    v = V[np.searchsorted(ts, t)]
    c = (v[top] * p1[a:e][top][:, None]).sum(0)
    c /= max(np.linalg.norm(c), 1e-9)
    # leave-one-out for the candidates that are themselves in the top 20
    cs = v @ c
    cos[a:e] = np.where(cfn[t] > 0, cs, np.nan)
extra["st_cos_pseudo"] = cos
log("second-pass features done")
np.savez(X / "bench" / "stack_feats.npz", **extra)
b.run("stack_all", extra=extra)
b.run("stack_p1_only", extra={"st_p1": p1, "st_rank": rank})
b.run("stack_groups", extra={k: v for k, v in extra.items() if "art" in k or "alb" in k or "work" in k})
