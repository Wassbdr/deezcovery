"""O5b: dense playlist neighbourhood, corrected without training. The raw centroids were useless (cosine 0.94-0.99 for
every neighbour): a dominant common direction squashes everything. Here the centroids are centred and their first
principal components removed ("all-but-the-top"), which spreads the similarities; then the K nearest base playlists
vote for their tracks as before.   Needs softknn/val_full.npy, val_first10.npy (explore.softknn build).
  BENCH9=1 python -m explore.softknn2 [n_pcs]
"""
import sys

import numpy as np

from dc.common import DATA, KEY, Base, log
from explore.softknn import OUT, neighbours, query_emb, vote
from explore.xc import X

NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def fit(E, npc):
    rng = np.random.default_rng(0)
    S = np.asarray(E[np.sort(rng.choice(len(E), 150_000, replace=False))], np.float32)
    S = S[np.abs(S).sum(1) > 0]
    mu = S.mean(0)
    _, _, vt = np.linalg.svd(S - mu, full_matrices=False)
    return mu, vt[:npc]


def apply(Z, mu, U):
    Z = np.asarray(Z, np.float32)
    nz = np.abs(Z).sum(1) > 0
    Y = Z - mu
    if len(U):
        Y -= (Y @ U.T) @ U
    Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-9)
    Y[~nz] = 0
    return Y


if __name__ == "__main__":
    from explore.bench import Bench
    b = Bench()
    base = Base("val")
    cf = np.load(DATA / "meta" / "cf.npy", mmap_mode="r")
    cfn = np.load(DATA / "meta" / "cf_norm.npy")
    nb_ = len(b.sel) - b.na
    extra = {}
    for name, file, after10, last in (("full", "val_full.npy", False, 0), ("first", "val_first10.npy", True, 0)):
        E = np.load(OUT / file, mmap_mode="r")
        mu, U = fit(E, NPC)
        Et = np.concatenate([apply(E[i:i + 200_000], mu, U) for i in range(0, len(E), 200_000)])
        Q = apply(query_emb(b.q, cf, cfn, last), mu, U)
        idx, sim = neighbours(Q, Et, k=400)
        ok = sim.max(1) > 0
        log(f"[{name}, {NPC} components removed] mean best similarity {sim.max(1)[ok].mean():.3f}, mean 400th {sim.min(1)[ok].mean():.3f}")
        votes = vote(base, b.q, idx, sim, after10)
        sc = np.full(len(b.tid), np.nan, np.float32); rk = sc.copy(); rel = sc.copy()
        prec, hits_out, n_out = [], 0, 0
        for i, (t, s) in enumerate(votes):
            if len(t) == 0:
                continue
            a, e = b.ptr[i], b.ptr[i + 1]
            o = np.argsort(t)
            p = np.clip(np.searchsorted(t[o], b.tid[a:e]), 0, len(t) - 1)
            hit_ = t[o][p] == b.tid[a:e]
            sc[a:e] = np.where(hit_, s[o][p], 0)
            rk[a:e] = np.where(hit_, o[p], 5000)
            rel[a:e] = sc[a:e] / s[0]
            if i >= b.na:
                top = t[:50]
                hid = b.htid[b.hptr[i]:b.hptr[i + 1]]
                h = np.isin(top, hid)
                outm = ~np.isin(top, b.tid[a:e])
                prec.append(h.mean()); hits_out += int((h & outm).sum()); n_out += int(outm.sum())
        log(f"[{name}] its own top 50: precision {np.mean(prec):.4f}; outside the 500 candidates: {n_out / nb_:.1f} per query, hit rate {hits_out / max(n_out, 1):.4f}")
        extra.update({f"sk2_{name}": sc, f"sk2_{name}_rank": rk, f"sk2_{name}_rel": rel, f"sk2_{name}_top": np.repeat(sim.max(1), np.diff(b.ptr))})
        del Et
    np.savez(X / "bench" / f"softknn2_{NPC}_feats.npz", **extra)
    b.run(f"softknn2_{NPC}", extra=extra)
