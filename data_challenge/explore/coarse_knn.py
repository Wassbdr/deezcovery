"""O11: coarser neighbourhoods for the queries whose visible tracks are shared with almost no base playlist.
The classical neighbourhood matches playlists on exact track ids. Here the same recipe (IDF-like weight
1/((f-1)^0.4 + 1), similarity / sqrt(neighbour length), K best, (s / max)^2, vote of the neighbours' TRACKS) is run
after mapping the playlists to
  artist level : two playlists are close when they share ARTISTS (whatever the tracks)
  work level   : they share works (artist + normalised title), i.e. robust to versions
Features on the bench rows: the candidate's vote relative to the best one, and its rank.
  BENCH9=1 python -m explore.coarse_knn
"""
import numpy as np
import scipy.sparse as sp

from dc.common import DATA, Base, hm, log
from explore.stfeats import rank_in_query
from explore.xc import X

K = 1000


def level_matrix(base, code):
    """Binary playlists x groups CSR and the group of every tid (tracks without a group get their own)."""
    g = code[:base.n_items].astype(np.int64).copy()
    miss = g < 0
    g[miss] = g.max() + 1 + np.arange(miss.sum())
    rows = np.repeat(np.arange(base.n_rows), base.lens)
    cols = g[np.asarray(base.seq)]
    M = sp.csr_matrix((np.ones(len(cols), np.float32), (rows, cols)), shape=(base.n_rows, int(g.max()) + 1))
    M.sum_duplicates()
    M.data[:] = 1.0
    return M, g


def votes(b, base, M, g):
    MT = M.T.tocsr()
    gf = np.asarray(M.sum(0)).ravel()
    w = (1.0 / (np.maximum(gf - 1.0, 0.0) ** 0.4 + 1.0)).astype(np.float32)
    norm = np.sqrt(np.maximum(np.asarray(M.sum(1)).ravel(), 1)).astype(np.float32)
    Mt = base.M()
    out = np.full(len(b.tid), np.nan, np.float64)
    nq = len(b.sel)
    step = 200
    for c0 in range(0, nq, step):
        c1 = min(c0 + step, nq)
        seeds = [np.unique(g[b.q.seeds(i)]) for i in range(c0, c1)]
        sizes = [len(s) for s in seeds]
        if sum(sizes) == 0:
            continue
        cols = np.concatenate(seeds)
        Q = sp.csr_matrix((w[cols], (np.repeat(np.arange(c1 - c0), sizes), cols)), shape=(c1 - c0, M.shape[1]))
        S = (Q @ MT).tocsr()
        S.data /= norm[S.indices]
        nd, ni, nptr = [], [], [0]
        for r in range(c1 - c0):
            d, ix = S.data[S.indptr[r]:S.indptr[r + 1]], S.indices[S.indptr[r]:S.indptr[r + 1]]
            if len(d) > K:
                sel = np.argpartition(-d, K - 1)[:K]
                d, ix = d[sel], ix[sel]
            if len(d):
                d = (d / d.max()) ** 2
            nd.append(d); ni.append(ix); nptr.append(nptr[-1] + len(d))
        Sk = sp.csr_matrix((np.concatenate(nd), np.concatenate(ni), np.asarray(nptr)), shape=S.shape)
        P = (Sk @ Mt).tocsr()
        for r in range(c1 - c0):
            i = c0 + r
            a, e = b.ptr[i], b.ptr[i + 1]
            if a == e or sizes[r] == 0:
                continue
            row = P.getrow(r)
            if row.nnz == 0:
                out[a:e] = 0
                continue
            o = np.argsort(row.indices)
            ti, tv = row.indices[o], row.data[o]
            p = np.clip(np.searchsorted(ti, b.tid[a:e]), 0, len(ti) - 1)
            out[a:e] = np.where(ti[p] == b.tid[a:e], tv[p], 0) / tv.max()
        if c0 % 5000 == 0:
            log(f"   {c0}/{nq}")
    return out


if __name__ == "__main__":
    from explore.bench import OUT, Bench
    b = Bench()
    base = Base("val")
    nq = len(b.sel)
    extra = {}
    for name, code in (("ak", np.load(DATA / "meta" / "artist.npy")), ("wk", np.load(X / "meta" / "work.npy"))):
        M, g = level_matrix(base, code)
        v = votes(b, base, M, g)
        s = np.nan_to_num(v, nan=-1.0)
        nd, rc = b.evaluate(s[b.n_tr:])
        log(f"[{name}] vote alone on the 500 candidates: score {hm(nd.mean(), rc.mean()):.4f}")
        extra[f"{name}_vote"] = v
        extra[f"{name}_rank"] = rank_in_query(s, b.qi, b.ptr).astype(np.float32)
        del M
    np.savez(X / "bench" / "coarse_feats.npz", **extra)
    b.run("coarse", extra=extra)
    b.run("coarse_ak", extra={k: v for k, v in extra.items() if k.startswith("ak")})
    b.run("coarse_wk", extra={k: v for k, v in extra.items() if k.startswith("wk")})
    ref = {}
    for name in ("x_cknn_vote", "x_cknn_item"):
        s = np.load(X / "nn" / name / "rr_train.npy", mmap_mode="r")[b.rows].astype(np.float64)
        best = np.zeros(nq); np.maximum.at(best, b.qi, s)
        ref[name] = s; ref[name + "_rank"] = rank_in_query(s, b.qi, b.ptr).astype(np.float32); ref[name + "_gap"] = best[b.qi] - s
    b.run("cknn2_plus_coarse", extra={**ref, **extra}, vs="cknn2")
