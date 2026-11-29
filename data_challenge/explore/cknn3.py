"""E3b: hybrid neighbourhood. The classical neighbours (base playlists sharing visible tracks, Kelen-style similarity)
are RE-WEIGHTED by the learned similarity of explore.cknn2 (query tower . continuation tower of the neighbour):
  hy_22 = sum over the 2,000 best overlap neighbours n containing c of (s_n / max s)^2 * max(cos_n, 0)^2
  hy_14 = the same with exponents 1 and 4;   hy_cosmean = overlap-weighted mean learned similarity of the neighbours
  containing c;   hy_top300 = vote of the 300 overlap neighbours with the best learned similarity (weights cos^3)
Bench rows only (queries with at least one visible track).     BENCH9=1 python -m explore.cknn3
"""
import numpy as np
import scipy.sparse as sp
import torch

from dc.common import Base, log
from explore.cknn2 import D, MAXQ, common, load, pad, pad_words, word_ids
from explore.xc import X

KOV = 2000
NAMES = ["hy_22", "hy_14", "hy_cosmean", "hy_top300", "hy_ov"]


def main():
    from explore.bench import Bench
    model, row, vocab = load()
    cf, cfn = common()
    base = Base("val")
    SEQ = np.asarray(base.seq)
    indptr = base.indptr
    n_known = len(row)
    Bv = np.zeros((base.n_rows, D), np.float32)
    with torch.no_grad():
        for r0 in range(0, base.n_rows, 4096):
            r1 = min(r0 + 4096, base.n_rows)
            tt, tm = pad([SEQ[indptr[r]:indptr[r + 1]] for r in range(r0, r1)], 200)
            Bv[r0:r1] = model.enc_t(tt, tm, row, cf, cfn).cpu().numpy()
    b = Bench()
    nq = len(b.sel)
    Zq = np.zeros((nq, D), np.float32)
    with torch.no_grad():
        for c0 in range(0, nq, 1024):
            c1 = min(c0 + 1024, nq)
            qt, qm = pad([b.q.seeds(i) for i in range(c0, c1)], MAXQ)
            Zq[c0:c1] = model.enc_q(qt, qm, pad_words([word_ids(b.q.titles[i], vocab) for i in range(c0, c1)]), row, cf, cfn).cpu().numpy()
    del cf
    torch.cuda.empty_cache()
    log("base and queries encoded")
    MT = base.MT()
    freq = base.freq.astype(np.float64)
    w = (1.0 / (np.maximum(freq - 1.0, 0.0) ** 0.4 + 1.0)).astype(np.float32)
    norm = np.sqrt(np.maximum(base.lens, 1)).astype(np.float32)
    out = np.full((len(b.tid), len(NAMES)), np.nan, np.float32)
    step = 200
    for c0 in range(0, nq, step):
        c1 = min(c0 + step, nq)
        seeds = [b.q.seeds(i) for i in range(c0, c1)]
        sizes = [len(s) for s in seeds]
        if sum(sizes) == 0:
            continue
        cols = np.concatenate(seeds)
        Q = sp.csr_matrix((w[cols], (np.repeat(np.arange(c1 - c0), sizes), cols)), shape=(c1 - c0, base.n_items))
        S = (Q @ MT).tocsr()
        for j in range(c1 - c0):
            d, ix = S.data[S.indptr[j]:S.indptr[j + 1]], S.indices[S.indptr[j]:S.indptr[j + 1]]
            if len(d) == 0:
                continue
            d = d / norm[ix]
            if len(d) > KOV:
                sel = np.argpartition(-d, KOV - 1)[:KOV]
                d, ix = d[sel], ix[sel]
            s = d / d.max()
            cos = np.maximum(Bv[ix] @ Zq[c0 + j], 0)
            i = c0 + j
            a, e = b.ptr[i], b.ptr[i + 1]
            cand = b.tid[a:e]
            la = indptr[ix]
            ln = indptr[ix + 1] - la
            off = np.concatenate([[0], np.cumsum(ln)])
            pos = np.arange(off[-1]) - np.repeat(off[:-1], ln) + np.repeat(la, ln)
            t = SEQ[pos]
            o = np.argsort(cand)
            p = np.clip(np.searchsorted(cand[o], t), 0, len(cand) - 1)
            ok = cand[o][p] == t
            tgt = o[p[ok]]
            rep = np.repeat(np.arange(len(ix)), ln)[ok]
            top = np.zeros(len(ix), np.float32)
            if len(ix) > 300:
                top[np.argpartition(-cos, 299)[:300]] = 1
            else:
                top[:] = 1
            res = np.zeros((e - a, len(NAMES)), np.float64)
            for k, wv in enumerate((s ** 2 * cos ** 2, s * cos ** 4, s * cos, top * cos ** 3, s)):
                res[:, k] = np.bincount(tgt, weights=wv[rep], minlength=e - a)
            res[:, 2] = res[:, 2] / np.maximum(res[:, 4], 1e-12)
            for k in (0, 1, 3):
                res[:, k] /= max(res[:, k].max(), 1e-12)
            out[a:e] = res
        if c0 % 5000 == 0:
            log(f"   hybrid {c0}/{nq}")
    extra = {n: out[:, k] for k, n in enumerate(NAMES[:4])}
    np.savez(X / "bench" / "cknn3_feats.npz", **extra)
    from dc.common import hm
    for n in NAMES[:4]:
        nd, rc = b.evaluate(np.nan_to_num(extra[n][b.n_tr:], nan=-1).astype(np.float64))
        log(f"[{n}] alone on the 500 candidates: score {hm(nd.mean(), rc.mean()):.4f}")
    nd, rc = b.evaluate(b.X[b.n_tr:, b.names.index("knn_score")].astype(np.float64))
    log(f"[knn_score] alone on the 500 candidates: score {hm(nd.mean(), rc.mean()):.4f}")
    b.run("cknn3_hybrid", extra=extra)
    ck = {}
    from explore.stfeats import rank_in_query
    for name in ("x_cknn_vote", "x_cknn_item"):
        s = np.load(X / "nn" / name / "rr_train.npy", mmap_mode="r")[b.rows].astype(np.float64)
        best = np.zeros(nq); np.maximum.at(best, b.qi, s)
        ck[name] = s; ck[name + "_rank"] = rank_in_query(s, b.qi, b.ptr).astype(np.float32); ck[name + "_gap"] = best[b.qi] - s
    b.run("cknn3_hybrid_plus_cknn2", extra={**ck, **extra}, vs="cknn2")


if __name__ == "__main__":
    main()
