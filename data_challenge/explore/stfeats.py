"""Second-pass (list-context) features as functions: group aggregates of the first-pass probability and query-level
calibration. Used by the up-to-date bench (explore.bench with BENCH9=1) on the main pipeline's v9p first pass.
"""
import numpy as np

G = np.int64(1) << 32


def rank_in_query(score, qi, ptr):
    o = np.lexsort((-score, qi))
    rank = np.empty(len(score), np.int64)
    rank[o] = np.arange(len(score)) - ptr[qi[o]]
    return rank


def rank_to_prob(rank, label, rows):
    """Observed precision at each rank on the given (out-of-fold) rows, smoothed; applied to every row."""
    n = int(rank.max()) + 1
    hit = np.bincount(rank[rows], weights=label[rows].astype(np.float64), minlength=n)
    cnt = np.bincount(rank[rows], minlength=n)
    k = np.ones(9) / 9
    prec = np.convolve(hit, k, "same") / np.maximum(np.convolve(cnt, k, "same"), 1)
    return prec[rank].astype(np.float32)


def group_feats(qi, tid, p1, rank, code, name):
    c = code[tid].astype(np.int64)
    c = np.where(c < 0, -(tid.astype(np.int64) + 2), c)
    g = qi * G + (c + (np.int64(1) << 30))
    u, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, weights=p1)
    n = np.bincount(inv)
    mx = np.zeros(len(u)); np.maximum.at(mx, inv, p1)
    top = np.bincount(inv, weights=(rank < 50).astype(np.float64))
    oo = np.lexsort((-p1, inv))
    first = np.r_[0, np.flatnonzero(np.diff(inv[oo])) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(oo)]))
    rin = np.empty(len(p1), np.int64)
    rin[oo] = np.arange(len(oo)) - start
    return {f"st_{name}_mass_others": s[inv] - p1, f"st_{name}_n": n[inv], f"st_{name}_max": mx[inv],
            f"st_{name}_top50": top[inv], f"st_{name}_rank_in": rin}


def list_feats(qi, ptr, tid, p1, rank, artist, album, work):
    nq = len(ptr) - 1
    out = {"st_p1": p1, "st_rank": rank}
    for code, name in ((artist, "art"), (album, "alb"), (work, "work")):
        out.update(group_feats(qi, tid, p1, rank, code, name))
    out["st_exp50"] = np.bincount(qi, weights=p1 * (rank < 50), minlength=nq)[qi]
    return out
