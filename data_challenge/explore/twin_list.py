"""List-level redundancy between twins, on bench_b with the bench base model.
Two work keys: (T) same artist + normalised title; (E) identical 128 collaborative codes.
 (a) top-50 slots that are a twin of a better-ranked slot of the same top 50: share, precision, vs ranks 51-75
 (b) top-50 slots that are a twin of a VISIBLE track: share, precision
 (c) work right / version wrong: is the right version among the 500 candidates, at which rank
 (d) post-processing tests: drop the lower twin / drop twins of visible tracks, refill from rank 51
  bash explore/run.sh explore.twin_list
"""
import numpy as np

from dc.common import DATA, KEY, hm, log, paired_bootstrap, per_query
from explore.bench import OUT, Bench
from explore.xc import X

b = Bench(load_x=False)
nb = len(b.sel) - b.na
pred = np.load(OUT / "base.pred.npy")
bn = np.load(OUT / "base.npz")
qi = b.qi[b.n_tr:] - b.na
tid = b.tid[b.n_tr:]
lab = b.label[b.n_tr:].astype(bool)
o = np.lexsort((tid, -pred, qi))
qi, tid, lab = qi[o], tid[o], lab[o]                       # rows sorted by query then rank
ptr = b.ptr[b.na:] - b.n_tr
rank = np.arange(len(qi)) - ptr[qi]
scen = b.q.scen[b.na:]
hp = b.hptr[b.na:] - b.hptr[b.na]
ht = b.htid[b.hptr[b.na]:]
hq = np.repeat(np.arange(nb), np.diff(hp))
sq = np.repeat(np.arange(nb), np.diff(b.q.seed_ptr[b.na:]))
st = b.q.seed_tid[b.q.seed_ptr[b.na]:]

wT = np.load(X / "meta" / "work.npy").astype(np.int64)
miss = wT < 0
wT[miss] = -(np.where(miss)[0] + 2)
cf = np.load(DATA / "meta" / "cf.npy", mmap_mode="r")
cfn = np.load(DATA / "meta" / "cf_norm.npy")
allt = np.unique(np.concatenate([tid, ht, st]))
codes = np.ascontiguousarray(cf[allt])
view = codes.view(np.dtype((np.void, 128))).ravel()
_, inv = np.unique(view, return_inverse=True)
wE = np.full(len(cfn), -1, np.int64)
wE[allt] = np.where(cfn[allt] > 0, inv, -(allt.astype(np.int64) + 2))
G = np.int64(1) << 40
OFF = np.int64(1) << 38

for kname, w in (("T title key", wT), ("E identical embedding", wE)):
    g = qi * G + w[tid] + OFF
    # first occurrence (best rank) of each (query, work)
    first = np.ones(len(g), bool)
    oo = np.lexsort((rank, g))
    first[oo[1:]] = g[oo[1:]] != g[oo[:-1]]
    lower = ~first
    top = rank < 50
    log(f"=== key {kname}")
    log(f"(a) top-50 slots that are the twin of a better-ranked slot: {np.mean(lower[top]):.4f}; their precision {lab[top & lower].mean():.4f}; "
        f"other top-50 slots {lab[top & ~lower].mean():.4f}; ranks 41-50 {lab[(rank >= 40) & top].mean():.4f}; ranks 51-75 {lab[(rank >= 50) & (rank < 75)].mean():.4f}")
    # precision of the lower twin given the status of the better-ranked one
    best_lab = np.zeros(len(g), bool)
    ug, inv_g = np.unique(g, return_inverse=True)
    fl = np.zeros(len(ug), bool)
    fl[inv_g[first]] = lab[first]
    best_lab = fl[inv_g]
    m = top & lower
    log(f"     lower twin precision when the better-ranked version is a hit: {lab[m & best_lab].mean():.4f} (n {(m & best_lab).sum()}); when it is a miss: {lab[m & ~best_lab].mean():.4f} (n {(m & ~best_lab).sum()})")
    sk = np.unique(sq * G + w[st] + OFF)
    stw = np.isin(g, sk)
    log(f"(b) top-50 slots that are a twin of a visible track: {np.mean(stw[top]):.4f}, precision {lab[top & stw].mean():.4f}; among all 500 candidates {stw.mean():.4f}, precision {lab[stw].mean():.4f}")
    # (c) hidden works present in the top 50 through a wrong version only
    hk = hq * G + w[ht] + OFF
    topg = np.unique(g[top])
    tk = qi * KEY + tid
    h_in_top = np.isin(hq * KEY + ht, tk[top])
    wrong = np.isin(hk, topg) & ~h_in_top                     # hidden track not in top 50, but its work is
    # is another version of the same work a hit in the top 50 (then nothing to swap)?
    hitg = np.unique(g[top & lab])
    wrong_only = wrong & ~np.isin(hk, hitg)
    p = np.searchsorted(np.sort(tk), hq * KEY + ht)
    stk = np.sort(tk); ork = rank[np.argsort(tk)]
    p = np.clip(p, 0, len(stk) - 1)
    inc = stk[p] == hq * KEY + ht
    r = np.where(inc, ork[p], 9999)
    wq = 1.0 / np.diff(hp)[hq]
    log(f"(c) hidden mass whose work is in the top 50 but not the track: {np.sum(wq * wrong) / nb:.4f}; of which no version of the work is a hit: {np.sum(wq * wrong_only) / nb:.4f}")
    for nm, mm in (("work in top 50, track missed", wrong), ("... and no version is a hit", wrong_only)):
        log(f"     {nm}: right version in the 500 candidates {np.mean(inc[mm]):.3f}; rank 51-100 {np.mean((r[mm] >= 50) & (r[mm] < 100)):.3f}, 101-200 {np.mean((r[mm] >= 100) & (r[mm] < 200)):.3f}, 201-500 {np.mean((r[mm] >= 200) & (r[mm] < 500)):.3f}, absent {np.mean(~inc[mm]):.3f}")

    # (d) post-processing
    def rescore(keep_mask, label):
        k = np.where(keep_mask)[0]
        q2, t2 = qi[k], tid[k]
        p2 = np.zeros(nb + 1, np.int64)
        np.cumsum(np.bincount(q2, minlength=nb), out=p2[1:])
        nd, rc = per_query(p2, t2, hp, ht)
        obs, lo, hi, _ = paired_bootstrap((bn["ndcg"], bn["recall"]), (nd, rc), scen)
        log(f"(d) {label}: score {hm(nd.mean(), rc.mean()):.4f}, Δ {obs:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    rescore(~lower, "drop every lower-ranked twin (one version per work)")
    rescore(~stw, "drop twins of visible tracks")
    rescore(~(lower & ~best_lab) | True, "control (nothing dropped)")
    # swap test: one slot per work, but choose the version by another rule than the model score
    freq = np.load(DATA / "base" / "val" / "freq.npy")
    oo2 = np.lexsort((-freq[tid], g))
    f2 = np.ones(len(g), bool)
    f2[oo2[1:]] = g[oo2[1:]] != g[oo2[:-1]]
    # keep the work's best rank position but put the most frequent version there
    best_rank = np.zeros(len(ug), np.int64) + 10 ** 6
    np.minimum.at(best_rank, inv_g, rank)
    k = np.where(f2)[0]
    order = np.lexsort((best_rank[inv_g[k]], qi[k]))
    k = k[order]
    p2 = np.zeros(nb + 1, np.int64)
    np.cumsum(np.bincount(qi[k], minlength=nb), out=p2[1:])
    nd, rc = per_query(p2, tid[k], hp, ht)
    obs, lo, hi, _ = paired_bootstrap((bn["ndcg"], bn["recall"]), (nd, rc), scen)
    log(f"(d) one slot per work, version = the most frequent in the base: score {hm(nd.mean(), rc.mean()):.4f}, Δ {obs:+.4f} [{lo:+.4f}, {hi:+.4f}]")
