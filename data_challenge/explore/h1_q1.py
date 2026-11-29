"""H1 (twins / work level) oracle + features, and Q1 (metric-aligned weights), on the fast bench.
  bash explore/run.sh explore.h1_q1 [oracle] [feats] [q1]
"""
import sys

import numpy as np

from dc.common import CW, DATA, KEY, Base, hm, log, per_query
from dc.feats8 import FEATURES
from explore.bench import OUT, Bench
from explore.xc import X, cands_for

todo = sys.argv[1:] or ["oracle", "feats", "q1"]
b = Bench()
work = np.load(X / "meta" / "work.npy").astype(np.int64)
noid = work < 0
work[noid] = -(np.where(noid)[0] + 1)                    # tracks without key: their own work
W0 = np.int64(1) << 40


def gkey(qi, t):
    return qi.astype(np.int64) * W0 + work[t] + (np.int64(1) << 30)


nq = len(b.sel)
sq = np.repeat(np.arange(nq), np.diff(b.q.seed_ptr))
hq = np.repeat(np.arange(nq), b.nh)

if "oracle" in todo:
    pred = np.load(OUT / "base.pred.npy")
    qi = b.qi[b.n_tr:]
    tid = b.tid[b.n_tr:]
    o = np.lexsort((tid, -pred, qi))
    qi_o, tid_o = qi[o], tid[o]
    rank = np.arange(len(o)) - (b.ptr[qi_o] - b.n_tr)
    top = rank < 50
    tq, tt = qi_o[top], tid_o[top]
    hm_b = hq >= b.na
    hkey_t = hq[hm_b] * KEY + b.htid[hm_b]
    hkey_w = gkey(hq[hm_b], b.htid[hm_b])
    hit = np.isin(tq * KEY + tt, hkey_t)
    whit = np.isin(gkey(tq, tt), hkey_w)
    skey_w = gkey(sq, b.q.seed_tid)
    seed_twin = np.isin(gkey(tq, tt), skey_w)
    log(f"[H1 oracle] top-50 slots: exact hits {hit.mean():.4f}; work-level hits {whit.mean():.4f}; "
        f"slots that are a twin of a visible track {seed_twin.mean():.4f} (their exact hit rate {hit[seed_twin].mean() if seed_twin.any() else 0:.4f})")
    # duplicates of a work inside the top 50
    u, inv, cnt = np.unique(gkey(tq, tt), return_inverse=True, return_counts=True)
    dup = cnt[inv] > 1
    log(f"   slots sharing their work with another top-50 slot: {dup.mean():.4f} (exact hit rate {hit[dup].mean():.4f} vs {hit[~dup].mean():.4f})")
    # oracle A: every top-50 slot whose work is hidden is swapped to the right version (when that version is not already there)
    nb = nq - b.na
    nh = b.nh[b.na:]
    found_exact = np.bincount(tq - b.na, weights=hit, minlength=nb)
    # distinct hidden tids reachable = hidden tids whose work is in the top 50, capped by the slots carrying that work
    tw_keys, tw_cnt = np.unique(gkey(tq, tt), return_counts=True)
    hw_u, hw_cnt = np.unique(hkey_w, return_counts=True)
    p = np.searchsorted(tw_keys, hw_u)
    p[p == len(tw_keys)] = 0
    ok = tw_keys[p] == hw_u
    reach = np.minimum(hw_cnt[ok], tw_cnt[p[ok]])
    found_or = np.bincount((hw_u[ok] // W0) - b.na, weights=reach, minlength=nb)
    log(f"   recall: exact {np.mean(found_exact / nh):.4f} -> oracle version choice inside the top 50 {np.mean(found_or / nh):.4f} "
        f"(+{np.mean((found_or - found_exact) / nh):.4f})")
    # the same over the 500 candidates: work-level ceiling
    ck_w = np.unique(gkey(qi, tid))
    ck_t = qi * KEY + tid
    in_c = np.isin(hkey_t, ck_t)
    in_cw = np.isin(hkey_w, ck_w)
    wq = 1.0 / b.nh[hq[hm_b]]
    log(f"   hidden mass in the 500 candidates: exact {np.sum(wq * in_c) / nb:.4f}, at work level {np.sum(wq * in_cw) / nb:.4f}")

extra = None
if "feats" in todo:
    base = Base("val")
    freq = base.freq.astype(np.float64)
    wu, winv = np.unique(work[:len(freq)], return_inverse=True)
    wfreq = np.bincount(winv, weights=freq)[winv]
    wn = np.bincount(winv)[winv]
    knn = b.X[:, FEATURES.index("knn_score")].astype(np.float64)
    g = gkey(b.qi, b.tid)
    # twins outside the 500 candidates also count: knn_ref top 1000
    allq = np.concatenate([b.qa, b.qb])
    cq, ct, cr = cands_for("knn_ref", "rr_train", allq, 1000)
    pos = {int(v): i for i, v in enumerate(allq)}
    ci = np.fromiter((pos[int(v)] for v in cq), np.int64, len(cq))
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    from dc.common import CANDS
    t = ds.dataset(CANDS / "knn_ref" / "rr_train.parquet").to_table(filter=pc.field("qid").isin(list(map(int, allq))))
    tq_, tt_, ts_ = t["qid"].to_numpy(), t["tid"].to_numpy(), t["score"].to_numpy().astype(np.float64)
    ti = np.fromiter((pos[int(v)] for v in tq_), np.int64, len(tq_))
    g2 = gkey(ti, tt_)
    u2, inv2 = np.unique(g2, return_inverse=True)
    sum2 = np.bincount(inv2, weights=ts_)
    n2 = np.bincount(inv2)
    max2 = np.zeros(len(u2)); np.maximum.at(max2, inv2, ts_)
    p = np.clip(np.searchsorted(u2, g), 0, len(u2) - 1)
    okp = u2[p] == g
    w_sum = np.where(okp, sum2[p], knn)
    w_n = np.where(okp, n2[p], 1)
    w_max = np.where(okp, max2[p], knn)
    seed_twin = np.isin(g, gkey(sq, b.q.seed_tid))
    # album / artist context: is the candidate's album among the albums of the visible tracks (exists in v8 as n_same_album)
    extra = {
        "w_sum_knn": w_sum, "w_n_cands": w_n, "w_rel": knn / np.maximum(w_sum, 1e-12), "w_is_best": (knn >= w_max - 1e-12).astype(np.float32),
        "w_ver_share": freq[b.tid] / np.maximum(wfreq[b.tid], 1), "w_log_freq": np.log1p(wfreq[b.tid]), "w_n_versions": wn[b.tid],
        "w_seed_twin": seed_twin.astype(np.float32),
    }
    log(f"[H1 feats] rows with a twin among the 1,000 knn candidates: {(w_n > 1).mean():.3f}; twin of a visible track: {seed_twin.mean():.4f} "
        f"(label rate {b.label[seed_twin].mean():.4f} vs {b.label.mean():.4f})")
    np.savez(OUT / "h1_feats.npz", **extra)
    b.run("h1_all", extra=extra)
    b.run("h1_seedtwin_only", extra={"w_seed_twin": extra["w_seed_twin"]})
    b.run("h1_no_seedtwin", extra={k: v for k, v in extra.items() if k != "w_seed_twin"})

if "q1" in todo:
    nh_row = b.nh[b.qi].astype(np.float64)
    wpos = 0.69 / nh_row + 0.34 / CW[np.minimum(b.nh[b.qi], 50)]
    for name, w in (("q1_norm", np.where(b.label > 0, wpos / wpos[b.label > 0].mean(), 1.0)),
                    ("q1_allrows", wpos / wpos.mean()),
                    ("q1_sqrt", np.where(b.label > 0, np.sqrt(wpos) / np.sqrt(wpos[b.label > 0]).mean(), 1.0))):
        b.run(name, weight=w)
