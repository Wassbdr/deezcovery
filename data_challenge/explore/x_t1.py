"""« Titre + 1 morceau »: the title as a second pivot of the neighbourhood (for the GPU machines).
For a query (title T, one visible track s) and a candidate c on the v8 rows:
  seed pivot, soft title     neighbours = base playlists containing s (capped), each weighted by the IDF-weighted share
                             of the words of T found in its title:  t1_word = sum_n w_n [c in n] / sum_n w_n,
                             t1_word_sup = sum_n w_n  (support), t1_word_any = share of the neighbours with w_n > 0
  seed as the OPENING track  neighbours where s sits at position <= 3, voting only for the tracks after s:
                             t1_open (share containing c), t1_open_n (how many)
  title pivot, soft seed     neighbours = base playlists with exactly the title T (300 at most), each weighted by
                             max(cos(s, centroid of n), 0)^4 in the collaborative space: t1_tcos (share), t1_tcos_sup
Measured on the title + 1 queries of rr_train only (80 % train / 20 % test by query, LightGBM lambdarank on the v8
columns + every per-row score found under data/nn among BASE_NN and the px / tk blocks), paired bootstrap of the gap.
  python -m explore.x_t1 bench            env LGB_THREADS (8)
  python -m explore.x_t1 write <set> ...  -> data/nn/x_t1_<feature>/<set>.npy (0 outside the scenario)
"""
import os
import sys

import numpy as np

from dc.common import CW, DATA, FEATS, W, Base, Queries, hm, load_hidden, log, mode_of, paired_bootstrap
from explore.title_tok import toks

NAMES = ["t1_word", "t1_word_sup", "t1_word_any", "t1_open", "t1_open_n", "t1_tcos", "t1_tcos_sup"]
BASE_NN = ["nnp1", "s1_ens", "s1_ens8", "x_cknn_ens12_vote", "x_cknn_ens12_item", "x_cknn_ens8_vote", "x_cknn_ens8_item"]
CAP = 5000


def features(set_name, only=1):
    q = Queries(set_name)
    k = np.load(FEATS / "v8" / f"{set_name}.keys.npz")
    ptr, tid = k["ptr"], k["tid"]
    base = Base(mode_of(set_name))
    SEQ = np.asarray(base.seq)
    indptr = base.indptr
    iptr, irow, ipos = base.inv()
    N = base.n_rows
    tr = base.title_rows()
    index = {}
    for r, t in enumerate(base.titles):
        for w in set(toks(t or "")):
            index.setdefault(w, []).append(r)
    index = {w: np.asarray(v, np.int32) for w, v in index.items()}
    cf = np.load(DATA / "meta" / "cf.npy", mmap_mode="r")
    cfn = np.load(DATA / "meta" / "cf_norm.npy")
    idx = np.where(q.scen == only)[0]
    out = np.zeros((len(tid), len(NAMES)), np.float32)

    def gather(rows, start=None):
        a = indptr[rows] if start is None else start
        e = indptr[rows + 1]
        ln = np.maximum(e - a, 0)
        off = np.concatenate([[0], np.cumsum(ln)])
        pos = np.arange(off[-1]) - np.repeat(off[:-1], ln) + np.repeat(a, ln)
        return SEQ[pos], np.repeat(np.arange(len(rows)), ln)

    def vote(t, rep, w, cand, order):
        p = np.clip(np.searchsorted(cand[order], t), 0, len(cand) - 1)
        ok = cand[order][p] == t
        return np.bincount(order[p[ok]], weights=w[rep[ok]], minlength=len(cand))

    for n_done, i in enumerate(idx):
        a, e = ptr[i], ptr[i + 1]
        s = q.seeds(i)
        if a == e or len(s) == 0:
            continue
        s0 = int(s[0])
        cand = tid[a:e]
        order = np.argsort(cand)
        rows, pos = irow[iptr[s0]:iptr[s0 + 1]], ipos[iptr[s0]:iptr[s0 + 1]]
        if len(rows) > CAP:
            st = len(rows) // CAP
            rows, pos = rows[::st][:CAP], pos[::st][:CAP]
        rows = np.asarray(rows); pos = np.asarray(pos)
        o = np.zeros((e - a, len(NAMES)))
        ws = [w for w in dict.fromkeys(toks(q.titles[i] or "")) if w in index]
        if len(rows):
            if ws:
                idf = np.asarray([np.log(N / len(index[w])) for w in ws])
                sim = np.zeros(len(rows))
                for w, d in zip(ws, idf):
                    sim += d * np.isin(rows, index[w])
                sim /= idf.sum()
                if sim.sum() > 0:
                    t, rep = gather(rows[sim > 0])
                    o[:, 0] = vote(t, rep, sim[sim > 0], cand, order) / sim.sum()
                o[:, 1] = sim.sum(); o[:, 2] = (sim > 0).mean()
            op = pos <= 2
            if op.any():
                r2 = rows[op]
                t, rep = gather(r2, indptr[r2] + pos[op] + 1)
                o[:, 3] = vote(t, rep, np.ones(len(r2)), cand, order) / len(r2)
                o[:, 4] = len(r2)
        rt = tr.get(q.titles[i])
        if rt is not None and cfn[s0] > 0:
            if len(rt) > 300:
                rt = rt[:: len(rt) // 300][:300]
            t, rep = gather(rt)
            has = cfn[t] > 0
            if has.any():
                ut, inv = np.unique(t[has], return_inverse=True)
                V = cf[ut].astype(np.float32) / cfn[ut][:, None]
                sv = cf[s0].astype(np.float32) / cfn[s0]
                cen = np.zeros((len(rt), 128), np.float32)
                np.add.at(cen, rep[has], V[inv])
                cen /= np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-9)
                w = np.maximum(cen @ sv, 0) ** 4
                if w.sum() > 0:
                    o[:, 5] = vote(t, rep, w, cand, order) / w.sum()
                    o[:, 6] = w.sum()
        out[a:e] = o
        if n_done % 2000 == 0:
            log(f"   {set_name}: {n_done}/{len(idx)} title+1 queries")
    return q, k, idx, out


def bench():
    import lightgbm as lgb
    q, k, idx, F = features("rr_train")
    ptr = k["ptr"]
    rows = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in idx])
    cnt = np.diff(ptr)[idx]
    p2 = np.concatenate([[0], np.cumsum(cnt)])
    qi = np.repeat(np.arange(len(idx)), cnt)
    label = k["label"][rows]
    hptr, _ = load_hidden(q)
    nh = np.maximum(np.diff(hptr)[idx], 1)
    Xm = np.load(FEATS / "v8" / "rr_train.X.npy", mmap_mode="r")
    cols = [np.concatenate([np.asarray(Xm[ptr[i]:ptr[i + 1]]) for i in idx])]
    used = []
    for n in BASE_NN:
        f = DATA / "nn" / n / "rr_train.npy"
        if f.exists():
            cols.append(np.load(f, mmap_mode="r")[rows].astype(np.float32)[:, None]); used.append(n)
    for b in ("px", "tk"):
        f = DATA / "extra" / b / "rr_train.npy"
        if f.exists():
            cols.append(np.asarray(np.load(f, mmap_mode="r")[rows], np.float32)); used.append(b)
    X0 = np.concatenate(cols, axis=1)
    Fq = F[rows]
    log(f"title+1: {len(idx):,} queries, {len(rows):,} rows; base columns {X0.shape[1]} (v8 + {used})")
    lab = label.astype(bool)
    for j, n in enumerate(NAMES):
        v = Fq[:, j]
        nz = v > 0
        log(f"   {n}: non-zero on {nz.mean():.3f} of the rows; label rate {lab[nz].mean() if nz.any() else 0:.4f} vs {lab[~nz].mean():.4f} when zero")
    te = np.arange(len(idx)) % 5 == 0
    trm, tem = ~te[qi], te[qi]

    def metrics(score):
        o = np.lexsort((-score, qi))
        pos = np.arange(len(o)) - p2[qi[o]]
        top = pos < 50
        hit = label[o][top].astype(np.float64)
        dcg = np.bincount(qi[o][top], weights=hit * W[pos[top]], minlength=len(idx))
        found = np.bincount(qi[o][top], weights=hit, minlength=len(idx))
        return (dcg / CW[np.minimum(nh, 50)])[te], (found / nh)[te]

    P = dict(objective="lambdarank", learning_rate=0.06, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, lambdarank_truncation_level=120, verbose=-1,
             num_threads=int(os.environ.get("LGB_THREADS", 8)), seed=2026)
    res = {}
    for name, X in (("base", X0), ("base_seed2", X0), ("with_t1", np.concatenate([X0, Fq], axis=1))):
        p = dict(P, seed=7) if name == "base_seed2" else P
        m = lgb.train(p, lgb.Dataset(X[trm], label[trm], group=cnt[~te]), 400)
        s = np.zeros(len(qi)); s[tem] = m.predict(X[tem])
        res[name] = metrics(s)
        line = f"[x_t1] {name}: score {hm(res[name][0].mean(), res[name][1].mean()):.4f} (ndcg {res[name][0].mean():.4f}, recall {res[name][1].mean():.4f})"
        if name != "base":
            obs, lo, hi, _ = paired_bootstrap(res["base"], res[name], np.zeros(te.sum(), int))
            line += f" | delta vs base {obs:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        log(line)
        if name == "with_t1":
            imp = m.feature_importance("gain")
            tot = imp.sum()
            log("   gain of the new columns: " + ", ".join(f"{n} {imp[X0.shape[1] + j] / tot:.1%}" for j, n in enumerate(NAMES)))
    for j, n in enumerate(NAMES):
        nd, rc = metrics(Fq[:, j].astype(np.float64))
        log(f"   {n} alone on the rows: {hm(nd.mean(), rc.mean()):.4f}")
    log("X_T1 BENCH DONE")


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench()
    else:
        for s in sys.argv[2:]:
            _, _, _, F = features(s)
            for j, n in enumerate(NAMES):
                d = DATA / "nn" / f"x_{n}"
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"{s}.npy", F[:, j])
            log(f"[x_t1] {s} written")
        log("X_T1 WRITE DONE")
