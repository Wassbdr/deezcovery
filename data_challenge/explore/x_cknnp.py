"""Pseudo-relevance feedback in the QUERY TOWER of the contrastive encoders (idea of 04:40).
query = visible tracks + the k best candidates of the first pass (data/p1c/lr/<set>.npy: out-of-fold on rr_train, full
model elsewhere), then the usual neighbour vote and item score on the v8 rows. No retraining: the 4 encoders trained
on machine 2 (seeds 5-8, DC_EXPLORE/cknn2_s5.._s8) are averaged (votes averaged; item scores standardised per query).
Rows that are themselves pseudo-tracks get the score WITHOUT feedback of the same 4 encoders (DC_EXPLORE/nn/
x_cknn_{vote,item}_s5.._s8), so that a candidate never votes for itself.
  python -m explore.x_cknnp <set> ...   -> data/nn/x_cknnp{5,10}_{vote,item}/<set>.npy ; score alone on rr_train / dev
"""
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import torch

import explore.cknn2 as C
from dc.common import CW, DATA, FEATS, W, Base, Queries, hm, load_hidden, log, mode_of

SEEDS = os.environ.get("X_SEEDS", "5 6 7 8").split()
KS = tuple(int(x) for x in os.environ.get("X_KS", "5 10").split())
P1 = os.environ.get("X_P1", "p1c")                     # first pass used to pick the pseudo-tracks: data/<P1>/lr/<set>.npy
K = 300
XD = Path(os.environ["DC_EXPLORE"])
G = {}


def zrow(a, qi, nq):
    c = np.maximum(np.bincount(qi, minlength=nq), 1)
    m = np.bincount(qi, a, nq) / c
    sd = np.sqrt(np.bincount(qi, (a - m[qi]) ** 2, nq) / c + 1e-12)
    return (a - m[qi]) / sd[qi]


def vote_chunk(lo_hi):
    lo, hi = lo_hi
    SEQ, indptr, ptr, tid, idx, sim, q = G["SEQ"], G["indptr"], G["ptr"], G["tid"], G["idx"], G["sim"], G["q"]
    out = np.zeros(ptr[hi] - ptr[lo], np.float32)
    for i in range(lo, hi):
        a, e = ptr[i], ptr[i + 1]
        s = sim[i]
        if a == e or s.max() <= 0:
            continue
        w = np.clip((s - s.min()) / max(s.max() - s.min(), 1e-9), 0, 1) ** 3
        la = indptr[idx[i]]
        ln = indptr[idx[i] + 1] - la
        off = np.concatenate([[0], np.cumsum(ln)])
        pos = np.arange(off[-1]) - np.repeat(off[:-1], ln) + np.repeat(la, ln)
        u, inv = np.unique(SEQ[pos], return_inverse=True)
        sc = np.bincount(inv, weights=np.repeat(w, ln))
        keep = ~np.isin(u, q.seeds(i))
        u, sc = u[keep], sc[keep]
        if len(u) == 0:
            continue
        p = np.clip(np.searchsorted(u, tid[a:e]), 0, len(u) - 1)
        out[a - ptr[lo]:e - ptr[lo]] = np.where(u[p] == tid[a:e], sc[p], 0) / sc.max()
    return out


def main(sets):
    cf, cfn = C.common()
    for mode in ("val", "full"):
        todo = [s for s in sets if mode_of(s) == mode]
        if not todo:
            continue
        base = Base(mode)
        SEQ = np.asarray(base.seq)
        indptr = base.indptr
        acc = {(s, k, n): 0.0 for s in todo for k in KS for n in ("vote", "item")}
        meta = {}
        for s in todo:
            q = Queries(s)
            kk = np.load(FEATS / "v8" / f"{s}.keys.npz")
            ptr, tid = kk["ptr"], kk["tid"]
            p1 = np.load(DATA / P1 / "lr" / f"{s}.npy")
            assert len(p1) == len(tid), (s, len(p1), len(tid))
            qi = np.repeat(np.arange(q.n), np.diff(ptr))
            o = np.lexsort((-p1, qi))
            rank = np.empty(len(o), np.int64)
            rank[o] = np.arange(len(o)) - ptr[qi[o]]
            meta[s] = (q, ptr, tid, qi, rank, o)
        for sd in SEEDS:
            C.OUT = XD / f"cknn2_s{sd}"
            model, row, vocab = C.load()
            nk = len(row)
            Bv = torch.zeros((base.n_rows, C.D), device="cuda")
            with torch.no_grad():
                for r0 in range(0, base.n_rows, 4096):
                    r1 = min(r0 + 4096, base.n_rows)
                    tt, tm = C.pad([np.minimum(SEQ[indptr[r]:indptr[r + 1]], nk - 1) for r in range(r0, r1)], 200)
                    Bv[r0:r1] = model.enc_t(tt, tm, row, cf, cfn)
            for s in todo:
                q, ptr, tid, qi, rank, o = meta[s]
                for k in KS:
                    top = o[rank[o] < k]                                   # rows of the k best, grouped by query
                    tptr = np.concatenate([[0], np.cumsum(np.bincount(qi[top], minlength=q.n))])
                    idx = np.zeros((q.n, K), np.int64); sim = np.zeros((q.n, K), np.float32)
                    item = np.zeros(len(tid), np.float32)
                    with torch.no_grad():
                        for c0 in range(0, q.n, 512):
                            c1 = min(c0 + 512, q.n)
                            lists = [np.minimum(np.concatenate([q.seeds(i), tid[top[tptr[i]:tptr[i + 1]]]]), nk - 1) for i in range(c0, c1)]
                            qt, qm = C.pad(lists, 36)
                            zq = model.enc_q(qt, qm, C.pad_words([C.word_ids(q.titles[i], vocab) for i in range(c0, c1)]), row, cf, cfn)
                            sv, ix = (zq @ Bv.T).topk(K, dim=1)
                            idx[c0:c1], sim[c0:c1] = ix.cpu().numpy(), sv.cpu().numpy()
                            a, e = ptr[c0], ptr[c1]
                            if e > a:
                                ct = torch.from_numpy(np.minimum(tid[a:e], nk - 1).astype(np.int64)).cuda()
                                zi = model.enc_item(ct, row, cf, cfn)
                                item[a:e] = (zi * zq[torch.from_numpy(qi[a:e] - c0).cuda()]).sum(1).cpu().numpy()
                    G.update(SEQ=SEQ, indptr=indptr, ptr=ptr, tid=tid, idx=idx, sim=sim, q=q)
                    step = 500
                    with mp.get_context("fork").Pool(int(os.environ.get("X_PROCS", 12))) as pool:
                        parts = pool.map(vote_chunk, [(i, min(i + step, q.n)) for i in range(0, q.n, step)], chunksize=1)
                    acc[(s, k, "vote")] = acc[(s, k, "vote")] + np.concatenate(parts).astype(np.float64)
                    acc[(s, k, "item")] = acc[(s, k, "item")] + zrow(item.astype(np.float64), qi, q.n)
                log(f"seed {sd}: {s} done")
            del Bv, model
            torch.cuda.empty_cache()
        for s in todo:
            q, ptr, tid, qi, rank, o = meta[s]
            b0v = sum(np.load(XD / "nn" / f"x_cknn_vote_s{sd}" / f"{s}.npy").astype(np.float64) for sd in SEEDS) / len(SEEDS)
            b0i = sum(zrow(np.load(XD / "nn" / f"x_cknn_item_s{sd}" / f"{s}.npy").astype(np.float64), qi, q.n) for sd in SEEDS) / len(SEEDS)
            res = {"k0_vote": b0v, "k0_item": b0i}
            for k in KS:
                pseudo = rank < k
                for n, b0 in (("vote", b0v), ("item", b0i)):
                    v = acc[(s, k, n)] / len(SEEDS)
                    v[pseudo] = b0[pseudo]
                    d = DATA / "nn" / f"x_cknnp{k}_{n}"
                    d.mkdir(parents=True, exist_ok=True)
                    np.save(d / f"{s}.npy", v.astype(np.float32))
                    res[f"k{k}_{n}"] = v
            if s in ("rr_train", "dev"):
                kk = np.load(FEATS / "v8" / f"{s}.keys.npz")
                hptr, _ = load_hidden(q)
                nh = np.maximum(np.diff(hptr), 1)
                for name, sc in res.items():
                    oo = np.lexsort((-sc, qi))
                    pos = np.arange(len(oo)) - ptr[qi[oo]]
                    t = pos < 50
                    hit = kk["label"][oo][t].astype(np.float64)
                    nd = np.bincount(qi[oo][t], weights=hit * W[pos[t]], minlength=q.n) / CW[np.minimum(nh, 50)]
                    rc = np.bincount(qi[oo][t], weights=hit, minlength=q.n) / nh
                    per = " ".join(f"{hm(nd[q.scen == c].mean(), rc[q.scen == c].mean()):.4f}" for c in range(6))
                    log(f"[x_cknnp] {s} {name} alone: {hm(nd.mean(), rc.mean()):.4f} | by scenario 0-5: {per}")
            log(f"[x_cknnp] {s} written")
    log("X_CKNNP DONE")


if __name__ == "__main__":
    main(sys.argv[1:])
