"""E3c: "same start -> their continuation", with the trained encoder of explore.cknn2 and no new training.
Every base playlist is encoded TWICE: its first 10 tracks (+ title) through the QUERY tower, its tracks after
position 10 through the continuation tower. For a query:
  pf_qq    neighbours = base playlists whose START is closest to the query (query tower on both sides); they vote
           only for their tracks after position 10 (min-max similarity ^ 3)
  pf_mix   neighbours ranked by  cos(query, start of n) + cos(query, continuation of n); vote of their continuation
Bench rows; prefix scenarios only make full sense, but every query with tracks or a title gets a value.
  BENCH9=1 python -m explore.cknn4
"""
import numpy as np
import torch

from dc.common import Base, hm, log
from explore.cknn2 import D, MAXQ, common, load, pad, pad_words, word_ids
from explore.softknn import vote
from explore.stfeats import rank_in_query
from explore.xc import X

K = 300


def main():
    from explore.bench import Bench
    model, row, vocab = load()
    cf, cfn = common()
    base = Base("val")
    SEQ = np.asarray(base.seq)
    indptr = base.indptr
    titles = base.titles
    Bq = torch.zeros((base.n_rows, D), device="cuda")
    Bt = torch.zeros((base.n_rows, D), device="cuda")
    with torch.no_grad():
        for r0 in range(0, base.n_rows, 4096):
            r1 = min(r0 + 4096, base.n_rows)
            rows = range(r0, r1)
            qt, qm = pad([SEQ[indptr[r]:min(indptr[r] + 10, indptr[r + 1])] for r in rows], MAXQ)
            Bq[r0:r1] = model.enc_q(qt, qm, pad_words([word_ids(titles[r], vocab) for r in rows]), row, cf, cfn)
            tt, tm = pad([SEQ[min(indptr[r] + 10, indptr[r + 1]):indptr[r + 1]] for r in rows], 200)
            z = model.enc_t(tt, tm, row, cf, cfn)
            Bt[r0:r1] = z * (tm.sum(1, keepdim=True) > 0)
    log("base encoded twice (start through the query tower, continuation through the target tower)")
    b = Bench()
    nq = len(b.sel)
    res = {}
    for name in ("pf_qq", "pf_mix"):
        idx = np.zeros((nq, K), np.int64); sim = np.zeros((nq, K), np.float32)
        with torch.no_grad():
            for c0 in range(0, nq, 512):
                c1 = min(c0 + 512, nq)
                qt, qm = pad([b.q.seeds(i) for i in range(c0, c1)], MAXQ)
                zq = model.enc_q(qt, qm, pad_words([word_ids(b.q.titles[i], vocab) for i in range(c0, c1)]), row, cf, cfn)
                s = zq @ Bq.T
                if name == "pf_mix":
                    s = s + zq @ Bt.T
                sv, ix = s.topk(K, dim=1)
                idx[c0:c1], sim[c0:c1] = ix.cpu().numpy(), sv.cpu().numpy()
        votes = vote(base, b.q, idx, sim, True)
        vs = np.zeros(len(b.tid), np.float64)
        for i, (t, sc) in enumerate(votes):
            a, e = b.ptr[i], b.ptr[i + 1]
            if len(t) == 0 or a == e:
                continue
            o = np.argsort(t)
            p = np.clip(np.searchsorted(t[o], b.tid[a:e]), 0, len(t) - 1)
            vs[a:e] = np.where(t[o][p] == b.tid[a:e], sc[o][p] / sc[0], 0)
        nd, rc = b.evaluate(vs[b.n_tr:])
        scen = b.q.scen[b.na:]
        log(f"[{name}] alone on the 500 candidates: score {hm(nd.mean(), rc.mean()):.4f} | title + 10: {hm(nd[scen == 4].mean(), rc[scen == 4].mean()):.4f}, 25 random: {hm(nd[scen == 5].mean(), rc[scen == 5].mean()):.4f}")
        best = np.zeros(nq); np.maximum.at(best, b.qi, vs)
        res[name] = {f"x_cknn_{name}": vs, f"x_cknn_{name}_rank": rank_in_query(vs, b.qi, b.ptr).astype(np.float32), f"x_cknn_{name}_gap": best[b.qi] - vs}
    del Bq, Bt
    torch.cuda.empty_cache()
    np.savez(X / "bench" / "cknn4_feats.npz", **{k: v for d in res.values() for k, v in d.items()})
    ref = {}
    for name in ("x_cknn_vote", "x_cknn_item"):
        s = np.load(X / "nn" / name / "rr_train.npy", mmap_mode="r")[b.rows].astype(np.float64)
        best = np.zeros(nq); np.maximum.at(best, b.qi, s)
        ref[name] = s; ref[name + "_rank"] = rank_in_query(s, b.qi, b.ptr).astype(np.float32); ref[name + "_gap"] = best[b.qi] - s
    b.run("cknn2_plus_pfqq", extra={**ref, **res["pf_qq"]}, vs="cknn2")
    b.run("cknn2_plus_pfmix", extra={**ref, **res["pf_mix"]}, vs="cknn2")


if __name__ == "__main__":
    main()
