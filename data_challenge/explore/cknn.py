"""E3: playlist neighbourhood learned by contrast (GPU). Not a classifier: a two-tower encoder trained with InfoNCE to
match the START of a playlist (cut like the test scenarios) with its CONTINUATION, with in-batch negatives.

  item vector  = trainable id embedding (tracks seen >= 3 times in the base, one shared row for the others)
                 + linear map of the frozen collaborative embedding
  towers       = masked mean of the item vectors -> 2-layer MLP with residual -> L2 norm (one MLP per tower)
  training     = base `val` playlists only (no held-out playlist), 4,000 steps of 2,048 playlists, temperature 0.05
  use          = encode every base playlist with the continuation tower; for a query, its 300 nearest base playlists
                 vote for their tracks (weights = min-max similarity ^ 3, as explore.softknn); plus the direct score
                 query vector . continuation-tower vector of the candidate alone
Outputs on the bench rows: ck_vote, ck_vote_rank, ck_vote_rel, ck_top (best similarity), ck_item, ck_item_rank.
  BENCH9=1 python -m explore.cknn        (Modal GPU job)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dc.common import DATA, Base, log
from explore.softknn import vote
from explore.xc import X

D = 256
STEPS = 4000
BATCH = 2048
TAU = 0.05
MAXQ, MAXT = 25, 64
dev = "cuda"


class Towers(nn.Module):
    def __init__(self, n_rows):
        super().__init__()
        self.emb = nn.Embedding(n_rows, D, sparse=True)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.proj = nn.Linear(128, D)
        self.q = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.t = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))

    def items(self, tid, row, cf, cfn):
        e = cf[tid].float() / cfn[tid].clamp(min=1e-9).unsqueeze(-1)
        return self.emb(row[tid]) + self.proj(e)

    def pool(self, tid, mask, row, cf, cfn):
        x = self.items(tid, row, cf, cfn) * mask.unsqueeze(-1)
        return x.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)

    def enc(self, which, tid, mask, row, cf, cfn):
        p = self.pool(tid, mask, row, cf, cfn)
        mlp = self.q if which == "q" else self.t
        return F.normalize(p + mlp(p), dim=-1)


def pad(lists, width):
    out = np.zeros((len(lists), width), np.int64)
    m = np.zeros((len(lists), width), np.float32)
    for i, l in enumerate(lists):
        l = l[:width]
        out[i, :len(l)] = l
        m[i, :len(l)] = 1
    return torch.from_numpy(out).to(dev), torch.from_numpy(m).to(dev)


def main():
    from explore.bench import Bench
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    base = Base("val")
    SEQ = np.asarray(base.seq)
    indptr, lens = base.indptr, base.lens
    freq = base.freq
    row_np = np.zeros(base.n_items, np.int64)
    known = np.where(freq >= 3)[0]
    row_np[known] = 1 + np.arange(len(known))
    log(f"id embeddings for {len(known):,} tracks (base frequency >= 3), {base.n_rows:,} base playlists")
    row = torch.from_numpy(row_np).to(dev)
    cf = torch.from_numpy(np.load(DATA / "meta" / "cf.npy")).to(dev)
    cfn = torch.from_numpy(np.load(DATA / "meta" / "cf_norm.npy")).to(dev)
    model = Towers(len(known) + 1).to(dev)
    opt_s = torch.optim.SparseAdam(list(model.emb.parameters()), lr=2e-3)
    opt_d = torch.optim.Adam([p for n, p in model.named_parameters() if not n.startswith("emb")], lr=1e-3)
    ok = np.where((lens >= 12) & (lens <= 250))[0]
    for step in range(STEPS):
        rows = rng.choice(ok, BATCH, replace=False)
        ql, tl = [], []
        u = rng.random(BATCH)
        for r, x in zip(rows, u):
            pl = SEQ[indptr[r]:indptr[r + 1]]
            n = len(pl)
            if x < 0.1 and n >= 35:
                m = np.zeros(n, bool)
                m[rng.choice(n, 25, replace=False)] = True
                a, b = pl[m], pl[~m]
            else:
                k = 1 if x < 0.25 else (5 if x < 0.4 else 10)
                a, b = pl[:k], pl[k:]
            if len(b) > MAXT:
                b = b[np.sort(rng.choice(len(b), MAXT, replace=False))] if x < 0.5 else b[:MAXT]
            ql.append(a); tl.append(b)
        qt, qm = pad(ql, MAXQ)
        tt, tm = pad(tl, MAXT)
        zq = model.enc("q", qt, qm, row, cf, cfn)
        zt = model.enc("t", tt, tm, row, cf, cfn)
        logits = zq @ zt.T / TAU
        y = torch.arange(BATCH, device=dev)
        loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
        opt_s.zero_grad(); opt_d.zero_grad()
        loss.backward()
        opt_s.step(); opt_d.step()
        if step % 250 == 0 or step == STEPS - 1:
            acc = (logits.argmax(1) == y).float().mean().item()
            log(f"   step {step}: loss {loss.item():.3f}, in-batch top-1 {acc:.3f}")
    model.eval()
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("emb")}, X / "cknn_towers.pt")

    # ---- encode the base playlists (continuation tower on their whole content, capped at 200 tracks)
    Bv = np.zeros((base.n_rows, D), np.float32)
    with torch.no_grad():
        for r0 in range(0, base.n_rows, 4096):
            r1 = min(r0 + 4096, base.n_rows)
            tt, tm = pad([SEQ[indptr[r]:indptr[r + 1]] for r in range(r0, r1)], 200)
            Bv[r0:r1] = model.enc("t", tt, tm, row, cf, cfn).cpu().numpy()
    Bg = torch.from_numpy(Bv).to(dev)
    log("base playlists encoded")

    b = Bench()
    nq = len(b.sel)
    K = 300
    idx = np.zeros((nq, K), np.int64)
    sim = np.zeros((nq, K), np.float32)
    ck_item = np.full(len(b.tid), np.nan, np.float32)
    with torch.no_grad():
        for c0 in range(0, nq, 512):
            c1 = min(c0 + 512, nq)
            qt, qm = pad([b.q.seeds(i) for i in range(c0, c1)], MAXQ)
            zq = model.enc("q", qt, qm, row, cf, cfn)
            zq = zq * (qm.sum(1, keepdim=True) > 0)
            s, ix = (zq @ Bg.T).topk(K, dim=1)
            idx[c0:c1], sim[c0:c1] = ix.cpu().numpy(), s.cpu().numpy()
            # direct item score for the candidate rows of these queries
            a, e = b.ptr[c0], b.ptr[c1]
            ct = torch.from_numpy(b.tid[a:e].astype(np.int64)).to(dev)
            iv = model.items(ct, row, cf, cfn)
            zi = F.normalize(iv + model.t(iv), dim=-1)
            qrow = torch.from_numpy(b.qi[a:e] - c0).to(dev)
            ck_item[a:e] = (zi * zq[qrow]).sum(1).cpu().numpy()
    has = np.diff(b.q.seed_ptr) > 0
    sim[~has] = 0
    ck_item[~has[b.qi]] = np.nan
    log(f"neighbours done: mean best similarity {sim[has].max(1).mean():.3f}, mean {K}th {sim[has].min(1).mean():.3f}")
    del Bg, cf
    torch.cuda.empty_cache()

    votes = vote(base, b.q, idx, sim, False)
    sc = np.full(len(b.tid), np.nan, np.float32); rk = sc.copy(); rel = sc.copy()
    nb_ = nq - b.na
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
    log(f"[cknn] its own top 50 (vote of the 300 nearest playlists): precision {np.mean(prec):.4f}; outside the 500 candidates: "
        f"{n_out / nb_:.1f} per query, hit rate {hits_out / max(n_out, 1):.4f}")
    from explore.stfeats import rank_in_query
    extra = {"ck_vote": sc, "ck_vote_rank": rk, "ck_vote_rel": rel, "ck_top": np.repeat(sim.max(1), np.diff(b.ptr)),
             "ck_item": ck_item, "ck_item_rank": rank_in_query(np.nan_to_num(ck_item, nan=-9).astype(np.float64), b.qi, b.ptr).astype(np.float32)}
    np.savez(X / "bench" / "cknn_feats.npz", **extra)
    # the direct item score alone, as a ranking
    nd, rc = b.evaluate(np.nan_to_num(ck_item[b.n_tr:], nan=-9).astype(np.float64))
    from dc.common import hm
    log(f"[cknn] ranking the 500 candidates by the direct item score alone: score {hm(nd.mean(), rc.mean()):.4f}")
    nd, rc = b.evaluate(np.nan_to_num(sc[b.n_tr:], nan=-9).astype(np.float64))
    log(f"[cknn] ranking the 500 candidates by the neighbour vote alone: score {hm(nd.mean(), rc.mean()):.4f}")
    b.run("cknn", extra=extra)


if __name__ == "__main__":
    main()
