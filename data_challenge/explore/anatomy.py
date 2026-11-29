"""Step 1: anatomy of the misses of the best model (run f11) on 2,000 dev queries (fixed seed, test scenario mix).

One row per hidden track -> data/explore/anatomy/hidden.parquet, then the tables (printed + anatomy/tables.md).
  bash explore/run.sh explore.anatomy
"""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dc.common import DATA, KEY, SCEN_NAMES, Base, Queries, hm, load_hidden, load_run, log, per_query
from explore.xc import QDIR, SEED, X, cands_for, stratified, subset

RUN = "f11"
GENS = ["knn_ref", "knn_next", "prefix", "cf", "title_exact", "knn_K1000_a2"]
OUT = X / "anatomy"
OUT.mkdir(parents=True, exist_ok=True)
QDIR.mkdir(parents=True, exist_ok=True)


def main():
    q = Queries("dev")
    f = QDIR / "dev_anatomy_2000.npy"
    if not f.exists():
        np.save(f, stratified(q, 2000, [SEED, 101]))
    qids = np.load(f)
    q = subset(q, qids)
    hptr, htid = load_hidden(q)
    rptr, rtid = load_run(RUN, q)
    nd, rc = per_query(rptr, rtid, hptr, htid)
    log(f"`{RUN}` on the 2,000 anatomy queries: score {hm(nd.mean(), rc.mean()):.4f} (ndcg {nd.mean():.4f}, recall {rc.mean():.4f})")
    for i, n in enumerate(SCEN_NAMES[:6]):
        m = q.scen == i
        log(f"   {n:13s} n={m.sum():4d} score {hm(nd[m].mean(), rc[m].mean()):.4f} ndcg {nd[m].mean():.4f} recall {rc[m].mean():.4f}")

    base = Base("val")
    iptr, irow, ipos = base.inv()
    md = DATA / "meta"
    artist, album, cfn = np.load(md / "artist.npy"), np.load(md / "album.npy"), np.load(md / "cf_norm.npy")
    work = np.load(X / "meta" / "work.npy")
    wstrict = np.load(X / "meta" / "work_strict.npy")
    aud = np.load(X / "meta" / "has_audio.npy")
    freq = base.freq

    nq = q.n
    nh = np.diff(hptr)
    hq = np.repeat(np.arange(nq), nh)
    hkey = hq * KEY + htid
    qpos = {int(v): i for i, v in enumerate(q.qid)}

    # ---- where is each hidden track: f11 top 50, candidate lists
    rq = np.repeat(np.arange(nq), np.diff(rptr))
    top_key = rq * KEY + rtid
    in_top = np.isin(hkey, top_key)
    rank_in = {}
    cand_keys = {}                                   # generator -> (keys, rank)
    for g in GENS:
        cq, ct, cr = cands_for(g, "dev", qids)
        ci = np.fromiter((qpos[int(v)] for v in cq), np.int64, len(cq))
        k = ci * KEY + ct
        o = np.argsort(k)
        k, cr = k[o], cr[o]
        cand_keys[g] = (k, cr)
        p = np.clip(np.searchsorted(k, hkey), 0, max(len(k) - 1, 0))
        rank_in[g] = np.where(k[p] == hkey, cr[p], 9999) if len(k) else np.full(len(hkey), 9999)
        log(f"   {g}: {len(k) / nq:.0f} candidates per query, hidden found @500 {np.mean(rank_in[g] < 500):.3f} @1000 {np.mean(rank_in[g] < 1000):.3f}")
    best_rank = np.min(np.stack([rank_in[g] for g in GENS]), axis=0)
    in_rr = rank_in["knn_ref"] < 500                 # the re-ranker's candidate set (v8 = top 500 of knn_ref)

    # ---- twins
    def twin_flags(w):
        """hidden has a twin (same work, other tid) among: the seeds, f11's top 50, knn_ref@500, any generator@1000."""
        out = {}
        hw = w[htid]
        ok = hw >= 0
        sq = np.repeat(np.arange(nq), np.diff(q.seed_ptr))
        sw = w[q.seed_tid]
        out["seed"] = ok & np.isin(hq * KEY + hw, (sq * KEY + sw)[sw >= 0])     # a seed can never be the hidden track itself
        tw = w[rtid]
        m = np.isin(hq * KEY + hw, (rq * KEY + tw)[tw >= 0])
        out["top50"] = ok & m & ~in_top                                          # hidden not in the top 50 but its work is
        both = ok & m & in_top                                                   # in the top 50: is there ANOTHER version too?
        if both.any():
            cnt_keys, cnt = np.unique((rq * KEY + tw)[tw >= 0], return_counts=True)
            p = np.searchsorted(cnt_keys, (hq * KEY + hw)[both])
            b2 = np.zeros(len(hw), bool)
            b2[np.where(both)[0]] = cnt[p] > 1
            out["top50_dup"] = b2
        else:
            out["top50_dup"] = np.zeros(len(hw), bool)
        for name, gens, n in (("rr500", ["knn_ref"], 500), ("union1000", GENS, 1000)):
            ks = []
            for g in gens:
                k, r = cand_keys[g]
                k = k[r < n]
                cw = w[(k % KEY).astype(np.int64)]
                ks.append(((k // KEY) * KEY + cw)[cw >= 0])
            present = (rank_in["knn_ref"] < 500) if name == "rr500" else (best_rank < 1000)
            out[name] = ok & np.isin(hq * KEY + hw, np.concatenate(ks)) & ~present
        return out

    tw = twin_flags(work)
    tws = twin_flags(wstrict)
    wcnt = np.bincount(work[work >= 0])
    has_twin_any = (work[htid] >= 0) & (wcnt[np.maximum(work[htid], 0)] > 1)

    # ---- same artist / album as a seed
    sq = np.repeat(np.arange(nq), np.diff(q.seed_ptr))
    sa, sb = artist[q.seed_tid], album[q.seed_tid]
    same_artist = (artist[htid] >= 0) & np.isin(hq * KEY + artist[htid], (sq * KEY + sa)[sa >= 0])
    same_album = (album[htid] >= 0) & np.isin(hq * KEY + album[htid], (sq * KEY + sb)[sb >= 0])

    # ---- near-copies: base playlists holding >= 5 (>= 8) seeds; distance after their last aligned seed
    n_row5 = np.zeros(nq, np.int32); n_row8 = np.zeros(nq, np.int32); max_ov = np.zeros(nq, np.int32)
    d5 = np.full(len(htid), -9999, np.int32)        # -9999: in no such playlist; <0: before the last aligned seed; >0 distance after
    d8 = np.full(len(htid), -9999, np.int32)
    d3 = np.full(len(htid), -9999, np.int32)
    for i in range(nq):
        s = q.seeds(i)
        if len(s) == 0:
            continue
        rows = np.concatenate([irow[iptr[t]:iptr[t + 1]] for t in s])
        pos = np.concatenate([ipos[iptr[t]:iptr[t + 1]] for t in s])
        if len(rows) == 0:
            continue
        u, inv, cnt = np.unique(rows, return_inverse=True, return_counts=True)
        max_ov[i] = cnt.max()
        last = np.zeros(len(u), np.int32)
        np.maximum.at(last, inv, pos)
        n_row5[i] = (cnt >= 5).sum(); n_row8[i] = (cnt >= 8).sum()
        for thr, d in ((3, d3), (5, d5), (8, d8)):
            if len(s) < thr:
                continue
            m = cnt >= thr
            if not m.any():
                continue
            ur, ul = u[m], last[m]
            for j in range(hptr[i], hptr[i + 1]):
                t = htid[j]
                r, p = irow[iptr[t]:iptr[t + 1]], ipos[iptr[t]:iptr[t + 1]]
                if len(r) == 0:
                    continue
                k = np.searchsorted(ur, r)
                k[k == len(ur)] = 0
                hit = ur[k] == r
                if hit.any():
                    dist = p[hit].astype(np.int64) - ul[k[hit]]
                    after = dist[dist > 0]
                    d[j] = after.min() if len(after) else dist.max()
        if i % 400 == 0:
            log(f"   copies: {i}/{nq}")

    scen = q.scen[hq]
    n_seeds = np.diff(q.seed_ptr)[hq]
    hpos = n_seeds + (np.arange(len(htid)) - hptr[hq]) + 1          # 1-based playlist position (exact unless title+25rand)
    t = pa.table({
        "qi": hq.astype(np.int32), "qid": q.qid[hq], "scen": scen.astype(np.int8), "tid": htid, "pos": hpos.astype(np.int32),
        "n_hidden": nh[hq].astype(np.int32), "in_top": in_top, "in_rr": in_rr, "best_rank": best_rank.astype(np.int32),
        **{f"rank_{g}": rank_in[g].astype(np.int32) for g in GENS},
        "freq": freq[htid].astype(np.int32), "has_cf": cfn[htid] > 0, "has_audio": aud[htid],
        "same_artist": same_artist, "same_album": same_album, "has_twin_any": has_twin_any,
        **{f"twin_{k}": v for k, v in tw.items()}, **{f"twinS_{k}": v for k, v in tws.items()},
        "d3": d3, "d5": d5, "d8": d8, "n_row5": n_row5[hq], "n_row8": n_row8[hq], "max_ov": max_ov[hq],
    })
    pq.write_table(t, OUT / "hidden.parquet")
    log(f"wrote {len(htid):,} hidden tracks")


if __name__ == "__main__":
    main()
