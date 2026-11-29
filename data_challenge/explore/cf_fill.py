"""Scout's idea S-1: fallback collaborative embedding for the 41 % of tracks that have none.
  centroid per album / per artist = mean of the unit collaborative vectors of its tracks that have one, weighted by the
  frequency in base `val` (+1), renormalised;
  cf_fill[tid] = own unit vector, else the album centroid when the album has >= 2 embedded tracks, else the artist
  centroid, else zero;  fill_src in {0 own, 1 album, 2 artist, 3 none}.
Features (next to the existing cos_* columns, both sides filled: candidates AND visible tracks):
  cff_centroid, cff_last, cff_max, cff_last3, cff_src (candidate), cff_q_filled (share of visible tracks that needed a
  fallback), cff_q_none (share with no vector at all)
  BENCH9=1 python -m explore.cf_fill
"""
import numpy as np

from dc.common import DATA, Base, log
from explore.xc import X


def build(base):
    md = DATA / "meta"
    cf = np.load(md / "cf.npy")
    cfn = np.load(md / "cf_norm.npy")
    artist, album = np.load(md / "artist.npy"), np.load(md / "album.npy")
    n = len(cfn)
    has = cfn > 0
    U = np.zeros((n, 128), np.float32)
    U[has] = cf[has].astype(np.float32) / cfn[has][:, None]
    del cf
    w = np.zeros(n, np.float32)
    w[:base.n_items] = base.freq
    w += 1.0
    src = np.where(has, 0, 3).astype(np.int8)
    fill = U.copy()
    for level, code, minn in ((2, artist, 1), (1, album, 2)):            # album last: it overrides the artist fallback
        ok = has & (code >= 0)
        ng = int(code.max()) + 1
        cnt = np.bincount(code[ok], minlength=ng)
        C = np.zeros((ng, 128), np.float32)
        np.add.at(C, code[ok], U[ok] * w[ok][:, None])
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
        need = ~has & (code >= 0)
        need &= cnt[np.maximum(code, 0)] >= minn
        fill[need] = C[code[need]]
        src[need] = level
    log("fill source: " + ", ".join(f"{k}: {np.mean(src == k):.3f}" for k in range(4)))
    return fill, src


def features(base, q, ptr, tid, fill, src):
    names = ["cff_centroid", "cff_last", "cff_max", "cff_last3", "cff_src", "cff_q_filled", "cff_q_none"]
    out = np.full((len(tid), len(names)), np.nan, np.float32)
    for i in range(q.n):
        a, e = ptr[i], ptr[i + 1]
        s = q.seeds(i)
        if a == e:
            continue
        c = tid[a:e]
        out[a:e, 4] = src[c]
        if len(s) == 0:
            continue
        out[a:e, 5] = np.mean(src[s] > 0); out[a:e, 6] = np.mean(src[s] == 3)
        sv = s[src[s] < 3]
        if len(sv) == 0:
            continue
        S = fill[sv]
        C = fill[c]
        okc = src[c] < 3
        Mx = C @ S.T
        cen = S.mean(0)
        cen /= max(np.linalg.norm(cen), 1e-9)
        res = np.stack([C @ cen, Mx[:, -1], Mx.max(1), Mx[:, -3:].mean(1)], 1)
        res[~okc] = np.nan
        out[a:e, :4] = res
    return {n: out[:, k] for k, n in enumerate(names)}


if __name__ == "__main__":
    from explore.bench import OUT, Bench
    b = Bench()
    base = Base("val")
    fill, src = build(base)
    new = features(base, b.q, b.ptr, b.tid, fill, src)
    np.savez(X / "bench" / "cf_fill_feats.npz", **new)
    lab = b.label.astype(bool)
    for k, nm in enumerate(("own vector", "album centroid", "artist centroid", "none")):
        m = new["cff_src"] == k
        log(f"   candidates with {nm}: {m.mean():.3f}, label rate {lab[m].mean():.4f}")
    b.run("cf_fill", extra=new)
    mo = np.load(OUT / "max_overlap.npy") if (OUT / "max_overlap.npy").exists() else None
    if mo is not None:
        from dc.common import paired_bootstrap
        ref, z = np.load(OUT / "base.npz"), np.load(OUT / "cf_fill.npz")
        scen = b.q.scen[b.na:]
        for nm, m in (("<= 2", mo <= 2), ("3-4", (mo >= 3) & (mo <= 4)), ("5-7", (mo >= 5) & (mo <= 7)), (">= 8", mo >= 8)):
            obs, lo, hi, _ = paired_bootstrap((ref["ndcg"][m], ref["recall"][m]), (z["ndcg"][m], z["recall"][m]), scen[m])
            log(f"   class {nm}: {obs:+.4f} [{lo:+.4f}, {hi:+.4f}]")
