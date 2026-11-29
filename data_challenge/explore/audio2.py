"""Audio similarity from the main pipeline's reduced audio embeddings (/vol/out/audio_small: audio_tid.npy int32,
audio_pca_a.npy int8 [m, 64] = first 64 uncentred principal components, audio_scale.npy).
Features candidate x visible tracks: raw cosine with the centroid / the last / max / mean of the 3 best / min, and the
same after centring (the raw cosines average 0.93: a common direction dominates), has-audio flag, coherence of the
visible tracks (mean centred cosine to their centroid).
  BENCH9=1 python -m explore.audio2
"""
import numpy as np

from dc.common import Base, log, paired_bootstrap
from explore.xc import X

SRC = "/vol/out/audio_small"
NAMES = ["au_cen", "au_last", "au_max", "au_top3", "au_min", "auc_cen", "auc_last", "auc_max", "auc_top3", "au_has", "auc_coh"]


def load(n_items):
    tid = np.load(f"{SRC}/audio_tid.npy")
    A = np.load(f"{SRC}/audio_pca_a.npy").astype(np.float32)
    try:
        A = np.concatenate([A, np.load(f"{SRC}/audio_pca_b.npy").astype(np.float32)], axis=1)
        log("both halves of the reduced audio loaded (128 d)")
    except FileNotFoundError:
        log("first half of the reduced audio only (64 d)")
    raw = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
    mu = raw.mean(0)
    cen = raw - mu
    cen /= np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-9)
    rowof = np.full(max(n_items, int(tid.max()) + 1), -1, np.int64)
    rowof[tid] = np.arange(len(tid))
    return rowof, raw, cen


def features(q, ptr, tid, rowof, raw, cen):
    out = np.full((len(tid), len(NAMES)), np.nan, np.float32)
    for i in range(q.n):
        a, e = ptr[i], ptr[i + 1]
        if a == e:
            continue
        rc = rowof[tid[a:e]]
        hc = rc >= 0
        out[a:e, 9] = hc
        s = q.seeds(i)
        rs = rowof[s] if len(s) else np.zeros(0, np.int64)
        rs = rs[rs >= 0]
        if len(rs) == 0 or not hc.any():
            continue
        idx = np.where(hc)[0] + a
        for k0, V in ((0, raw), (5, cen)):
            S, C = V[rs], V[rc[hc]]
            M = C @ S.T
            c = S.mean(0)
            c /= max(np.linalg.norm(c), 1e-9)
            out[idx, k0] = C @ c
            out[idx, k0 + 1] = M[:, -1]
            out[idx, k0 + 2] = M.max(1)
            out[idx, k0 + 3] = np.sort(M, axis=1)[:, -min(3, M.shape[1]):].mean(1)
            if k0 == 0:
                out[idx, 4] = M.min(1)
            else:
                out[a:e, 10] = float((S @ c).mean())
    return {n: out[:, k] for k, n in enumerate(NAMES)}


if __name__ == "__main__":
    from explore.bench import OUT, Bench
    b = Bench()
    base = Base("val")
    rowof, raw, cen = load(base.n_items)
    new = features(b.q, b.ptr, b.tid, rowof, raw, cen)
    np.savez(X / "bench" / "audio2_feats.npz", **new)
    lab = b.label.astype(bool)
    log(f"candidates with audio: {np.nanmean(new['au_has']):.3f}")
    for n in ("au_cen", "auc_cen", "auc_max"):
        v = new[n]; ok = ~np.isnan(v)
        qs = np.quantile(v[ok], [0.25, 0.75, 0.95])
        log(f"   {n}: label rate in the bottom quarter {lab[ok & (v <= qs[0])].mean():.4f}, top quarter {lab[ok & (v > qs[1])].mean():.4f}, top 5 % {lab[ok & (v > qs[2])].mean():.4f}")
    b.run("audio_all", extra=new)
    b.run("audio_raw", extra={k: v for k, v in new.items() if k.startswith("au_")})
    b.run("audio_centred", extra={k: v for k, v in new.items() if k.startswith("auc_") or k == "au_has"})
    mo = np.load(OUT / "max_overlap.npy")
    ref, z = np.load(OUT / "base.npz"), np.load(OUT / "audio_all.npz")
    scen = b.q.scen[b.na:]
    for nm, m in (("<= 2", mo <= 2), ("3-4", (mo >= 3) & (mo <= 4)), ("5-7", (mo >= 5) & (mo <= 7)), (">= 8", mo >= 8)):
        obs, lo, hi, _ = paired_bootstrap((ref["ndcg"][m], ref["recall"][m]), (z["ndcg"][m], z["recall"][m]), scen[m])
        log(f"   class {nm}: {obs:+.4f} [{lo:+.4f}, {hi:+.4f}]")
