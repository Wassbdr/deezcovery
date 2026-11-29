"""O6b: second pass, pseudo-relevance feedback. The 20 best first-pass predictions act as pseudo visible tracks:
co-occurrence of every candidate with them in the base (same normalisation as the v8 `ii_*` features, each pseudo
track weighted by its first-pass probability, a candidate never counts with itself).
Needs bench/stack_feats.npz (explore.stack).     python -m explore.stack2
"""
import numba as nb
import numpy as np

from dc.common import Base, log
from explore.bench import Bench
from explore.xc import X

CAP = 1500
K = 20


@nb.njit(cache=True)
def prf(pseudo, w, cand, seq, indptr, iptr, irow, ipos, freq, cap, slot, out):
    n, m = len(pseudo), len(cand)
    for j in range(m):
        slot[cand[j]] = j
    co = np.zeros(m, np.float64)
    near = np.zeros(m, np.float64)
    wtot = 0.0
    for k in range(n):
        s = pseudo[k]
        a, b = iptr[s], iptr[s + 1]
        step = max(1, (b - a) // cap)
        co[:] = 0.0
        near[:] = 0.0
        ns = 0
        p = a
        while p < b:
            r, ps = irow[p], ipos[p]
            x, y = indptr[r], indptr[r + 1]
            for z in range(x, y):
                j = slot[seq[z]]
                if j >= 0:
                    co[j] += 1.0
                    if abs((z - x) - ps) <= 5:
                        near[j] += 1.0
            ns += 1
            p += step
        if ns == 0:
            continue
        wtot += w[k]
        for j in range(m):
            if co[j] > 0 and cand[j] != s:
                v = co[j] / np.sqrt(ns * max(freq[cand[j]], 1.0))
                out[j, 0] += w[k] * v
                if v > out[j, 1]:
                    out[j, 1] = v
                out[j, 2] += 1.0
                out[j, 3] += w[k] * near[j] / np.sqrt(ns * max(freq[cand[j]], 1.0))
                if k < 5:
                    out[j, 4] += w[k] * v
    for j in range(m):
        if wtot > 0:
            out[j, 0] /= wtot
            out[j, 3] /= wtot
        out[j, 2] /= n
        slot[cand[j]] = -1


def prf_feats(base, ptr, tid, p1, rank, k=K):
    iptr, irow, ipos = base.inv()
    irow, ipos, seq = np.asarray(irow), np.asarray(ipos), np.asarray(base.seq)
    freq = base.freq.astype(np.float64)
    slot = np.full(base.n_items, -1, np.int32)
    out = np.zeros((len(tid), 5), np.float64)
    for i in range(len(ptr) - 1):
        a, e = ptr[i], ptr[i + 1]
        if a == e:
            continue
        r = rank[a:e]
        sel = np.where(r < k)[0]
        sel = sel[np.argsort(r[sel])]
        prf(tid[a:e][sel].astype(np.int32), p1[a:e][sel].astype(np.float64), tid[a:e].astype(np.int32), seq, base.indptr,
            iptr, irow, ipos, freq, CAP, slot, out[a:e])
        if i % 5000 == 0:
            log(f"   prf {i}/{len(ptr) - 1}")
    return {"pf2_wsum": out[:, 0], "pf2_max": out[:, 1], "pf2_nz": out[:, 2], "pf2_near": out[:, 3], "pf2_top5": out[:, 4]}


if __name__ == "__main__":
    b = Bench()
    st = dict(np.load(X / "bench" / "stack_feats.npz"))
    new = prf_feats(Base("val"), b.ptr, b.tid, st["st_p1"], st["st_rank"])
    np.savez(X / "bench" / "stack2_feats.npz", **new)
    b.run("stack_prf", extra={**st, **new}, vs="stack_all")
    b.run("prf_only", extra={"st_p1": st["st_p1"], "st_rank": st["st_rank"], **new}, vs="stack_p1_only")
