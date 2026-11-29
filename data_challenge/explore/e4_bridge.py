"""E4: the "bridge" for « titre + 25 au hasard ». The visible tracks keep the playlist order (explore.e4_order), so a
hidden track sits BETWEEN two consecutive visible tracks. For a candidate c and consecutive visible tracks (a, b):
  aft_a(c) = base playlists where c comes 1..W positions after a;  bef_b(c) = where c comes 1..W positions before b
  br_sqrt = sum over pairs of sqrt(aft_a * bef_b) / sqrt(n_a * n_b),  br_min = sum of min(aft_a / n_a, bef_b / n_b)
  br_n    = pairs where both are > 0;   br_best = best pair value
  ba_aft, ba_bef = sum over ALL visible tracks of aft / n and bef / n (the existing tr* features only look after the last ones)
Only for scenario 5 (NaN elsewhere).     python -m explore.e4_bridge
"""
import numba as nb
import numpy as np

from dc.common import Base, log
from explore.xc import X

CAP = 2000
W = 3
NAMES = ["br_sqrt", "br_min", "br_n", "br_best", "ba_aft", "ba_bef"]


@nb.njit(cache=True)
def bridge(seeds, cand, seq, indptr, iptr, irow, ipos, cap, w, slot, out):
    n, m = len(seeds), len(cand)
    for j in range(m):
        slot[cand[j]] = j
    aft = np.zeros((n, m), np.float32)
    bef = np.zeros((n, m), np.float32)
    ns = np.zeros(n, np.float32)
    for k in range(n):
        s = seeds[k]
        a, b = iptr[s], iptr[s + 1]
        if a == b:
            continue
        step = max(1, (b - a) // cap)
        p = a
        while p < b:
            r, ps = irow[p], ipos[p]
            x, y = indptr[r], indptr[r + 1]
            for z in range(max(x, x + ps - w), min(y, x + ps + w + 1)):
                j = slot[seq[z]]
                if j >= 0:
                    if z > x + ps:
                        aft[k, j] += 1.0
                    elif z < x + ps:
                        bef[k, j] += 1.0
            ns[k] += 1.0
            p += step
    for k in range(n):
        if ns[k] == 0:
            continue
        for j in range(m):
            out[j, 4] += aft[k, j] / ns[k]
            out[j, 5] += bef[k, j] / ns[k]
        if k + 1 < n and ns[k + 1] > 0:
            for j in range(m):
                u, v = aft[k, j] / ns[k], bef[k + 1, j] / ns[k + 1]
                if u > 0 and v > 0:
                    g = np.sqrt(u * v)
                    out[j, 0] += g
                    out[j, 1] += min(u, v)
                    out[j, 2] += 1.0
                    if g > out[j, 3]:
                        out[j, 3] = g
    for j in range(m):
        slot[cand[j]] = -1


def features(base, q, ptr, tid, scen_only=5):
    iptr, irow, ipos = base.inv()
    irow, ipos, seq = np.asarray(irow), np.asarray(ipos), np.asarray(base.seq)
    slot = np.full(base.n_items, -1, np.int32)
    out = np.full((len(tid), len(NAMES)), np.nan, np.float32)
    for i in np.where(q.scen == scen_only)[0]:
        a, e = ptr[i], ptr[i + 1]
        s = q.seeds(i).astype(np.int32)
        if a == e or len(s) < 2:
            continue
        o = np.zeros((e - a, len(NAMES)), np.float64)
        bridge(s, tid[a:e].astype(np.int32), seq, base.indptr, iptr, irow, ipos, CAP, W, slot, o)
        out[a:e] = o
    return {n: out[:, k] for k, n in enumerate(NAMES)}


if __name__ == "__main__":
    from explore.bench import Bench
    b = Bench()
    new = features(Base("val"), b.q, b.ptr, b.tid)
    np.savez(X / "bench" / "bridge_feats.npz", **new)
    lab = b.label.astype(bool)
    m = ~np.isnan(new["br_n"])
    for lo, hi in ((0, 0), (1, 1), (2, 3), (4, 99)):
        mm = m & (new["br_n"] >= lo) & (new["br_n"] <= hi)
        log(f"   scenario-5 rows with {lo}-{hi} bridging pairs: {mm.sum():,} ({mm.sum() / m.sum():.3f}), label rate {lab[mm].mean():.4f}")
    b.run("bridge", extra=new)
