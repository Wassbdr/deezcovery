"""E2: which VERSION of a work does this playlist pick?  (work = artist + normalised title, explore.build_twin)

Reading queries by hand shows playlists whose visible tracks are minority versions (compilation / soundtrack / regional
releases) and whose hidden tracks are minority versions too, while we recommend the majority version.
Features, per candidate v of work W, from the base playlists that contain a visible track s (postings capped):
  vs_ratio        sum_s co(s, v) / sum_s cow(s, W)      share of version v among the co-occurrences of the visible tracks
                                                         with ANY version of W (cow counts a playlist once)
  vs_ratio_minor  the same, only over the visible tracks that are themselves a minority version (global share < 0.5)
  vs_ratio_max    max over the visible tracks of co(s, v) / cow(s, W)
  vs_den, vs_den_minor   the denominators (support)
  vs_glob         global share of v among the versions of W (base frequency);  vs_nver  number of versions in the base
  vs_lift         vs_ratio / vs_glob
  q_seed_vshare, q_seed_minor   query level: mean global version share of the visible tracks, share of minority versions
  python -m explore.verfeat           (bench rows; Modal)
"""
import numba as nb
import numpy as np

from dc.common import Base, log
from explore.xc import X

CAP = 3000
NAMES = ["vs_ratio", "vs_ratio_minor", "vs_ratio_max", "vs_den", "vs_den_minor", "vs_glob", "vs_nver", "vs_lift",
         "q_seed_vshare", "q_seed_minor"]


@nb.njit(cache=True)
def vers(seeds, minor, cand, cgrp, ngrp, cworks, seq, indptr, iptr, irow, work, cap, slot, slotw, stamp, out):
    m = len(cand)
    for j in range(m):
        slot[cand[j]] = j
    for g in range(ngrp):
        slotw[cworks[g]] = g
        stamp[g] = -1
    co = np.zeros(m, np.float64)
    cw = np.zeros(ngrp, np.float64)
    num = np.zeros(m, np.float64); den = np.zeros(m, np.float64)
    numm = np.zeros(m, np.float64); denm = np.zeros(m, np.float64)
    for k in range(len(seeds)):
        s = seeds[k]
        a, b = iptr[s], iptr[s + 1]
        if a == b:
            continue
        step = max(1, (b - a) // cap)
        co[:] = 0.0
        cw[:] = 0.0
        p = a
        while p < b:
            r = irow[p]
            for z in range(indptr[r], indptr[r + 1]):
                t = seq[z]
                j = slot[t]
                if j >= 0:
                    co[j] += 1.0
                w = work[t]
                if w >= 0:
                    g = slotw[w]
                    if g >= 0 and stamp[g] != p:
                        stamp[g] = p
                        cw[g] += 1.0
            p += step
        for j in range(m):
            d = cw[cgrp[j]]
            if d > 0:
                num[j] += co[j]; den[j] += d
                r_ = co[j] / d
                if r_ > out[j, 2]:
                    out[j, 2] = r_
                if minor[k]:
                    numm[j] += co[j]; denm[j] += d
    for j in range(m):
        out[j, 0] = num[j] / den[j] if den[j] > 0 else np.nan
        out[j, 1] = numm[j] / denm[j] if denm[j] > 0 else np.nan
        out[j, 3] = den[j]
        out[j, 4] = denm[j]
        slot[cand[j]] = -1
    for g in range(ngrp):
        slotw[cworks[g]] = -1


def features(base, q, ptr, tid, work):
    iptr, irow, _ = base.inv()
    irow, seq = np.asarray(irow), np.asarray(base.seq)
    freq = base.freq.astype(np.float64)
    n_items = base.n_items
    w = work[:n_items].astype(np.int64).copy()
    solo = w < 0
    nw = int(w.max()) + 1
    w[solo] = nw + np.arange(solo.sum())                       # tracks without a key: their own work
    wfreq = np.bincount(w, weights=freq)
    wn = np.bincount(w, weights=(freq > 0).astype(np.float64))
    glob = freq / np.maximum(wfreq[w], 1.0)
    work32 = w.astype(np.int32)
    slot = np.full(n_items, -1, np.int32)
    slotw = np.full(len(wfreq), -1, np.int32)
    out = np.zeros((len(tid), len(NAMES)), np.float32)
    for i in range(len(ptr) - 1):
        a, e = ptr[i], ptr[i + 1]
        if a == e:
            continue
        c = tid[a:e].astype(np.int32)
        cw_, cgrp = np.unique(work32[c], return_inverse=True)
        s = q.seeds(i).astype(np.int32)
        o = np.zeros((e - a, len(NAMES)), np.float64)
        if len(s):
            minor = glob[s] < 0.5
            stamp = np.full(len(cw_), -1, np.int64)
            vers(s, minor, c, cgrp.astype(np.int32), len(cw_), cw_.astype(np.int32), seq, base.indptr, iptr, irow, work32, CAP,
                 slot, slotw, stamp, o)
            o[:, 8] = glob[s].mean(); o[:, 9] = minor.mean()
        else:
            o[:, :5] = np.nan; o[:, 8:] = np.nan
        o[:, 5] = glob[c]; o[:, 6] = wn[work32[c]]
        o[:, 7] = o[:, 0] / np.maximum(o[:, 5], 1e-6)
        out[a:e] = o
        if i % 5000 == 0:
            log(f"   versions {i}/{len(ptr) - 1}")
    return {n: out[:, k] for k, n in enumerate(NAMES)}


if __name__ == "__main__":
    from explore.bench import Bench
    b = Bench()
    work = np.load(X / "meta" / "work.npy")
    new = features(Base("val"), b.q, b.ptr, b.tid, work)
    np.savez(X / "bench" / "ver_feats.npz", **new)
    multi = new["vs_nver"] > 1
    lab = b.label.astype(bool)
    log(f"rows whose work has several versions in the base: {multi.mean():.3f}; label rate there {lab[multi].mean():.4f}")
    for lo, hi in ((0, .1), (.1, .3), (.3, .6), (.6, .9), (.9, 1.01)):
        m = multi & (new["vs_ratio"] >= lo) & (new["vs_ratio"] < hi)
        g = multi & (new["vs_glob"] >= lo) & (new["vs_glob"] < hi)
        log(f"   conditional share {lo:.1f}-{hi:.1f}: label rate {lab[m].mean():.4f} (n {m.sum():,}) | global share in the same band: {lab[g].mean():.4f} (n {g.sum():,})")
    b.run("ver", extra=new)
    B = X / "bench"
    second = {}
    for f in ("stack_feats", "stack3_feats", "stack2_feats"):
        second.update(dict(np.load(B / f"{f}.npz")))
    b.run("ver_on_second", extra={**second, **new}, vs="pack_second")
