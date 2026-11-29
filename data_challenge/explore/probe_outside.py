"""Own hypotheses O1/O2: cheap generators that reach tracks OUTSIDE the re-ranker's 500 candidates, judged by the
precision of what they add against the precision of the model's marginal slots (ranks 41-50), on bench_b.

  O1 album completion: every track of the albums of the visible tracks (catalogue-wide, so also tracks absent from the base)
  O2 artist completion: every track of the artists of the visible tracks
  O3 rare-track link: tracks of base playlists that share a visible track of base frequency <= 5 ("same curator")
  bash explore/run.sh explore.probe_outside
"""
import numpy as np

from dc.common import DATA, KEY, SCEN_NAMES, Base, log
from explore.bench import OUT, Bench

b = Bench(load_x=False)
base = Base("val")
iptr, irow, ipos = base.inv()
indptr, seq, freq = base.indptr, base.seq, base.freq
md = DATA / "meta"
artist, album, poprank = np.load(md / "artist.npy"), np.load(md / "album.npy"), np.load(md / "poprank.npy")
nb = len(b.sel) - b.na
scen = b.q.scen[b.na:]

# ---- the model's precision by rank band
pred = np.load(OUT / "base.pred.npy")
qi = b.qi[b.n_tr:] - b.na
tid = b.tid[b.n_tr:]
lab = b.label[b.n_tr:]
o = np.lexsort((tid, -pred, qi))
rank = np.empty(len(o), np.int64)
rank[o] = np.arange(len(o)) - (b.ptr[b.na + qi[o]] - b.n_tr)
for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 75), (75, 100)):
    m = (rank >= lo) & (rank < hi)
    log(f"model precision at ranks {lo + 1}-{hi}: {lab[m].mean():.4f}   " + " ".join(
        f"{SCEN_NAMES[s][:8]} {lab[m & (scen[qi] == s)].mean():.3f}" for s in range(6)))
ckey = qi * KEY + tid


def index_by(code):
    o = np.argsort(code, kind="stable")
    c = code[o]
    start = np.searchsorted(c, np.arange(c.max() + 2))
    return o, start


alb_o, alb_s = index_by(album)
art_o, art_s = index_by(artist)


def report(name, rows):
    """rows: list of (query j, tid array, group array) of proposed tracks (seeds excluded)."""
    J = np.concatenate([np.full(len(t), j) for j, t, g in rows]) if rows else np.zeros(0, np.int64)
    T = np.concatenate([t for j, t, g in rows]) if rows else np.zeros(0, np.int64)
    Gp = np.concatenate([g for j, t, g in rows]) if rows else np.zeros(0, np.int64)
    k = J * KEY + T
    hq = np.repeat(np.arange(nb), b.nh[b.na:])
    hk = hq * KEY + b.htid[b.hptr[b.na]:]
    hit = np.isin(k, hk)
    inside = np.isin(k, ckey)
    w = 1.0 / b.nh[b.na + J]
    log(f"[{name}] {len(k) / nb:.0f} proposals per query, {inside.mean():.1%} already in the 500 candidates; "
        f"hit rate inside {hit[inside].mean():.4f}, outside {hit[~inside].mean():.4f}; "
        f"recall mass outside the candidates {np.sum(w * hit * ~inside) / nb:.4f}")
    for gname, gm in sorted({int(g): Gp == g for g in np.unique(Gp)}.items()):
        mo = gm & ~inside
        if mo.sum() < 200:
            continue
        log(f"     group {gname}: outside n/query {mo.sum() / nb:.1f}, hit rate {hit[mo].mean():.4f}, mass {np.sum(w * hit * mo) / nb:.4f}"
            f" | by scenario: " + " ".join(f"{SCEN_NAMES[s][:8]} {hit[mo & (scen[J] == s)].mean() if (mo & (scen[J] == s)).any() else 0:.3f}/{(mo & (scen[J] == s)).sum() / max((scen == s).sum(), 1):.0f}" for s in range(1, 6)))
    return J, T, Gp, hit, inside


for name, code, co, cs in (("O1 album", album, alb_o, alb_s), ("O2 artist", artist, art_o, art_s)):
    rows = []
    for j in range(nb):
        s = b.q.seeds(b.na + j)
        c = code[s]
        c = c[c >= 0]
        if len(c) == 0:
            continue
        u, cnt = np.unique(c, return_counts=True)
        ts, gs = [], []
        for a, n in zip(u, cnt):
            t = co[cs[a]:cs[a + 1]]
            if len(t) > 400:                                   # huge artists: keep their 400 most popular tracks
                t = t[np.argsort(-poprank[t], kind="stable")[:400]]
            t = t[~np.isin(t, s)]
            ts.append(t); gs.append(np.full(len(t), min(n, 4)))
        rows.append((j, np.concatenate(ts), np.concatenate(gs)))
    report(name + " (group = visible tracks sharing it, capped at 4)", rows)

rows = []
for j in range(nb):
    s = b.q.seeds(b.na + j)
    rare = s[(freq[s] >= 1) & (freq[s] <= 5)]
    if len(rare) == 0:
        continue
    r = np.unique(np.concatenate([irow[iptr[t]:iptr[t + 1]] for t in rare]))
    t = np.concatenate([np.asarray(seq[indptr[x]:indptr[x + 1]]) for x in r])
    t, c = np.unique(t, return_counts=True)
    keep = ~np.isin(t, s)
    rows.append((j, t[keep], np.minimum(c[keep], 3)))
report("O3 rare link (group = linked playlists containing it, capped at 3)", rows)
