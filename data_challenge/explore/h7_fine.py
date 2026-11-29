"""H7 (REPORT ONLY): fine structure of the test file order. Mean distinct albums among the visible tracks (10-visible
scenarios only) over consecutive windows of 100 rows, share of each scenario per window, and the same statistic for
rr_train sorted by nb_distinct_albums / nb_distinct_artists for comparison (rank correlation with the position).
  bash explore/run.sh explore.h7_fine
"""
import numpy as np
import pyarrow.parquet as pq

from dc.common import CACHE, DATA, Queries, log

md = DATA / "meta"
artist, album = np.load(md / "artist.npy"), np.load(md / "album.npy")
q = Queries("test")
keep = q.qid < 7000
ten = np.isin(q.scen, (3, 4)) & keep
va = np.full(q.n, np.nan); vr = np.full(q.n, np.nan)
for i in np.where(ten)[0]:
    s = q.seeds(i)
    if len(s) >= 8:
        va[i] = len(np.unique(album[s])) / len(s); vr[i] = len(np.unique(artist[s])) / len(s)
order = np.argsort(q.qid)
va, vr, sc = va[order][:7000], vr[order][:7000], q.scen[order][:7000]
log("windows of 100 rows, mean distinct albums per visible track (x100):")
log(" ".join(f"{np.nanmean(va[i:i + 100]) * 100:3.0f}" for i in range(0, 7000, 100)))
log("same for artists:")
log(" ".join(f"{np.nanmean(vr[i:i + 100]) * 100:3.0f}" for i in range(0, 7000, 100)))
log("share of title+10 per window of 500: " + " ".join(f"{np.mean(sc[i:i + 500] == 4):.2f}" for i in range(0, 7000, 500)))
log("share of title_only per window of 500: " + " ".join(f"{np.mean(sc[i:i + 500] == 0):.2f}" for i in range(0, 7000, 500)))
ok = ~np.isnan(va)
pos = np.arange(7000)[ok]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


log(f"test: Spearman(file position, distinct albums among visible) = {spearman(pos, va[ok]):+.3f}; artists {spearman(pos, vr[ok]):+.3f}")

# reference: rr_train 10-visible queries, Spearman of the same visible statistic with each full-playlist attribute
pl = pq.read_table(CACHE / "playlists.parquet").sort_by("pid")
qr = Queries("rr_train")
idx = np.where(np.isin(qr.scen, (3, 4)))[0][:12000]
a = np.asarray([len(np.unique(album[qr.seeds(i)])) / 10 for i in idx])
r = np.asarray([len(np.unique(artist[qr.seeds(i)])) / 10 for i in idx])
rng = np.random.default_rng(0)
for c in ("nb_tracks", "nb_distinct_artists", "nb_distinct_albums", "nb_favorites"):
    v = pl[c].to_numpy()[qr.qid[idx]].astype(np.float64) + rng.random(len(idx)) * 1e-3
    log(f"rr_train: Spearman({c}, distinct albums among visible) = {spearman(v, a):+.3f}; artists {spearman(v, r):+.3f}")
for c, d in (("nb_distinct_albums", "nb_tracks"), ("nb_distinct_artists", "nb_tracks")):
    v = pl[c].to_numpy()[qr.qid[idx]] / pl[d].to_numpy()[qr.qid[idx]] + rng.random(len(idx)) * 1e-6
    log(f"rr_train: Spearman({c}/{d}, distinct albums among visible) = {spearman(v, a):+.3f}; artists {spearman(v, r):+.3f}")
