"""H7 (REPORT ONLY): which playlist attribute, used as a sort key, reproduces the profile seen along the test file order?
Test profile for title+10 (deciles of the file order): distinct artists among the 10 visible tracks
  3.42 5.70 5.83 6.46 6.35 6.82 6.93 7.33 7.27 7.83   and median train frequency of the visible tracks 107 ... 911.
We sort the rr_train title+10 queries by each attribute of the full playlist and print the same profile.
  bash explore/run.sh explore.h7_key
"""
import numpy as np
import pyarrow.parquet as pq

from dc.common import CACHE, DATA, Base, Queries, log

md = DATA / "meta"
artist = np.load(md / "artist.npy")
pl = pq.read_table(CACHE / "playlists.parquet").sort_by("pid")
attr = {c: pl[c].to_numpy().astype(np.float64) for c in ("nb_tracks", "nb_distinct_artists", "nb_distinct_albums", "nb_favorites")}
attr["artists/tracks"] = attr["nb_distinct_artists"] / attr["nb_tracks"]
attr["albums/tracks"] = attr["nb_distinct_albums"] / attr["nb_tracks"]
attr["tracks/artists"] = attr["nb_tracks"] / attr["nb_distinct_artists"]
q = Queries("rr_train")
base = Base("val")
f = base.freq
idx = np.where(q.scen == 4)[0]
na = np.asarray([len(np.unique(artist[q.seeds(i)])) for i in idx], np.float64)
mf = np.asarray([np.median(f[q.seeds(i)]) for i in idx])
rng = np.random.default_rng(0)
# mean popularity of the whole playlist (visible + hidden would be needed: use visible as a proxy) is not an attribute; skip
T_ART = np.array([3.42, 5.70, 5.83, 6.46, 6.35, 6.82, 6.93, 7.33, 7.27, 7.83])
T_FRQ = np.array([107, 501, 459, 651, 602, 714, 701, 743, 788, 911.])
for name, v in attr.items():
    for sign in (1, -1):
        key = sign * v[q.qid[idx]] + rng.random(len(idx)) * 1e-6
        o = np.argsort(key, kind="stable")
        pa_ = np.asarray([b.mean() for b in np.array_split(na[o], 10)])
        pf_ = np.asarray([b.mean() for b in np.array_split(mf[o], 10)])
        log(f"sort by {'+' if sign > 0 else '-'}{name:20s} artists: " + " ".join(f"{x:5.2f}" for x in pa_) + f" | rmse {np.sqrt(np.mean((pa_ - T_ART) ** 2)):.2f}"
            + " | freq: " + " ".join(f"{x:5.0f}" for x in pf_))
log("test                             artists: " + " ".join(f"{x:5.2f}" for x in T_ART) + " | freq: " + " ".join(f"{x:5.0f}" for x in T_FRQ))
