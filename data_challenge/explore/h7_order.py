"""H7 (REPORT ONLY, never transmitted): does the order of the rows in the test file / the train files carry information?
  bash explore/run.sh explore.h7_order
"""
import numpy as np
import pyarrow.parquet as pq

from dc.common import CACHE, DATA, SCEN_NAMES, VAL, Base, Queries, log

md = DATA / "meta"
artist, album, poprank = np.load(md / "artist.npy"), np.load(md / "album.npy"), np.load(md / "poprank.npy")
raw = pq.read_table(DATA / "playlists/test-input/playlists_test_input-000000000000.parquet")
pf = pq.ParquetFile(DATA / "playlists/test-input/playlists_test_input-000000000000.parquet")
log(f"test file: {pf.metadata.num_rows} rows, {pf.metadata.num_row_groups} row groups, created by {pf.metadata.created_by}")
ids = raw["playlist_id"].to_pylist()
titles = raw["title"].to_pylist()
nt = np.asarray([len(x or []) for x in raw["tracks"].to_pylist()])
ht = np.asarray([bool(t) for t in titles])
log("first 30 rows (n visible, title?): " + " ".join(f"{n}{'T' if h else '-'}" for n, h in zip(nt[:30], ht[:30])))
log(f"playlist_id sorted ascending: {ids == sorted(ids)}; titles sorted: {[t or '' for t in titles] == sorted(t or '' for t in titles)}")
first = np.asarray([int(i[:8], 16) for i in ids], dtype=np.float64)
pos = np.arange(len(ids))
log(f"corr(file position, id prefix) = {np.corrcoef(pos, first)[0, 1]:+.3f}; corr(position, n visible) = {np.corrcoef(pos, nt)[0, 1]:+.3f}")

q = Queries("test")
base = Base("full")
f = base.freq
tr = base.title_rows()
k = 10
for sc in range(6):
    idx = np.where(q.scen == sc)[0]
    if len(idx) < 50:
        continue
    blocks = np.array_split(idx, k)

    def stat(fn):
        return " ".join(f"{np.mean([fn(i) for i in bl]):8.2f}" for bl in blocks)
    log(f"--- {SCEN_NAMES[sc]} ({len(idx)} playlists), means over {k} consecutive blocks of the file order; first/last row {idx[0]}/{idx[-1]}")
    if sc > 0:
        log("   distinct artists among visible : " + stat(lambda i: len(np.unique(artist[q.seeds(i)])) if len(q.seeds(i)) else 0))
        log("   distinct albums among visible  : " + stat(lambda i: len(np.unique(album[q.seeds(i)])) if len(q.seeds(i)) else 0))
        log("   median train freq of visible   : " + stat(lambda i: np.median(f[q.seeds(i)]) if len(q.seeds(i)) else 0))
        log("   mean popularity rank / 1000    : " + stat(lambda i: poprank[q.seeds(i)].mean() / 1000 if len(q.seeds(i)) else 0))
    if q.titles[idx[0]] is not None:
        log("   same-title train playlists     : " + stat(lambda i: len(tr.get(q.titles[i], ()))))
        log("   title length (chars)           : " + stat(lambda i: len(q.titles[i] or "")))
        log("   first letter code              : " + stat(lambda i: ord((q.titles[i] or " ")[0]) if ord((q.titles[i] or " ")[0]) < 500 else 500))

# ---- train: does the cache pid order (file order) correlate with playlist attributes?
pl = pq.read_table(CACHE / "playlists.parquet").sort_by("pid")
pid = pl["pid"].to_numpy()
for c in ("nb_tracks", "nb_distinct_artists", "nb_distinct_albums", "nb_favorites"):
    v = pl[c].to_numpy().astype(np.float64)
    bl = np.array_split(v, 10)
    log(f"train {c:20s} corr with file order {np.corrcoef(pid, v)[0, 1]:+.4f} | deciles of the order: " + " ".join(f"{b.mean():7.2f}" for b in bl))
ratio = pl["nb_distinct_artists"].to_numpy() / np.maximum(pl["nb_tracks"].to_numpy(), 1)
log("train artists/tracks by decile of the order: " + " ".join(f"{b.mean():.3f}" for b in np.array_split(ratio, 10)))
tid_ids = pl["playlist_id"].to_pylist()
log(f"train playlist_id sorted: {tid_ids[:200000] == sorted(tid_ids[:200000])}")
