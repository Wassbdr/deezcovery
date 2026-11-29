"""Data for the scout's LLM probe: 200 dev queries of the poor-neighbourhood class (at most 2 visible tracks shared with
one base playlist; fixed seed), their first 100 candidates in the order of the f11 models (mean of the in-query
percentile ranks of m_lgb_v8 and m_lgb_v8b on the v8 rows), with label and readable metadata.
  -> data/explore/scout_probe.parquet        qid, scen, title, rank (1-100), score, label, tid, artist_name, song_title, album_title
  -> data/explore/scout_probe_queries.parquet  qid, scen, title, pos, tid, artist_name, song_title   (visible tracks in order)
Note: for « titre seul », the submitted f11 uses the exact-title count instead of the model; here every scenario is in
model order.     bash explore/run.sh explore.scout_probe
"""
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dc.common import BASE, DATA, FEATS, Base, Queries, log
from explore.xc import SEED, X

q = Queries("dev")
k = np.load(FEATS / "v8" / "dev.keys.npz")
ptr, tid, label = k["ptr"], k["tid"], k["label"]
assert (k["qid"] == q.qid).all()
base = Base("val")
iptr, irow, _ = base.inv()
rng = np.random.default_rng([SEED, 909])
picked = []
for i in rng.permutation(q.n):
    s = q.seeds(i)
    mo = 0
    if len(s):
        rows = np.concatenate([irow[iptr[t]:iptr[t + 1]] for t in s])
        if len(rows) > 3_000_000:
            continue
        if len(rows):
            mo = np.unique(rows, return_counts=True)[1].max()
    if mo <= 2 and ptr[i + 1] - ptr[i] >= 100:
        picked.append(int(i))
        if len(picked) == 200:
            break
picked = np.sort(np.asarray(picked))
log(f"{len(picked)} queries; scenarios: {np.bincount(q.scen[picked], minlength=6).tolist()}")
p1 = np.load(DATA / "preds" / "m_lgb_v8" / "dev.npy", mmap_mode="r")
p2 = np.load(DATA / "preds" / "m_lgb_v8b" / "dev.npy", mmap_mode="r")
rows = {c: [] for c in ("qid", "scen", "title", "rank", "score", "label", "tid")}
qrows = {c: [] for c in ("qid", "scen", "title", "pos", "tid")}
for i in picked:
    a, e = ptr[i], ptr[i + 1]
    n = e - a
    r = (np.argsort(np.argsort(np.asarray(p1[a:e]))) + np.argsort(np.argsort(np.asarray(p2[a:e])))) / (2.0 * (n - 1))
    o = np.argsort(-r, kind="stable")[:100]
    for j, x in enumerate(o):
        rows["qid"].append(int(q.qid[i])); rows["scen"].append(int(q.scen[i])); rows["title"].append(q.titles[i])
        rows["rank"].append(j + 1); rows["score"].append(float(r[x])); rows["label"].append(int(label[a + x])); rows["tid"].append(int(tid[a + x]))
    for pos, t in enumerate(q.seeds(i)):
        qrows["qid"].append(int(q.qid[i])); qrows["scen"].append(int(q.scen[i])); qrows["title"].append(q.titles[i])
        qrows["pos"].append(pos + 1); qrows["tid"].append(int(t))
need = sorted(set(rows["tid"]) | set(qrows["tid"]))
con = duckdb.connect()
con.execute("SET memory_limit='700MB'; SET threads=2")
meta = {r[0]: r[1:] for r in con.sql(f"""SELECT d.tid, m.artist_name, m.song_title, m.album_title
    FROM read_parquet('{BASE}/full/song_ids.parquet') d JOIN read_parquet('{DATA}/tracks/tracks_metadata-*.parquet') m USING (song_id)
    WHERE d.tid IN ({','.join(map(str, need))})""").fetchall()}
for d in (rows, qrows):
    d["artist_name"] = [meta.get(t, (None, None, None))[0] for t in d["tid"]]
    d["song_title"] = [meta.get(t, (None, None, None))[1] for t in d["tid"]]
rows["album_title"] = [meta.get(t, (None, None, None))[2] for t in rows["tid"]]
pq.write_table(pa.table(rows), X / "scout_probe.parquet")
pq.write_table(pa.table(qrows), X / "scout_probe_queries.parquet")
lab = np.asarray(rows["label"]); rk = np.asarray(rows["rank"])
log(f"written: {len(lab):,} candidate rows; positives in ranks 1-50: {lab[rk <= 50].sum()}, in ranks 51-100: {lab[rk > 50].sum()}")
