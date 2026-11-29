"""E1 (reading by hand): for a few dev queries, the visible tracks, our first false positives and the first missed
hidden tracks, with artist / title / album.   bash explore/run.sh explore.read_queries [n] [scenario] [seed]
Output goes to data/explore/anatomy/read_<scenario>_<seed>.txt (Deezer metadata: stays under data/).
"""
import sys

import duckdb
import numpy as np

from dc.common import BASE, DATA, SCEN_NAMES, Base, Queries, load_hidden, load_run
from explore.xc import X, subset

n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
sc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
RUN = "f11"
q = Queries("dev")
qids = np.load(X / "queries" / "dev_anatomy_2000.npy")
q = subset(q, qids)
hptr, htid = load_hidden(q)
rptr, rtid = load_run(RUN, q)
freq = Base("val").freq
rng = np.random.default_rng(seed)
pick = rng.choice(np.where(q.scen == sc)[0], n, replace=False)
need = set()
blocks = []
for i in pick:
    s = q.seeds(i)
    hid = htid[hptr[i]:hptr[i + 1]]
    top = rtid[rptr[i]:rptr[i + 1]]
    hit = np.isin(top, hid)
    fp = top[~hit][:10]
    missed = hid[~np.isin(hid, top)][:12]
    blocks.append((i, s, top, hit, fp, missed, hid))
    for a in (s, fp, missed, top[hit][:6]):
        need.update(int(x) for x in a)
con = duckdb.connect()
con.execute("SET memory_limit='700MB'; SET threads=2")
ids = ",".join(map(str, sorted(need)))
rows = con.sql(f"""SELECT d.tid, m.artist_name, m.song_title, m.album_title FROM read_parquet('{BASE}/full/song_ids.parquet') d
                   JOIN read_parquet('{DATA}/tracks/tracks_metadata-*.parquet') m USING (song_id) WHERE d.tid IN ({ids})""").fetchall()
meta = {r[0]: r[1:] for r in rows}


def show(t):
    a, s, al = meta.get(int(t), ("?", "?", "?"))
    return f"{(a or '?')[:24]:24s} | {(s or '?')[:38]:38s} | {(al or '?')[:30]:30s} | f={freq[t]}"


out = []
for i, s, top, hit, fp, missed, hid in blocks:
    out.append(f"\n=== {SCEN_NAMES[q.scen[i]]} | title: {q.titles[i]!r} | hidden {len(hid)} | hits in top 50: {hit.sum()} (ranks {list(np.where(hit)[0][:12] + 1)})")
    out.append("  VISIBLE")
    out += [f"    {k + 1:2d} {show(t)}" for k, t in enumerate(s)]
    out.append("  HITS (first 6)")
    out += [f"       {show(t)}" for t in top[hit][:6]]
    out.append("  FALSE POSITIVES (first 10 by rank)")
    out += [f"       {show(t)}" for t in fp]
    out.append("  MISSED HIDDEN (first 12 in playlist order)")
    out += [f"       {show(t)}" for t in missed]
txt = "\n".join(out)
(X / "anatomy" / f"read_{sc}_{seed}.txt").write_text(txt, encoding="utf-8")
print(txt)
