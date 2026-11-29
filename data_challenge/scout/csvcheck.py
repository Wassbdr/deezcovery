"""Scout counter-check of a final CSV: counts, distinct tracks, no visible track, top-50 overlap with a reference CSV
per scenario.   python -I scout/csvcheck.py <csv> <ref csv>   (run from data_challenge/, after validate_submission.py)"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
TEST_DIR = HERE.parent / "data" / "playlists" / "test-input"
SCEN = ["title_only", "title+1", "5_notitle", "10_notitle", "title+10", "title+25rand", "control"]


def read(path):
    d = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        assert next(r) == ["playlist_id", "rank", "track_id"], "header"
        for pid, rank, tid in r:
            d[pid].append((int(rank), tid))
    return {p: [t for _, t in sorted(v)] for p, v in d.items()}


vis, scen = {}, {}
for f in sorted(TEST_DIR.glob("*.parquet")):
    t = pq.read_table(f).to_pylist()
    for row in t:
        tr = row.get("tracks") or []
        vis[row["playlist_id"]] = set(tr)
        has_title = bool(row.get("title") or row.get("name"))
        n = len(tr)
        if n == 0:
            s = 0
        elif n == 1:
            s = 1 if has_title else 6
        elif n == 5:
            s = 2
        elif n == 10:
            s = 4 if has_title else 3
        else:
            s = 5
        scen[row["playlist_id"]] = s
a, b = read(sys.argv[1]), read(sys.argv[2])
bad = []
if set(a) != set(vis):
    bad.append(f"playlists: {len(a)} in CSV vs {len(vis)} in test input ({len(set(vis) - set(a))} missing)")
n50 = sum(len(v) == 50 for v in a.values())
nd = sum(len(set(v)) == 50 for v in a.values())
nv = sum(len(set(v) & vis.get(p, set())) for p, v in a.items())
print(f"playlists {len(a)} (test input {len(vis)}), with 50 rows {n50}, with 50 distinct {nd}, visible tracks proposed {nv}")
ov = defaultdict(list)
for p in a:
    if p in b:
        ov[scen.get(p, -1)].append(len(set(a[p]) & set(b[p])) / 50)
print("top-50 overlap with ref by scenario: " + " · ".join(
    f"{SCEN[s] if s >= 0 else '?'} {sum(v) / len(v):.3f} (n={len(v)})" for s, v in sorted(ov.items())))
if n50 != len(a) or nd != len(a) or nv:
    bad.append("counts")
print("ANOMALY: " + "; ".join(bad) if bad else "COUNTS OK")
