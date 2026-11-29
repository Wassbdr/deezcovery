"""Tables of the error anatomy (reads anatomy/hidden.parquet). Every share is recall-weighted: a hidden track weighs
1 / (hidden tracks of its playlist), averaged over playlists, i.e. its exact contribution to Recall (before the min(50) cap).
  bash explore/run.sh explore.anatomy_tables
"""
import numpy as np
import pyarrow.parquet as pq

from dc.common import SCEN_NAMES
from explore.xc import X

t = pq.read_table(X / "anatomy" / "hidden.parquet").to_pydict()
d = {k: np.asarray(v) for k, v in t.items()}
nq_s = {s: len(np.unique(d["qi"][d["scen"] == s])) for s in range(6)}
w = 1.0 / d["n_hidden"]
cols = list(range(6)) + [-1]
lines = []


def share(mask, s, within=None):
    m = (d["scen"] == s) if s >= 0 else np.ones(len(w), bool)
    den = (w * m * (within if within is not None else 1)).sum()
    return (w * m * mask * (within if within is not None else 1)).sum() / den if den else float("nan")


def row(label, mask, within=None):
    lines.append(f"| {label} | " + " | ".join(f"{share(mask, s, within):.3f}" for s in cols) + " |")


def head(title):
    lines.append(f"\n**{title}**\n")
    lines.append("| | " + " | ".join([SCEN_NAMES[s] for s in range(6)] + ["ALL"]) + " |")
    lines.append("|---|" + "---|" * 7)


top, rr, br = d["in_top"], d["in_rr"], d["best_rank"]
miss = ~top
loc = {"A. in f11 top 50": top, "B. missed, in re-ranker candidates (knn_ref@500)": ~top & rr,
       "C. missed, only in union of 6 generators @500": ~top & ~rr & (br < 500),
       "D. missed, only in union @1000": ~top & ~rr & (br >= 500) & (br < 1000), "E. missed, nowhere": ~top & ~rr & (br >= 1000)}
head("1. Where the hidden tracks are (share of recall mass)")
for k, v in loc.items():
    row(k, v)
lines.append("| mean hidden per playlist | " + " | ".join(
    f"{np.mean(d['n_hidden'][(d['scen'] == s) if s >= 0 else slice(None)] * 0 + d['n_hidden'][(d['scen'] == s) if s >= 0 else slice(None)]):.0f}" for s in cols) + " |")

nowhere = loc["E. missed, nowhere"]
f = d["freq"]
fb = {"freq 0 (absent from base)": f == 0, "freq 1": f == 1, "freq 2-4": (f >= 2) & (f <= 4), "freq 5-19": (f >= 5) & (f <= 19),
      "freq 20-99": (f >= 20) & (f <= 99), "freq 100+": f >= 100}
for name, within in (("all missed tracks (B-E)", miss), ("tracks found nowhere (E)", nowhere), ("ALL hidden tracks", None), ("top-50 hits (A)", top)):
    head(f"2. Train frequency, among {name}")
    for k, v in fb.items():
        row(k, v, within)
    row("has collaborative embedding", d["has_cf"], within)
    row("has audio embedding", d["has_audio"], within)
    row("audio but no collaborative embedding", d["has_audio"] & ~d["has_cf"], within)
    row("same artist as a visible track", d["same_artist"], within)
    row("same album as a visible track", d["same_album"], within)

head("3. Twins (same artist + normalised title, other song_id) — share of ALL hidden recall mass")
row("hidden track has a twin somewhere in the catalogue", d["has_twin_any"])
row("missed and a twin is among the visible tracks", miss & d["twin_seed"])
row("missed and a twin is in f11's top 50", d["twin_top50"])
row("  same, strict key (raw title)", d["twinS_top50"])
row("hit, and another version of it is ALSO in the top 50 (wasted slot)", d["twin_top50_dup"])
row("not in knn_ref@500 but a twin is", d["twin_rr500"])
row("in no generator@1000 but a twin is in one", d["twin_union1000"])
row("found nowhere (E) and has a twin among visible", nowhere & d["twin_seed"])

for thr in (3, 5, 8):
    dd = d[f"d{thr}"]
    cat = {f"in no base playlist with >= {thr} visible tracks": dd == -9999, "in one, but before its last aligned visible track": (dd > -9999) & (dd <= 0),
           "after, distance 1-5": (dd >= 1) & (dd <= 5), "after, distance 6-20": (dd >= 6) & (dd <= 20), "after, distance 21+": dd >= 21}
    for name, within in (("ALL hidden", None), ("missed (B-E)", miss), ("found nowhere (E)", nowhere)):
        head(f"4. Near-copies with >= {thr} visible tracks — among {name}")
        for k, v in cat.items():
            row(k, v, within)

p = d["pos"]
pb = {"position <= 20": p <= 20, "21-50": (p >= 21) & (p <= 50), "51-100": (p >= 51) & (p <= 100), "101+": p > 100}
head("5. Playlist position: share of recall mass (exact except title+25rand)")
for k, v in pb.items():
    row(k, v)
head("5b. Hit rate (in f11 top 50) by position")
for k, v in pb.items():
    row(k, top, v)
head("5c. Found-nowhere rate by position")
for k, v in pb.items():
    row(k, nowhere, v)

head("6. Hit rate of f11 by class")
for k, v in fb.items():
    row(k, top, v)
row("same artist as a visible track", top, d["same_artist"])
row("other artist", top, ~d["same_artist"])
head("6b. Recall mass by overlap of the best near-copy (max visible tracks shared with one base playlist)")
mo = d["max_ov"]
for k, v in {"max overlap 0-2": mo <= 2, "3-4": (mo >= 3) & (mo <= 4), "5-7": (mo >= 5) & (mo <= 7), "8+": mo >= 8}.items():
    row(k, v)
head("6c. Hit rate by that overlap")
for k, v in {"max overlap 0-2": mo <= 2, "3-4": (mo >= 3) & (mo <= 4), "5-7": (mo >= 5) & (mo <= 7), "8+": mo >= 8}.items():
    row(k, top, v)

out = "\n".join(lines)
(X / "anatomy" / "tables.md").write_text(out, encoding="utf-8")
print(out)
