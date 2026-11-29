"""H4 sizing: score of the titled scenarios by number of base playlists with exactly the same title (bench_b, base model).
  bash explore/run.sh explore.title_buckets
"""
import numpy as np

from dc.common import SCEN_NAMES, Base, hm, log
from explore.bench import OUT, Bench

b = Bench(load_x=False)
base = Base("val")
tr = base.title_rows()
bn = np.load(OUT / "base.npz")
nb = len(b.sel) - b.na
scen = b.q.scen[b.na:]
nt = np.asarray([len(tr.get(t, ())) if t else -1 for t in b.q.titles[b.na:]])
for sc in (0, 1, 4, 5):
    for lo, hi in ((0, 0), (1, 4), (5, 19), (20, 99), (100, 999), (1000, 10 ** 9)):
        m = (scen == sc) & (nt >= lo) & (nt <= hi)
        if m.sum() >= 5:
            log(f"{SCEN_NAMES[sc]:13s} same-title playlists {lo:4d}-{min(hi, 99999):5d}: {m.sum():4d} queries ({m.sum() / (scen == sc).sum():.1%}), "
                f"score {hm(bn['ndcg'][m].mean(), bn['recall'][m].mean()):.4f} (ndcg {bn['ndcg'][m].mean():.3f}, recall {bn['recall'][m].mean():.3f})")
ex = [t for t, n, s in zip(b.q.titles[b.na:], nt, scen) if s == 0 and n <= 4][:60]
log("title-only queries with < 5 same-title playlists: " + " | ".join(ex))
