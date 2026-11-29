"""H7 (REPORT ONLY, never transmitted, never applied to the test): how much would the leaked attribute be worth?
The test file looks sorted by nb_distinct_albums of the complete playlist. On the bench (local validation only) we add
that attribute as query-level features, to size the question for the organisers.
  bash explore/run.sh explore.h7_value
"""
import numpy as np
import pyarrow.parquet as pq

from dc.common import CACHE, DATA, log
from explore.bench import Bench

b = Bench()
album = np.load(DATA / "meta" / "album.npy")
pl = pq.read_table(CACHE / "playlists.parquet", columns=["pid", "nb_distinct_albums"]).sort_by("pid")
D = pl["nb_distinct_albums"].to_numpy()[b.q.qid].astype(np.float32)
nq = len(b.sel)
vis = np.asarray([len(np.unique(album[b.q.seeds(i)])) for i in range(nq)], np.float32)
ns = np.diff(b.q.seed_ptr).astype(np.float32)
rng = np.random.default_rng(3)
for name, d in (("exact", D), ("noisy rank (+-5 % of the file)", None)):
    if d is None:
        r = np.argsort(np.argsort(D + rng.random(nq) * 0.99)) / nq + rng.normal(0, 0.05, nq)
        d = np.quantile(D, np.clip(r, 0, 1)).astype(np.float32)
    new = np.maximum(d - vis, 0)
    extra = {"lk_albums": d[b.qi], "lk_new_albums": new[b.qi], "lk_new_per_seed": (new / np.maximum(ns, 1))[b.qi]}
    log(f"[H7 value] {name}: queries with no new album to come {np.mean(new[b.na:] == 0):.3f}, <= 2 new albums {np.mean(new[b.na:] <= 2):.3f}")
    b.run("h7_" + name.split()[0], extra=extra)
