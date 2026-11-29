"""Is the test drawn like our validation sets? Visible tracks of the test vs visible tracks of dev, per scenario:
unseen rate, train frequency, external popularity rank, embedding coverage, artist diversity, same-title playlists.
(Frequencies: dev against base `val`, test against base `full`; `val` has 6.5 % fewer playlists.)
  bash explore/run.sh explore.shift_probe
"""
import numpy as np
import pyarrow.parquet as pq

from dc.common import DATA, SCEN_NAMES, VAL, Base, Queries, log

md = DATA / "meta"
artist, poprank, cfn = np.load(md / "artist.npy"), np.load(md / "poprank.npy"), np.load(md / "cf_norm.npy")
t = pq.read_table(VAL / "test.parquet")
raw = t["n_seeds_raw"].to_numpy()
for name, mode in (("dev", "val"), ("test", "full")):
    q = Queries(name)
    base = Base(mode)
    f = base.freq
    tr = base.title_rows()
    ns = q.n_seeds()
    sq = np.repeat(np.arange(q.n), ns)
    s = q.seed_tid
    for sc in range(6):
        m = q.scen == sc
        ms = m[sq]
        if not m.any():
            continue
        unseen = (1 - ns[m].sum() / raw[m].sum()) if name == "test" else float((f[s[ms]] == 0).mean()) if ms.any() else 0
        fs = f[s[ms]] if ms.any() else np.zeros(1)
        fs = fs[fs > 0] * (1.0 if name == "test" else 1 / 0.935)
        if len(fs) == 0:
            fs = np.zeros(1)
        pr = poprank[s[ms]] if ms.any() else np.zeros(1)
        nt = np.asarray([len(tr.get(x, ())) for x, k in zip(q.titles, m) if k and x]) if any(q.titles[i] for i in np.where(m)[0][:5]) else np.zeros(1)
        if len(nt) == 0:
            nt = np.zeros(1)
        div = np.mean([len(np.unique(artist[q.seeds(i)])) / max(len(q.seeds(i)), 1) for i in np.where(m)[0][:1500] if len(q.seeds(i))]) if ms.any() else 0
        log(f"{name:4s} {SCEN_NAMES[sc]:13s} n={m.sum():5d} unseen {unseen:.4f} | freq q25/50/75 {np.percentile(fs, 25):6.0f} {np.percentile(fs, 50):6.0f} {np.percentile(fs, 75):6.0f}"
            f" | poprank q25/50/75 {np.percentile(pr, 25):7.0f} {np.percentile(pr, 50):7.0f} {np.percentile(pr, 75):7.0f} | cf {np.mean(cfn[s[ms]] > 0) if ms.any() else 0:.3f}"
            f" | artist div {div:.3f} | same-title playlists q25/50/75 {np.percentile(nt, 25):5.0f} {np.percentile(nt, 50):5.0f} {np.percentile(nt, 75):5.0f}, <5: {np.mean(nt < 5):.3f}, 0: {np.mean(nt == 0):.3f}")
