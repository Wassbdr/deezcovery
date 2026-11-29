"""Tiny synthetic data tree (no Deezer data) in the layout of dc.common, to smoke-test dc.scout_* on the scout box.
   python synth_tree.py <root>   -> <root>/data/{base/val, val/dev*.parquet, feats/v8/dev.keys.npz}"""
import sys, numpy as np, pyarrow as pa, pyarrow.parquet as pq
from pathlib import Path
R = Path(sys.argv[1]) / "data"; rng = np.random.default_rng(0)
NI, NP, NC = 5000, 3000, 20
cl = rng.integers(0, NC, NI)
def pl(n):
    c = rng.integers(0, NC); pool = np.flatnonzero(cl == c)
    return rng.choice(pool, min(n, len(pool)), replace=False).astype(np.int32)
rows = [pl(int(rng.integers(5, 60))) for _ in range(NP)]
b = R / "base/val"; b.mkdir(parents=True, exist_ok=True)
seq = np.concatenate(rows); ind = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
np.save(b / "seq.npy", seq); np.save(b / "indptr.npy", ind); np.save(b / "pid.npy", np.arange(NP)); np.save(b / "favs.npy", np.ones(NP))
np.save(b / "freq.npy", np.bincount(seq, minlength=NI).astype(np.int64))
pq.write_table(pa.table({"title": ["t%d" % (i % 50) for i in range(NP)]}), b / "titles.parquet")
v = R / "val"; v.mkdir(parents=True, exist_ok=True)
Q = 300; qs, sc, hid, kt, kq, kl, kp = [], [], [], [], [], [], [0]
for i in range(Q):
    p = pl(40); k = [0, 1, 5, 10][i % 4]; s, h = p[:k], p[k:]
    qs.append(s); hid.append(h); sc.append(i % 6)
    cand = np.setdiff1d(np.unique(np.concatenate([h, rng.integers(0, NI, 200)])), s)[:150].astype(np.int32)
    kt.append(cand); kq.append(np.full(len(cand), i)); kl.append(np.isin(cand, h).astype(np.int8)); kp.append(kp[-1] + len(cand))
pq.write_table(pa.table({"qid": np.arange(Q), "scen": np.array(sc, np.int8), "title": ["t%d" % (i % 50) for i in range(Q)],
                         "seeds": pa.array([x.tolist() for x in qs], pa.list_(pa.int32()))}), v / "dev.parquet")
pq.write_table(pa.table({"qid": np.arange(Q), "hidden": pa.array([x.tolist() for x in hid], pa.list_(pa.int32()))}), v / "dev_hidden.parquet")
f = R / "feats/v8"; f.mkdir(parents=True, exist_ok=True)
np.savez(f / "dev.keys.npz", ptr=np.array(kp, np.int64), tid=np.concatenate(kt), qid=np.arange(Q), label=np.concatenate(kl))
print("synthetic tree ok", R)
# extra sets/bases for dc.scout_title_emb: rr_train and test copy dev, base/full copies base/val
import shutil
for s in ("rr_train", "test"):
    shutil.copy(v / "dev.parquet", v / f"{s}.parquet")
    np.savez(f / f"{s}.keys.npz", **dict(np.load(f / "dev.keys.npz")))
shutil.copy(v / "dev_hidden.parquet", v / "rr_train_hidden.parquet")
shutil.copytree(b, R / "base/full", dirs_exist_ok=True)
print("extra sets ok")
(R / "meta").mkdir(parents=True, exist_ok=True)
art = (np.arange(NI) // 7).astype(np.int32); art[rng.random(NI) < 0.02] = -1
np.save(R / "meta/artist.npy", art)
print("meta ok")
