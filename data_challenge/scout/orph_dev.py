"""S1 step (a): does the collaborative embedding of a rarely-seen track point at the playlist that contains it?
Local analogue on `dev`: hidden tracks whose full-train frequency is 1 (this dev playlist is their only playlist).
For each, rank of the true dev playlist among the 10 000 dev playlists by cosine(track, centroid of visible tracks)."""
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, sys
D = str(Path(__file__).resolve().parents[2] / "data")
SET = sys.argv[1] if len(sys.argv) > 1 else "dev"
rng = np.random.default_rng(0)
freq = pq.read_table(f"{D}/cache/tracks_dict.parquet", columns=["freq"]).column(0).to_numpy()
cf = np.load(f"{D}/meta/cf.npy", mmap_mode="r"); cfn = np.load(f"{D}/meta/cf_norm.npy")
q = pq.read_table(f"{D}/val/{SET}.parquet").to_pandas(); h = pq.read_table(f"{D}/val/{SET}_hidden.parquet").to_pandas()
assert (q.qid.values == h.qid.values).all()

def vec(t):
    t = np.asarray(t, dtype=np.int64); t = t[cfn[t] > 0]
    if len(t) == 0: return None, 0
    v = (cf[np.sort(t)].astype(np.float32) / cfn[np.sort(t)][:, None]).mean(0)
    return v / (np.linalg.norm(v) + 1e-9), len(t)

C, keep, nseed = [], [], []
for i, s in enumerate(q.seeds):
    v, n = vec(s)
    if v is not None: C.append(v); keep.append(i); nseed.append(n)
C = np.stack(C); keep = np.array(keep); row_of = -np.ones(len(q), int); row_of[keep] = np.arange(len(keep))
print(f"{SET}: {len(q)} queries, {len(keep)} with >=1 visible track with an embedding")

def unit(t):
    t = np.asarray(t, dtype=np.int64); o = np.argsort(t)
    e = np.empty((len(t), 128), np.float32); e[o] = cf[t[o]].astype(np.float32) / cfn[t[o]][:, None]; return e

tot_mass = 0.0
for F in (1, 2, 3, 5):
    T, R, M = [], [], 0.0
    for i, hid in enumerate(h.hidden):
        hid = np.asarray(hid); tot_mass += 0 if F > 1 else 1.0
        sel = hid[(freq[hid] == F)]; M += len(sel) / len(hid)
        sel = sel[cfn[sel] > 0]
        if row_of[i] < 0: continue
        T += list(sel); R += [row_of[i]] * len(sel)
    T = np.array(T); R = np.array(R)
    if len(T) == 0: continue
    S = unit(T) @ C.T
    true = S[np.arange(len(T)), R]; rank = (S > true[:, None]).sum(1)
    mx = S.max(1)
    # control: random tracks of the same frequency that are not hidden in this set
    hs = set(np.concatenate(h.hidden.values).tolist())
    pool = np.flatnonzero((freq == F) & (cfn > 0)); ctl = rng.choice(pool, 6000, replace=False)
    ctl = np.array([t for t in ctl if t not in hs][:5000]); Sc = unit(ctl) @ C.T; mxc = Sc.max(1)
    auc = (mx[:, None] > mxc[None, :]).mean()
    print(f"\nfreq={F}: hidden tracks {len(T)} with emb (mass share of hidden, all queries: {M/len(q):.4f})")
    print(f"  true playlist rank: top1 {np.mean(rank==0):.3f}  top5 {np.mean(rank<5):.3f}  top50 {np.mean(rank<50):.3f}  median {np.median(rank):.0f} / {len(C)}")
    print(f"  max cos true-hidden q10/50/90: {np.quantile(mx,[.1,.5,.9]).round(3)}  cos to true playlist q50 {np.median(true):.3f}")
    print(f"  max cos control       q10/50/90: {np.quantile(mxc,[.1,.5,.9]).round(3)}  AUC(max cos, hidden vs control) {auc:.3f}")
    ns = np.array(nseed)[R]
    for lo, hi in ((1, 1), (2, 5), (6, 10), (11, 30)):
        m = (ns >= lo) & (ns <= hi)
        if m.sum() > 30: print(f"    visible with emb {lo}-{hi}: n {m.sum():5d}  top1 {np.mean(rank[m]==0):.3f}  top50 {np.mean(rank[m]<50):.3f}")
