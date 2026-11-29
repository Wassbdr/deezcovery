"""E1: can the current features tell the hidden tracks we rank 51-300 from the false positives we rank 1-50?
Rows of bench_b scored by the bench base model; a LightGBM classifier is trained on half of the queries and tested
on the other half. AUC near 0.5 = the missing signal is not in the features. Also the profile of both groups.
  BENCH9=1 python -m explore.e1_errors
"""
import lightgbm as lgb
import numpy as np

from dc.common import log
from explore.bench import OUT, Bench
from explore.xc import THREADS

b = Bench()
pred = np.load(OUT / "base.pred.npy")
qi = b.qi[b.n_tr:] - b.na
lab = b.label[b.n_tr:].astype(bool)
Xb = b.X[b.n_tr:]
o = np.lexsort((-pred, qi))
rank = np.empty(len(pred), np.int64)
rank[o] = np.arange(len(pred)) - (b.ptr[b.na + qi[o]] - b.n_tr)
pos = lab & (rank >= 50) & (rank < 300)
neg = ~lab & (rank < 50)
log(f"missed hidden at ranks 51-300: {pos.sum():,}; false positives at ranks 1-50: {neg.sum():,}")
sel = pos | neg
tr = sel & (qi % 2 == 0)
te = sel & (qi % 2 == 1)


def auc(y, s):
    o = np.argsort(s)
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


for label, cols in (("all current features", list(range(Xb.shape[1]))),
                    ("without the model's own first/second-pass scores", [i for i, n in enumerate(b.names) if not n.startswith("st_")])):
    m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                       bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=THREADS, seed=1),
                  lgb.Dataset(Xb[tr][:, cols], pos[tr].astype(int), feature_name=[b.names[i] for i in cols]), 300)
    p = m.predict(Xb[te][:, cols])
    a = auc(pos[te], p)
    imp = sorted(zip(m.feature_importance("gain"), [b.names[i] for i in cols]), reverse=True)
    tot = sum(g for g, _ in imp)
    log(f"[E1] {label}: AUC {a:.4f} | AUC of the base score itself on the same rows: {auc(pos[te], pred[te]):.4f}")
    log("     top features: " + ", ".join(f"{n} {g / tot:.1%}" for g, n in imp[:14]))
    # what would swapping buy? precision of the classifier's best "missed" rows vs its worst "false positive" rows
    for q_ in (0.01, 0.05, 0.10):
        k = int(q_ * te.sum())
        top = np.argsort(-p)[:k]
        log(f"     the {q_:.0%} rows the classifier is surest are 'missed hidden': {pos[te][top].mean():.3f} really are (base rate {pos[te].mean():.3f})")
for n in ("log_freq", "poprank", "knn_rank", "cos_centroid", "n_same_artist", "has_cf", "title_cnt", "dup_n", "ii_max"):
    if n in b.names:
        j = b.names.index(n)
        log(f"   {n:14s} median among missed hidden {np.nanmedian(Xb[pos, j]):10.4f} | among false positives {np.nanmedian(Xb[neg, j]):10.4f} | hits in top 50 {np.nanmedian(Xb[lab & (rank < 50), j]):10.4f}")
