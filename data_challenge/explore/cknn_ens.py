"""E3: ensemble of contrastive encoders as ONE score. Measured on the main pipeline: averaging neural models pays much more
than enlarging one (his 4-model scorer: 0.163 -> 0.176 alone). Here the votes (and the item scores, standardised
inside the query) of the 4 encoders trained tonight (base, next-10 target, last-3 tower, no id embedding) are averaged.
  BENCH9=1 python -m explore.cknn_ens bench          gain vs the single transmitted encoder
  python -m explore.cknn_ens write <set> ...         /vol/explore/nn/x_cknn_ens_vote/<set>.npy, x_cknn_ens_item/<set>.npy
"""
import sys

import numpy as np

from dc.common import FEATS, hm, log
from explore.stfeats import rank_in_query
from explore.xc import X

import os

TAGS = os.environ.get("CK_ENS_TAGS", ",_n10,_last,_noid").split(",")     # "" = the first encoder
NAME = os.environ.get("CK_ENS_NAME", "x_cknn_ens")


def zq(s, qi, nq):
    mean = np.bincount(qi, weights=s, minlength=nq) / np.maximum(np.bincount(qi, minlength=nq), 1)
    var = np.bincount(qi, weights=(s - mean[qi]) ** 2, minlength=nq) / np.maximum(np.bincount(qi, minlength=nq), 1)
    return (s - mean[qi]) / np.sqrt(var[qi] + 1e-12)


def ens(set_name, rows=None, qi=None, nq=None):
    vote = item = 0.0
    for t in TAGS:
        v = np.load(X / "nn" / f"x_cknn_vote{t}" / f"{set_name}.npy", mmap_mode="r")
        i = np.load(X / "nn" / f"x_cknn_item{t}" / f"{set_name}.npy", mmap_mode="r")
        v = np.asarray(v[rows] if rows is not None else v, np.float64)
        i = np.asarray(i[rows] if rows is not None else i, np.float64)
        vote = vote + v / len(TAGS)
        item = item + zq(i, qi, nq) / len(TAGS)
    return vote, item


if sys.argv[1] == "bench":
    from explore.bench import Bench
    b = Bench()
    nq = len(b.sel)
    vote, item = ens("rr_train", b.rows, b.qi, nq)
    for nm, s in (("ensemble vote", vote), ("ensemble item", item)):
        nd, rc = b.evaluate(s[b.n_tr:])
        log(f"[{nm}] alone on the 500 candidates: score {hm(nd.mean(), rc.mean()):.4f}")

    def cols(prefix, v, it):
        out = {}
        for name, s in ((f"{prefix}_vote", v), (f"{prefix}_item", it)):
            best = np.full(nq, -1e9); np.maximum.at(best, b.qi, s)
            out[name] = s; out[name + "_rank"] = rank_in_query(s, b.qi, b.ptr).astype(np.float32); out[name + "_gap"] = best[b.qi] - s
        return out
    e = cols(NAME, vote, item)
    v1 = np.asarray(np.load(X / "nn" / "x_cknn_vote" / "rr_train.npy", mmap_mode="r")[b.rows], np.float64)
    i1 = np.asarray(np.load(X / "nn" / "x_cknn_item" / "rr_train.npy", mmap_mode="r")[b.rows], np.float64)
    one = cols("x_cknn", v1, i1)
    b.run(f"{NAME}_only", extra=e, vs="cknn2")
    if (__import__("explore.bench", fromlist=["OUT"]).OUT / "cknn_ens_only.npz").exists() and NAME != "x_cknn_ens":
        b.run(f"{NAME}_only_vs_ens4", extra=e, vs="cknn_ens_only")
else:
    for s in sys.argv[2:]:
        k = np.load(FEATS / "v8" / f"{s}.keys.npz")
        nq = len(k["ptr"]) - 1
        qi = np.repeat(np.arange(nq), np.diff(k["ptr"]))
        vote, item = ens(s, None, qi, nq)
        for name, arr in ((f"{NAME}_vote", vote), (f"{NAME}_item", item)):
            d = X / "nn" / name
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{s}.npy", arr.astype(np.float32))
        log(f"[x_cknn_ens] {s}: {len(vote):,} rows written")
