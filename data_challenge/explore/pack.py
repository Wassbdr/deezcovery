"""Cumulative test of the surviving feature blocks on the big bench (reads the *_feats.npz written by each test).
  python -m explore.pack [variant ...]
"""
import sys

import numpy as np

from dc.common import CW, log
from explore.bench import Bench
from explore.xc import X

b = Bench()
B = X / "bench"
blk = {}
for name, f in (("h1", "h1_feats"), ("tok", "title_tok_feats"), ("tm", "title_match_feats"), ("st", "stack_feats"),
                ("coh", "stack3_feats"), ("prf", "stack2_feats")):
    p = B / f"{f}.npz"
    if p.exists():
        blk[name] = dict(np.load(p))
    else:
        log(f"missing block {name}")
nh_row = b.nh[b.qi].astype(np.float64)
wpos = 0.69 / nh_row + 0.34 / CW[np.minimum(b.nh[b.qi], 50)]
q1 = np.where(b.label > 0, wpos / wpos[b.label > 0].mean(), 1.0)


def merge(*names):
    out = {}
    for n in names:
        out.update(blk.get(n, {}))
    return out


variants = {
    "pack_first": (("h1", "tok", "tm"), None),                       # blocks that need no first pass
    "pack_second": (("st", "coh", "prf"), None),                     # second-pass blocks only
    "pack_all": (("h1", "tok", "tm", "st", "coh", "prf"), None),
    "pack_all_q1": (("h1", "tok", "tm", "st", "coh", "prf"), q1),
    "pack_noprf": (("h1", "tok", "tm", "st", "coh"), None),
}
for v in (sys.argv[1:] or list(variants)):
    names, w = variants[v]
    b.run(v, extra=merge(*names), weight=w)
