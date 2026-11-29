"""Which of the exploration blocks still add something ON TOP of the main pipeline's best model? Up-to-date bench
(BENCH9=1: v9p columns + his out-of-fold first pass + second-pass list features, lambdarank). The blocks were computed
once on the same rows by the v8 bench (data/explore/bench/*_feats.npz).
  BENCH9=1 python -m explore.pack9 [block ...]
"""
import sys

import numpy as np

from dc.common import log
from explore.bench import Bench
from explore.xc import X

b = Bench()
B = X / "bench"
blocks = {"tk": "title_tok_feats", "h1": "h1_feats", "tm": "title_match_feats", "ver": "ver_feats", "bridge": "bridge_feats",
          "h3": "h3_feats"}
todo = sys.argv[1:] or ["tk", "ver", "h1", "tm", "bridge", "all"]
loaded = {}
for k, f in blocks.items():
    if (B / f"{f}.npz").exists():
        loaded[k] = dict(np.load(B / f"{f}.npz"))
for k in todo:
    if k == "all":
        extra = {}
        for kk in ("tk", "ver", "h1", "tm", "bridge"):
            extra.update(loaded.get(kk, {}))
        b.run("b9_all", extra=extra)
    elif k in loaded:
        b.run(f"b9_{k}", extra=loaded[k])
    else:
        log(f"missing block {k}")
