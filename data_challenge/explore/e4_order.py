"""E4 check: do the 25 random visible tracks of the TEST keep the playlist order? For consecutive visible tracks (a, b):
base playlists where b comes after a within 5 positions (forward) vs before a (backward). Same for the prefix
scenario « titre + 10 » (known to be ordered) and for dev « 25 au hasard » (ordered by construction in our split).
  bash explore/run.sh explore.e4_order
"""
import numpy as np

from dc.common import Base, Queries, log


def measure(set_name, mode, scen, nmax=300):
    q = Queries(set_name)
    base = Base(mode)
    iptr, irow, ipos = base.inv()
    fwd = bwd = pairs = 0
    for i in np.where(q.scen == scen)[0][:nmax]:
        s = q.seeds(i)
        for a, b in zip(s[:-1], s[1:]):
            ra, pa = irow[iptr[a]:iptr[a + 1]], ipos[iptr[a]:iptr[a + 1]]
            rb, pb = irow[iptr[b]:iptr[b + 1]], ipos[iptr[b]:iptr[b + 1]]
            if len(ra) == 0 or len(rb) == 0 or len(ra) > 20000 or len(rb) > 20000:
                continue
            _, ia, ib = np.intersect1d(ra, rb, return_indices=True)
            d = pb[ib].astype(np.int64) - pa[ia]
            fwd += int(((d > 0) & (d <= 5)).sum()); bwd += int(((d < 0) & (d >= -5)).sum()); pairs += 1
    log(f"{set_name:5s} scenario {scen}: {pairs} consecutive pairs, forward within 5: {fwd}, backward within 5: {bwd}, ratio {fwd / max(bwd, 1):.2f}")


measure("test", "full", 4)
measure("test", "full", 5)
measure("dev", "val", 5)
