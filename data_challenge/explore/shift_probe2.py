"""Follow-up of shift_probe: histogram of distinct artists / albums among the 10 visible tracks, test vs dev vs rr_train,
and along the test file order.   bash explore/run.sh explore.shift_probe2
"""
import numpy as np

from dc.common import DATA, SCEN_NAMES, Queries, log

md = DATA / "meta"
artist, album = np.load(md / "artist.npy"), np.load(md / "album.npy")
for name in ("dev", "rr_train", "test"):
    q = Queries(name)
    for sc in (3, 4, 2, 5):
        idx = np.where(q.scen == sc)[0]
        full = [i for i in idx if len(q.seeds(i)) == (5 if sc == 2 else 25 if sc == 5 else 10)]
        na = np.asarray([len(np.unique(artist[q.seeds(i)])) for i in full])
        nal = np.asarray([len(np.unique(album[q.seeds(i)])) for i in full])
        top = 5 if sc == 2 else 25 if sc == 5 else 10
        h = np.bincount(na, minlength=top + 1)[1:] / len(na)
        log(f"{name:8s} {SCEN_NAMES[sc]:13s} n={len(full):5d} mean distinct artists {na.mean():.2f}, albums {nal.mean():.2f} | "
            f"share with 1 artist {np.mean(na == 1):.3f}, <=3 artists {np.mean(na <= 3):.3f}, all distinct {np.mean(na == top):.3f}, 1 album {np.mean(nal == 1):.3f}, <=2 albums {np.mean(nal <= 2):.3f}")
        if name == "test" and sc == 4:
            k = len(full) // 5
            log("     along the file order (5 blocks): " + " ".join(f"{na[i * k:(i + 1) * k].mean():.2f}" for i in range(5)))
