"""O7: text match between the playlist title and the candidate's artist name / album title / song title.
Features (NaN when the query has no title): the artist name (album title, song title) is exactly the title, or appears
inside the title as a run of tokens; plus the same at query level (does the title name an artist at all).
  bash explore/run.sh explore.title_match
"""
import numpy as np

from dc.common import SCEN_NAMES, log
from explore.bench import Bench
from explore.build_names import h64, norm, title_grams
from explore.xc import X

b = Bench()
_nh = np.load(X / "meta" / "name_hash.npz")
nh = {k: _nh[k] for k in ("artist", "album", "song")}          # load once: an NpzFile re-reads the array at every access
nq = len(b.sel)
extra = {k: np.full(len(b.tid), np.nan, np.float32) for k in
         ("tm_art_exact", "tm_art_in", "tm_alb_exact", "tm_alb_in", "tm_song_in", "tm_q_art_rows", "tm_q_alb_rows")}
for i in range(nq):
    t = b.q.titles[i]
    if not t:
        continue
    a, e = b.ptr[i], b.ptr[i + 1]
    tid = b.tid[a:e]
    full = h64(norm(t)) if norm(t) else 0
    grams = np.fromiter(title_grams(t), np.int64) if norm(t) else np.zeros(0, np.int64)
    ha, hb, hs = nh["artist"][tid], nh["album"][tid], nh["song"][tid]
    extra["tm_art_exact"][a:e] = (ha == full) & (ha != 0)
    extra["tm_art_in"][a:e] = np.isin(ha, grams) & (ha != 0)
    extra["tm_alb_exact"][a:e] = (hb == full) & (hb != 0)
    extra["tm_alb_in"][a:e] = np.isin(hb, grams) & (hb != 0)
    extra["tm_song_in"][a:e] = np.isin(hs, grams) & (hs != 0)
    extra["tm_q_art_rows"][a:e] = extra["tm_art_in"][a:e].sum()
    extra["tm_q_alb_rows"][a:e] = extra["tm_alb_in"][a:e].sum()
sc = b.q.scen[b.qi]
for k in ("tm_art_exact", "tm_art_in", "tm_alb_exact", "tm_alb_in", "tm_song_in"):
    v = extra[k]
    m = v == 1
    log(f"{k}: {np.nanmean(v):.4f} of titled rows; label rate when 1: {b.label[m].mean():.4f} vs {b.label[~np.isnan(v) & ~m].mean():.4f} | by scenario: "
        + " ".join(f"{SCEN_NAMES[s][:8]} {b.label[m & (sc == s)].mean() if (m & (sc == s)).sum() > 20 else float('nan'):.3f}/{(m & (sc == s)).sum()}" for s in (0, 1, 4, 5)))
np.savez(X / "bench" / "title_match_feats.npz", **extra)
b.run("title_match", extra=extra)
