"""Style signals (team note of 01:30): does the candidate look like the visible tracks in ways the co-occurrence
signals do not see?  Needs /explore/meta/style.npz (explore.build_style).
  version type   for live / remix / compilation-like album / single-like / feat. / cover-instrumental / deluxe:
                 the candidate's flag, the share of visible tracks with the flag, their product
  language       share of the visible tracks (with a known language) in the candidate's language; candidate language
                 known; share of the visible tracks in the majority language (how monolingual the playlist is)
  obscurity      log frequency of the candidate minus the median / min / max over the visible tracks; share of the
                 visible tracks that are rarer than the candidate; same with the external popularity rank
  diversity      distinct albums / visible tracks; share of visible tracks from "various-artists" albums (albums with
                 >= 4 artists in the catalogue); the candidate's album is such an album
  BENCH9=1 python -m explore.style
"""
import numpy as np

from dc.common import DATA, Base, log
from explore.xc import X

BITS = [(1, "live"), (4, "remix"), (64, "comp"), (512, "single"), (256, "feat"), (128, "cover"), (32, "deluxe")]
NAMES = ([f"sy_{n}_{k}" for _, n in BITS for k in ("c", "q", "x")]
         + ["sy_lang_same", "sy_lang_known", "sy_lang_mono", "sy_lf_med", "sy_lf_min", "sy_lf_max", "sy_lf_pct",
            "sy_pop_med", "sy_pop_pct", "sy_alb_div", "sy_va_q", "sy_va_c"])


def features(base, q, ptr, tid):
    st = np.load(X / "meta" / "style.npz")
    vtype, lang = st["vtype"], st["lang"]
    md = DATA / "meta"
    artist, album, poprank = np.load(md / "artist.npy"), np.load(md / "album.npy"), np.load(md / "poprank.npy").astype(np.float64)
    # various-artists albums: >= 4 distinct artists among the album's tracks
    ok = (album >= 0) & (artist >= 0)
    pair = np.unique(album[ok].astype(np.int64) * (1 << 22) + artist[ok])
    na = np.bincount((pair >> 22).astype(np.int64), minlength=album.max() + 1)
    va = np.zeros(len(album), bool)
    va[ok] = na[album[ok]] >= 4
    lf = np.log1p(base.freq.astype(np.float64))
    out = np.full((len(tid), len(NAMES)), np.nan, np.float32)
    nb = len(BITS)
    for i in range(q.n):
        a, e = ptr[i], ptr[i + 1]
        s = q.seeds(i)
        if a == e:
            continue
        c = tid[a:e]
        o = np.zeros((e - a, len(NAMES)), np.float64)
        for k, (bit, _) in enumerate(BITS):
            cb = (vtype[c] & bit) > 0
            o[:, 3 * k] = cb
            if len(s):
                qs = ((vtype[s] & bit) > 0).mean()
                o[:, 3 * k + 1] = qs
                o[:, 3 * k + 2] = cb * qs
            else:
                o[:, 3 * k + 1:3 * k + 3] = np.nan
        j = 3 * nb
        o[:, j + 1] = lang[c] > 0
        o[:, j + 11] = va[c]
        if len(s):
            ls = lang[s][lang[s] > 0]
            if len(ls):
                cnt = np.bincount(ls, minlength=7)
                o[:, j] = np.where(lang[c] > 0, cnt[lang[c]] / len(ls), np.nan)
                o[:, j + 2] = cnt.max() / len(ls)
            else:
                o[:, j] = np.nan; o[:, j + 2] = np.nan
            fs = np.sort(lf[s])
            o[:, j + 3] = lf[c] - np.median(fs); o[:, j + 4] = lf[c] - fs[0]; o[:, j + 5] = lf[c] - fs[-1]
            o[:, j + 6] = np.searchsorted(fs, lf[c]) / len(fs)
            ps = np.sort(poprank[s])
            o[:, j + 7] = np.log1p(poprank[c]) - np.log1p(np.median(ps))
            o[:, j + 8] = np.searchsorted(ps, poprank[c]) / len(ps)
            o[:, j + 9] = len(np.unique(album[s])) / len(s)
            o[:, j + 10] = va[s].mean()
        else:
            o[:, [j, j + 2, j + 3, j + 4, j + 5, j + 6, j + 7, j + 8, j + 9, j + 10]] = np.nan
        out[a:e] = o
    return {n: out[:, k] for k, n in enumerate(NAMES)}


if __name__ == "__main__":
    from explore.bench import OUT, Bench
    b = Bench()
    new = features(Base("val"), b.q, b.ptr, b.tid)
    np.savez(X / "bench" / "style_feats.npz", **new)
    lab = b.label.astype(bool)
    for n in ("sy_live_x", "sy_comp_x", "sy_single_x", "sy_lang_same", "sy_lf_pct", "sy_va_c"):
        v = new[n]
        okv = ~np.isnan(v)
        qs = np.quantile(v[okv], [0.5, 0.9])
        log(f"   {n}: label rate when low (<= median) {lab[okv & (v <= qs[0])].mean():.4f}, high (> p90) {lab[okv & (v > qs[1])].mean():.4f}")
    b.run("style", extra=new)
    groups = {"vtype": [n for n in NAMES if n.split("_")[1] in {x for _, x in BITS}], "lang": [n for n in NAMES if "lang" in n],
              "obsc": [n for n in NAMES if "_lf_" in n or "_pop_" in n], "div": ["sy_alb_div", "sy_va_q", "sy_va_c"]}
    for g, cols in groups.items():
        b.run(f"style_{g}", extra={n: new[n] for n in cols})
    ck = {}
    from explore.stfeats import rank_in_query
    for name in ("x_cknn_vote", "x_cknn_item"):
        s = np.load(X / "nn" / name / "rr_train.npy", mmap_mode="r")[b.rows].astype(np.float64)
        best = np.zeros(len(b.sel)); np.maximum.at(best, b.qi, s)
        ck[name] = s; ck[name + "_rank"] = rank_in_query(s, b.qi, b.ptr).astype(np.float32); ck[name + "_gap"] = best[b.qi] - s
    b.run("style_plus_cknn2", extra={**ck, **new}, vs="cknn2")
