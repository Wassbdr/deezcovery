"""O10: « titre seul », repli bayésien sur les mots du titre. Rule-based, no training: all the title-only queries of the
local rr_train (they are outside base `val`), split in two halves (tune on the first, confirm on the second).

  P0(t) = share of the n0 base playlists with exactly this title that contain track t        (the current reference)
  Pw(t) = idf-weighted mean over the words of the title of the share of playlists whose title contains the word
  P2(t) = the same over the playlists whose title shares at least 2 words (when the title has >= 2 words)
  score = n0 / (n0 + m) * P0 + m / (n0 + m) * Pback,   Pback = P2 when it exists (mixed with Pw), else Pw
  bash explore/run.sh explore.title_only_backoff
"""
import numpy as np

from dc.common import Base, Queries, hm, load_hidden, log, paired_bootstrap
from explore.title_tok import toks

CAP = 3000
W = 1.0 / np.log2(np.arange(2, 52))
CWs = np.concatenate([[0.0], np.cumsum(W)])


def main():
    q = Queries("rr_train")
    hptr, htid = load_hidden(q)
    base = Base("val")
    SEQ = np.asarray(base.seq)
    indptr = base.indptr
    N = base.n_rows
    tr = base.title_rows()
    index = {}
    for r, t in enumerate(base.titles):
        for w in set(toks(t)):
            index.setdefault(w, []).append(r)
    index = {w: np.asarray(v, np.int32) for w, v in index.items()}
    log(f"index: {len(index):,} words")
    idx = np.where(q.scen == 0)[0]
    POP = base.pop_order(400)

    def share(rows):
        """(tids, share of the rows containing each tid)"""
        if len(rows) > CAP:
            rows = rows[:: len(rows) // CAP][:CAP]
        a, e = indptr[rows], indptr[rows + 1]
        ln = e - a
        off = np.concatenate([[0], np.cumsum(ln)])
        pos = np.arange(off[-1]) - np.repeat(off[:-1], ln) + np.repeat(a, ln)
        t, c = np.unique(SEQ[pos], return_counts=True)
        return t, c / len(rows)

    def score(lst, hid):
        hit = np.isin(lst[:50], hid)
        return (hit * W[:len(hit)]).sum() / CWs[min(len(hid), 50)], hit.sum() / len(hid)

    MS = (0, 2, 5, 10, 20)
    res = {m: [] for m in MS}
    res2 = {m: [] for m in MS}
    n0s, nws = [], []
    for k, i in enumerate(idx):
        title = q.titles[i]
        hid = htid[hptr[i]:hptr[i + 1]]
        rows0 = tr.get(title, np.zeros(0, np.int32))
        n0 = len(rows0)
        ws = [w for w in dict.fromkeys(toks(title)) if w in index]
        parts = []                                            # (tids, probability, weight)
        if n0:
            t0, p0 = share(rows0)
        else:
            t0, p0 = np.zeros(0, np.int32), np.zeros(0)
        idf = np.asarray([np.log(N / len(index[w])) for w in ws])
        tw, pw = np.zeros(0, np.int32), np.zeros(0)
        if len(ws):
            ts, ps = [], []
            for w, d in zip(ws, idf):
                t, p = share(index[w])
                ts.append(t); ps.append(p * d / idf.sum())
            tw, inv = np.unique(np.concatenate(ts), return_inverse=True)
            pw = np.bincount(inv, weights=np.concatenate(ps))
        t2, p2 = np.zeros(0, np.int32), np.zeros(0)
        if len(ws) >= 2:
            u, c = np.unique(np.concatenate([index[w] for w in ws]), return_counts=True)
            two = u[c >= 2]
            two = two[~np.isin(two, rows0)]
            if len(two) >= 3:
                t2, p2 = share(two)
        n0s.append(n0); nws.append(len(ws))
        allt = np.unique(np.concatenate([t0, tw, t2]))

        def at(t, p):
            out = np.zeros(len(allt))
            out[np.searchsorted(allt, t)] = p
            return out
        P0, Pw, P2 = at(t0, p0), at(tw, pw), at(t2, p2)
        for m in MS:
            lam = n0 / (n0 + m) if n0 + m > 0 else 0.0
            for store, back in ((res, Pw), (res2, 0.7 * P2 + 0.3 * Pw if len(t2) else Pw)):
                s = lam * P0 + (1 - lam) * back if m > 0 else P0          # m = 0: the true reference (exact count only)
                keep = s > 0
                o = np.lexsort((allt[keep], -s[keep]))[:50]
                lst = allt[keep][o]
                if len(lst) < 50:                                         # padded with base popularity, as every run
                    lst = np.concatenate([lst, POP[~np.isin(POP, lst)]])[:50]
                store[m].append(score(lst, hid))
        if k % 500 == 0:
            log(f"   {k}/{len(idx)}")
    n0s = np.asarray(n0s)
    half = np.arange(len(idx)) % 2 == 0
    ref = np.asarray(res[0])
    for label, store in (("words", res), ("2-word match then words", res2)):
        for m in MS:
            a = np.asarray(store[m])
            line = f"[{label}] m={m:3d}: "
            for nm, mask in (("tune", half), ("confirm", ~half)):
                obs, lo, hi, _ = paired_bootstrap((ref[mask, 0], ref[mask, 1]), (a[mask, 0], a[mask, 1]), np.zeros(mask.sum(), int))
                line += f"{nm} {hm(a[mask, 0].mean(), a[mask, 1].mean()):.4f} Δ {obs:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
            line += "| Δ by n0: " + " ".join(
                f"{lo}-{hi}: {hm(a[b_, 0].mean(), a[b_, 1].mean()) - hm(ref[b_, 0].mean(), ref[b_, 1].mean()):+.4f} (n {b_.sum()})"
                for lo, hi in ((0, 0), (1, 4), (5, 19), (20, 99), (100, 10 ** 9)) for b_ in [(n0s >= lo) & (n0s <= hi)] if b_.sum())
            log(line)


if __name__ == "__main__":
    main()
