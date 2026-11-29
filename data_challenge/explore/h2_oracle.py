"""H2 oracle: near-copies and aligned continuation, on the bench_b queries (paired with the bench baseline).

For every query with >= 5 visible tracks: the base playlists sharing >= thr visible tracks ("sources"). A source predicts
its tracks after its last aligned visible track, in order, then its other non-visible tracks.
  - best source (oracle): the source whose own top 50 has the best recall
  - realistic rule: the source with the largest overlap (ties: order-respecting, then the shortest tail)
  - vote: sum over sources of overlap-weighted, distance-decayed votes
Also H7 (report only): do playlists adjacent in the train file order (cache pid +-k) share hidden tracks?
  bash explore/run.sh explore.h2_oracle
"""
import numpy as np

from dc.common import Base, hm, log
from explore.bench import OUT, Bench

b = Bench(load_x=False)
base = Base("val")
iptr, irow, ipos = base.inv()
indptr, seq = base.indptr, base.seq
bn = np.load(OUT / "base.npz")
nb = len(b.sel) - b.na
rc_base = bn["recall"]
nd_base = bn["ndcg"]
W = 1.0 / np.log2(np.arange(2, 52))
CWs = np.concatenate([[0.0], np.cumsum(W)])


def score_list(lst, hid):
    lst = lst[:50]
    hit = np.isin(lst, hid)
    return (hit * W[:len(lst)]).sum() / CWs[min(len(hid), 50)], hit.sum() / len(hid)


res = {thr: dict(n=0, base=[], best=[], rule=[], vote=[], nsrc=[], blend=[]) for thr in (5, 8, 10)}
ordered_share = []
for j in range(nb):
    i = b.na + j
    s = b.q.seeds(i)
    if len(s) < 5:
        continue
    hid = b.htid[b.hptr[i]:b.hptr[i + 1]]
    rows = np.concatenate([irow[iptr[t]:iptr[t + 1]] for t in s])
    pos = np.concatenate([ipos[iptr[t]:iptr[t + 1]] for t in s])
    sidx = np.concatenate([np.full(iptr[t + 1] - iptr[t], k) for k, t in enumerate(s)])
    if len(rows) == 0:
        continue
    u, inv, cnt = np.unique(rows, return_inverse=True, return_counts=True)
    last = np.zeros(len(u), np.int64)
    np.maximum.at(last, inv, pos)
    for thr in (5, 8, 10):
        if len(s) < thr:
            continue
        m = np.where(cnt >= thr)[0]
        if len(m) == 0:
            continue
        if len(m) > 300:
            m = m[np.argsort(-cnt[m], kind="stable")[:300]]
        R = res[thr]
        R["n"] += 1
        R["nsrc"].append(len(m))
        R["base"].append((nd_base[j], rc_base[j]))
        cands = {}
        best = (-1, 0.0, 0.0)
        rule = None
        for k in m:
            r = u[k]
            pl = np.asarray(seq[indptr[r]:indptr[r + 1]])
            la = last[k]
            tail = pl[la + 1:]
            head = pl[:la]
            head = head[~np.isin(head, s)]
            lst = np.concatenate([tail[~np.isin(tail, s)], head[::-1]])
            nd, rc = score_list(lst, hid)
            if rc > best[2] or best[0] < 0:
                best = (k, nd, rc)
            # order respected: positions of the shared visible tracks increase with their index
            sel = inv == k
            o = np.argsort(sidx[sel])
            in_order = bool((np.diff(pos[sel][o]) > 0).all())
            key = (cnt[k], in_order, -abs(len(tail) - 40))
            if rule is None or key > rule[0]:
                rule = (key, nd, rc)
            wsrc = (cnt[k] / len(s)) ** 3 * (1.5 if in_order else 1.0)
            for d, t in enumerate(lst[:200]):
                cands[t] = cands.get(t, 0.0) + wsrc / (1.0 + d / 20.0)
        R["best"].append(best[1:])
        R["rule"].append(rule[1:])
        vt = np.asarray(sorted(cands, key=lambda t: -cands[t])[:50], np.int64)
        R["vote"].append(score_list(vt, hid))

for thr, R in res.items():
    if not R["n"]:
        continue
    f = lambda a: (np.mean([x[0] for x in a]), np.mean([x[1] for x in a]))
    line = f"[H2] overlap >= {thr}: {R['n']} of {nb} queries ({R['n'] / nb:.1%}), median sources {np.median(R['nsrc']):.0f}"
    for k in ("base", "best", "rule", "vote"):
        nd, rc = f(R[k])
        line += f" | {k}: score {hm(nd, rc):.4f} (ndcg {nd:.3f}, recall {rc:.3f})"
    log(line)
    # what an oracle switch (best source when it beats the model) would add to the overall bench recall
    gain = np.sum([max(x[1] - y[1], 0) for x, y in zip(R["best"], R["base"])]) / nb
    gain_rule = np.sum([x[1] - y[1] for x, y in zip(R["rule"], R["base"])]) / nb
    gain_vote = np.sum([x[1] - y[1] for x, y in zip(R["vote"], R["base"])]) / nb
    log(f"     overall recall: oracle switch to the best source {gain:+.4f}; always the rule {gain_rule:+.4f}; always the vote {gain_vote:+.4f}")

# ---- H7 (report only): adjacency in the train file order
pid = base.pid
row_of = np.full(pid.max() + 2, -1, np.int64)
row_of[pid[pid >= 0]] = np.where(pid >= 0)[0]
for k in (1, 5, 50):
    tot = hit = 0.0
    rnd = 0.0
    rng = np.random.default_rng(1)
    for j in range(0, nb, 4):
        i = b.na + j
        qid = int(b.q.qid[i])
        hid = b.htid[b.hptr[i]:b.hptr[i + 1]]
        for off, acc in ((0, "adj"), (int(rng.integers(5000, 900000)), "rnd")):
            near = []
            for d in range(-k, k + 1):
                p = (qid + off + d) % len(row_of)
                if d and row_of[p] >= 0:
                    r = row_of[p]
                    near.append(np.asarray(seq[indptr[r]:indptr[r + 1]]))
            if near:
                v = np.isin(hid, np.concatenate(near)).mean()
                if acc == "adj":
                    hit += v
                else:
                    rnd += v
        tot += 1
    log(f"[H7] hidden tracks present in the +-{k} playlists adjacent in train order: {hit / tot:.4f} (random far playlists: {rnd / tot:.4f})")
