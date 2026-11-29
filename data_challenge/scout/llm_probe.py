"""S5 probe: does a local LLM's judgement separate hidden tracks from false positives AT EQUAL RANK of our model?

Input (built by the exploration branch from f11 on 200 poor-neighbourhood dev queries): probe.parquet (qid, scen, title, rank 1-100,
score, label, tid, artist_name, song_title, album_title) and probe_queries.parquet (visible tracks in order).
LLM: P(Yes) / (P(Yes) + P(No)) for "would this track appear later in this playlist?", one prompt per (query, candidate),
the playlist part is a shared prefix (vLLM prefix caching).
Readouts: within-query AUC (LLM vs model), AUC inside rank bands, and the real test: re-rank the 100 by
z(model) + w * z(LLM logit) and count hidden tracks in the top 50 against the model's own top 50 (paired bootstrap),
with w chosen on one half of the queries and read on the other half (2-fold).
  python llm_probe.py <dir with the two parquet files> [model]
"""
import math
import sys

import numpy as np
import pandas as pd

D = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-7B-Instruct"
SCEN = ["titre seul", "titre+1", "5 sans titre", "10 sans titre", "titre+10", "25 hasard"]

c = pd.read_parquet(f"{D}/probe.parquet").sort_values(["qid", "rank"]).reset_index(drop=True)
v = pd.read_parquet(f"{D}/probe_queries.parquet").sort_values(["qid", "pos"])
vis = {q: g for q, g in v.groupby("qid")}


def track(a, t, al=None):
    s = f"{a} – {t}"
    return s + (f" (album: {al})" if al and al != t else "")


def prefix(q, title):
    lines = []
    if title:
        lines.append(f'A user created a music streaming playlist titled "{title}".')
    else:
        lines.append("A user created a music streaming playlist (no title shown).")
    g = vis.get(q)
    if g is not None and len(g):
        lines.append("Its first tracks, in order, are:")
        for i, (a, t) in enumerate(zip(g.artist_name, g.song_title), 1):
            lines.append(f"{i}. {track(a, t)}")
    else:
        lines.append("No track of the playlist is shown, only its title.")
    lines.append("Would the following track plausibly appear later in this same playlist, given its genre, scene, "
                 "language, era and mood? Answer with Yes or No only.")
    return "\n".join(lines) + "\nTrack: "


from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(MODEL, max_model_len=4096, gpu_memory_utilization=0.90, enable_prefix_caching=True)
tok = llm.get_tokenizer()
sys_msg = "You are a music expert who knows artists and scenes from every country (France, Brazil, USA, Africa, Latin America...)."
prompts = []
first = c.groupby("qid").head(1).set_index("qid")
for r in c.itertuples():
    u = prefix(r.qid, first.loc[r.qid, "title"]) + track(r.artist_name, r.song_title, r.album_title)
    prompts.append(tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": u}],
                                           tokenize=False, add_generation_prompt=True))
print(prompts[0][-700:], flush=True)
yes_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", " Yes", "yes", "YES"]}
no_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ["No", " No", "no", "NO"]}
outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
lg = np.zeros(len(c))
for i, o in enumerate(outs):
    lp = o.outputs[0].logprobs[0]
    py = sum(math.exp(x.logprob) for t, x in lp.items() if t in yes_ids)
    pn = sum(math.exp(x.logprob) for t, x in lp.items() if t in no_ids)
    lg[i] = math.log(py + 1e-9) - math.log(pn + 1e-9)
c["llm"] = lg
c.to_parquet(f"{D}/probe_llm.parquet")
print(f"\nLLM logit: mean {lg.mean():.2f}, sd {lg.std():.2f}; mean on hidden {lg[c.label == 1].mean():.2f}, on others {lg[c.label == 0].mean():.2f}")


def auc(s, y):
    p, n = s[y == 1], s[y == 0]
    if len(p) == 0 or len(n) == 0:
        return np.nan
    return ((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def wq_auc(df, col, band=None):
    a = []
    for _, g in df.groupby("qid"):
        if band:
            g = g[(g["rank"] >= band[0]) & (g["rank"] <= band[1])]
        a.append(auc(g[col].values, g["label"].values))
    return np.nanmean(a), np.sum(~np.isnan(a))


print("\nWithin-query AUC (pairs inside the same query)")
for col in ("score", "llm"):
    print(f"  {col:5s} all 100: {wq_auc(c, col)[0]:.3f}", end="")
    for b in ((1, 25), (26, 50), (51, 75), (76, 100), (41, 60)):
        a, n = wq_auc(c, col, b)
        print(f" | ranks {b[0]}-{b[1]}: {a:.3f} (n={n})", end="")
    print()
for s in sorted(c.scen.unique()):
    m = c.scen == s
    print(f"  scen {SCEN[s]:13s}: queries {c[m].qid.nunique():3d}  AUC model {wq_auc(c[m], 'score')[0]:.3f}  LLM {wq_auc(c[m], 'llm')[0]:.3f}")

# re-rank the 100 with a blend; hits in the top 50
def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


c["zs"] = c.groupby("qid")["score"].transform(z)
c["zl"] = c.groupby("qid")["llm"].transform(z)
qids = np.array(sorted(c.qid.unique()))
nh = c.groupby("qid")["label"].sum()        # hidden among the 100 (the true denominator is larger: hits are what we compare)


def hits(w, qs):
    out = {}
    for q, g in c[c.qid.isin(qs)].groupby("qid"):
        s = g["zs"].values + w * g["zl"].values
        top = np.argsort(-s, kind="stable")[:50]
        out[q] = g["label"].values[top].sum()
    return pd.Series(out)


W = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0]
base = hits(0, qids)
print(f"\nHidden tracks in the top 50: model alone {base.sum()} (exploration count: 1088)")
for w in W[1:]:
    h = hits(w, qids)
    print(f"  w={w:<5} {h.sum()}  ({h.sum() - base.sum():+d})")
rng = np.random.default_rng(0)
perm = rng.permutation(qids)
folds = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
tot = []
for k in (0, 1):
    tr, te = folds[k], folds[1 - k]
    best = max(W, key=lambda w: hits(w, tr).sum() - hits(0, tr).sum())
    d = hits(best, te) - hits(0, te)
    tot.append(d)
    print(f"  fold {k}: w chosen on the other half = {best}, gain on this half {d.sum():+d} hidden tracks")
d = pd.concat(tot)
bs = [d.sample(len(d), replace=True, random_state=i).sum() for i in range(2000)]
print(f"2-fold gain: {d.sum():+d} hidden tracks in the top 50 over 200 queries ({d.sum() / base.sum():+.1%}), "
      f"90% CI [{np.quantile(bs, .05):+.0f} ; {np.quantile(bs, .95):+.0f}]")
for s in sorted(c.scen.unique()):
    qs = c[c.scen == s].qid.unique()
    print(f"  scen {SCEN[s]:13s}: {d[d.index.isin(qs)].sum():+d}")
print("PROBE DONE")
