"""O1 album completion, split by base frequency of the proposed track (0 = track absent from the base: in validation
these exist only through held-out playlists, a construction artefact), and realistic insertion test on bench_b.
Also H7 (report only): the "orphans" = songs of the metadata that are in no train playlist.
  bash explore/run.sh explore.o1_album
"""
import numpy as np
import pyarrow.parquet as pq

from dc.common import BASE, DATA, KEY, SCEN_NAMES, VAL, Base, hm, log, paired_bootstrap, per_query
from explore.bench import OUT, Bench

b = Bench(load_x=False)
base = Base("val")
freq = base.freq
md = DATA / "meta"
album, artist = np.load(md / "album.npy"), np.load(md / "artist.npy")
nb = len(b.sel) - b.na
scen = b.q.scen[b.na:]
o_ = np.argsort(album, kind="stable")
st = np.searchsorted(album[o_], np.arange(album.max() + 2))
alb_size = np.diff(st)

pred = np.load(OUT / "base.pred.npy")
qi = b.qi[b.n_tr:] - b.na
tid = b.tid[b.n_tr:]
ckey = qi * KEY + tid
hq = np.repeat(np.arange(nb), b.nh[b.na:])
hk = hq * KEY + b.htid[b.hptr[b.na]:]

J, T, NS, SZ, POS = [], [], [], [], []
for j in range(nb):
    s = b.q.seeds(b.na + j)
    a = album[s]
    ok = a >= 0
    if not ok.any():
        continue
    u, cnt = np.unique(a[ok], return_counts=True)
    for x, n in zip(u, cnt):
        t = o_[st[x]:st[x + 1]]
        t = t[~np.isin(t, s)]
        if len(t) > 60:
            continue
        lastpos = np.max(np.where(a == x)[0])                       # index of the last visible track of this album
        J.append(np.full(len(t), j)); T.append(t); NS.append(np.full(len(t), n)); SZ.append(np.full(len(t), alb_size[x]))
        POS.append(np.full(len(t), len(s) - 1 - lastpos))
J, T, NS, SZ, POS = map(np.concatenate, (J, T, NS, SZ, POS))
k = J * KEY + T
hit = np.isin(k, hk)
inside = np.isin(k, ckey)
f0 = freq[T] == 0
w = 1.0 / b.nh[b.na + J]
rand = scen[J] == 5
log("album proposals outside the 500 candidates: n per query, hit rate, recall mass — by visible tracks of the album, base frequency, scenario type")
for n0, n1 in ((1, 1), (2, 2), (3, 3), (4, 5), (6, 99)):
    for fname, fm in (("freq 0", f0), ("freq 1-4", ~f0 & (freq[T] <= 4)), ("freq 5+", freq[T] >= 5)):
        for sname, sm in (("prefix scenarios", ~rand), ("25 random", rand)):
            m = (NS >= n0) & (NS <= n1) & ~inside & fm & sm
            if m.sum() >= 30:
                log(f"   {n0}-{n1} visible | {fname:8s} | {sname:16s}: n {m.sum():6d}, hit {hit[m].mean():.3f}, mass {np.sum(w * hit * m) / nb:.4f}")
# the share of the album already visible is the natural score
share = NS / np.maximum(SZ, 1)
for lo, hi in ((0, .1), (.1, .2), (.2, .35), (.35, .5), (.5, 1.01)):
    for fname, fm in (("freq 0", f0), ("freq >= 1", ~f0)):
        m = (share >= lo) & (share < hi) & ~inside & fm
        if m.sum() >= 30:
            log(f"   visible share of the album {lo:.2f}-{hi:.2f} | {fname:9s}: n {m.sum():6d}, hit {hit[m].mean():.3f}, mass {np.sum(w * hit * m) / nb:.4f}"
                f" | album run ends at the last visible track: hit {hit[m & (POS == 0)].mean() if (m & (POS == 0)).any() else 0:.3f} (n {(m & (POS == 0)).sum()})")

# ---- realistic insertion: album tracks outside the candidates with >= 3 visible tracks of the album enter the list
bn = np.load(OUT / "base.npz")
o = np.lexsort((tid, -pred, qi))
ptr = b.ptr[b.na:] - b.n_tr
hp = b.hptr[b.na:] - b.hptr[b.na]
ht = b.htid[b.hptr[b.na]:]
for label, fm in (("freq >= 1 only (clean)", ~f0), ("all album tracks (includes the freq-0 artefact)", np.ones(len(T), bool))):
    for min_ns, min_share, at in ((3, 0.0, 10), (3, 0.2, 5), (2, 0.2, 15), (3, 0.2, 0), (4, 0.0, 0), (2, 0.35, 5)):
        m = (NS >= min_ns) & (share >= min_share) & ~inside & fm
        add = {}
        for j, t, sh in zip(J[m], T[m], share[m]):
            add.setdefault(j, []).append((-sh, t))
        tops, pp = [], [0]
        for j in range(nb):
            lst = tid[o[ptr[j]:ptr[j + 1]]][:50]
            if j in add:
                ins = np.asarray([t for _, t in sorted(add[j])][:20])
                lst = np.concatenate([lst[:at], ins, lst[at:]])[:50]
            tops.append(lst); pp.append(pp[-1] + len(lst))
        nd, rc = per_query(np.asarray(pp), np.concatenate(tops), hp, ht)
        obs, lo, hi, _ = paired_bootstrap((bn["ndcg"], bn["recall"]), (nd, rc), scen)
        log(f"[insert] {label}: >= {min_ns} visible, share >= {min_share}, at rank {at + 1}: {len(add)} queries touched, "
            f"score {hm(nd.mean(), rc.mean()):.4f} Δ {obs:+.4f} [{lo:+.4f}, {hi:+.4f}], Δrecall {rc.mean() - bn['recall'].mean():+.4f}")

# ---- H7 (report only): orphans of the metadata
full_ids = pq.read_table(BASE / "full" / "song_ids.parquet")["song_id"]
ffreq = np.load(BASE / "full" / "freq.npy")
log(f"[H7] tids of base `full`: {len(ffreq):,}; with train frequency 0: {(ffreq == 0).sum():,}")
import duckdb
con = duckdb.connect()
con.execute("SET memory_limit='800MB'; SET threads=3")
M = f"read_parquet('{DATA}/tracks/tracks_metadata-*.parquet')"
TR = f"read_parquet('{DATA}/cache/tracks_dict.parquet')"
TE = f"read_parquet('{DATA}/playlists/test-input/playlists_test_input-000000000000.parquet')"
con.execute(f"CREATE TEMP TABLE orph AS SELECT m.song_id, m.album_id, m.artist_id, m.popularity_rank, len(m.collaborative_embedding) > 0 AS has_cf FROM {M} m ANTI JOIN {TR} t USING (song_id)")
con.execute(f"CREATE TEMP TABLE tv AS SELECT DISTINCT unnest(tracks) AS song_id FROM {TE}")
print(con.sql("SELECT count(*) orphans, count(*) FILTER (WHERE song_id IN (SELECT song_id FROM tv)) visible_in_test, avg(has_cf::INT) cf, median(popularity_rank) pop FROM orph").fetchall())
con.execute(f"CREATE TEMP TABLE tva AS SELECT DISTINCT m.album_id FROM tv JOIN {M} m USING (song_id)")
con.execute(f"CREATE TEMP TABLE tvr AS SELECT DISTINCT m.artist_id FROM tv JOIN {M} m USING (song_id)")
print(con.sql("""SELECT count(*) hidden_orphans, avg((album_id IN (SELECT album_id FROM tva))::INT) album_of_a_test_visible_track,
                 avg((artist_id IN (SELECT artist_id FROM tvr))::INT) artist_of_a_test_visible_track, avg(has_cf::INT) cf, median(popularity_rank) pop
                 FROM orph WHERE song_id NOT IN (SELECT song_id FROM tv)""").fetchall())
print(con.sql(f"SELECT count(*) test_visible_distinct, count(*) FILTER (WHERE song_id NOT IN (SELECT song_id FROM {TR})) not_in_train, count(*) FILTER (WHERE song_id NOT IN (SELECT song_id FROM {M})) not_in_meta FROM tv").fetchall())
