"""H1 support: a "work" id per tid = (artist, normalised song title). Twins = different tids with the same work id.

Writes data/explore/meta/work.npy (int32, -1 when the track has no metadata/title), work_strict.npy (artist + lowercased
raw title, no version stripping) and has_audio.npy (bool).   bash explore/run.sh explore.build_twin
"""
import re
import unicodedata

import duckdb
import numpy as np

from dc.common import BASE, DATA, log
from explore.xc import X

OUT = X / "meta"
OUT.mkdir(parents=True, exist_ok=True)
KW = (r"remaster(?:ed|is[ée]e?|izado)?|version|versi[oó]n|edit|mix|remix|live|deluxe|bonus|explicit|clean|feat\.?|ft\.?|"
      r"featuring|with|mono|stereo|single|album|radio|original|acoustic|ac[uú]stic[oa]|instrumental|demo|anniversary|"
      r"edition|[ée]dition|re-?recorded|taylor'?s|from|soundtrack|ost|en vivo|en directo|ao vivo|\d{4}")
PAREN = re.compile(r"\s*[\(\[][^\)\]]*\b(?:" + KW + r")\b[^\)\]]*[\)\]]", re.I)
DASH = re.compile(r"\s+[-–—]\s+[^-–—]*\b(?:" + KW + r")\b.*$", re.I)
FEAT = re.compile(r"\s+(?:feat\.?|ft\.?|featuring)\s+.*$", re.I)
PUNCT = re.compile(r"[^\w\s]|_")
WS = re.compile(r"\s+")


def norm(t):
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = PAREN.sub("", t)
    t = DASH.sub("", t)
    t = FEAT.sub("", t)
    t = PUNCT.sub(" ", t)
    return WS.sub(" ", t).strip()


def main():
    con = duckdb.connect()
    con.execute("SET memory_limit='900MB'; SET threads=3; SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{X}/tmp'")
    n_items = con.sql(f"SELECT count(*) FROM read_parquet('{BASE}/full/song_ids.parquet')").fetchall()[0][0]
    artist = np.load(DATA / "meta" / "artist.npy")
    rdr = con.sql(f"""SELECT d.tid, m.song_title FROM read_parquet('{DATA}/tracks/tracks_metadata-*.parquet') m
                      JOIN read_parquet('{BASE}/full/song_ids.parquet') d USING (song_id)
                      WHERE m.song_title IS NOT NULL""").to_arrow_reader(200_000)
    h = np.zeros(n_items, np.int64)
    hs = np.zeros(n_items, np.int64)
    ok = np.zeros(n_items, bool)
    done = 0
    samples = []
    for b in rdr:
        tids = b.column(0).to_numpy()
        titles = b.column(1).to_pylist()
        for tid, t in zip(tids, titles):
            n = norm(t)
            a = int(artist[tid])
            if not n or a < 0:
                continue
            h[tid] = hash((a, n))
            hs[tid] = hash((a, t.lower().strip()))
            ok[tid] = True
        if len(samples) < 40:
            samples += [(t, norm(t)) for t in titles[:400] if norm(t) != t.lower()][:10]
        done += len(tids)
        if done % 2_000_000 < 200_000:
            log(f"{done:,} titles")
    for name, arr in (("work", h), ("work_strict", hs)):
        w = np.full(n_items, -1, np.int32)
        _, inv = np.unique(arr[ok], return_inverse=True)
        w[ok] = inv
        np.save(OUT / f"{name}.npy", w)
        cnt = np.bincount(inv)
        log(f"{name}: {ok.sum():,} tids with a key, {len(cnt):,} works, {(cnt > 1).sum():,} works with twins, "
            f"{(cnt[inv] > 1).mean():.1%} of tids have a twin")
    for s in samples[:30]:
        print("   ", s)

    aud = np.zeros(n_items, bool)
    t = con.sql(f"""SELECT d.tid FROM read_parquet('{DATA}/embeddings-audio/*.parquet') a
                    JOIN read_parquet('{BASE}/full/song_ids.parquet') d USING (song_id)
                    WHERE a.audio_embedding_scale > 0""").fetchnumpy()["tid"]
    aud[t] = True
    np.save(OUT / "has_audio.npy", aud)
    log(f"audio: {aud.sum():,} tids with a non-zero scale ({aud.mean():.1%})")


if __name__ == "__main__":
    main()
