"""O7 support: stable 64-bit hashes of the normalised artist name, album title and song title of every tid
(data/explore/meta/name_hash.npz: artist, album, song; 0 = missing).   bash explore/run.sh explore.build_names
"""
import hashlib
import re
import unicodedata

import duckdb
import numpy as np

from dc.common import BASE, DATA, log
from explore.xc import X

PUNCT = re.compile(r"[^\w\s]|_")
WS = re.compile(r"\s+")


def norm(t):
    t = unicodedata.normalize("NFKD", (t or "").lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return WS.sub(" ", PUNCT.sub(" ", t)).strip()


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little", signed=True) or 1


def title_grams(title, max_n=5):
    """Hashes of every contiguous token n-gram of a normalised playlist title."""
    tok = norm(title).split()
    return {h64(" ".join(tok[i:i + n])) for n in range(1, max_n + 1) for i in range(len(tok) - n + 1)}


def main():
    con = duckdb.connect()
    con.execute("SET memory_limit='900MB'; SET threads=3; SET preserve_insertion_order=false")
    n_items = con.sql(f"SELECT count(*) FROM read_parquet('{BASE}/full/song_ids.parquet')").fetchall()[0][0]
    out = {k: np.zeros(n_items, np.int64) for k in ("artist", "album", "song")}
    rdr = con.sql(f"""SELECT d.tid, m.artist_name, m.album_title, m.song_title FROM read_parquet('{DATA}/tracks/tracks_metadata-*.parquet') m
                      JOIN read_parquet('{BASE}/full/song_ids.parquet') d USING (song_id)""").to_arrow_reader(200_000)
    cache = {}
    done = 0
    for b in rdr:
        tids = b.column(0).to_numpy()
        for k, col in (("artist", 1), ("album", 2), ("song", 3)):
            vals = b.column(col).to_pylist()
            arr = out[k]
            for tid, v in zip(tids, vals):
                if v:
                    x = cache.get(v) if k == "artist" else None
                    if x is None:
                        n = norm(v)
                        x = h64(n) if n else 0
                        if k == "artist" and len(cache) < 900_000:
                            cache[v] = x
                    arr[tid] = x
        done += len(tids)
        if done % 2_000_000 < 200_000:
            log(f"{done:,}")
    np.savez(X / "meta" / "name_hash.npz", **out)
    log("written")


if __name__ == "__main__":
    main()
