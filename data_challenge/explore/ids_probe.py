"""Are song_id / album_id / artist_id / playlist_id ordered in time? Quick probe (H3-own: temporal rank).
  bash explore/run.sh explore.ids_probe
"""
import duckdb
import numpy as np

from dc.common import BASE, CACHE, DATA, log

con = duckdb.connect()
con.execute("SET memory_limit='800MB'; SET threads=3")
M = f"read_parquet('{DATA}/tracks/tracks_metadata-*.parquet')"
print(con.sql(f"SELECT song_id, album_id, artist_id, lyrics_id, song_title, album_title, artist_name, popularity_rank FROM {M} USING SAMPLE 12").fetchall())
print(con.sql(f"SELECT playlist_id, title, nb_tracks FROM read_parquet('{CACHE}/playlists.parquet') LIMIT 8").fetchall())
print(con.sql(f"SELECT playlist_id, title FROM read_parquet('{DATA}/playlists/test-input/playlists_test_input-000000000000.parquet') LIMIT 5").fetchall())
print(con.sql(f"""SELECT min(length(song_id)), max(length(song_id)), count(*) FILTER (WHERE try_cast(song_id AS BIGINT) IS NOT NULL), count(*),
                  count(*) FILTER (WHERE try_cast(album_id AS BIGINT) IS NOT NULL) FROM {M}""").fetchall())
# known anchors: titles with a year in the album title -> does the id grow with the year?
print(con.sql(f"""WITH y AS (SELECT try_cast(song_id AS BIGINT) sid, try_cast(album_id AS BIGINT) aid,
                         try_cast(regexp_extract(album_title, '(19[5-9][0-9]|20[0-2][0-9])', 1) AS INT) yr FROM {M})
                  SELECT yr, count(*) n, median(sid) med_song, median(aid) med_album, quantile_cont(sid, 0.1) p10, quantile_cont(sid, 0.9) p90
                  FROM y WHERE yr BETWEEN 1990 AND 2026 GROUP BY yr ORDER BY yr""").fetchall())
