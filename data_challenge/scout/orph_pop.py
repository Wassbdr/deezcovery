"""S1 step (b): who are the metadata 'orphans'? Excludes control files explicitly."""
from pathlib import Path
import duckdb
D = str(Path(__file__).resolve().parents[2] / "data")
con = duckdb.connect(); con.sql("SET memory_limit='2GB'; SET threads=4")
con.sql(f"CREATE TABLE md AS SELECT song_id, artist_id, album_id, popularity_rank pr, len(collaborative_embedding)>0 has_cf, lyrics_id IS NOT NULL has_ly FROM read_parquet('{D}/tracks/tracks_metadata-part-*.parquet')")
con.sql(f"CREATE TABLE tr AS SELECT song_id FROM read_parquet('{D}/cache/tracks_dict.parquet')")
con.sql(f"CREATE TABLE tv AS SELECT DISTINCT unnest(tracks) song_id FROM read_parquet('{D}/playlists/test-input/playlists_test_input-0*.parquet')")
import glob
ctl = glob.glob(f"{D}/playlists/**/*controls*.parquet", recursive=True); print(ctl)
con.sql("CREATE TABLE ct (song_id VARCHAR)")
for f in ctl: con.sql(f"INSERT INTO ct SELECT DISTINCT unnest(tracks) FROM read_parquet('{f}')")
print("control tracks", con.sql("SELECT count(DISTINCT song_id) FROM ct").fetchall())
con.sql("CREATE TABLE orph AS SELECT * FROM md WHERE song_id NOT IN (SELECT song_id FROM tr) AND song_id NOT IN (SELECT song_id FROM tv)")
print("orphans (not train, not test visible):", con.sql("SELECT count(*), count(*) FILTER (WHERE song_id IN (SELECT song_id FROM ct)) in_controls FROM orph").fetchall())
con.sql("CREATE TABLE o2 AS SELECT * FROM orph WHERE song_id NOT IN (SELECT song_id FROM ct)")
print("orphans outside controls: n, has_cf, has_lyrics, median poprank")
print(con.sql("SELECT count(*), avg(has_cf::INT), avg(has_ly::INT), median(pr) FROM o2").fetchall())
print("test-visible unknown to train: n, has_cf, has_lyrics, median poprank")
print(con.sql("SELECT count(*), avg(has_cf::INT), avg(has_ly::INT), median(pr) FROM md WHERE song_id IN (SELECT song_id FROM tv) AND song_id NOT IN (SELECT song_id FROM tr)").fetchall())
print("train tracks seen once: has_cf, median poprank")
print(con.sql(f"SELECT avg(has_cf::INT), median(pr) FROM md JOIN read_parquet('{D}/cache/tracks_dict.parquet') d USING (song_id) WHERE d.freq=1").fetchall())
# artist shared with a test-visible track: orphans vs train singletons
con.sql("CREATE TABLE tva AS SELECT DISTINCT artist_id FROM md WHERE song_id IN (SELECT song_id FROM tv)")
print("share with an artist of a test-visible track: orphans, train freq-1 tracks")
print(con.sql("SELECT avg((artist_id IN (SELECT artist_id FROM tva))::INT) FROM o2").fetchall(),
      con.sql(f"SELECT avg((artist_id IN (SELECT artist_id FROM tva))::INT) FROM md JOIN read_parquet('{D}/cache/tracks_dict.parquet') d USING (song_id) WHERE d.freq=1").fetchall())
# do orphans' albums/artists have other tracks in train? (albums fully absent => catalogue added from elsewhere)
print("orphans whose album has a train track; whose artist has a train track")
con.sql("CREATE TABLE tra AS SELECT DISTINCT album_id, artist_id FROM md WHERE song_id IN (SELECT song_id FROM tr)")
print(con.sql("SELECT avg((album_id IN (SELECT album_id FROM tra))::INT), avg((artist_id IN (SELECT artist_id FROM tra))::INT) FROM o2").fetchall())
