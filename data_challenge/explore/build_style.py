"""Style attributes of every track, from the text metadata (local, streaming):
  data/explore/meta/style.npz
    vtype  uint16 bit flags from song_title / album_title:
           1 live · 2 remaster · 4 remix · 8 edit/radio · 16 acoustic/unplugged · 32 deluxe/bonus/expanded/anniversary ·
           64 compilation-like album title (best of, greatest hits, hits, collection, essential, anthology, vol., various,
           années/anos/years/90s..., playlist, top, now, soundtrack/ost/bande originale) · 128 instrumental/karaoke/cover/
           tribute · 256 feat. · 512 single-like (album title == song title) · 1024 sped up / slowed / nightcore
    lang   int8 language of the lyrics extract by stop-word vote (0 unknown, 1 en, 2 fr, 3 es, 4 pt, 5 de, 6 it), then
           propagated to the artist's other tracks when >= 70 % of the artist's detected tracks agree
  bash explore/run.sh explore.build_style
"""
import re

import duckdb
import numpy as np

from dc.common import BASE, DATA, log
from explore.xc import X

PAT = [
    (1, r"\blive\b|en vivo|ao vivo|en directo|en concert|\bconcert\b|unplugged live"),
    (2, r"remaster"),
    (4, r"\bremix\b|\brmx\b|\bmix\b"),
    (8, r"\bedit\b|radio version|single version|version radio"),
    (16, r"acoustic|acoustique|ac[uú]stic|unplugged"),
    (32, r"deluxe|bonus|expanded|anniversary|anniversaire|special edition|[ée]dition"),
    (128, r"instrumental|karaoke|karaok[eé]|\bcover\b|tribute|in the style of|originally performed"),
    (256, r"\bfeat\b|\bft\b|featuring"),
    (1024, r"sped up|slowed|nightcore|reverb"),
]
PAT = [(b, re.compile(p, re.I)) for b, p in PAT]
COMP = re.compile(r"best of|greatest|\bhits\b|collection|essential|anthology|\bvol\b|volume|various|ann[ée]es|\banos\b|years|"
                  r"\b[0-9]0s\b|\b[0-9]0er\b|playlist|\btop\b|\bnow\b|soundtrack|\bost\b|bande originale|compilation|"
                  r"ultimate|classics|platinum|gold|[ée]xitos|sucessos|le meilleur|the very best|definitive", re.I)
STOP = {
    1: "the and you that with for this your not are was but have all what when just like know love don't i'm it's".split(),
    2: "les des une est que pas dans pour qui sur mais mon moi toi nous vous avec tout elle j'ai c'est suis".split(),
    3: "que los las una por con para pero como más cuando porque esta soy eres mis tus quiero corazón".split(),
    4: "não você uma com para mais meu minha quando porque está isso seu sua nós tudo vou coração".split(),
    5: "und ich nicht das der die ist ein mit auf mich dich wir sie aber wenn nur noch mein dein".split(),
    6: "che non per una sono con più come quando anche mio tuo questa cuore perché della nel sei".split(),
}
WORD = re.compile(r"[\w']+")


def lang_of(text):
    ws = WORD.findall(text.lower())
    if len(ws) < 8:
        return 0
    best, score = 0, 0
    s = set()
    cnt = {}
    for w in ws:
        cnt[w] = cnt.get(w, 0) + 1
    for l, words in STOP.items():
        v = sum(cnt.get(w, 0) for w in words)
        if v > score:
            best, score = l, v
    return best if score >= max(3, 0.06 * len(ws)) else 0


def main():
    con = duckdb.connect()
    con.execute("SET memory_limit='800MB'; SET threads=3; SET preserve_insertion_order=false")
    n = con.sql(f"SELECT count(*) FROM read_parquet('{BASE}/full/song_ids.parquet')").fetchall()[0][0]
    vtype = np.zeros(n, np.uint16)
    lang = np.zeros(n, np.int8)
    rdr = con.sql(f"""SELECT d.tid, m.song_title, m.album_title, m.lyrics_extract FROM read_parquet('{DATA}/tracks/tracks_metadata-*.parquet') m
                      JOIN read_parquet('{BASE}/full/song_ids.parquet') d USING (song_id)""").to_arrow_reader(100_000)
    done = 0
    for b in rdr:
        tids = b.column(0).to_numpy()
        st, at, ly = b.column(1).to_pylist(), b.column(2).to_pylist(), b.column(3).to_pylist()
        for tid, s, a, l in zip(tids, st, at, ly):
            s, a = s or "", a or ""
            both = s + " | " + a
            v = 0
            for bit, p in PAT:
                if p.search(both):
                    v |= bit
            if COMP.search(a):
                v |= 64
            if s and s.lower() == a.lower():
                v |= 512
            vtype[tid] = v
            if l:
                lang[tid] = lang_of(l)
        done += len(tids)
        if done % 1_000_000 < 100_000:
            log(f"{done:,}")
    artist = np.load(DATA / "meta" / "artist.npy")
    det = (lang > 0) & (artist >= 0)
    na = artist.max() + 1
    counts = np.zeros((na, 7), np.int32)
    np.add.at(counts, (artist[det], lang[det]), 1)
    tot = counts.sum(1)
    top = counts.argmax(1)
    sure = (tot >= 1) & (counts.max(1) >= 0.7 * tot)
    fill = (lang == 0) & (artist >= 0)
    lang[fill] = np.where(sure[artist[fill]], top[artist[fill]], 0)
    np.savez(X / "meta" / "style.npz", vtype=vtype, lang=lang)
    log("flags: " + ", ".join(f"{b}: {np.mean(vtype & b > 0):.3f}" for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)))
    log("languages: " + ", ".join(f"{l}: {np.mean(lang == l):.3f}" for l in range(7)) + f" (detected from lyrics: {det.mean():.3f})")


if __name__ == "__main__":
    main()
