"""O9: audio embeddings (1,024 d int8), the only modality nobody uses. Modal only.
  python -m explore.audio build     /vol/explore/audio/*.parquet -> /vol/explore/audio_emb.npy (int8 [n_items, 1024], tid rows) + audio_norm.npy
  python -m explore.audio bench     cosine features candidate x visible tracks on the bench rows
"""
import glob
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dc.common import log
from explore.xc import X


def build():
    ids = pq.read_table(X / "meta" / "song_ids.parquet").sort_by("tid")["song_id"].combine_chunks()
    n = len(ids)
    A = np.lib.format.open_memmap(X / "audio_emb.npy", mode="w+", dtype=np.int8, shape=(n, 1024))
    norm = np.zeros(n, np.float32)
    done = 0
    for f in sorted(glob.glob(str(X / "audio" / "*.parquet"))):
        pf = pq.ParquetFile(f)
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g, columns=["song_id", "audio_embedding"])
            emb = t["audio_embedding"].combine_chunks()
            ln = pc.list_value_length(emb).to_numpy(zero_copy_only=False)
            ok = ln == 1024
            tid = pc.fill_null(pc.index_in(t["song_id"], value_set=ids), -1).to_numpy()
            keep = ok & (tid >= 0)
            if not keep.any():
                continue
            vals = emb.filter(pa.array(ok)).flatten().to_numpy(zero_copy_only=False).astype(np.int8).reshape(-1, 1024)
            vals = vals[(tid >= 0)[ok]]
            A[tid[keep]] = vals
            norm[tid[keep]] = np.sqrt((vals.astype(np.float32) ** 2).sum(1))
            done += int(keep.sum())
        log(f"{f.split('/')[-1]}: {done:,} tids so far")
    A.flush()
    np.save(X / "audio_norm.npy", norm)
    log(f"audio matrix written: {(norm > 0).mean():.1%} of tids")


def feats(q, ptr, tid, A, norm):
    """Per candidate row: cosine with the centroid / last / max / mean of the 3 best visible tracks (NaN without audio)."""
    names = ("au_cos_centroid", "au_cos_last", "au_cos_max", "au_cos_top3", "au_cos_min", "au_seed_coh")
    out = {k: np.full(len(tid), np.nan, np.float32) for k in names}
    for i in range(q.n):
        s = q.seeds(i)
        s = s[norm[s] > 0]
        if len(s) == 0:
            continue
        a, e = ptr[i], ptr[i + 1]
        c = tid[a:e]
        has = norm[c] > 0
        if not has.any():
            continue
        S = A[s].astype(np.float32) / norm[s][:, None]
        C = A[c[has]].astype(np.float32) / norm[c[has]][:, None]
        M = C @ S.T
        cen = S.mean(0)
        cen /= max(np.linalg.norm(cen), 1e-9)
        idx = np.where(has)[0] + a
        out["au_cos_centroid"][idx] = C @ cen
        out["au_cos_last"][idx] = M[:, -1]
        out["au_cos_max"][idx] = M.max(1)
        out["au_cos_min"][idx] = M.min(1)
        k = min(3, M.shape[1])
        out["au_cos_top3"][idx] = np.sort(M, axis=1)[:, -k:].mean(1)
        out["au_seed_coh"][a:e] = float((S @ cen).mean())          # how acoustically coherent the visible tracks are
    return out


def bench():
    from explore.bench import Bench
    b = Bench()
    A = np.load(X / "audio_emb.npy")
    norm = np.load(X / "audio_norm.npy")
    log("audio matrix in RAM")
    extra = feats(b.q, b.ptr, b.tid, A, norm)
    del A
    np.savez(X / "bench" / "audio_feats.npz", **extra)
    b.run("audio", extra=extra)
    b.run("audio_nocoh", extra={k: v for k, v in extra.items() if k != "au_seed_coh"})


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else bench()
