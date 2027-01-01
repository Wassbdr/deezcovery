from pathlib import Path
import pyarrow.parquet as pq, numpy as np
D = str(Path(__file__).resolve().parents[2] / "data")
for f in ["cache/tracks_dict.parquet","val/dev.parquet","val/dev_hidden.parquet","val/test.parquet"]:
    t=pq.ParquetFile(f"{D}/{f}"); print(f, t.metadata.num_rows, t.schema_arrow)
t=pq.read_table(f"{D}/val/test.parquet").slice(0,3).to_pylist(); print(t)
cfn=np.load(f"{D}/meta/cf_norm.npy",mmap_mode="r"); print("cf_norm", cfn.shape, cfn.dtype, cfn[:5])
cf=np.load(f"{D}/meta/cf.npy",mmap_mode="r"); print("cf", cf.shape, cf.dtype, cf[0,:8])
sc=np.load(f"{D}/meta/cf_scale.npy",mmap_mode="r"); print("scale", sc[:5])
import glob; m=sorted(glob.glob(f"{D}/tracks/tracks_metadata-part-*.parquet")); print(m[:2]); print(pq.ParquetFile(m[0]).schema_arrow)
