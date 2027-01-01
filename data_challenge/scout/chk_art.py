from pathlib import Path
import numpy as np
a = np.load(Path(__file__).resolve().parents[2] / "data/meta/artist.npy", mmap_mode="r")
print(a.shape, a.dtype, int(a.min()), int(a.max()), int((a < 0).sum()))
