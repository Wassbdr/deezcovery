import numpy as np
a = np.load("/home/wass/track2/Deezer_Hack/data/meta/artist.npy", mmap_mode="r")
print(a.shape, a.dtype, int(a.min()), int(a.max()), int((a < 0).sum()))
