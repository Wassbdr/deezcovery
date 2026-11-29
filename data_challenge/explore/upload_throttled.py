"""Upload files to /explore/<remote dir>/ of the team's private Modal volume at a capped rate, so that the venue's
uplink stays usable (an unthrottled upload made every Modal call time out).
  uv run --no-project --with modal python explore/upload_throttled.py <MB per second> <remote dir> <file> [<file> ...]
"""
import os
import sys
import time

import modal


class Throttled:
    def __init__(self, path, rate):
        self.f = open(path, "rb")
        self.rate = rate
        self.t0 = time.time()
        self.sent = 0

    def read(self, n=-1):
        if n is None or n < 0 or n > 1 << 20:
            n = 1 << 20
        b = self.f.read(n)
        self.sent += len(b)
        wait = self.sent / self.rate - (time.time() - self.t0)
        if wait > 0:
            time.sleep(wait)
        return b

    def seek(self, *a):
        r = self.f.seek(*a)
        self.sent = self.f.tell(); self.t0 = time.time() - self.sent / self.rate
        return r

    def tell(self):
        return self.f.tell()

    def close(self):
        self.f.close()

    def __getattr__(self, k):
        return getattr(self.f, k)


rate = float(sys.argv[1]) * 1e6
remote = sys.argv[2].strip("/")
vol = modal.Volume.from_name("deezcovery-dc")
for path in sys.argv[3:]:
    name = os.path.basename(path)
    t = time.time()
    with vol.batch_upload(force=True) as batch:
        batch.put_file(Throttled(path, rate), f"/explore/{remote}/{name}")
    print(f"{name}: {os.path.getsize(path) / 1e6:.0f} MB in {time.time() - t:.0f} s", flush=True)
