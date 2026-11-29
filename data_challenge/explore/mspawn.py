"""Spawn a job on the deployed dc-explore app:  python explore/mspawn.py <name> "<command>" [big]
The current explore/*.py travel with the call (a warm container may still hold an older image)."""
import glob
import io
import sys
import tarfile

import modal

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in sorted(glob.glob("explore/*.py")):
        t.add(f)
kind = sys.argv[3] if len(sys.argv) > 3 else ""
fn = modal.Function.from_name("dc-explore", {"big": "big_job", "gpu": "gpu_job"}.get(kind, "job"))
call = fn.spawn(sys.argv[2], sys.argv[1], buf.getvalue())
print("spawned", sys.argv[1], call.object_id)
