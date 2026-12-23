"""Score the `dev` split of a run with evaluate.py, the organisers' script (used by demo.sh).

Writes dev_inputs.jsonl, dev_targets.jsonl and submissions/dev.csv, then calls evaluate.py on them: the same
files and the same command as for any labelled validation set.
"""
import csv
import json
import subprocess
import sys

from dc.common import Base, Queries, load_hidden, load_run

run = sys.argv[1]
q = Queries("dev")
song = Base("val").song_ids().to_pylist()
hptr, htid = load_hidden(q)
ptr, tid = load_run(run, q)

with open("dev_inputs.jsonl", "w", encoding="utf-8") as inputs, \
        open("dev_targets.jsonl", "w", encoding="utf-8") as targets, \
        open("submissions/dev.csv", "w", encoding="utf-8", newline="") as sub:
    wr = csv.writer(sub, lineterminator="\n")
    wr.writerow(("playlist_id", "rank", "track_id"))
    for i in range(q.n):
        key = f"q{q.qid[i]}"
        seeds = [song[t] for t in q.seeds(i)]
        hidden = [song[t] for t in htid[hptr[i]:hptr[i + 1]]]
        inputs.write(json.dumps({"playlist_id": key, "title": q.titles[i], "tracks": seeds}) + "\n")
        targets.write(json.dumps({"playlist_id": key, "tracks": hidden}) + "\n")
        wr.writerows((key, rank + 1, song[t]) for rank, t in enumerate(tid[ptr[i]:ptr[i + 1]]))

sys.exit(subprocess.call([sys.executable, "evaluate.py", "dev_inputs.jsonl", "dev_targets.jsonl", "submissions/dev.csv"]))
