"""validate_submission.py on a tiny made-up test input."""
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SRC = Path(__file__).resolve().parents[1]
GOOD = [("p", r, f"t{r}") for r in range(1, 51)]


@pytest.fixture
def validate(tmp_path):
    # the script reads <parent of its folder>/data, so it runs from a copy
    code = tmp_path / "data_challenge"
    code.mkdir()
    for name in ("validate_submission.py", "evaluate.py"):
        shutil.copy(SRC / name, code / name)
    test_dir = tmp_path / "data" / "playlists" / "test-input"
    test_dir.mkdir(parents=True)
    pq.write_table(pa.table({"playlist_id": ["p"], "tracks": [["seed"]]}),
                   test_dir / "playlists_test_input-000000000000.parquet")

    def run(rows):
        csv = tmp_path / "s.csv"
        csv.write_text("playlist_id,rank,track_id\n" + "".join(f"{p},{r},{t}\n" for p, r, t in rows))
        return subprocess.run([sys.executable, str(code / "validate_submission.py"), str(csv)],
                              capture_output=True, text=True)

    return run


def test_valid_submission(validate):
    res = validate(GOOD)
    assert res.returncode == 0, res.stderr
    assert res.stdout.startswith("OK")


@pytest.mark.parametrize("rows", [
    GOOD[:49],                                             # only 49 tracks
    GOOD[:49] + [("p", 50, "t1")],                         # same track twice
    GOOD[:49] + [("p", 49, "t50")],                        # same rank twice
    GOOD[:49] + [("p", 50, "seed")],                       # a visible track proposed
    GOOD + [("unknown", 1, "t1")],                         # unknown playlist
], ids=["too_short", "duplicate_track", "duplicate_rank", "visible_track", "unknown_playlist"])
def test_invalid_submission(validate, rows):
    res = validate(rows)
    assert res.returncode != 0
    assert "INVALID" in res.stderr
