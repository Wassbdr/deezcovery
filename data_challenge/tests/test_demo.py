"""End to end on synthetic data: demo.sh (generators, features, LightGBM, CSV, format check, score)."""
import os
import re
import subprocess
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "demo.sh"


def test_demo_runs_to_a_valid_csv(tmp_path):
    env = dict(os.environ, DEMO_DIR=str(tmp_path / "work"))
    res = subprocess.run(["bash", str(DEMO)], env=env, capture_output=True, text=True, timeout=900)
    log = res.stdout + res.stderr
    assert res.returncode == 0, log[-4000:]
    assert "OK: demo.csv · 7000 test playlists · 128 control playlists · 356400 rows" in res.stdout
    score = re.search(r'"score": ([0-9.]+)', res.stdout)
    assert score and float(score.group(1)) > 0, log[-2000:]
    assert len((tmp_path / "work" / "data_challenge" / "submissions" / "demo.csv").read_text().splitlines()) == 356401
