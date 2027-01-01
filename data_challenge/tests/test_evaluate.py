"""The metric: evaluate.py (the organisers' script) and its copy used by the harness (dc.common)."""
from math import log2

import numpy as np

import evaluate
from dc.common import hm, per_query


def test_hand_computed_score(tmp_path):
    # one playlist, two hidden tracks, found at ranks 1 and 3
    top = ["a", "x", "b"] + [f"y{i}" for i in range(47)]
    csv = tmp_path / "s.csv"
    csv.write_text("playlist_id,rank,track_id\n" + "".join(f"p,{r},{t}\n" for r, t in enumerate(top, 1)))
    seeds, targets, _ = evaluate.evaluation_data(
        [{"playlist_id": "p", "tracks": ["s"]}], [{"playlist_id": "p", "tracks": ["a", "b"]}])
    _, _, ndcg, recall = evaluate.score_predictions(csv, {"p": (seeds["p"], targets["p"], False)})

    expected_ndcg = (1 + 1 / log2(4)) / (1 + 1 / log2(3))
    assert np.isclose(ndcg, expected_ndcg)
    assert recall == 1.0
    assert np.isclose(evaluate.harmonic_mean(ndcg, recall), 2 * expected_ndcg / (expected_ndcg + 1))


def test_harness_agrees_with_evaluate(tmp_path):
    rng = np.random.default_rng(0)
    tops = [rng.permutation(200)[:50] for _ in range(20)]
    hidden = [rng.permutation(200)[: rng.integers(1, 90)] for _ in range(20)]
    ptr = np.arange(21) * 50
    hptr = np.concatenate([[0], np.cumsum([len(h) for h in hidden])])
    ndcg, recall = per_query(ptr, np.concatenate(tops), hptr, np.concatenate(hidden))

    csv = tmp_path / "s.csv"
    csv.write_text("playlist_id,rank,track_id\n" + "".join(
        f"p{i},{r},t{t}\n" for i, top in enumerate(tops) for r, t in enumerate(top, 1)))
    playlists = {f"p{i}": (set(), {f"t{t}" for t in h}, False) for i, h in enumerate(hidden)}
    _, _, off_ndcg, off_recall = evaluate.score_predictions(csv, playlists)

    assert np.isclose(ndcg.mean(), off_ndcg)
    assert np.isclose(recall.mean(), off_recall)
    assert np.isclose(hm(ndcg.mean(), recall.mean()), evaluate.harmonic_mean(off_ndcg, off_recall))
