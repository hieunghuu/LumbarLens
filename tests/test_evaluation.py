"""Metrics, localizer errors and run lookup on small hand-made cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lumbarlens.localizer_metrics import score_points, summarize
from lumbarlens.metrics import P_COLS, compare_runs, holm, sensitivity_thresholds
from lumbarlens.runs import Source, finished_folds, parse_replacements


def predictions(scores: list[float], labels: list[int]) -> pd.DataFrame:
    """Listhesis rows, one study each."""
    rows = []
    for i, (score, label) in enumerate(zip(scores, labels, strict=True)):
        row = {"dataset": "spider", "study_id": i, "level": "l4_l5", "head": "listhesis", "side": "", "label": label}
        rows.append({**row, **dict.fromkeys(P_COLS, np.nan), "p_0": 1 - score, "p_1": score})
    return pd.DataFrame(rows)


def test_threshold_is_the_highest_that_reaches_the_sensitivity():
    positives = [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.1]
    preds = predictions([*positives, 0.2, 0.05], [1] * 10 + [0, 0])
    assert sensitivity_thresholds(preds)["listhesis"]["sens90"] == pytest.approx(0.3)


def test_compare_ignores_unknown_labels_and_finds_no_difference_with_itself():
    preds = predictions([0.9, 0.2, 0.8, 0.4, 0.6], [1, 0, 1, 0, -1])
    row = compare_runs(preds, preds, n_boot=50, seed=0)[0]
    assert row["n_units"] == 4
    assert row["difference"] == 0
    assert row["p_value"] == 1


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_point_on_another_series_is_a_slice_miss():
    series = pd.DataFrame({"study_id": 1, "series_id": [10, 11], "slice_spacing": 4.0, "pixel_spacing_row": 1.0,
                           "pixel_spacing_col": 1.0})  # fmt: skip
    slices = pd.DataFrame({"study_id": 1, "series_id": [10, 11], "sorted_index": 0, "origin_x": 0.0, "origin_y": 0.0,
                           "origin_z": 0.0, "normal_x": 1.0, "normal_y": 0.0, "normal_z": 0.0})  # fmt: skip
    tokens = ["canal_none_l1_l2", "canal_none_l2_l3"]
    truth = pd.DataFrame({"study_id": 1, "token_id": tokens, "series_id": 10, "z": 0, "x": 0.0, "y": 0.0,
                          "lps_x": 0.0, "lps_y": 0.0, "lps_z": [30.0, 0.0]})  # fmt: skip
    points = pd.DataFrame({"study_id": 1, "token_id": tokens, "series_id": [10, 11], "slice": 0, "x_can": 0.0,
                           "y_can": 0.0, "lps_x": 0.0, "lps_y": 3.0, "lps_z": [30.0, 0.0], "slice_conf": 1.0,
                           "kpt_conf": 1.0})  # fmt: skip
    result = summarize(score_points(points, truth, series, slices))["canal"]
    assert result["slice_within_1"] == 0.5
    assert result["plane_within_1"] == 1
    assert result["error_mm_median"] == 3
    assert result["level_correct"] == 1


def test_only_folds_trained_to_the_end_count(tmp_path):
    for name in ("fold0.pt", "fold1.pt", "last_fold1.pt"):
        (tmp_path / name).touch()
    assert finished_folds({"llens_ax": Source(tmp_path, None)}, 5) == [0]
    with pytest.raises(ValueError, match="--use"):
        parse_replacements(["llens_axx=runs/exp"])
