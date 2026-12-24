"""Localizer points against the annotated points."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lumbarlens.findings import GROUP_ROLE, KEYPOINT_LOCALIZER, SLICE_LOCALIZER, TOKEN_BY_ID
from lumbarlens.geometry import distance_to_plane

LPS = ["lps_x", "lps_y", "lps_z"]
KEYS = ["study_id", "token_id"]
PLANE_WITHIN_1 = 1.5  # slice spacings: the point's own slice is at most one away


def score_points(points: pd.DataFrame, truth: pd.DataFrame, series: pd.DataFrame, slices: pd.DataFrame,
                 on_true_slice: pd.DataFrame | None = None) -> pd.DataFrame:  # fmt: skip
    """One row per annotated point.

    slice_error: slices, same series only. plane_error: distance to the predicted slice in slice spacings, any
    series. error_mm: 3D. inplane_mm: keypoint predicted on the annotated slice (needs ``on_true_slice``).
    level_ok: the prediction is closest to the annotation of its own level.
    """
    spacing = series[["study_id", "series_id", "pixel_spacing_row", "pixel_spacing_col"]]
    truth = truth.merge(spacing, on=["study_id", "series_id"])
    truth = truth[[*KEYS, "series_id", "z", "x", "y", *LPS, "pixel_spacing_row", "pixel_spacing_col"]]
    scored = truth.merge(points, on=KEYS, how="left", suffixes=("_true", ""))
    true_lps = scored[[f"{c}_true" for c in LPS]].to_numpy(float)
    scored["group"] = [TOKEN_BY_ID[token_id].group for token_id in scored["token_id"]]
    scored["located"] = scored["lps_x"].notna()
    same_series = scored["series_id"].eq(scored["series_id_true"]).fillna(False).astype(bool)
    scored["slice_error"] = (scored["slice"] - scored["z"]).abs().where(same_series)
    scored["plane_error"] = _plane_error(scored, true_lps, series, slices)
    scored["error_mm"] = np.linalg.norm(scored[LPS].to_numpy(float) - true_lps, axis=1)
    scored["inplane_mm"] = np.nan
    if on_true_slice is not None:
        scored = scored.merge(on_true_slice, on=KEYS, how="left")
        dx = (scored["x_on_slice"] - scored["x"]) * scored["pixel_spacing_col"]
        dy = (scored["y_on_slice"] - scored["y"]) * scored["pixel_spacing_row"]
        scored["inplane_mm"] = np.hypot(dx, dy)
    scored["level_ok"] = _closest_to_own_level(scored, true_lps)
    return scored


def _plane_error(scored: pd.DataFrame, true_lps: np.ndarray, series: pd.DataFrame, slices: pd.DataFrame):
    predicted = scored[["study_id", "series_id", "slice"]].astype({"series_id": float, "slice": float})
    planes = slices.merge(series[["study_id", "series_id", "slice_spacing"]], on=["study_id", "series_id"])
    planes = planes.rename(columns={"sorted_index": "slice"}).astype({"series_id": float, "slice": float})
    planes = predicted.merge(planes, on=["study_id", "series_id", "slice"], how="left", validate="many_to_one")
    origins = planes[["origin_x", "origin_y", "origin_z"]].to_numpy(float)
    normals = planes[["normal_x", "normal_y", "normal_z"]].to_numpy(float)
    return distance_to_plane(origins, normals, true_lps) / planes["slice_spacing"].to_numpy(float)


def _closest_to_own_level(scored: pd.DataFrame, true_lps: np.ndarray) -> list:
    """Per row True / False, NaN when not located; compares levels of the same site only."""
    sites = [f"{TOKEN_BY_ID[t].group}_{TOKEN_BY_ID[t].side}" for t in scored["token_id"]]
    predicted = scored[LPS].to_numpy(float)
    result = np.full(len(scored), np.nan, dtype=object)
    row_numbers = pd.Series(np.arange(len(scored)))
    for _, rows in row_numbers.groupby([scored["study_id"].to_numpy(), np.array(sites)]):
        rows = rows.to_numpy()
        for i in rows:
            if np.isnan(predicted[i, 0]):
                continue
            distances = np.linalg.norm(true_lps[rows] - predicted[i], axis=1)
            result[i] = bool(rows[np.argmin(distances)] == i)
    return list(result)


def summarize(scored: pd.DataFrame) -> dict[str, dict]:
    """Per group; a missing point or another series counts as a miss in every share."""
    out = {}
    for group, rows in scored.groupby("group"):
        level_ok = rows["level_ok"].dropna().astype(bool)
        out[group] = {
            "n_points": len(rows),
            "located": float(rows["located"].mean()),
            "slice_exact": float((rows["slice_error"] == 0).mean()),
            "slice_within_1": float((rows["slice_error"] <= 1).mean()),
            "plane_within_1": float((rows["plane_error"] <= PLANE_WITHIN_1).mean()),
            "inplane_mm_median": float(rows["inplane_mm"].median()),
            "inplane_mm_p90": float(rows["inplane_mm"].quantile(0.9)),
            "error_mm_median": float(rows["error_mm"].median()),
            "error_mm_p90": float(rows["error_mm"].quantile(0.9)),
            "within_5mm": float((rows["error_mm"] <= 5).mean()),
            "within_10mm": float((rows["error_mm"] <= 10).mean()),
            "level_correct": float(level_ok.mean()),
        }
    return out


def confidence_thresholds(scored: pd.DataFrame, quantile: float, correct_mm: float) -> dict[str, float]:
    """Localizer name -> tau: low quantile of the confidence of its correct points."""
    tau = {}
    for group, rows in scored.groupby("group"):
        role = GROUP_ROLE[group]
        if role in SLICE_LOCALIZER:
            confidence = rows.loc[rows["slice_error"] <= 1, "slice_conf"]
            tau[SLICE_LOCALIZER[role]] = float(confidence.quantile(quantile))
        confidence = rows.loc[rows["error_mm"] <= correct_mm, "kpt_conf"]
        tau[KEYPOINT_LOCALIZER[role]] = float(confidence.quantile(quantile))
    return tau
