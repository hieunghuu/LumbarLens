"""Metrics of the findings: calibration, AUROC, thresholds, study-level bootstrap, paired comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score, roc_curve

from lumbarlens.findings import HEAD_DATASET, HEADS, N_CLASSES, POSITIVE_FROM

P_COLS = [f"p_{i}" for i in range(max(N_CLASSES.values()))]
EPS = 1e-12
T_RANGE = (0.05, 20.0)
UNIT_KEYS = ["dataset", "study_id", "level", "head", "side"]
SENS_TARGETS = {"sens85": 0.85, "sens90": 0.90, "sens95": 0.95}


def calibrated_p(log_p: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(log p / T)."""
    scaled = log_p / temperature
    e = np.exp(scaled - scaled.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def calibrate_rows(preds: pd.DataFrame, temperatures: dict[str, float]) -> pd.DataFrame:
    """Copy of ``preds`` with each head calibrated by its temperature."""
    out = preds.copy()
    for head, rows in preds.groupby("head"):
        columns = P_COLS[: N_CLASSES[head]]
        log_p = np.log(rows[columns].to_numpy(float) + EPS)
        out.loc[rows.index, columns] = calibrated_p(log_p, float(temperatures[head]))
    return out


def positive_score(p: np.ndarray, head: str) -> np.ndarray:
    """P(positive) from class probabilities [n, C]."""
    return p[:, POSITIVE_FROM[head] :].sum(1)


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    """NaN when only one class is present."""
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def head_auroc(rows: pd.DataFrame, head: str) -> float:
    known = rows[rows["label"] >= 0]
    y = (known["label"].to_numpy() >= POSITIVE_FROM[head]).astype(int)
    p = known[P_COLS[: N_CLASSES[head]]].to_numpy(float)
    return auroc(y, positive_score(p, head))


def head_nll(rows: pd.DataFrame, head: str) -> float:
    known = rows[rows["label"] >= 0]
    if known.empty:
        return float("nan")
    p = known[P_COLS[: N_CLASSES[head]]].to_numpy(float)
    y = known["label"].to_numpy()
    return float(-np.log(p[np.arange(len(y)), y] + EPS).mean())


def selection_score(preds: pd.DataFrame) -> tuple[tuple[float, float], dict]:
    """Checkpoint selection: mean AUROC over heads, then lowest mean NLL."""
    aurocs = {}
    nlls = []
    for head, rows in preds.groupby("head"):
        aurocs[head] = head_auroc(rows, head)
        nlls.append(head_nll(rows, head))
    values = np.array(list(aurocs.values()))
    mean_auroc = float(np.nanmean(values)) if np.isfinite(values).any() else -np.inf
    mean_nll = float(np.nanmean(nlls)) if np.isfinite(nlls).any() else np.inf
    logs = {"val_auroc_mean": mean_auroc, "val_nll_mean": mean_nll}
    for head, value in aurocs.items():
        logs[f"val_auroc_{head}"] = value
    return (mean_auroc, -mean_nll), logs


# ---------------------------------------------------------------- calibration and thresholds


def binary_target(rows: pd.DataFrame, head: str) -> tuple[np.ndarray, np.ndarray]:
    """(y, P(positive)) of rows with a known label."""
    y = (rows["label"].to_numpy() >= POSITIVE_FROM[head]).astype(int)
    p = rows[P_COLS[: N_CLASSES[head]]].to_numpy(float)
    return y, positive_score(p, head)


def fit_temperature(rows: pd.DataFrame, head: str) -> float:
    """T with the lowest NLL on the known labels of one head."""
    known = rows[rows["label"] >= 0]
    y = known["label"].to_numpy()
    log_p = np.log(known[P_COLS[: N_CLASSES[head]]].to_numpy(float) + EPS)

    def nll(temperature: float) -> float:
        p = calibrated_p(log_p, temperature)
        return float(-np.log(p[np.arange(len(y)), y] + EPS).mean())

    return float(minimize_scalar(nll, bounds=T_RANGE, method="bounded").x)


def fit_temperatures(preds: pd.DataFrame) -> dict[str, float]:
    return {head: fit_temperature(rows, head) for head, rows in preds.groupby("head")}


def cross_fit_calibration(preds: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Each fold calibrated with temperatures from the other folds; (calibrated rows, fold -> temperatures)."""
    folds = sorted(int(k) for k in preds["fold"].unique())
    if len(folds) < 2:
        raise ValueError(f"calibration needs at least two folds, got {folds}")
    parts = []
    temperatures = {}
    for k in folds:
        temperatures[k] = fit_temperatures(preds[preds["fold"] != k])
        parts.append(calibrate_rows(preds[preds["fold"] == k], temperatures[k]))
    return pd.concat(parts).loc[preds.index], temperatures


def sensitivity_thresholds(calibrated: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per head: the highest threshold that reaches each target sensitivity."""
    thresholds = {}
    for head, rows in calibrated.groupby("head"):
        y, score = binary_target(rows[rows["label"] >= 0], head)
        _, sensitivity, cuts = roc_curve(y, score)
        cuts = np.clip(cuts, 0.0, 1.0)  # the first cut is inf
        thresholds[head] = {}
        for name, target in SENS_TARGETS.items():
            first = np.flatnonzero(sensitivity >= target)[0]
            thresholds[head][name] = float(cuts[first])
    return thresholds


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int) -> float:
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        selected = bins == b
        if selected.any():
            ece += selected.mean() * abs(p[selected].mean() - y[selected].mean())
    return float(ece)


# ---------------------------------------------------------------- study-level bootstrap


def study_matrix(rows: pd.DataFrame, values: np.ndarray, fill: float) -> np.ndarray:
    """[studies, level x side]: one value per row of ``rows``, ``fill`` where a unit is missing."""
    studies = rows["dataset"].astype(str) + ":" + rows["study_id"].astype(str)
    units = rows["level"].astype(str) + ":" + rows["side"].astype(str)
    study_index, study_names = pd.factorize(studies, sort=True)
    unit_index, unit_names = pd.factorize(units, sort=True)
    matrix = np.full((len(study_names), len(unit_names)), fill, dtype=float)
    matrix[study_index, unit_index] = values
    return matrix


def pooled_auroc(y: np.ndarray, p: np.ndarray) -> float:
    known = y >= 0
    return auroc(y[known], p[known])


def bootstrap(stat, arrays: tuple[np.ndarray, ...], n_boot: int, seed: int) -> np.ndarray:
    """``stat(*arrays)`` on studies drawn with replacement; undefined resamples are dropped."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    values = []
    for _ in range(n_boot):
        drawn = rng.integers(0, n, size=n)
        values.append(stat(*(a[drawn] for a in arrays)))
    values = np.array(values, dtype=float)
    return values[np.isfinite(values)]


def interval(values: np.ndarray) -> tuple[float, float]:
    """Percentile 95% interval."""
    if not len(values):
        return float("nan"), float("nan")
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


# ---------------------------------------------------------------- one run


def head_metrics(raw: pd.DataFrame, calibrated: pd.DataFrame, head: str, n_boot: int, seed: int, ece_bins: int) -> dict:
    """Metrics of one head; ranking metrics use the raw probabilities."""
    raw = raw[raw["label"] >= 0]
    calibrated = calibrated.loc[raw.index]
    y, score = binary_target(raw, head)
    _, score_calibrated = binary_target(calibrated, head)
    arrays = (study_matrix(raw, y, -1), study_matrix(raw, score, 0))
    low, high = interval(bootstrap(pooled_auroc, arrays, n_boot, seed))
    row = {
        "head": head,
        "dataset": HEAD_DATASET[head],
        "n_studies": int(raw["study_id"].nunique()),
        "n_units": len(raw),
        "n_evidence_missing": int(raw["evidence_missing"].sum()),
        "prevalence": float(y.mean()),
        "auroc": auroc(y, score),
        "auroc_ci": [low, high],
        "auprc": float(average_precision_score(y, score)) if y.any() else float("nan"),
        "nll_raw": head_nll(raw, head),
        "nll_calibrated": head_nll(calibrated, head),
        "ece_calibrated": expected_calibration_error(y, score_calibrated, ece_bins),
    }
    if head == "pfirrmann":
        grade = raw["label"].to_numpy()
        predicted = calibrated[P_COLS[: N_CLASSES[head]]].to_numpy(float).argmax(1)
        row["qwk"] = float(cohen_kappa_score(grade, predicted, weights="quadratic"))
        row["mae"] = float(np.abs(grade - predicted).mean())
    return row


def operating_points(calibrated: pd.DataFrame, head: str, thresholds: dict, n_boot: int, seed: int) -> list[dict]:
    """Sensitivity and specificity of one head at its frozen thresholds."""
    known = calibrated[calibrated["label"] >= 0]
    y, score = binary_target(known, head)
    rows = []
    for name, threshold in thresholds.items():
        called = study_matrix(known, score >= threshold, 0)
        row = {"head": head, "target": name, "threshold": threshold, "n_positive": int(y.sum()),
               "n_negative": int((y == 0).sum())}  # fmt: skip
        for metric, truth, wanted in (("sensitivity", 1, 1), ("specificity", 0, 0)):

            def rate(y_matrix, call_matrix, truth=truth, wanted=wanted):
                calls = call_matrix[y_matrix == truth]
                return (calls == wanted).mean() if len(calls) else float("nan")

            arrays = (study_matrix(known, y, -1), called)
            row[metric] = float(rate(*arrays))
            row[f"{metric}_ci"] = list(interval(bootstrap(rate, arrays, n_boot, seed)))
        rows.append(row)
    return rows


# ---------------------------------------------------------------- two runs


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values."""
    n = len(p_values)
    adjusted = [0.0] * n
    largest = 0.0
    for rank, i in enumerate(np.argsort(p_values)):
        largest = max(largest, min(1.0, (n - rank) * p_values[i]))
        adjusted[i] = largest
    return adjusted


def compare_runs(preds_a: pd.DataFrame, preds_b: pd.DataFrame, n_boot: int, seed: int) -> list[dict]:
    """AUROC A - B per head on the units both runs predict; the same resampled studies for both."""
    merged = preds_a.merge(preds_b, on=UNIT_KEYS, suffixes=("_a", "_b"))
    if (merged["label_a"] != merged["label_b"]).any():
        raise ValueError("the two runs have different labels")
    merged = merged[merged["label_a"] >= 0]
    rows = []
    for head in HEADS:
        units = merged[merged["head"] == head]
        if units.empty:
            continue
        y = (units["label_a"].to_numpy() >= POSITIVE_FROM[head]).astype(int)
        columns = P_COLS[: N_CLASSES[head]]
        score_a = positive_score(units[[f"{c}_a" for c in columns]].to_numpy(float), head)
        score_b = positive_score(units[[f"{c}_b" for c in columns]].to_numpy(float), head)
        arrays = (study_matrix(units, y, -1), study_matrix(units, score_a, 0), study_matrix(units, score_b, 0))

        def difference(y, a, b):
            return pooled_auroc(y, a) - pooled_auroc(y, b)

        differences = bootstrap(difference, arrays, n_boot, seed)
        low, high = interval(differences)
        p_value = min(1.0, 2 * min((differences <= 0).mean(), (differences >= 0).mean()))
        rows.append(
            {
                "head": head,
                "n_studies": int(units["study_id"].nunique()),
                "n_units": len(units),
                "auroc_a": auroc(y, score_a),
                "auroc_b": auroc(y, score_b),
                "difference": difference(*arrays),
                "difference_ci": [low, high],
                "p_value": float(p_value),
            }
        )
    for row, p in zip(rows, holm([row["p_value"] for row in rows]), strict=True):
        row["p_holm"] = p
    return rows
