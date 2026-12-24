"""Class probabilities: calibration, the binary score of each finding and its AUROC."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lumbarlens.findings import N_CLASSES, POSITIVE_FROM

P_COLS = [f"p_{i}" for i in range(max(N_CLASSES.values()))]
EPS = 1e-12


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
