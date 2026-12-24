"""Class probabilities: calibration and the binary score of each finding."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
