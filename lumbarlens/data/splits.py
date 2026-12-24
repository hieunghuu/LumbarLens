"""Frozen patient-level split: test first, then stratified folds over the rest."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def rsna_strata(labels: pd.DataFrame, min_count: int) -> pd.Series:
    """Worst canal grade x any moderate+ foramen x any moderate+ subarticular."""
    worst = labels.groupby("study_id").max(numeric_only=True)
    foramen = (worst[["y_foramen_left", "y_foramen_right"]].max(axis=1) >= 1).astype(int)
    subart = (worst[["y_subart_left", "y_subart_right"]].max(axis=1) >= 1).astype(int)
    strata = worst["y_canal"].astype(str) + "_" + foramen.astype(str) + subart.astype(str)
    return _merge_rare(strata, min_count)


def spider_strata(labels: pd.DataFrame, min_count: int) -> pd.Series:
    """Any Pfirrmann >= 4 x any herniation x any Modic."""
    worst = labels.groupby("study_id").max(numeric_only=True)
    pfirrmann = (worst["y_pfirrmann"] >= 3).astype(int)
    modic = (worst["y_modic"] > 0).astype(int)
    strata = pfirrmann.astype(str) + worst["y_herniation"].astype(str) + modic.astype(str)
    return _merge_rare(strata, min_count)


def _merge_rare(strata: pd.Series, min_count: int) -> pd.Series:
    count = strata.map(strata.value_counts())
    return strata.where(count >= min_count, "rare")


def spider_test_ids(overview: pd.DataFrame) -> set[int]:
    """SPIDER's own validation subset."""
    patient = overview["new_file_name"].str.split("_").str[0].astype(int)
    return set(patient[overview["subset"] == "validation"])


def make_split(strata: pd.Series, n_folds: int, seed: int, test_frac: float | None = None,
               test_ids: set[int] | None = None) -> pd.DataFrame:  # fmt: skip
    """study_id, split (train | test), fold (-1 = test); test drawn by ``test_frac`` or given."""
    ids = strata.index.to_numpy()
    if test_ids is None:
        train_ids, test = train_test_split(ids, test_size=test_frac, random_state=seed, stratify=strata.to_numpy())
    else:
        is_test = strata.index.isin(test_ids)
        train_ids, test = ids[~is_test], ids[is_test]
    folds = pd.Series(-1, index=train_ids)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(splitter.split(train_ids, strata.loc[train_ids], groups=train_ids)):
        folds.iloc[val] = k
    train_table = pd.DataFrame({"study_id": train_ids, "split": "train", "fold": folds.to_numpy()})
    test_table = pd.DataFrame({"study_id": test, "split": "test", "fold": -1})
    return pd.concat([train_table, test_table]).sort_values("study_id", ignore_index=True)


def write_split(split: pd.DataFrame, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"{path} is frozen")
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_parquet(path, index=False)
