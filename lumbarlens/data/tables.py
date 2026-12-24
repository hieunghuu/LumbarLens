"""Reads what prepare_data.py wrote: series, labels, points and the frozen split of one dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from lumbarlens.data.crops import KEYS, complete_labels, crop_table, label_columns

DATASETS = ("rsna", "spider")
TABLES = ("series", "slices", "labels", "points")


def table_path(cfg, dataset: str, name: str) -> Path:
    return Path(cfg.tables_root) / f"{dataset}_{name}.parquet"


def split_path(cfg, dataset: str) -> Path:
    return Path(cfg.splits_root) / f"{dataset}_v1.parquet"


def cache_dir(cfg, dataset: str) -> Path:
    return (Path(cfg.cache_root) / dataset).resolve()


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run prepare_data.py")
    return pd.read_parquet(path)


def split_hash(cfg, dataset: str) -> str:
    split = read_table(split_path(cfg, dataset)).sort_values("study_id")
    return hashlib.sha256(split.to_csv(index=False).encode()).hexdigest()


def dev_folds(cfg, dataset: str) -> pd.Series:
    """study_id -> fold, training studies only."""
    split = read_table(split_path(cfg, dataset))
    return split[split["split"] == "train"].set_index("study_id")["fold"]


def usable_points(cfg, dataset: str, study_ids) -> pd.DataFrame:
    """Annotated points on a usable series of the right role, first of duplicates, with absolute cache_path."""
    points = read_table(table_path(cfg, dataset, "points"))
    series = read_table(table_path(cfg, dataset, "series"))
    points = points[points["study_id"].isin(study_ids) & points["x"].notna()]
    points = points[~points["flags"].str.contains("role_mismatch")]
    points = points.drop_duplicates(["study_id", "token_id"])
    points = points.merge(series[["study_id", "series_id", "cache_path"]], on=["study_id", "series_id"])
    cache = cache_dir(cfg, dataset)
    points["cache_path"] = [str(cache / path) for path in points["cache_path"]]
    return points.astype({"z": int})


def level_units(cfg, dataset: str, study_ids) -> pd.DataFrame:
    """One row per disc level with the label of every head, -1 = unknown."""
    labels = read_table(table_path(cfg, dataset, "labels"))
    units = labels[labels["study_id"].isin(study_ids)].copy()
    units.insert(0, "dataset", dataset)
    return complete_labels(units)[[*KEYS, *label_columns()]].sort_values(["study_id", "level"], ignore_index=True)


def level_tables(cfg, dataset: str, study_ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(units, crops): labels per level and crops at the annotated points."""
    series = read_table(table_path(cfg, dataset, "series"))
    crops = crop_table(dataset, usable_points(cfg, dataset, study_ids), series, cache_dir(cfg, dataset))
    return level_units(cfg, dataset, study_ids), crops


def sqrt_repeat(n_first: int, n_extra: int) -> int:
    """How often to repeat a smaller dataset so its share follows the square root of its size."""
    return max(1, round(np.sqrt(n_first / max(n_extra, 1))))


def classifier_fold(tables: dict[str, tuple], fold_of: dict[str, pd.Series], k: int):
    """(training units, validation units) of fold k; ``tables`` from ``level_tables`` per dataset."""
    train = []
    val = []
    for dataset, (units, crops) in tables.items():
        in_fold = units["study_id"].map(fold_of[dataset]) == k
        val.append(units[in_fold])
        with_crop = units[~in_fold].merge(crops[KEYS].drop_duplicates(), on=KEYS)
        if train:
            repeat = sqrt_repeat(len(train[0]), len(with_crop))
            with_crop = pd.concat([with_crop] * repeat, ignore_index=True)
        train.append(with_crop)
    return pd.concat(train, ignore_index=True), pd.concat(val, ignore_index=True)
