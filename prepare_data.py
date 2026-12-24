"""RSNA and SPIDER as released -> volume cache, tables and frozen splits. Finished steps are skipped."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from lumbarlens.data.ingest import ingest_rsna, ingest_spider
from lumbarlens.data.labels import rsna_labels, rsna_points, spider_labels, spider_points
from lumbarlens.data.splits import make_split, rsna_strata, spider_strata, spider_test_ids, write_split
from lumbarlens.data.tables import DATASETS, cache_dir, read_table, split_path, table_path


def prepare_series(cfg, dataset: str, raw: Path) -> pd.DataFrame:
    """Volumes -> cache; returns the series table."""
    path = table_path(cfg, dataset, "series")
    if path.exists():
        print(f"{dataset}: volumes done")
        return read_table(path)
    ingest = ingest_rsna if dataset == "rsna" else ingest_spider
    series, slices = ingest(raw, cache_dir(cfg, dataset), int(cfg.workers))
    path.parent.mkdir(parents=True, exist_ok=True)
    slices.to_parquet(table_path(cfg, dataset, "slices"), index=False)
    series.to_parquet(path, index=False)  # written last: marks the step as done
    excluded = series.loc[series["excluded"], "reason"].value_counts().to_dict()
    print(f"{dataset}: {int((~series['excluded']).sum())} series, excluded {excluded}")
    return series


def prepare_labels(cfg, dataset: str, raw: Path, series: pd.DataFrame) -> pd.DataFrame:
    labels_path = table_path(cfg, dataset, "labels")
    if labels_path.exists():
        print(f"{dataset}: labels done")
        return read_table(labels_path)
    cache = cache_dir(cfg, dataset)
    if dataset == "rsna":
        labels = rsna_labels(pd.read_csv(raw / "train.csv"))
        points = rsna_points(pd.read_csv(raw / "train_label_coordinates.csv"), series, cache)
    else:
        labels = spider_labels(pd.read_csv(raw / "radiological_gradings.csv"))
        points = spider_points(raw / "masks", series, cache)
    points.to_parquet(table_path(cfg, dataset, "points"), index=False)
    labels.to_parquet(labels_path, index=False)  # written last: marks the step as done
    print(f"{dataset}: {len(labels)} levels, {int(points['x'].notna().sum())} points")
    return labels


def prepare_split(cfg, dataset: str, raw: Path, labels: pd.DataFrame) -> None:
    path = split_path(cfg, dataset)
    if path.exists():
        print(f"{dataset}: split frozen in {path}")
        return
    n_folds = int(cfg.n_folds)
    seed = int(cfg.split_seed)
    min_count = 2 * n_folds
    if dataset == "rsna":
        split = make_split(rsna_strata(labels, min_count), n_folds, seed, test_frac=float(cfg.rsna_test_frac))
    else:
        test_ids = spider_test_ids(pd.read_csv(raw / "overview.csv"))
        split = make_split(spider_strata(labels, min_count), n_folds, seed, test_ids=test_ids)
    write_split(split, path)
    print(f"{dataset}: split {split['split'].value_counts().to_dict()} -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=DATASETS, help="one dataset")
    parser.add_argument("overrides", nargs="*", help="configs/data.yaml values, e.g. raw_root=/mnt/raw")
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load("configs/data.yaml"), OmegaConf.from_dotlist(args.overrides))
    for dataset in DATASETS:
        if args.only and dataset != args.only:
            continue
        raw = Path(cfg.raw_root).expanduser() / dataset
        series = prepare_series(cfg, dataset, raw)
        labels = prepare_labels(cfg, dataset, raw, series)
        prepare_split(cfg, dataset, raw, labels)


if __name__ == "__main__":
    main()
