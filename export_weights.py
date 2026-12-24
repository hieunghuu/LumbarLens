"""Gather trained checkpoints into a self-contained weights folder."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from lumbarlens.data.crops import head_prior
from lumbarlens.data.tables import DATASETS, dev_folds, level_units, read_table, table_path
from lumbarlens.findings import CROP_TYPES, HEADS, LOCALIZERS
from lumbarlens.localize import fit_axial_offsets
from lumbarlens.metrics import calibrate_rows, fit_temperatures, sensitivity_thresholds
from lumbarlens.runs import MODEL_NAMES, WEIGHTS_FILE, find_sources, finished_folds, parse_replacements
from lumbarlens.utils import load_json

# LumbarLens name -> name in an lbp-pipeline bundle
BUNDLE_NAMES = {
    "llens_sslice_t2": "slice_sag_t2",
    "llens_sslice_t1": "slice_sag_t1",
    "llens_sag_t2": "kpt_sag_t2",
    "llens_sag_t1": "kpt_sag_t1",
    "llens_ax": "kpt_ax_t2",
}
LOCALIZER_KEYS = ("backbone", "size", "hidden", "dec_ch", "sigma")
CLASSIFIER_KEYS = ("backbone", "dim", "dropout", "drop_path", "geometry")
FROZEN_KEYS = ("model_version", "folds", "decision_threshold", "temperatures", "thresholds", "priors", "loc_qc",
               "axial", "axial_offsets_mm", "series_rules")  # fmt: skip


def pick(cfg, keys: tuple[str, ...]) -> dict:
    values = OmegaConf.to_container(cfg)
    return {key: values[key] for key in keys if key in values}


def check_classifier(model) -> None:
    """LLensCls only implements the mf_v2 architecture, with this head and crop order."""
    expected = {"heads": list(HEADS), "crops": list(CROP_TYPES), "fusion": "level", "query": "head", "primary": True}
    values = OmegaConf.to_container(model)
    for key, value in expected.items():
        if values.get(key) != value:
            raise ValueError(f"bundle model.{key} = {values.get(key)}, LLensCls needs {value}")


def export_bundle(source: Path, out: Path) -> None:
    """``source``: mf_bundle.yaml plus one folder per model (config.yaml, fold{k}.pt)."""
    bundle = OmegaConf.load(source / "mf_bundle.yaml")
    check_classifier(bundle.model)
    weights = pick(bundle, FROZEN_KEYS)
    weights["classifier"] = pick(bundle.model, CLASSIFIER_KEYS)
    weights["localizers"] = {}
    weights["loc_tau"] = {}
    folders = {"llens_cls": source / "lens_cls"}
    for name, old_name in BUNDLE_NAMES.items():
        folders[name] = source / old_name
        loc_cfg = OmegaConf.load(source / old_name / "config.yaml").loc
        weights["localizers"][name] = pick(loc_cfg, LOCALIZER_KEYS)
        weights["loc_tau"][name] = float(bundle.loc_tau[old_name])
    write_weights(weights, folders, out)


def export_runs(root: Path, replace: dict[str, Path], eval_dir: Path, data_cfg, out: Path) -> None:
    """Trained runs -> weights; everything frozen comes from the training studies, never from test."""
    settings = OmegaConf.load("configs/pipeline.yaml")
    sources = find_sources(MODEL_NAMES, root, replace, data_cfg)
    folds = finished_folds(sources, int(data_cfg.n_folds))
    if len(folds) < int(data_cfg.n_folds):
        raise ValueError(f"only folds {folds} are trained for every model")
    localizer = load_json(eval_dir / "metrics.json")
    evaluated = {name: str(sources[name].folder) for name in LOCALIZERS}
    if localizer["models"] != evaluated or localizer["folds"] != folds:
        raise ValueError(f"{eval_dir} evaluated other models: run evaluate.py localizer again")

    classifier = sources["llens_cls"]
    preds = pd.concat([pd.read_parquet(classifier.folder / f"preds_fold{k}.parquet") for k in folds], ignore_index=True)
    temperatures = fit_temperatures(preds)
    units = pd.concat([level_units(data_cfg, d, dev_folds(data_cfg, d).index) for d in DATASETS], ignore_index=True)
    annotated = read_table(table_path(data_cfg, "rsna", "points"))
    weights = {
        "model_version": f"{classifier.folder.name}_{datetime.now():%Y%m%d-%H%M%S}",
        "folds": folds,
        "decision_threshold": settings.decision_threshold,
        "temperatures": temperatures,
        "thresholds": sensitivity_thresholds(calibrate_rows(preds, temperatures)),
        "priors": {head: head_prior(units, head).tolist() for head in HEADS},
        "loc_qc": settings.loc_qc,
        "loc_tau": localizer["tau"],
        "axial": settings.axial,
        "axial_offsets_mm": fit_axial_offsets(annotated, dev_folds(data_cfg, "rsna").index),
        "series_rules": settings.series_rules,
        "classifier": classifier.model,
        "localizers": {name: sources[name].model for name in LOCALIZERS},
    }
    write_weights(weights, {name: source.folder for name, source in sources.items()}, out)


def write_weights(weights: dict, folders: dict[str, Path], out: Path) -> None:
    if (out / WEIGHTS_FILE).exists():
        raise FileExistsError(f"{out / WEIGHTS_FILE} exists: choose another --out")
    for name, folder in folders.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        for k in weights["folds"]:
            shutil.copyfile(folder / f"fold{k}.pt", out / name / f"fold{k}.pt")
    OmegaConf.save(OmegaConf.create(weights), out / WEIGHTS_FILE)  # written last: marks a complete export
    print(f"{len(folders)} models x {len(weights['folds'])} folds -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-bundle", type=Path, help="folder with an lbp-pipeline bundle, instead of runs/")
    parser.add_argument("--use", action="append", default=[], help="another run for one model: llens_ax=runs/exp")
    parser.add_argument("--localizer-eval", default="localizer", help="its evaluation in runs/eval")
    parser.add_argument("--out", type=Path, default=Path("weights"))
    args = parser.parse_args()
    if args.from_bundle:
        export_bundle(args.from_bundle, args.out)
        return
    data_cfg = OmegaConf.load("configs/data.yaml")
    eval_dir = Path("runs/eval") / args.localizer_eval
    export_runs(Path("runs"), parse_replacements(args.use), eval_dir, data_cfg, args.out)


if __name__ == "__main__":
    main()
