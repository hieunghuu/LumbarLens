"""Out-of-fold evaluation of the localizers and the classifier, paired comparison, and the one-time test run."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from lumbarlens import LumbarLens
from lumbarlens.data.crops import LevelCrops, collate_levels, head_prior, localized_crops
from lumbarlens.data.tables import (
    DATASETS,
    cache_dir,
    classifier_fold,
    dev_folds,
    level_tables,
    level_units,
    read_table,
    split_path,
    table_path,
    usable_points,
)
from lumbarlens.engine import amp_settings, make_loader, predict_levels, resolve_device
from lumbarlens.findings import HEADS, LEVELS, LOCALIZERS, TOKEN_BY_ID
from lumbarlens.localize import (
    fit_axial_offsets,
    keypoints_on_true_slices,
    load_localizers,
    localize_studies,
    low_confidence,
    qc_flags,
)
from lumbarlens.localizer_metrics import PLANE_WITHIN_1, confidence_thresholds, score_points, summarize
from lumbarlens.metrics import compare_runs, cross_fit_calibration, head_metrics, operating_points
from lumbarlens.models.classifier import build_classifier
from lumbarlens.runs import find_sources, finished_folds, fold_path, parse_replacements
from lumbarlens.utils import markdown_table, save_json

EVAL = Path("runs/eval")
TEST_LOG = Path("runs/test_access.log")
TARGETS_NOTE = "Positive: moderate or severe stenosis, Pfirrmann 4-5, any Modic type, otherwise finding present."


def load_config(overrides: list[str]) -> DictConfig:
    cfg = OmegaConf.load("configs/pipeline.yaml")
    cfg.data = OmegaConf.load("configs/data.yaml")
    OmegaConf.set_struct(cfg, True)  # a mistyped override is an error
    cfg.merge_with_dotlist(overrides)
    return cfg


# ---------------------------------------------------------------- localizers


def evaluate_localizers(cfg: DictConfig, root: Path, replace: dict[str, Path], out: Path) -> None:
    """Every study is localized by the models that did not train on it; tau comes from RSNA."""
    sources = find_sources(LOCALIZERS, root, replace, cfg.data)
    folds = finished_folds(sources, int(cfg.data.n_folds))
    device = resolve_device(cfg.device)
    points = {dataset: [] for dataset in DATASETS}
    on_true_slice = {dataset: [] for dataset in DATASETS}
    offsets = {}
    for k in folds:
        paths = {name: [fold_path(source, k)] for name, source in sources.items()}
        models = load_localizers(paths, {name: source.model for name, source in sources.items()}, device)
        for dataset in DATASETS:
            fold_of = dev_folds(cfg.data, dataset)
            study_ids = fold_of.index[fold_of == k]
            fold_offsets = None
            if dataset == "rsna":
                annotated = read_table(table_path(cfg.data, dataset, "points"))
                offsets[k] = fit_axial_offsets(annotated, fold_of.index[fold_of != k])
                fold_offsets = offsets[k]
            series = read_table(table_path(cfg.data, dataset, "series"))
            slices = read_table(table_path(cfg.data, dataset, "slices"))
            cache = cache_dir(cfg.data, dataset)
            located = localize_studies(study_ids, series, slices, models, cache, cfg.axial, device, fold_offsets)
            points[dataset].append(located.assign(fold=k))
            truth = usable_points(cfg.data, dataset, study_ids)
            on_true_slice[dataset].append(keypoints_on_true_slices(truth, models, device))
            print(f"localizer fold {k}: {len(study_ids)} {dataset} studies", flush=True)

    result = {"models": {name: str(source.folder) for name, source in sources.items()}, "folds": folds,
              "axial_offsets_mm": offsets, "datasets": {}}  # fmt: skip
    report = ["# Localizers, out-of-fold", ""]
    for dataset in DATASETS:
        table = pd.concat(points[dataset], ignore_index=True)
        scored = score_dataset(cfg, dataset, table, pd.concat(on_true_slice[dataset], ignore_index=True))
        if dataset == "rsna":
            result["tau"] = confidence_thresholds(scored, float(cfg.loc_qc.conf_quantile), float(cfg.loc_qc.correct_mm))
        table["flags"] = qc_flags(table, cfg.loc_qc)
        table["low_loc_conf"] = low_confidence(table, result["tau"])
        out.mkdir(parents=True, exist_ok=True)
        table.to_parquet(out / f"{dataset}_points.parquet", index=False)
        result["datasets"][dataset] = {"n_studies": table["study_id"].nunique(), "groups": summarize(scored)}
        report += localizer_report(dataset, result["datasets"][dataset], scored)
    report += ["## Confidence thresholds", "", markdown_table([{k: f"{v:.4f}" for k, v in result["tau"].items()}]), ""]
    save_json(result, out / "metrics.json")
    write_report(report, out)


def score_dataset(cfg: DictConfig, dataset: str, points: pd.DataFrame, on_true_slice=None) -> pd.DataFrame:
    truth = usable_points(cfg.data, dataset, points["study_id"].unique())
    series = read_table(table_path(cfg.data, dataset, "series"))
    slices = read_table(table_path(cfg.data, dataset, "slices"))
    return score_points(points, truth, series, slices, on_true_slice)


def localizer_report(dataset: str, result: dict, scored: pd.DataFrame) -> list[str]:
    rows = []
    for group, m in result["groups"].items():
        rows.append(
            {
                "group": group,
                "points": m["n_points"],
                "located": f"{m['located']:.3f}",
                "slice exact": f"{m['slice_exact']:.3f}",
                "slice within 1": f"{m['slice_within_1']:.3f}",
                "plane within 1": f"{m['plane_within_1']:.3f}",
                "in-plane mm, true slice (median / p90)": f"{m['inplane_mm_median']:.1f} / {m['inplane_mm_p90']:.1f}",
                "3D mm (median / p90)": f"{m['error_mm_median']:.1f} / {m['error_mm_p90']:.1f}",
                "within 5 / 10 mm": f"{m['within_5mm']:.3f} / {m['within_10mm']:.3f}",
                "level correct": f"{m['level_correct']:.3f}",
            }
        )
    levels = pd.Series([TOKEN_BY_ID[token_id].level for token_id in scored["token_id"]], index=scored.index)
    level_rows = []
    for level in LEVELS:
        row = {"level": level}
        for group in result["groups"]:
            errors = scored.loc[(levels == level) & (scored["group"] == group), "plane_error"]
            row[group] = f"{(errors <= PLANE_WITHIN_1).mean():.3f}"
        level_rows.append(row)
    return [f"## {dataset}, {result['n_studies']} studies", "",
            "Shares count a missing point, or a point on another series, as a miss. Plane within 1: any series, "
            f"at most {PLANE_WITHIN_1} slice spacings from the predicted slice.", "", markdown_table(rows), "",
            "Plane within 1, per level:", "", markdown_table(level_rows), ""]  # fmt: skip


# ---------------------------------------------------------------- classifier


def evaluate_classifier(cfg: DictConfig, root: Path, replace: dict[str, Path], points_name: str | None,
                        out: Path) -> None:  # fmt: skip
    """``points_name``: an evaluated localizer in runs/eval; None = crops at the annotated points."""
    source = find_sources(["llens_cls"], root, replace, cfg.data)["llens_cls"]
    folds = finished_folds({"llens_cls": source}, int(cfg.data.n_folds))
    saved = [source.folder / f"preds_fold{k}.parquet" for k in folds]
    if points_name is None and all(path.exists() for path in saved):
        preds = pd.concat([pd.read_parquet(path) for path in saved], ignore_index=True)
    else:
        preds = predict_out_of_fold(cfg, source, folds, points_name)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out / "preds_oof.parquet", index=False)
    calibrated, temperatures = cross_fit_calibration(preds)
    rows = []
    for head in HEADS:
        selected = preds[preds["head"] == head]
        rows.append(
            head_metrics(selected, calibrated, head, int(cfg.n_boot), int(cfg.seed), int(cfg.ece_bins))
        )
    where = "annotated points" if points_name is None else f"localizer points (runs/eval/{points_name})"
    save_json({"model": str(source.folder), "points": where, "folds": folds, "temperatures": temperatures,
               "heads": rows}, out / "metrics.json")  # fmt: skip
    write_report(
        ["# LLens-Cls, out-of-fold", "",
         f"Model `{source.folder}`, folds {folds}, crops at the {where}. {TARGETS_NOTE} Temperatures are fit on the "
         "other folds. 95% CI: study-level bootstrap.", "", *findings_report(rows)], out)  # fmt: skip


def predict_out_of_fold(cfg: DictConfig, source, folds: list[int], points_name: str | None) -> pd.DataFrame:
    """Fold k's model on fold k's studies, in batches as during training."""
    device = resolve_device(cfg.device)
    amp, dtype = amp_settings(True, device)
    batch_size = OmegaConf.load("configs/llens_cls.yaml").batch_size
    fold_of = {dataset: dev_folds(cfg.data, dataset) for dataset in DATASETS}
    crops = {}
    if points_name is not None:
        for dataset in DATASETS:
            crops[dataset] = crops_at_localizer(cfg, dataset, points_name, fold_of[dataset], folds)
    tables = {dataset: level_tables(cfg.data, dataset, fold_of[dataset].index) for dataset in DATASETS}
    if points_name is None:
        crops = {dataset: annotated for dataset, (_, annotated) in tables.items()}
    all_crops = pd.concat(crops.values(), ignore_index=True)
    parts = []
    for k in folds:
        train_units, val_units = classifier_fold(tables, fold_of, k)
        priors = {head: head_prior(train_units, head) for head in HEADS}
        model = build_classifier(source.model, priors, pretrained=False)
        model.load_state_dict(torch.load(fold_path(source, k), map_location="cpu", weights_only=True))
        dataset = LevelCrops(val_units, all_crops, source.model.geometry, train=False)
        loader = make_loader(dataset, batch_size, cfg, device, False, collate_levels)
        preds = predict_levels(model.to(device), loader, dataset.units, priors, device, amp, dtype)
        parts.append(preds.assign(fold=k))
        print(f"llens_cls fold {k}: {len(val_units)} levels", flush=True)
    return pd.concat(parts, ignore_index=True)


def crops_at_localizer(cfg: DictConfig, dataset: str, points_name: str, fold_of: pd.Series, folds) -> pd.DataFrame:
    path = EVAL / points_name / f"{dataset}_points.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run evaluate.py localizer first")
    points = pd.read_parquet(path)
    if not (points["study_id"].map(fold_of) == points["fold"]).all():
        raise ValueError(f"{path}: some studies were localized by models that trained on them")
    if not set(folds) <= set(points["fold"]):
        raise ValueError(f"{path} does not cover folds {folds}")
    series = read_table(table_path(cfg.data, dataset, "series"))
    return localized_crops(dataset, points, series, cache_dir(cfg.data, dataset))


def findings_report(rows: list[dict]) -> list[str]:
    lines = []
    for dataset in DATASETS:
        aurocs = [row["auroc"] for row in rows if row["dataset"] == dataset]
        lines.append(f"- Mean AUROC, {dataset}: **{sum(aurocs) / len(aurocs):.3f}**")
    shown = []
    for row in rows:
        low, high = row["auroc_ci"]
        shown.append(
            {
                "finding": row["head"],
                "dataset": row["dataset"],
                "studies / units": f"{row['n_studies']} / {row['n_units']}",
                "prevalence": f"{row['prevalence']:.3f}",
                "AUROC [95% CI]": f"{row['auroc']:.3f} [{low:.3f}, {high:.3f}]",
                "AUPRC": f"{row['auprc']:.3f}",
                "NLL raw / calibrated": f"{row['nll_raw']:.3f} / {row['nll_calibrated']:.3f}",
                "ECE": f"{row['ece_calibrated']:.3f}",
                "no crop": row["n_evidence_missing"],
            }
        )
    pfirrmann = next(row for row in rows if row["head"] == "pfirrmann")
    grade_line = f"Pfirrmann grade: quadratic kappa {pfirrmann['qwk']:.3f}, mean error {pfirrmann['mae']:.3f}."
    return [*lines, "", markdown_table(shown), "", grade_line, ""]


def write_report(lines: list[str], out: Path) -> None:
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"-> {out}")


# ---------------------------------------------------------------- comparison


def compare(cfg: DictConfig, folder_a: Path, folder_b: Path) -> None:
    """Folders written by ``evaluate.py llens_cls``."""
    preds_a = pd.read_parquet(folder_a / "preds_oof.parquet")
    preds_b = pd.read_parquet(folder_b / "preds_oof.parquet")
    rows = compare_runs(preds_a, preds_b, int(cfg.n_boot), int(cfg.seed))
    out = EVAL / f"compare_{folder_a.name}_vs_{folder_b.name}"
    save_json({"a": str(folder_a), "b": str(folder_b), "findings": rows}, out / "metrics.json")
    shown = []
    for row in rows:
        low, high = row["difference_ci"]
        shown.append(
            {
                "finding": row["head"],
                "studies / units": f"{row['n_studies']} / {row['n_units']}",
                "A": f"{row['auroc_a']:.4f}",
                "B": f"{row['auroc_b']:.4f}",
                "A - B [95% CI]": f"{row['difference']:+.4f} [{low:+.4f}, {high:+.4f}]",
                "p": f"{row['p_value']:.4f}",
                "p (Holm)": f"{row['p_holm']:.4f}",
            }
        )
    write_report(
        ["# Out-of-fold AUROC, A vs B", "", f"A = `{folder_a}`, B = `{folder_b}`. Units predicted by both; paired "
         "study-level bootstrap; Holm over the findings.", "", markdown_table(shown), ""], out)  # fmt: skip


# ---------------------------------------------------------------- test set, once


def evaluate_test(cfg: DictConfig, weights: Path, out: Path) -> None:
    """The exported pipeline on the held-out studies, with its frozen temperatures and thresholds."""
    if out.exists():
        raise FileExistsError(f"{out} exists: the test set is evaluated once")
    TEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    lens = LumbarLens(weights, cfg.device)
    with TEST_LOG.open("a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M} {weights} {lens.cfg.model_version} -> {out}\n")
    all_preds = []
    report = ["# Test set", "", f"Weights `{weights}` ({lens.cfg.model_version}). {TARGETS_NOTE} Temperatures and "
              "thresholds are frozen in the weights. 95% CI: study-level bootstrap.", ""]  # fmt: skip
    localizer_lines = []
    result = {"weights": str(weights), "model_version": str(lens.cfg.model_version), "localizer": {}}
    out.mkdir(parents=True)
    for dataset in DATASETS:
        split = read_table(split_path(cfg.data, dataset))
        study_ids = split.loc[split["split"] == "test", "study_id"].sort_values()
        preds, points = predict_studies(cfg, lens, dataset, study_ids)
        points.to_parquet(out / f"{dataset}_points.parquet", index=False)
        all_preds.append(preds)
        scored = score_dataset(cfg, dataset, points)
        result["localizer"][dataset] = {"n_studies": len(study_ids), "groups": summarize(scored)}
        localizer_lines += localizer_report(dataset, result["localizer"][dataset], scored)
    preds = pd.concat(all_preds, ignore_index=True)
    preds.to_parquet(out / "preds_test.parquet", index=False)
    rows = []
    operating = []
    for head in HEADS:
        selected = preds[preds["head"] == head]
        rows.append(head_metrics(selected, selected, head, int(cfg.n_boot), int(cfg.seed), int(cfg.ece_bins)))
        operating += operating_points(selected, head, lens.thresholds[head], int(cfg.n_boot), int(cfg.seed))
    result["heads"] = rows
    result["operating_points"] = operating
    save_json(result, out / "metrics.json")
    decision = lens.cfg.decision_threshold
    report += [*findings_report(rows), f"## Operating points (decision: {decision})", "",
               markdown_table(operating_rows(operating)), "", *localizer_lines]  # fmt: skip
    write_report(report, out)


def predict_studies(cfg: DictConfig, lens: LumbarLens, dataset: str, study_ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(predictions, localizer points) of ingested studies through the whole pipeline."""
    units = level_units(cfg.data, dataset, study_ids)
    series = read_table(table_path(cfg.data, dataset, "series"))
    slices = read_table(table_path(cfg.data, dataset, "slices"))
    cache = cache_dir(cfg.data, dataset)
    all_preds = []
    all_points = []
    for i, study_id in enumerate(study_ids, start=1):
        preds, points, _ = lens.predict_ingested(
            series[series["study_id"] == study_id],
            slices[slices["study_id"] == study_id],
            cache,
            study_id,
            dataset,
            units[units["study_id"] == study_id],
        )
        all_preds.append(preds)
        all_points.append(points)
        if i % 50 == 0 or i == len(study_ids):
            print(f"{dataset}: {i} / {len(study_ids)} studies", flush=True)
    return pd.concat(all_preds, ignore_index=True), pd.concat(all_points, ignore_index=True)


def operating_rows(operating: list[dict]) -> list[dict]:
    shown = []
    for row in operating:
        sens_low, sens_high = row["sensitivity_ci"]
        spec_low, spec_high = row["specificity_ci"]
        shown.append(
            {
                "finding": row["head"],
                "threshold": f"{row['target']}: {row['threshold']:.3f}",
                "positives / negatives": f"{row['n_positive']} / {row['n_negative']}",
                "sensitivity [95% CI]": f"{row['sensitivity']:.3f} [{sens_low:.3f}, {sens_high:.3f}]",
                "specificity [95% CI]": f"{row['specificity']:.3f} [{spec_low:.3f}, {spec_high:.3f}]",
            }
        )
    return shown


# ---------------------------------------------------------------- command line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("localizer", "llens_cls"):
        command = commands.add_parser(name)
        command.add_argument("--models", type=Path, default=Path("runs"), help="runs/ or an exported weights folder")
        command.add_argument("--use", action="append", default=[], help="another run for one model: llens_ax=runs/exp")
        command.add_argument("--name", help="output folder in runs/eval")
        if name == "llens_cls":
            command.add_argument("--points", help="localizer: crops at the points in runs/eval/localizer")
    command = commands.add_parser("compare")
    command.add_argument("a", type=Path)
    command.add_argument("b", type=Path)
    command = commands.add_parser("test")
    command.add_argument("--weights", type=Path, default=Path("weights"))
    command.add_argument("--allow-test", action="store_true", help="required: the test set is evaluated once")
    for command in commands.choices.values():
        command.add_argument("overrides", nargs="*", help="config values, e.g. data.cache_root=/mnt/cache")
    args = parser.parse_args()
    cfg = load_config(args.overrides)
    if args.command == "localizer":
        evaluate_localizers(cfg, args.models, parse_replacements(args.use), EVAL / (args.name or "localizer"))
    elif args.command == "llens_cls":
        name = args.name or ("llens_cls" if args.points is None else f"llens_cls_{args.points}")
        evaluate_classifier(cfg, args.models, parse_replacements(args.use), args.points, EVAL / name)
    elif args.command == "compare":
        compare(cfg, args.a, args.b)
    else:
        if not args.allow_test:
            parser.error("test needs --allow-test: the test set is evaluated once, after every choice is frozen")
        evaluate_test(cfg, args.weights, EVAL / "test")


if __name__ == "__main__":
    main()
