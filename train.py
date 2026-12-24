"""Train one LumbarLens model with 5-fold cross-validation on the annotated points."""

from __future__ import annotations

import argparse
import os
import resource
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from lumbarlens.data.crops import KEYS, LevelCrops, collate_levels, head_prior
from lumbarlens.data.datasets import KeypointSlices, SliceStacks, keypoint_samples, pad_stacks, slice_samples
from lumbarlens.data.tables import dev_folds, level_tables, split_hash, usable_points
from lumbarlens.engine import amp_settings, fit, make_loader, predict_levels, resolve_device, seed_everything
from lumbarlens.findings import HEADS, LOCALIZERS, TOKEN_BY_ID
from lumbarlens.localize import build_localizer
from lumbarlens.metrics import selection_score
from lumbarlens.models.classifier import build_classifier, classifier_loss
from lumbarlens.models.keypoint_model import keypoint_loss
from lumbarlens.models.slice_model import slice_loss
from lumbarlens.utils import load_json, save_json

MODELS = ("lens_sslice", "lens_sag", "lens_ax", "lens_cls")
# settings that may change between two launches of the same run
MACHINE_KEYS = ("device", "num_workers")


def sqrt_repeat(n_first: int, n_extra: int) -> int:
    """How often to repeat a smaller dataset so its share follows the square root of its size."""
    return max(1, round(np.sqrt(n_first / max(n_extra, 1))))


# ---------------------------------------------------------------- localizers


def localizer_samples(cfg: DictConfig, name: str, dataset: str) -> list[dict]:
    kind, role = LOCALIZERS[name]
    points = usable_points(cfg.data, dataset, dev_folds(cfg.data, dataset).index)
    has_role = [TOKEN_BY_ID[token_id].role == role for token_id in points["token_id"]]
    points = points[has_role]
    if kind == "slice":
        return slice_samples(points, role)
    return keypoint_samples(points, role)


def train_localizer(cfg: DictConfig, name: str, folds: list[int], run_dir: Path) -> None:
    samples = {}
    fold_of = {}
    for dataset in cfg.datasets:
        samples[dataset] = localizer_samples(cfg, name, dataset)
        fold_of[dataset] = dev_folds(cfg.data, dataset)
    for k in folds:
        if (run_dir / f"history_fold{k}.json").exists():
            print(f"{run_dir.name} fold {k}: done")
            continue
        train = []
        val = {}
        for i, dataset in enumerate(cfg.datasets):
            rows = [s for s in samples[dataset] if fold_of[dataset][s["study_id"]] != k]
            if i > 0:
                rows = rows * sqrt_repeat(len(train), len(rows))
            train += rows
            val[dataset] = [s for s in samples[dataset] if fold_of[dataset][s["study_id"]] == k]
        seed_everything(int(cfg.seed) + k)
        train_localizer_fold(cfg, name, k, train, val, run_dir)
        (run_dir / f"last_fold{k}.pt").unlink(missing_ok=True)


def train_localizer_fold(cfg: DictConfig, name: str, k: int, train: list, val: dict[str, list], run_dir: Path) -> None:
    kind, _ = LOCALIZERS[name]
    m = cfg.model
    device = resolve_device(cfg.trainer.device)
    amp, dtype = amp_settings(bool(cfg.trainer.amp), device)

    def loader(rows: list, is_train: bool):
        if kind == "slice":
            dataset = SliceStacks(rows, int(m.size))
            collate = pad_stacks
        else:
            dataset = KeypointSlices(rows, int(m.size), is_train)
            collate = None
        return make_loader(dataset, cfg.batch_size, cfg.trainer, device, shuffle=is_train, collate_fn=collate)

    train_loader = loader(train, True)
    val_loaders = {dataset: loader(rows, False) for dataset, rows in val.items()}
    model = build_localizer(name, m, pretrained=True).to(device)
    print(f"{run_dir.name} fold {k}: {len(train)} train samples on {device}", flush=True)

    def loss_fn(model, batch: dict) -> torch.Tensor:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)
        if kind == "slice":
            return slice_loss(model(x, mask), y, mask, float(m.sigma))
        return keypoint_loss(model(x), y, mask, float(m.sigma), float(m.lam))

    @torch.no_grad()
    def evaluate(model) -> tuple[tuple, dict]:
        """Lowest validation loss wins; datasets count equally."""
        model.eval()
        logs = {}
        for dataset, val_loader in val_loaders.items():
            total = 0.0
            n = 0
            for batch in val_loader:
                with torch.autocast(device.type, dtype=dtype, enabled=amp):
                    total += loss_fn(model, batch).item() * len(batch["x"])
                n += len(batch["x"])
            logs[f"val_loss_{dataset}"] = total / n if n else float("inf")
        mean = float(np.mean(list(logs.values())))
        logs["val_loss"] = mean
        return (-mean,), logs

    fit(model, train_loader, loss_fn, evaluate, cfg.trainer, run_dir, k)


# ---------------------------------------------------------------- classifier


def train_classifier(cfg: DictConfig, folds: list[int], run_dir: Path) -> None:
    tables = {}
    fold_of = {}
    for dataset in cfg.datasets:
        fold_of[dataset] = dev_folds(cfg.data, dataset)
        tables[dataset] = level_tables(cfg.data, dataset, fold_of[dataset].index)
    all_crops = pd.concat([crops for _, crops in tables.values()], ignore_index=True)
    for k in folds:
        preds_path = run_dir / f"preds_fold{k}.parquet"
        if preds_path.exists():
            print(f"{run_dir.name} fold {k}: done")
            continue
        train = []
        val = []
        for i, dataset in enumerate(cfg.datasets):
            units, crops = tables[dataset]
            in_fold = units["study_id"].map(fold_of[dataset]) == k
            val.append(units[in_fold])
            with_crop = units[~in_fold].merge(crops[KEYS].drop_duplicates(), on=KEYS)
            if i > 0:
                repeat = sqrt_repeat(len(train[0]), len(with_crop))
                with_crop = pd.concat([with_crop] * repeat, ignore_index=True)
            train.append(with_crop)
        train_units = pd.concat(train, ignore_index=True)
        val_units = pd.concat(val, ignore_index=True)
        seed_everything(int(cfg.seed) + k)
        preds = train_classifier_fold(cfg, k, train_units, val_units, all_crops, run_dir)
        preds["fold"] = k
        preds.to_parquet(preds_path, index=False)
        (run_dir / f"last_fold{k}.pt").unlink(missing_ok=True)


def train_classifier_fold(cfg: DictConfig, k: int, train_units: pd.DataFrame, val_units: pd.DataFrame,
                          crops: pd.DataFrame, run_dir: Path) -> pd.DataFrame:  # fmt: skip
    """Returns the best epoch's predictions on the validation fold."""
    device = resolve_device(cfg.trainer.device)
    amp, dtype = amp_settings(bool(cfg.trainer.amp), device)
    geometry = cfg.model.geometry
    train_set = LevelCrops(train_units, crops, geometry, train=True, drop_role_p=float(cfg.drop_role_p))
    val_set = LevelCrops(val_units, crops, geometry, train=False)
    train_loader = make_loader(train_set, cfg.batch_size, cfg.trainer, device, True, collate_levels)
    val_loader = make_loader(val_set, cfg.batch_size, cfg.trainer, device, False, collate_levels)
    priors = {head: head_prior(train_units, head) for head in HEADS}
    model = build_classifier(cfg.model, priors, pretrained=True).to(device)
    print(f"{run_dir.name} fold {k}: {len(train_units)} train levels, {len(val_units)} val on {device}", flush=True)

    def loss_fn(model, batch: dict) -> torch.Tensor:
        logits, has = model(batch["crops"], len(batch["row"]))
        return classifier_loss(logits, has, batch["y"])

    def predict(model) -> pd.DataFrame:
        return predict_levels(model, val_loader, val_set.units, priors, device, amp, dtype)

    def evaluate(model) -> tuple[tuple, dict]:
        return selection_score(predict(model))

    fit(model, train_loader, loss_fn, evaluate, cfg.trainer, run_dir, k)
    return predict(model)


# ---------------------------------------------------------------- runs


def resolve_configs(model: str, only: str | None, name: str | None, overrides: list[str]) -> dict[str, DictConfig]:
    """Run name -> config; lens_sslice and lens_sag hold two models, t2 and t1."""
    cfg = OmegaConf.load(f"configs/{model}.yaml")
    cfg.data = OmegaConf.load("configs/data.yaml")
    OmegaConf.set_struct(cfg, True)  # a mistyped override is an error
    cfg.merge_with_dotlist(overrides)
    OmegaConf.set_struct(cfg, False)
    variants = cfg.pop("variants", None)
    if variants is None:
        if only:
            raise ValueError(f"--only: {model} is a single model")
        cfg.name = model
        return {name or model: cfg}
    configs = {}
    for variant, settings in variants.items():
        if only and variant != only:
            continue
        variant_cfg = OmegaConf.merge(cfg, settings)
        variant_cfg.name = f"{model}_{variant}"
        configs[f"{name or model}_{variant}"] = variant_cfg
    return configs


def comparable(cfg: DictConfig) -> dict:
    """The settings that define an experiment."""
    values = OmegaConf.to_container(cfg)
    values.pop("data")
    for key in MACHINE_KEYS:
        values["trainer"].pop(key)
    return values


def open_run(run_dir: Path, cfg: DictConfig) -> None:
    """Create the run, or check that a resumed one has the same settings; log the launch."""
    config_path = run_dir / "config.yaml"
    hashes = {dataset: split_hash(cfg.data, dataset) for dataset in cfg.datasets}
    if config_path.exists():
        if comparable(OmegaConf.load(config_path)) != comparable(cfg):
            raise ValueError(f"{config_path} has other settings: choose another --name")
        if load_json(run_dir / "launches.json")[0]["split_hash"] != hashes:
            raise ValueError(f"{run_dir} was trained on another split")
        launches = load_json(run_dir / "launches.json")
    else:
        launches = []
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False).stdout != ""
    launches.append(
        {
            "time": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            "git_sha": commit,
            "git_dirty": dirty,
            "seed": int(cfg.seed),
            "torch": torch.__version__,
            "split_hash": hashes,
        }
    )
    save_json(launches, run_dir / "launches.json")
    OmegaConf.save(cfg, config_path)


def prepare_process() -> None:
    # crop sizes vary between batches and fragment GPU memory
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # every cached volume keeps a file open in each worker
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--only", choices=("t2", "t1"), help="one of the two models of lens_sslice / lens_sag")
    parser.add_argument("--fold", type=int, help="one fold (default: all)")
    parser.add_argument("--name", help="run name for an experiment (default: the model name)")
    parser.add_argument("overrides", nargs="*", help="config values, e.g. trainer.epochs=2")
    args = parser.parse_intermixed_args()
    prepare_process()
    for run_name, cfg in resolve_configs(args.model, args.only, args.name, args.overrides).items():
        run_dir = Path("runs") / run_name
        folds = [args.fold] if args.fold is not None else list(range(int(cfg.data.n_folds)))
        if not set(folds) <= set(range(int(cfg.data.n_folds))):
            raise ValueError(f"--fold {args.fold}: 0 to {int(cfg.data.n_folds) - 1}")
        open_run(run_dir, cfg)
        if cfg.name == "lens_cls":
            train_classifier(cfg, folds, run_dir)
        else:
            train_localizer(cfg, cfg.name, folds, run_dir)


if __name__ == "__main__":
    main()
