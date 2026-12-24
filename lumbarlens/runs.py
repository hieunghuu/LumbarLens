"""Where the trained models are: a ``runs/`` folder from train.py or an exported weights folder."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from omegaconf import DictConfig, OmegaConf

from lumbarlens.data.tables import split_hash
from lumbarlens.findings import LOCALIZERS
from lumbarlens.utils import load_json

MODEL_NAMES = (*LOCALIZERS, "llens_cls")
WEIGHTS_FILE = "lumbarlens.yaml"


class Source(NamedTuple):
    """One trained model: ``folder/fold{k}.pt`` and its ``model`` config."""

    folder: Path
    model: DictConfig


def find_sources(names, root: Path, replace: dict[str, Path], data_cfg) -> dict[str, Source]:
    """``root`` holds one folder per model; ``replace`` points a model at another run (an experiment)."""
    weights = OmegaConf.load(root / WEIGHTS_FILE) if (root / WEIGHTS_FILE).exists() else None
    sources = {}
    for name in names:
        if weights is None or name in replace:
            sources[name] = _run_source(name, replace.get(name, root / name), data_cfg)
        else:
            model = weights.classifier if name == "llens_cls" else weights.localizers[name]
            sources[name] = Source(root / name, model)
    return sources


def _run_source(name: str, folder: Path, data_cfg) -> Source:
    if not (folder / "config.yaml").exists():
        raise FileNotFoundError(f"{folder}: no trained {name} there")
    cfg = OmegaConf.load(folder / "config.yaml")
    if cfg.name != name:
        raise ValueError(f"{folder} is a {cfg.name} run, not {name}")
    trained_on = load_json(folder / "launches.json")[0]["split_hash"]
    for dataset, value in trained_on.items():
        if value != split_hash(data_cfg, dataset):
            raise ValueError(f"{folder} was trained on another {dataset} split")
    return Source(folder, cfg.model)


def fold_path(source: Source, k: int) -> Path:
    return source.folder / f"fold{k}.pt"


def finished_folds(sources: dict[str, Source], n_folds: int) -> list[int]:
    """Folds that every model has trained to the end."""
    folds = []
    for k in range(n_folds):
        done = True
        for source in sources.values():
            running = (source.folder / f"last_fold{k}.pt").exists()
            done = done and fold_path(source, k).exists() and not running
        if done:
            folds.append(k)
    if not folds:
        raise FileNotFoundError("no fold is trained to the end for " + ", ".join(sources))
    return folds


def parse_replacements(items: list[str]) -> dict[str, Path]:
    """["llens_ax=runs/exp"] -> {"llens_ax": Path("runs/exp")}."""
    replace = {}
    for item in items:
        name, _, folder = item.partition("=")
        if name not in MODEL_NAMES or not folder:
            raise ValueError(f"--use {item}: expected <model>=<run folder>, model one of {MODEL_NAMES}")
        replace[name] = Path(folder)
    return replace
