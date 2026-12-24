"""Gather trained checkpoints into a self-contained weights folder."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from omegaconf import OmegaConf

from lumbarlens.findings import CROP_TYPES, HEADS
from lumbarlens.pipeline import WEIGHTS_FILE

# LumbarLens name -> name in an lbp-pipeline bundle
BUNDLE_NAMES = {
    "lens_sslice_t2": "slice_sag_t2",
    "lens_sslice_t1": "slice_sag_t1",
    "lens_sag_t2": "kpt_sag_t2",
    "lens_sag_t1": "kpt_sag_t1",
    "lens_ax": "kpt_ax_t2",
}
LOCALIZER_KEYS = ("backbone", "size", "hidden", "dec_ch", "sigma")
CLASSIFIER_KEYS = ("backbone", "dim", "dropout", "drop_path", "geometry")
FROZEN_KEYS = ("model_version", "folds", "decision_threshold", "temperatures", "thresholds", "priors", "loc_qc",
               "axial", "axial_offsets_mm", "series_rules")  # fmt: skip


def pick(cfg, keys: tuple[str, ...]) -> dict:
    values = OmegaConf.to_container(cfg)
    return {key: values[key] for key in keys if key in values}


def check_classifier(model) -> None:
    """LensCls only implements the mf_v2 architecture, with this head and crop order."""
    expected = {"heads": list(HEADS), "crops": list(CROP_TYPES), "fusion": "level", "query": "head", "primary": True}
    values = OmegaConf.to_container(model)
    for key, value in expected.items():
        if values.get(key) != value:
            raise ValueError(f"bundle model.{key} = {values.get(key)}, LensCls needs {value}")


def export_bundle(source: Path, out: Path) -> None:
    """``source``: mf_bundle.yaml plus one folder per model (config.yaml, fold{k}.pt)."""
    bundle = OmegaConf.load(source / "mf_bundle.yaml")
    check_classifier(bundle.model)
    weights = pick(bundle, FROZEN_KEYS)
    weights["classifier"] = pick(bundle.model, CLASSIFIER_KEYS)
    weights["localizers"] = {}
    weights["loc_tau"] = {}
    folders = {"lens_cls": source / "lens_cls"}
    for name, old_name in BUNDLE_NAMES.items():
        folders[name] = source / old_name
        loc_cfg = OmegaConf.load(source / old_name / "config.yaml").loc
        weights["localizers"][name] = pick(loc_cfg, LOCALIZER_KEYS)
        weights["loc_tau"][name] = float(bundle.loc_tau[old_name])
    write_weights(weights, folders, out)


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
    parser.add_argument("--from-bundle", type=Path, required=True, help="folder with an lbp-pipeline bundle")
    parser.add_argument("--out", type=Path, default=Path("weights"))
    args = parser.parse_args()
    export_bundle(args.from_bundle, args.out)


if __name__ == "__main__":
    main()
