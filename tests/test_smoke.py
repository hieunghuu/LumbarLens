"""Synthetic DICOM study and random weights through predict: shapes and output only, not accuracy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
import pytest
import torch
from omegaconf import OmegaConf
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from lumbarlens import LumbarLens
from lumbarlens.findings import HEADS, LEVELS, LOCALIZERS, N_CLASSES
from lumbarlens.localize import build_localizer
from lumbarlens.models.classifier import build_classifier

SIZE = 128
SAGITTAL = [0, 1, 0, 0, 0, -1]
AXIAL = [1, 0, 0, 0, 1, 0]


def write_series(folder: Path, description: str, orientation: list[int], n_slices: int) -> None:
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n_slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SeriesDescription = description
        ds.InstanceNumber = n_slices - i  # reversed on purpose: order must come from geometry
        ds.ImageOrientationPatient = orientation
        if orientation == SAGITTAL:
            ds.ImagePositionPatient = [(i - n_slices / 2) * 4.0, -128, 128]
        else:
            ds.ImagePositionPatient = [-128, -128, 128 - i * 4.0]
        ds.PixelSpacing = [2.0, 2.0]
        ds.Rows = ds.Columns = SIZE
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelData = rng.integers(0, 1000, (SIZE, SIZE), dtype=np.uint16).tobytes()
        pydicom.dcmwrite(folder / f"{i}.dcm", ds, enforce_file_format=True)


@pytest.fixture(scope="module")
def weights(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("weights")
    torch.manual_seed(0)
    localizers = {}
    for name, (kind, _) in LOCALIZERS.items():
        cfg = {"backbone": "convnext_atto", "size": 64, "hidden": 16, "sigma": 0.75}
        if kind == "keypoint":
            cfg = {"backbone": "convnext_atto", "size": 64, "dec_ch": 8, "sigma": 2.0}
        localizers[name] = cfg
        (out / name).mkdir()
        torch.save(build_localizer(name, OmegaConf.create(cfg), False).state_dict(), out / name / "fold0.pt")
    geometry = {
        "sagT2_c": {"w_mm": [104, 48], "p": [64, 32], "d_mm": 12.0},
        "sagT1_s": {"w_mm": 36, "p": 32, "d_mm": 12.0},
        "axT2_s": {"w_mm": 26, "p": 32, "d_mm": 12.0},
    }
    classifier = {"backbone": "convnext_atto", "dim": 32, "dropout": 0.0, "drop_path": 0.0, "geometry": geometry}
    priors = {head: [1 / N_CLASSES[head]] * N_CLASSES[head] for head in HEADS}
    (out / "llens_cls").mkdir()
    model = build_classifier(OmegaConf.create(classifier), priors, False)
    torch.save(model.state_dict(), out / "llens_cls" / "fold0.pt")
    config = {
        "model_version": "smoke",
        "folds": [0],
        "decision_threshold": "sens90",
        "temperatures": dict.fromkeys(HEADS, 1.0),
        "thresholds": {head: {"sens90": 0.5} for head in HEADS},
        "priors": priors,
        "localizers": localizers,
        "classifier": classifier,
        "loc_tau": dict.fromkeys(LOCALIZERS, 0.0),
        "loc_qc": {"spacing_min_mm": 15.0, "spacing_max_mm": 60.0, "min_levels": 3},
        "axial": {"d_max_spacing_factor": 1.0, "d_max_min_mm": 3.0},
        "axial_offsets_mm": dict.fromkeys(LEVELS, 0.0),
        "series_rules": {"sag_t1": ["sag.*t1"], "sag_t2": ["sag.*t2"], "ax_t2": ["ax.*t2"]},
    }
    OmegaConf.save(OmegaConf.create(config), out / "lumbarlens.yaml")
    return out


def test_full_study(weights, tmp_path):
    write_series(tmp_path / "study" / "1", "SAG T2", SAGITTAL, 9)
    write_series(tmp_path / "study" / "2", "SAG T1", SAGITTAL, 9)
    write_series(tmp_path / "study" / "3", "AX T2", AXIAL, 60)
    result = LumbarLens(weights, "cpu").predict(tmp_path / "study")
    assert result["missing_roles"] == []
    assert list(result["levels"]) == list(LEVELS)
    for level in result["levels"].values():
        assert set(level["findings"]) == set(HEADS)
        assert {"axT2_L", "axT2_R"} <= set(level["evidence"])
        assert sum(level["findings"]["canal"]["p"]) == pytest.approx(1, abs=1e-3)


def test_one_slice_series(weights, tmp_path):
    write_series(tmp_path / "study" / "1", "SAG T2", SAGITTAL, 1)
    result = LumbarLens(weights, "cpu").predict(tmp_path / "study")
    assert result["missing_roles"] == ["sag_t1", "ax_t2"]
    canal = result["levels"]["l4_l5"]["findings"]["canal"]
    assert canal["evidence_missing"] is False


def test_no_usable_series(weights, tmp_path):
    write_series(tmp_path / "study" / "1", "LOCALIZER", SAGITTAL, 3)
    result = LumbarLens(weights, "cpu").predict(tmp_path / "study")
    assert result["abstain"] == {"value": True, "reasons": ["no_usable_series"]}
    assert result["levels"]["l4_l5"]["findings"]["canal"]["positive"] is None


def test_unknown_role(weights, tmp_path):
    write_series(tmp_path / "study" / "1", "", SAGITTAL, 3)
    with pytest.raises(ValueError, match="series_roles"):
        LumbarLens(weights, "cpu").predict(tmp_path / "study", {"1": "sagittal"})
