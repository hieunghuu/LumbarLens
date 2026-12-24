"""DICOM or .mha series -> canonical uint16 volumes [Z, H, W] with per-slice geometry."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk

from lumbarlens.findings import ROLE_PLANE
from lumbarlens.geometry import (
    SLICE_AXIS,
    TARGET,
    apply_ops,
    canonical_geometry,
    canonical_ops,
    normal,
    plane_and_obliquity,
    slice_centres,
    slice_positions,
)
from lumbarlens.utils import load_json, save_json

DICOM_GLOBS = ("*.dcm", "*.ima")
REQUIRED_TAGS = ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "Rows", "Columns")
SPACING_CV_MAX = 0.2  # above this a series is flagged irregular_spacing
SAME_POSITION_MM = 1e-3


class MissingTagError(ValueError):
    """A slice lacks a tag the geometry needs."""


# ---------------------------------------------------------------- DICOM files


def dicom_files(series_dir: Path) -> list[Path]:
    files = []
    for pattern in DICOM_GLOBS:
        files += series_dir.glob(pattern)
    return sorted(files)


def read_tag(series_dir: Path, tag: str) -> str | None:
    """``tag`` of the first file, None when absent or unreadable."""
    files = dicom_files(series_dir)
    if not files:
        return None
    try:
        value = pydicom.dcmread(files[0], stop_before_pixels=True, specific_tags=[tag]).get(tag)
    except (TypeError, OSError, pydicom.errors.InvalidDicomError):
        return None
    return str(value) if value not in (None, "") else None


def classify_series(description: str | None, rules: Mapping[str, Sequence[str]]) -> str | None:
    """Series description -> role by case-insensitive regex."""
    text = (description or "").lower()
    for role, patterns in rules.items():
        for pattern in patterns:
            if re.search(pattern, text):
                return role
    return None


def slice_geometry(files: Sequence[Path]) -> dict[str, np.ndarray]:
    """Per slice: origin, r, c, spacing, shape and InstanceNumber (-1 if absent)."""
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    for tag in REQUIRED_TAGS:
        for header in headers:
            value = header.get(tag)
            if value is None or (hasattr(value, "__len__") and len(value) == 0):
                raise MissingTagError(tag)
    orientation = np.array([[float(v) for v in h.ImageOrientationPatient] for h in headers])
    return {
        "origin": np.array([[float(v) for v in h.ImagePositionPatient] for h in headers]),
        "r": orientation[:, :3],
        "c": orientation[:, 3:],
        "spacing": np.array([[float(v) for v in h.PixelSpacing] for h in headers]),
        "shape": np.array([[int(h.Rows), int(h.Columns)] for h in headers]),
        "instance": np.array([int(h.get("InstanceNumber") or -1) for h in headers]),
    }


def read_pixels(files: Sequence[Path]) -> np.ndarray:
    """Greyscale slices [Z, H, W] as uint16."""
    # shortcut: RescaleSlope / Intercept ignored, upgrade if they vary within a series
    slices = []
    for f in files:
        image = pydicom.dcmread(f).pixel_array
        if image.ndim != 2:
            raise ValueError(f"expected a single greyscale image, got shape {image.shape}")
        slices.append(np.clip(image, 0, 65535).astype(np.uint16))
    return np.stack(slices)


# ---------------------------------------------------------------- one study


def ingest_study_dir(
    study_dir: Path,
    cache: Path,
    study_id: int,
    series_roles: Mapping[int, str] | None = None,
    rules: Mapping[str, Sequence[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``{study_dir}/{series}/*.dcm`` -> volumes in ``cache``, plus the series and slices tables.

    Roles come from ``series_roles`` when given, else from ``rules`` on the SeriesDescription.
    """
    series_dirs = [p for p in Path(study_dir).iterdir() if p.is_dir()]
    series_dirs.sort(key=_folder_order)
    rows = []
    slices = []
    taken = set()
    for series_dir in series_dirs:
        series_id = _series_id(series_dir, taken)
        taken.add(series_id)
        description = read_tag(series_dir, "SeriesDescription")
        if series_roles is not None:
            role = series_roles.get(series_id, "other")
        else:
            role = classify_series(description, rules or {}) or "other"
        row, series_slices = ingest_series(study_id, series_id, description, role, series_dir, Path(cache))
        rows.append(row)
        slices += series_slices
    return pd.DataFrame(rows), pd.DataFrame(slices)


def _folder_order(path: Path) -> tuple:
    """Numeric folder names first, in numeric order."""
    number = int(path.name) if path.name.isdigit() else 0
    return (not path.name.isdigit(), number, path.name)


def _series_id(series_dir: Path, taken: set[int]) -> int:
    """Numeric folder name, else SeriesNumber, else a free id."""
    if series_dir.name.isdigit():
        return int(series_dir.name)
    number = read_tag(series_dir, "SeriesNumber")
    series_id = int(float(number)) if number else -1
    if series_id < 0 or series_id in taken:
        series_id = 900000 + len(taken)
    return series_id


def ingest_series(study_id, series_id, description, role: str, series_dir: Path, cache: Path):
    """One DICOM series -> (series row, slice rows); an unusable series is excluded with a reason."""
    files = dicom_files(series_dir)
    row = series_row(study_id, series_id, role, description, len(files))
    if role == "other":
        return excluded(row, "unknown_role")
    if not files:
        return excluded(row, "missing_files")
    try:
        geom = slice_geometry(files)
    except MissingTagError:
        return excluded(row, "missing_required_tag")
    except (pydicom.errors.InvalidDicomError, OSError, ValueError):
        return excluded(row, "unreadable_header")

    def load(order: list[int]) -> np.ndarray:
        return read_pixels([files[i] for i in order])

    return build_series(row, geom, load, cache / str(study_id) / f"{series_id}.npy")


def series_row(study_id, series_id, role: str, description, n_files: int) -> dict:
    return {
        "study_id": study_id,
        "series_id": series_id,
        "role": role,
        "series_description": description,
        "excluded": True,
        "reason": None,
        "flags": "",
        "n_files": n_files,
    }


def excluded(row: dict, reason: str) -> tuple[dict, list]:
    row["reason"] = reason
    return row, []


def build_series(row: dict, geom: dict, load: Callable[[list[int]], np.ndarray], npy: Path) -> tuple[dict, list]:
    """Check the plane, sort the slices, write the canonical volume (.npy) and its geometry (.json)."""
    planes = []
    obliquity = []
    ops = []
    for r, c in zip(geom["r"], geom["c"], strict=True):
        plane, degrees = plane_and_obliquity(r, c)
        planes.append(plane)
        obliquity.append(degrees)
        ops.append(canonical_ops(r, c, plane) if plane in TARGET else "")

    # keep the largest group of slices that share the role's plane and one orientation
    groups = Counter(zip(planes, ops, strict=True))
    fitting = [(n, key) for key, n in groups.items() if key[0] == ROLE_PLANE[row["role"]]]
    if not fitting:
        return excluded(row, "role_plane_mismatch" if len(groups) == 1 else "mixed_orientation")
    plane, kept_ops = max(fitting)[1]
    keep = [i for i in range(len(planes)) if (planes[i], ops[i]) == (plane, kept_ops)]
    if len({tuple(geom["shape"][i]) for i in keep}) > 1:
        return excluded(row, "inconsistent_shape")

    shape = tuple(int(v) for v in geom["shape"][keep[0]])
    centres = slice_centres(geom["origin"][keep], geom["r"][keep], geom["c"][keep], geom["spacing"][keep], shape)
    pos = slice_positions(centres, plane)
    order = np.argsort(pos, kind="stable")
    idx = [keep[i] for i in order]
    pos = pos[order]
    try:
        volume = load(idx)
    except Exception:  # any decoder failure excludes the series, not the study
        return excluded(row, "pixel_decode_error")

    # drop identical copies at one position
    copy = np.zeros(len(idx), bool)
    for i in range(1, len(idx)):
        same_position = pos[i] - pos[i - 1] <= SAME_POSITION_MM
        copy[i] = same_position and np.array_equal(volume[i], volume[i - 1])
    idx = [i for i, is_copy in zip(idx, copy, strict=True) if not is_copy]
    pos = pos[~copy]
    volume = volume[~copy]

    steps = np.diff(pos)
    gaps = steps[steps > SAME_POSITION_MM]
    spacing_cv = float(gaps.std() / gaps.mean()) if len(gaps) > 1 else 0.0
    flags = []
    if len(keep) < len(planes):
        flags.append("dropped_slices")
    if copy.any():
        flags.append("duplicate_images")
    if (steps <= SAME_POSITION_MM).any():
        flags.append("duplicate_positions")
    if spacing_cv > SPACING_CV_MAX:
        flags.append("irregular_spacing")

    origin, r, c, spacing = canonical_geometry(
        geom["origin"][idx], geom["r"][idx], geom["c"][idx], geom["spacing"][idx], shape, kept_ops
    )
    volume = apply_ops(volume, kept_ops)
    row.update(
        excluded=False,
        flags=",".join(flags),
        plane=plane,
        obliquity_deg=max(obliquity[i] for i in idx),
        ops=kept_ops,
        n_slices=len(idx),
        n_dropped=len(planes) - len(keep),
        rows=volume.shape[1],
        cols=volume.shape[2],
        pixel_spacing_row=float(spacing[0, 0]),
        pixel_spacing_col=float(spacing[0, 1]),
        slice_spacing=float(np.median(gaps)) if len(gaps) else float("nan"),
        spacing_cv=spacing_cv,
        cache_path=f"{row['study_id']}/{row['series_id']}.npy",
    )
    meta = {
        "series_row": row,
        "orig_shape": list(shape),
        "instance_numbers": geom["instance"][idx],
        "origin": origin,
        "row_dir": r,
        "col_dir": c,
        "spacing": spacing,
    }
    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, volume)
    save_json(meta, npy.with_suffix(".json"))  # written last: marks the series as complete
    return row, slice_rows(meta)


def slice_rows(meta: dict) -> list[dict]:
    """One row per slice: position, origin and normal."""
    row = meta["series_row"]
    origin, r, c, spacing = (np.asarray(meta[key], float) for key in ("origin", "row_dir", "col_dir", "spacing"))
    normals = normal(r, c)
    pos = slice_positions(slice_centres(origin, r, c, spacing, (row["rows"], row["cols"])), row["plane"])
    rows = []
    for k in range(len(origin)):
        rows.append(
            {
                "study_id": row["study_id"],
                "series_id": row["series_id"],
                "sorted_index": k,
                "instance_number": int(meta["instance_numbers"][k]),
                "pos_mm": float(pos[k]),
                "origin_x": float(origin[k, 0]),
                "origin_y": float(origin[k, 1]),
                "origin_z": float(origin[k, 2]),
                "normal_x": float(normals[k, 0]),
                "normal_y": float(normals[k, 1]),
                "normal_z": float(normals[k, 2]),
            }
        )
    return rows


# ---------------------------------------------------------------- training datasets

RSNA_ROLE = {"Sagittal T1": "sag_t1", "Sagittal T2/STIR": "sag_t2", "Axial T2": "ax_t2"}
SPIDER_SERIES = {"t1": (1, "sag_t1"), "t2": (2, "sag_t2")}  # file suffix -> (series id, role)


def read_mha(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(array [k, j, i], origin, spacing (i, j, k), axes [3, 3] = LPS direction of each index axis)."""
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"{path.name}: not a 3D scalar image")
    axes = np.array(image.GetDirection()).reshape(3, 3).T
    return sitk.GetArrayFromImage(image), np.array(image.GetOrigin()), np.array(image.GetSpacing()), axes


def ingest_mha(study_id: int, series_id: int, kind: str, role: str, path: Path, cache: Path) -> tuple[dict, list]:
    """One SPIDER volume, cut into slices along the axis closest to the role's slice axis."""
    row = series_row(study_id, series_id, role, kind, 1)
    try:
        array, offset, spacing, axes = read_mha(path)
    except (RuntimeError, ValueError):  # SimpleITK raises RuntimeError on unreadable files
        return excluded(row, "unreadable_header")
    slice_axis = int(np.argmax(np.abs(axes @ SLICE_AXIS[ROLE_PLANE[role]])))
    column_axis, row_axis = (axis for axis in range(3) if axis != slice_axis)
    volume = np.transpose(array, (2 - slice_axis, 2 - row_axis, 2 - column_axis)).astype(np.int32)
    # some volumes are stored with a -1000 offset: shift instead of clipping tissue away
    volume = np.clip(volume - min(int(volume.min()), 0), 0, 65535).astype(np.uint16)
    n = len(volume)
    geom = {
        "origin": offset + np.arange(n)[:, None] * spacing[slice_axis] * axes[slice_axis],
        "r": np.tile(axes[column_axis], (n, 1)),
        "c": np.tile(axes[row_axis], (n, 1)),
        "spacing": np.tile([spacing[row_axis], spacing[column_axis]], (n, 1)),
        "shape": np.tile(volume.shape[1:], (n, 1)),
        "instance": np.arange(1, n + 1),
    }

    def load(order: list[int]) -> np.ndarray:
        return volume[order]

    return build_series(row, geom, load, cache / str(study_id) / f"{series_id}.npy")


def _from_cache(cache: Path, study_id: int, series_id: int) -> tuple[dict, list] | None:
    """Rows of a series already ingested, else None."""
    meta_path = cache / str(study_id) / f"{series_id}.json"
    if not meta_path.exists():
        return None
    meta = load_json(meta_path)
    return meta["series_row"], slice_rows(meta)


def _ingest_rsna_series(study_id: int, series_id: int, description: str, images: Path, cache: Path):
    done = _from_cache(cache, study_id, series_id)
    if done is not None:
        return done
    role = RSNA_ROLE.get(description, "other")
    series_dir = images / str(study_id) / str(series_id)
    return ingest_series(study_id, series_id, description, role, series_dir, cache)


def _ingest_spider_series(study_id: int, kind: str, images: Path, cache: Path):
    series_id, role = SPIDER_SERIES[kind]
    done = _from_cache(cache, study_id, series_id)
    if done is not None:
        return done
    return ingest_mha(study_id, series_id, kind, role, images / f"{study_id}_{kind}.mha", cache)


def ingest_rsna(raw: Path, cache: Path, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    listed = pd.read_csv(raw / "train_series_descriptions.csv").sort_values(["study_id", "series_id"])
    jobs = []
    for row in listed.itertuples():
        jobs.append((int(row.study_id), int(row.series_id), row.series_description, raw / "train_images", cache))
    return _run_jobs(_ingest_rsna_series, jobs, workers)


def ingest_spider(raw: Path, cache: Path, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = []
    for path in (raw / "images").glob("*.mha"):
        study_id, kind = path.stem.split("_", 1)
        if kind in SPIDER_SERIES:  # t2_SPACE is not used
            jobs.append((int(study_id), kind, raw / "images", cache))
    jobs.sort(key=lambda job: job[:2])
    return _run_jobs(_ingest_spider_series, jobs, workers)


def _run_jobs(ingest_one: Callable, jobs: list[tuple], workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not jobs:
        raise FileNotFoundError("no series found: check data.raw_root")
    rows = []
    slices = []
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(ingest_one, *zip(*jobs, strict=True), chunksize=8)
        for i, (row, series_slices) in enumerate(results, start=1):
            rows.append(row)
            slices += series_slices
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i} / {len(jobs)} series", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(slices)
