"""RSNA and SPIDER annotations -> level labels (y_<head>) and points in canonical pixels and LPS mm."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lumbarlens.data.ingest import read_mha
from lumbarlens.findings import LEVELS, ROLE_PLANE, SITE_CONDITION, TOKEN_BY_ID
from lumbarlens.geometry import SLICE_AXIS, lps_to_pixel, map_point, nearest_slice, normal, pixel_to_lps
from lumbarlens.utils import load_json

POINT_COLUMNS = ["study_id", "series_id", "token_id", "z", "x", "y", "lps_x", "lps_y", "lps_z", "flags"]

# ---------------------------------------------------------------- RSNA

SEVERITY = {"Normal/Mild": 0, "Moderate": 1, "Severe": 2}
SITE_BY_NAME = {condition.replace("_", " ").title(): site for site, condition in SITE_CONDITION.items()}
LEVEL_BY_NAME = {level.upper().replace("_", "/"): level for level in LEVELS}


def rsna_labels(grades: pd.DataFrame) -> pd.DataFrame:
    """train.csv -> one row per (study, level); -1 = not graded."""
    rows = []
    for study in grades.to_dict("records"):
        for level in LEVELS:
            row = {"study_id": int(study["study_id"]), "level": level}
            for (group, side), condition in SITE_CONDITION.items():
                grade = study[f"{condition}_{level}"]
                column = "y_canal" if group == "canal" else f"y_{group}_{side}"
                row[column] = -1 if pd.isna(grade) else SEVERITY[grade]
            rows.append(row)
    return pd.DataFrame(rows).sort_values("study_id", kind="stable", ignore_index=True)


def rsna_points(coordinates: pd.DataFrame, series: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """train_label_coordinates.csv -> points; unusable ones keep NaN positions."""
    series_by_key = {(s.study_id, s.series_id): s for s in series.itertuples()}
    metas = {}
    rows = []
    for raw in coordinates.itertuples():
        group, side = SITE_BY_NAME[raw.condition]
        token = TOKEN_BY_ID[f"{group}_{side}_{LEVEL_BY_NAME[raw.level]}"]
        key = (int(raw.study_id), int(raw.series_id))
        row = dict.fromkeys(POINT_COLUMNS, np.nan)
        row.update(study_id=key[0], series_id=key[1], token_id=token.id)
        rows.append(row)
        flags = []
        s = series_by_key.get(key)
        if s is not None and s.role != token.role:
            flags.append("role_mismatch")
        row["flags"] = flags
        if s is None or s.excluded:
            continue
        if key not in metas:
            metas[key] = load_json(cache / str(key[0]) / f"{key[1]}.json")
        meta = metas[key]
        if int(raw.instance_number) not in meta["instance_numbers"]:
            continue
        instances = meta["instance_numbers"]
        z = len(instances) - 1 - instances[::-1].index(int(raw.instance_number))  # last one if repeated
        x, y = map_point(raw.x, raw.y, tuple(meta["orig_shape"]), meta["series_row"]["ops"])
        lps = pixel_to_lps(meta["origin"][z], meta["row_dir"][z], meta["col_dir"][z], meta["spacing"][z], x, y)
        row.update(z=z, x=x, y=y, lps_x=lps[0], lps_y=lps[1], lps_z=lps[2])
    points = pd.DataFrame(rows, columns=POINT_COLUMNS)
    duplicated = points.duplicated(["study_id", "token_id"], keep=False)
    for flags, is_duplicate in zip(points["flags"], duplicated, strict=True):
        if is_duplicate:
            flags.append("duplicate")
    points["flags"] = points["flags"].str.join(",")
    return points


# ---------------------------------------------------------------- SPIDER

# Vertebra 1 is L5 and disc 200 + n lies below vertebra n
LEVEL_OF_DISC = {1: "l5_s1", 2: "l4_l5", 3: "l3_l4", 4: "l2_l3", 5: "l1_l2"}
CANAL_LABEL, DISC_LABEL = 100, 200
BAND_MM = 2.0  # canal voxels this close to the disc's mid-line define the point
# column -> (head, lowest grade, number of grades)
GRADINGS = {
    "Pfirrman grade": ("pfirrmann", 1, 5),
    "Modic": ("modic", 0, 4),
    "UP endplate": ("up_endplate", 0, 2),
    "LOW endplate": ("low_endplate", 0, 2),
    "Spondylolisthesis": ("listhesis", 0, 2),
    "Disc herniation": ("herniation", 0, 2),
    "Disc narrowing": ("narrowing", 0, 2),
    "Disc bulging": ("bulging", 0, 2),
}


def spider_labels(gradings: pd.DataFrame) -> pd.DataFrame:
    """radiological_gradings.csv -> one row per (study, level), classes from 0."""
    rows = gradings[gradings["IVD label"].isin(LEVEL_OF_DISC)]
    labels = pd.DataFrame({"study_id": rows["Patient"].astype(int), "level": rows["IVD label"].map(LEVEL_OF_DISC)})
    for column, (head, lowest, n_grades) in GRADINGS.items():
        classes = rows[column].astype(int) - lowest
        if not classes.between(0, n_grades - 1).all():
            raise ValueError(f"radiological_gradings.csv: unexpected values in {column}")
        labels[f"y_{head}"] = classes
    if labels.duplicated(["study_id", "level"]).any():
        raise ValueError("radiological_gradings.csv: a disc is graded twice")
    return labels.sort_values(["study_id", "level"], ignore_index=True)


def _voxels_to_lps(index: np.ndarray, offset, spacing, axes) -> np.ndarray:
    """Array indices [n, 3] (k, j, i) -> LPS mm."""
    return offset + (index[:, ::-1] * spacing) @ axes


def canal_points(mask: np.ndarray, offset, spacing, axes) -> dict[str, np.ndarray]:
    """Level -> LPS centre of the canal at the height of that disc."""
    slice_axis = 2 - int(np.argmax(np.abs(axes @ SLICE_AXIS[ROLE_PLANE["sag_t2"]])))
    height_axis = 2 - int(np.argmax(np.abs(axes[:, 2])))
    canal = np.argwhere(mask == CANAL_LABEL)
    points = {}
    for n, level in LEVEL_OF_DISC.items():
        disc = np.argwhere(mask == DISC_LABEL + n)
        if not len(disc):
            continue
        # start from the middle canal slice at this height: a scoliotic canal moves between slices
        lowest, highest = disc[:, height_axis].min(), disc[:, height_axis].max()
        near = canal[(canal[:, height_axis] >= lowest) & (canal[:, height_axis] <= highest)]
        centre = near[:, slice_axis].mean() if len(near) else np.bincount(disc[:, slice_axis]).argmax()
        disc_slices = sorted(np.unique(disc[:, slice_axis]), key=lambda z: abs(z - centre))
        for z in disc_slices[:3]:
            disc_lps = _voxels_to_lps(disc[disc[:, slice_axis] == z], offset, spacing, axes)
            canal_lps = _voxels_to_lps(canal[canal[:, slice_axis] == z], offset, spacing, axes)
            disc_centre = disc_lps.mean(0)
            long_axis = np.linalg.svd(disc_lps - disc_centre, full_matrices=False)[2][0]
            relative = canal_lps - disc_centre
            to_midline = relative - (relative @ long_axis)[:, None] * long_axis
            in_band = np.linalg.norm(to_midline, axis=1) <= BAND_MM
            if in_band.any():
                points[level] = canal_lps[in_band].mean(0)
                break
    return points


def spider_points(masks: Path, series: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """Canal points from the masks, on the study's sagittal T2."""
    rows = []
    for s in series[(series["role"] == "sag_t2") & ~series["excluded"]].itertuples():
        found = canal_points(*read_mha(masks / f"{s.study_id}_t2.mha"))
        meta = load_json(cache / str(s.study_id) / f"{s.series_id}.json")
        origin, r, c, spacing = (np.asarray(meta[key], float) for key in ("origin", "row_dir", "col_dir", "spacing"))
        for level, lps in found.items():
            z, _ = nearest_slice(lps, origin, normal(r, c))
            x, y = lps_to_pixel(origin[z], r[z], c[z], spacing[z], lps)
            rows.append(
                {
                    "study_id": s.study_id,
                    "series_id": s.series_id,
                    "token_id": f"canal_none_{level}",
                    "z": z,
                    "x": float(x),
                    "y": float(y),
                    "lps_x": lps[0],
                    "lps_y": lps[1],
                    "lps_z": lps[2],
                    "flags": "",
                }
            )
    return pd.DataFrame(rows, columns=POINT_COLUMNS)
