"""Classifier inputs: up to six crops in mm around the points of one disc level."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, default_collate

from lumbarlens.findings import (
    CROP_GEOMETRY,
    CROP_ROLE,
    CROP_TYPES,
    HEADS,
    N_CLASSES,
    SITE_CROP,
    TOKEN_BY_ID,
    head_sides,
)
from lumbarlens.geometry import lps_to_pixel, nearest_slice, normal
from lumbarlens.utils import load_json

MEAN, STD = 0.449, 0.226  # grey-level ImageNet statistics
KEYS = ["dataset", "study_id", "level"]
CROP_COLUMNS = ["cache_path", "z", "x", "y", "sp_r", "sp_c", "sp_s", "mirror", "flip_z"]

# Training augmentation
SCALE, ROT_DEG, SHIFT_MM = 0.15, 10.0, 4.0
BRIGHT_CONTRAST, GAMMA, NOISE_MAX = 0.2, (0.8, 1.2), 0.03
SLICE_SHIFT_P = 0.3

# ---------------------------------------------------------------- pixels


def intensity_range(volume: np.ndarray) -> tuple[float, float]:
    """0.5 / 99.5 percentiles on a subsample of the volume."""
    lo, hi = np.percentile(volume[:, ::4, ::4], [0.5, 99.5])
    return float(lo), float(max(hi, lo + 1.0))


def to_unit(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def slice_indices(z: int, k: int, n: int) -> np.ndarray:
    """k slices around z; the edge slice repeats outside the volume."""
    return np.clip(np.arange(z - k // 2, z + k // 2 + 1), 0, n - 1)


def slices_for_depth(depth_mm: float, slice_spacing: float) -> int:
    """Odd slice count closest to ``depth_mm``, at least 1."""
    if not math.isfinite(slice_spacing):  # single-slice series
        return 1
    return 2 * math.floor(max(depth_mm / slice_spacing - 1, 0) / 2 + 0.5) + 1


def crop(volume, z, x, y, spacing, k, w_mm, p, mirror=False, affine=None, shift_mm=(0.0, 0.0)) -> np.ndarray:
    """Window of ``w_mm`` around pixel (x, y), sampled to ``p`` pixels: [k, P_y, P_x].

    ``w_mm`` / ``p``: a number or an (x, y) pair; ``spacing`` = (row, column) mm.
    """
    _, h, w = volume.shape
    images = np.asarray(volume[slice_indices(z, k, len(volume))], dtype=np.float32)
    images = torch.from_numpy(images)[:, None]
    w_x, w_y = np.broadcast_to(np.asarray(w_mm, float), 2)
    p_x, p_y = np.broadcast_to(np.asarray(p, int), 2)
    mm_x = (np.arange(p_x) + 0.5 - p_x / 2) * w_x / p_x
    mm_y = (np.arange(p_y) + 0.5 - p_y / 2) * w_y / p_y
    offset = np.stack(np.meshgrid(mm_x, mm_y, indexing="xy"), axis=-1)
    if affine is not None:
        offset = offset @ np.asarray(affine, float).T
    offset = offset + np.asarray(shift_mm, float)
    px = x + offset[..., 0] / spacing[1]
    py = y + offset[..., 1] / spacing[0]
    grid = np.stack([(px + 0.5) / w * 2 - 1, (py + 0.5) / h * 2 - 1], axis=-1)
    grid = torch.from_numpy(grid.astype(np.float32))[None].expand(len(images), -1, -1, -1)
    out = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0].numpy()
    if mirror:
        out = out[:, :, ::-1].copy()
    return out


# ---------------------------------------------------------------- crop table


def localized_crops(dataset: str, points: pd.DataFrame, series: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """Crops at the localizer's points; SPIDER only gets the canal ones, as in training."""
    located = points[points["reason"].eq("")]
    located = located.rename(columns={"slice": "z", "x_can": "x", "y_can": "y"})
    return crop_table(dataset, located, series, cache)


def crop_table(dataset: str, located: pd.DataFrame, series: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """One row per crop from ``study_id, token_id, series_id, z, x, y, lps_*``."""
    cache = Path(cache).resolve()
    usable = series[~series["excluded"]] if len(series) else series
    series_by_key = {(s.study_id, s.series_id): s for s in usable.itertuples()}
    rows = []
    canal_points = []
    for point in located.itertuples():
        token = TOKEN_BY_ID[point.token_id]
        if token.group == "canal":
            canal_points.append(point)
        elif dataset == "spider":
            continue
        s = series_by_key.get((point.study_id, int(point.series_id)))
        if s is None:
            continue
        crop_type = SITE_CROP[(token.group, token.side)]
        rows.append(
            {
                **_crop_row(dataset, point.study_id, token.level, crop_type, s, cache),
                "z": int(point.z),
                "x": float(point.x),
                "y": float(point.y),
            }
        )
    rows += _central_t1(dataset, canal_points, usable, cache)
    return pd.DataFrame(rows, columns=[*KEYS, "crop_type", *CROP_COLUMNS])


def _crop_row(dataset: str, study_id, level: str, crop_type: str, s, cache: Path) -> dict:
    # right-side crops are flipped to look like the left side
    return {
        "dataset": dataset,
        "study_id": study_id,
        "level": level,
        "crop_type": crop_type,
        "cache_path": str(cache / s.cache_path),
        "sp_r": s.pixel_spacing_row,
        "sp_c": s.pixel_spacing_col,
        "sp_s": s.slice_spacing,
        "mirror": crop_type == "axT2_R",
        "flip_z": crop_type == "sagT1_R",
    }


def _central_t1(dataset: str, canal_points: list, usable: pd.DataFrame, cache: Path) -> list[dict]:
    """``sagT1_c``: the canal points projected onto the study's first sagittal T1."""
    first_t1 = {}
    if len(usable):
        for s in usable[usable["role"] == "sag_t1"].sort_values(["study_id", "series_id"]).itertuples():
            first_t1.setdefault(s.study_id, s)
    metas = {}
    rows = []
    seen = set()
    for point in canal_points:
        level = TOKEN_BY_ID[point.token_id].level
        s = first_t1.get(point.study_id)
        if s is None or (point.study_id, level) in seen:
            continue
        seen.add((point.study_id, level))
        if s.cache_path not in metas:
            metas[s.cache_path] = load_json((cache / s.cache_path).with_suffix(".json"))
        meta = metas[s.cache_path]
        origin, r, c, spacing = (np.asarray(meta[key], float) for key in ("origin", "row_dir", "col_dir", "spacing"))
        lps = np.array([point.lps_x, point.lps_y, point.lps_z], float)
        z, distance = nearest_slice(lps, origin, normal(r, c))
        if distance > float(s.slice_spacing):
            continue
        x, y = lps_to_pixel(origin[z], r[z], c[z], spacing[z], lps)
        if not (0 <= x < s.cols and 0 <= y < s.rows):
            continue
        row = _crop_row(dataset, point.study_id, level, "sagT1_c", s, cache)
        rows.append({**row, "z": z, "x": float(x), "y": float(y)})
    return rows


def label_columns() -> list[str]:
    """``y_<head>``, or ``y_<head>_left`` / ``_right`` for sided heads."""
    columns = []
    for head in HEADS:
        for side in head_sides(head):
            columns.append(f"y_{head}_{side}" if side else f"y_{head}")
    return columns


def complete_labels(units: pd.DataFrame) -> pd.DataFrame:
    """Add the missing label columns; -1 = unknown."""
    units = units.copy()
    for column in label_columns():
        if column not in units.columns:
            units[column] = -1
        units[column] = units[column].fillna(-1).astype(int)
    return units


# ---------------------------------------------------------------- dataset


class CropReader:
    """Reads the crops of one type; ``train`` turns augmentation on."""

    def __init__(self, rows: pd.DataFrame, geometry, train: bool):
        self.rows = rows.to_dict("records")
        self.w_mm = geometry.w_mm
        self.p = geometry.p
        self.depth_mm = float(geometry.d_mm)
        self.train = train
        self.volumes = {}

    def _volume(self, path: str):
        if path not in self.volumes:
            volume = np.load(path, mmap_mode="r")
            self.volumes[path] = (volume, *intensity_range(volume))
        return self.volumes[path]

    def read(self, i: int) -> dict:
        """x [K, H, W] standardized, mask [K] (False = repeated edge slice)."""
        r = self.rows[i]
        volume, lo, hi = self._volume(r["cache_path"])
        z = r["z"]
        affine = None
        shift = (0.0, 0.0)
        if self.train:
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, ()).item()))  # worker-safe
            if rng.random() < SLICE_SHIFT_P:
                z += int(rng.choice([-1, 1]))
            theta = np.deg2rad(rng.uniform(-ROT_DEG, ROT_DEG))
            rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            affine = rng.uniform(1 - SCALE, 1 + SCALE) * rotation
            shift = tuple(rng.uniform(-SHIFT_MM, SHIFT_MM, 2))
        z = int(np.clip(z, 0, len(volume) - 1))
        k = slices_for_depth(self.depth_mm, r["sp_s"])
        x = crop(volume, z, r["x"], r["y"], (r["sp_r"], r["sp_c"]), k, self.w_mm, self.p, r["mirror"], affine, shift)
        x = to_unit(x, lo, hi)
        if self.train:
            x = x ** rng.uniform(*GAMMA)
            x = (x - 0.5) * (1 + rng.uniform(-BRIGHT_CONTRAST, BRIGHT_CONTRAST)) + 0.5
            x = x + rng.uniform(-BRIGHT_CONTRAST, BRIGHT_CONTRAST)
            x = x + rng.normal(0, rng.uniform(0, NOISE_MAX), x.shape)
        x = torch.from_numpy(((x - MEAN) / STD).astype(np.float32))
        real = slice_indices(z, k, len(volume)) == np.arange(z - k // 2, z + k // 2 + 1)
        mask = torch.from_numpy(real)
        if r["flip_z"]:
            x = x.flip(0)
            mask = mask.flip(0)
        return {"x": x, "mask": mask}


class LevelCrops(Dataset):
    """One sample = one disc level: its crops and the label of every head."""

    def __init__(self, units: pd.DataFrame, crops: pd.DataFrame, geometry, train: bool, drop_role_p: float = 0.0):
        """drop_role_p: training probability of hiding each series role, keeping at least one."""
        self.units = units.reset_index(drop=True)
        self.train = train
        self.drop_role_p = float(drop_role_p)
        self.readers = {}
        self.position = {}  # crop type -> reader row per unit, -1 = absent
        for crop_type in CROP_TYPES:
            table = crops[crops["crop_type"] == crop_type].drop_duplicates(KEYS).reset_index(drop=True)
            self.readers[crop_type] = CropReader(table, geometry[CROP_GEOMETRY[crop_type]], train)
            table_rows = table[KEYS].assign(reader_row=np.arange(len(table)))
            matched = self.units[KEYS].merge(table_rows, on=KEYS, how="left")
            self.position[crop_type] = matched["reader_row"].fillna(-1).astype(int).to_numpy()
        self.labels = {}
        for head in HEADS:
            sides = head_sides(head)
            columns = [f"y_{head}_{side}" if side else f"y_{head}" for side in sides]
            values = self.units[columns].to_numpy()
            self.labels[head] = values if len(sides) > 1 else values[:, 0]

    def __len__(self) -> int:
        return len(self.units)

    def _kept_types(self, i: int) -> list[str]:
        present = [crop_type for crop_type in CROP_TYPES if self.position[crop_type][i] >= 0]
        if not (self.train and self.drop_role_p > 0 and present):
            return present
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, ()).item()))
        roles = sorted({CROP_ROLE[crop_type] for crop_type in present})
        kept_roles = [role for role in roles if rng.random() >= self.drop_role_p]
        if not kept_roles:
            kept_roles = [roles[rng.integers(len(roles))]]
        return [crop_type for crop_type in present if CROP_ROLE[crop_type] in kept_roles]

    def __getitem__(self, i: int) -> dict:
        crops = {}
        for crop_type in self._kept_types(i):
            crops[crop_type] = self.readers[crop_type].read(self.position[crop_type][i])
        labels = {}
        for head in HEADS:
            labels[head] = torch.as_tensor(self.labels[head][i], dtype=torch.long)
        return {"crops": crops, "y": labels, "row": i}


def pad_crops(items: list[dict]) -> dict:
    """Pad to the largest slice count with repeated, masked edge slices."""
    k = max(len(item["x"]) for item in items)
    padded = []
    for item in items:
        x = item["x"]
        mask = item["mask"]
        pad = (k - len(x)) // 2  # both counts are odd
        if pad:
            before = x[:1].expand(pad, *x.shape[1:])
            after = x[-1:].expand(pad, *x.shape[1:])
            x = torch.cat([before, x, after])
            hidden = torch.zeros(pad, dtype=torch.bool)
            mask = torch.cat([hidden, mask, hidden])
        padded.append({"x": x, "mask": mask})
    return default_collate(padded)


def collate_levels(batch: list[dict]) -> dict:
    """Per crop type: stacked crops and ``pos``, their sample index in the batch."""
    labels = {}
    for head in HEADS:
        labels[head] = torch.stack([sample["y"][head] for sample in batch])
    crops = {}
    for crop_type in CROP_TYPES:
        positions = [i for i, sample in enumerate(batch) if crop_type in sample["crops"]]
        if not positions:
            continue
        stacked = pad_crops([batch[i]["crops"][crop_type] for i in positions])
        crops[crop_type] = {**stacked, "pos": torch.tensor(positions)}
    return {"crops": crops, "y": labels, "row": torch.tensor([sample["row"] for sample in batch])}


def head_prior(units: pd.DataFrame, head: str) -> np.ndarray:
    """Class frequencies of the known labels, both sides pooled, add-one smoothed."""
    columns = [f"y_{head}_{side}" if side else f"y_{head}" for side in head_sides(head)]
    values = units[columns].to_numpy().reshape(-1)
    known = values[values >= 0]
    counts = np.bincount(known, minlength=N_CLASSES[head])
    return (counts + 1.0) / (len(known) + N_CLASSES[head])
