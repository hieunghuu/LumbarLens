"""Localizer inputs: slices padded to a square, resized, with their neighbours as channels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from lumbarlens.data.crops import MEAN, STD, intensity_range, slice_indices, to_unit
from lumbarlens.findings import LEVELS, TOKEN_BY_ID, TOKENS, Token

NEIGHBOUR_P = 0.3  # training: probability of using a neighbouring slice


def n_targets(kind: str, role: str) -> int:
    """Outputs of a localizer: 5 levels, 10 for the T1 slice model (sides), 2 for the axial keypoints."""
    if role == "ax_t2":
        return 2
    if kind == "slice" and role == "sag_t1":
        return 2 * len(LEVELS)
    return len(LEVELS)


def target_index(kind: str, role: str, token: Token) -> int:
    """Position of ``token`` among the localizer's outputs."""
    level = LEVELS.index(token.level)
    if role == "ax_t2":
        return ("right", "left").index(token.side)
    if kind == "slice" and role == "sag_t1":
        return ("left", "right").index(token.side) * len(LEVELS) + level
    return level


def role_tokens(role: str) -> list[Token]:
    return [token for token in TOKENS if token.role == role]


def to_norm(x, size: int):
    """Canonical pixel -> [-1, 1]; size = longest image side."""
    return (np.asarray(x, float) + 0.5) / size * 2 - 1


def from_norm(u, size: int):
    """[-1, 1] -> canonical pixel; size = longest image side."""
    return (np.asarray(u, float) + 1) * size / 2 - 0.5


def load_volume(cache: Path, cache_path: str) -> tuple[np.ndarray, float, float]:
    """Memory-mapped volume and its intensity range."""
    volume = np.load(Path(cache) / cache_path, mmap_mode="r")
    lo, hi = intensity_range(volume)
    return volume, lo, hi


def square(images: np.ndarray, size: int) -> torch.Tensor:
    """[C, H, W] in [0, 1] -> padded right / bottom, resized, standardized [C, size, size]."""
    _, h, w = images.shape
    side = max(h, w)
    t = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32))
    t = F.pad(t, (0, side - w, 0, side - h))
    t = F.interpolate(t[None], size=(size, size), mode="bilinear", align_corners=False, antialias=True)[0]
    return (t - MEAN) / STD


def stack(volume: np.ndarray, lo: float, hi: float, size: int) -> torch.Tensor:
    """Slice model input [Z, 3, size, size]; channels = slices z - 1, z, z + 1."""
    slices = square(to_unit(np.asarray(volume, dtype=np.float32), lo, hi), size)
    n = len(volume)
    neighbours = np.clip(np.arange(n)[:, None] + np.array([-1, 0, 1]), 0, n - 1)
    return slices[neighbours]


def plane(volume: np.ndarray, z: int, lo: float, hi: float, size: int) -> torch.Tensor:
    """Keypoint model input [3, size, size] for slice z."""
    idx = slice_indices(z, 3, len(volume))
    return square(to_unit(np.asarray(volume[idx], dtype=np.float32), lo, hi), size)


# ---------------------------------------------------------------- training samples


def slice_samples(points: pd.DataFrame, role: str) -> list[dict]:
    """One sample per series: the true slice of each target, -1 = unknown."""
    samples = []
    for (study_id, _, path), group in points.groupby(["study_id", "series_id", "cache_path"]):
        targets = np.full(n_targets("slice", role), -1)
        for point in group.itertuples():
            targets[target_index("slice", role, TOKEN_BY_ID[point.token_id])] = point.z
        samples.append({"study_id": study_id, "cache_path": path, "targets": targets})
    return samples


def keypoint_samples(points: pd.DataFrame, role: str) -> list[dict]:
    """One sample per slice: points [J, 2] in pixels, NaN = not on this slice."""
    samples = []
    for (study_id, _, path, z), group in points.groupby(["study_id", "series_id", "cache_path", "z"]):
        xy = np.full((n_targets("keypoint", role), 2), np.nan)
        for point in group.itertuples():
            j = target_index("keypoint", role, TOKEN_BY_ID[point.token_id])
            if np.isnan(xy[j, 0]):  # both foramina share one output: keep the first
                xy[j] = (point.x, point.y)
        samples.append({"study_id": study_id, "cache_path": path, "z": int(z), "points": xy})
    return samples


class SliceStacks(Dataset):
    """x [Z, 3, S, S], y [T] true slice per target."""

    def __init__(self, samples: list[dict], size: int):
        self.samples = samples
        self.size = size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        sample = self.samples[i]
        volume, lo, hi = load_volume(Path("/"), sample["cache_path"])
        return {"x": stack(volume, lo, hi, self.size), "y": torch.as_tensor(sample["targets"], dtype=torch.long)}


def pad_stacks(batch: list[dict]) -> dict:
    """Pad to the longest stack; mask True = real slice."""
    longest = max(len(item["x"]) for item in batch)
    x = torch.zeros(len(batch), longest, *batch[0]["x"].shape[1:])
    mask = torch.zeros(len(batch), longest, dtype=torch.bool)
    for i, item in enumerate(batch):
        n = len(item["x"])
        x[i, :n] = item["x"]
        mask[i, :n] = True
    return {"x": x, "mask": mask, "y": torch.stack([item["y"] for item in batch])}


class KeypointSlices(Dataset):
    """x [3, S, S], y [J, 2] in [-1, 1], mask [J] True = known."""

    def __init__(self, samples: list[dict], size: int, train: bool):
        self.samples = samples
        self.size = size
        self.train = train
        self.volumes = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        sample = self.samples[i]
        path = sample["cache_path"]
        if path not in self.volumes:
            self.volumes[path] = load_volume(Path("/"), path)
        volume, lo, hi = self.volumes[path]
        z = sample["z"]
        if self.train and torch.rand(()).item() < NEIGHBOUR_P:
            step = 1 if torch.rand(()).item() < 0.5 else -1
            z = int(np.clip(z + step, 0, len(volume) - 1))
        known = ~np.isnan(sample["points"][:, 0])
        y = to_norm(sample["points"], max(volume.shape[1:]))
        y = np.where(known[:, None], y, 0.0)  # finite, masked out in the loss
        return {
            "x": plane(volume, z, lo, hi, self.size),
            "y": torch.as_tensor(y, dtype=torch.float32),
            "mask": torch.as_tensor(known),
        }
