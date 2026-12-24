"""Localizer inputs: slices padded to a square, resized, with their neighbours as channels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lumbarlens.data.crops import MEAN, STD, intensity_range, slice_indices, to_unit
from lumbarlens.findings import LEVELS, TOKENS, Token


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
