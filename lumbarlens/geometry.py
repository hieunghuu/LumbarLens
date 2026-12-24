"""DICOM geometry in LPS mm: canonical orientation, pixel <-> LPS, sagittal -> axial assignment.

origin = ImagePositionPatient, r / c = direction of increasing column / row, spacing = (row, column) mm.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lumbarlens.findings import LEVELS

PLANES = ("sagittal", "coronal", "axial")
# Slice order: sagittal patient right -> left, axial superior -> inferior.
SLICE_AXIS = {"sagittal": np.array([1.0, 0.0, 0.0]), "axial": np.array([0.0, 0.0, -1.0])}
# Canonical direction of increasing (column, row).
TARGET = {
    "sagittal": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
    "axial": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
}

# ---------------------------------------------------------------- slices and pixels


def normal(r: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = np.cross(r, c)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def plane_and_obliquity(r: np.ndarray, c: np.ndarray) -> tuple[str, float]:
    """Plane of the slice and its tilt in degrees."""
    n = np.abs(normal(np.asarray(r, float), np.asarray(c, float)))
    plane = PLANES[int(np.argmax(n))]
    return plane, float(np.degrees(np.arccos(np.clip(n.max(), 0.0, 1.0))))


def pixel_to_lps(origin, r, c, spacing, x, y) -> np.ndarray:
    origin, r, c, spacing = (np.asarray(a, float) for a in (origin, r, c, spacing))
    x = np.asarray(x, float)[..., None]
    y = np.asarray(y, float)[..., None]
    return origin + x * spacing[..., 1:2] * r + y * spacing[..., 0:1] * c


def lps_to_pixel(origin, r, c, spacing, p) -> tuple[np.ndarray, np.ndarray]:
    """LPS point -> (column x, row y)."""
    origin, r, c, spacing, p = (np.asarray(a, float) for a in (origin, r, c, spacing, p))
    d = p - origin
    x = (d * r).sum(-1) / spacing[..., 1]
    y = (d * c).sum(-1) / spacing[..., 0]
    return x, y


def distance_to_plane(origin, n, point) -> np.ndarray:
    d = np.asarray(point, float) - np.asarray(origin, float)
    return np.abs((d * np.asarray(n, float)).sum(-1))


def slice_centres(origin, r, c, spacing, shape) -> np.ndarray:
    """LPS point of each image centre; shape = (rows, cols)."""
    h, w = shape
    return pixel_to_lps(origin, r, c, spacing, (w - 1) / 2, (h - 1) / 2)


def slice_positions(centres, plane: str) -> np.ndarray:
    """Position along the slice axis, from centres: corners of tilted axial blocks can swap order."""
    return np.asarray(centres, float) @ SLICE_AXIS[plane]


def nearest_slice(point, origins, normals) -> tuple[int, float]:
    d = distance_to_plane(origins, normals, point)
    k = int(np.argmin(d))
    return k, float(d[k])


# ---------------------------------------------------------------- canonical orientation


def canonical_ops(r, c, plane: str) -> str:
    """Operations to the canonical axes, e.g. "T,FR": transpose, flip columns, flip rows."""
    u, v = TARGET[plane]
    r = np.asarray(r, float)
    c = np.asarray(c, float)
    ops = []
    if np.argmax(np.abs(r)) == np.argmax(np.abs(v)) and np.argmax(np.abs(c)) == np.argmax(np.abs(u)):
        ops.append("T")
        r, c = c, r
    if r @ u < 0:
        ops.append("FC")
    if c @ v < 0:
        ops.append("FR")
    return ",".join(ops)


def _split_ops(ops: str) -> list[str]:
    return [op for op in ops.split(",") if op]


def apply_ops(volume: np.ndarray, ops: str) -> np.ndarray:
    for op in _split_ops(ops):
        if op == "T":
            volume = np.swapaxes(volume, -1, -2)
        elif op == "FC":
            volume = volume[..., ::-1]
        else:
            volume = volume[..., ::-1, :]
    return np.ascontiguousarray(volume)


def map_point(x: float, y: float, shape: tuple[int, int], ops: str) -> tuple[float, float]:
    """Original pixel in an image of ``shape`` -> canonical pixel."""
    h, w = shape
    for op in _split_ops(ops):
        if op == "T":
            x, y, h, w = y, x, w, h
        elif op == "FC":
            x = w - 1 - x
        else:
            y = h - 1 - y
    return x, y


def canonical_geometry(origin, r, c, spacing, shape: tuple[int, int], ops: str):
    """Per-slice (origin, r, c, spacing) after ``ops``: every pixel keeps its LPS point."""
    origin, r, c, spacing = (np.array(a, float) for a in (origin, r, c, spacing))
    h, w = shape
    for op in _split_ops(ops):
        if op == "T":
            r, c, h, w = c, r, w, h
            spacing = spacing[..., ::-1]
        elif op == "FC":
            origin = origin + (w - 1) * spacing[..., 1:2] * r
            r = -r
        else:
            origin = origin + (h - 1) * spacing[..., 0:1] * c
            c = -c
    return origin, r, c, np.ascontiguousarray(spacing)


# ---------------------------------------------------------------- sagittal points -> axial slices


def level_anchor(canal=None, foramen_left=None, foramen_right=None) -> np.ndarray | None:
    """The canal point, else the middle of both foramina, else None."""
    if canal is not None:
        return np.asarray(canal, float)
    if foramen_left is not None and foramen_right is not None:
        return (np.asarray(foramen_left, float) + np.asarray(foramen_right, float)) / 2
    return None


def spine_axis(anchors: dict[str, np.ndarray], level: str) -> np.ndarray:
    """Unit vector along the spine at ``level``, pointing up."""
    i = LEVELS.index(level)
    here = anchors[level]
    up = anchors.get(LEVELS[i - 1], here) if i > 0 else here
    down = anchors.get(LEVELS[i + 1], here) if i + 1 < len(LEVELS) else here
    v = np.asarray(up, float) - np.asarray(down, float)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else np.array([0.0, 0.0, 1.0])


def assign_axial(
    anchors: dict[str, np.ndarray], series: pd.DataFrame, slices: pd.DataFrame, cfg, offsets: dict | None = None
) -> pd.DataFrame:
    """One study: the axial slice nearest to each level anchor; ``accepted`` = close enough."""
    planes = []
    for s in series[series["role"] == "ax_t2"].itertuples():
        planes.append((s.series_id, s.slice_spacing, slices[slices["series_id"] == s.series_id]))
    rows = []
    for level, anchor in anchors.items():
        if offsets:
            anchor = anchor + float(offsets.get(level, 0.0)) * spine_axis(anchors, level)
        best = None
        best_distance = np.inf
        for series_id, spacing, table in planes:
            origins = table[["origin_x", "origin_y", "origin_z"]].to_numpy()
            normals = table[["normal_x", "normal_y", "normal_z"]].to_numpy()
            k, distance = nearest_slice(anchor, origins, normals)
            if distance >= best_distance:
                continue
            best_distance = distance
            max_distance = float(cfg.d_max_min_mm)
            if np.isfinite(spacing):  # NaN for a single slice
                max_distance = max(cfg.d_max_spacing_factor * spacing, max_distance)
            best = {
                "level": level,
                "series_id": series_id,
                "sorted_index": int(table["sorted_index"].iloc[k]),
                "distance_mm": distance,
                "accepted": distance <= max_distance,
            }
        if best is not None:
            rows.append(best)
    return pd.DataFrame(rows, columns=["level", "series_id", "sorted_index", "distance_mm", "accepted"])
