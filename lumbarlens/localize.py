"""Points of one study: sagittal slices -> sagittal points -> axial slices -> axial points, plus QC flags."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from lumbarlens.data.datasets import from_norm, load_volume, n_targets, plane, role_tokens, stack, target_index
from lumbarlens.findings import KEYPOINT_LOCALIZER, LEVELS, LOCALIZERS, SLICE_LOCALIZER, TOKEN_BY_ID, TOKENS
from lumbarlens.geometry import assign_axial, level_anchor, pixel_to_lps, spine_axis
from lumbarlens.models.keypoint_model import KeypointModel, dsnt, keypoint_confidence
from lumbarlens.models.slice_model import SliceModel, decode_slices
from lumbarlens.utils import load_json

LPS = ["lps_x", "lps_y", "lps_z"]
POINT_COLS = ["series_id", "slice", "x_can", "y_can", *LPS, "slice_conf", "kpt_conf"]

# ---------------------------------------------------------------- models


def build_localizer(name: str, cfg, pretrained: bool) -> nn.Module:
    kind, role = LOCALIZERS[name]
    if kind == "slice":
        return SliceModel(cfg.backbone, pretrained, n_targets(kind, role), int(cfg.hidden))
    return KeypointModel(cfg.backbone, pretrained, n_targets(kind, role), int(cfg.dec_ch))


def load_localizers(paths: dict[str, list[Path]], cfgs, device: torch.device) -> dict[str, tuple[list, object]]:
    """Name -> (one model per checkpoint, its config)."""
    out = {}
    for name, checkpoints in paths.items():
        models = []
        for path in checkpoints:
            model = build_localizer(name, cfgs[name], pretrained=False)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            models.append(model.to(device).eval())
        out[name] = (models, cfgs[name])
    return out


# ---------------------------------------------------------------- one study


@torch.no_grad()
def predict_keypoints(models: list[nn.Module], cfg, volume, lo, hi, zs: list[int], device) -> dict[int, tuple]:
    """Slice z -> (points [J, 2] in [-1, 1], confidence [J]), averaged over the folds."""
    zs = sorted(set(zs))
    x = torch.stack([plane(volume, z, lo, hi, int(cfg.size)) for z in zs]).to(device)
    fold_points = []
    fold_confs = []
    for model in models:
        heat, mu = dsnt(model(x))
        fold_points.append(mu)
        fold_confs.append(keypoint_confidence(heat, mu, float(cfg.sigma)))
    points = torch.stack(fold_points).mean(0).cpu().numpy()
    confs = torch.stack(fold_confs).mean(0).cpu().numpy()
    return {z: (points[i], confs[i]) for i, z in enumerate(zs)}


def _point_row(token_id: str, series_id, meta: dict, volume, z: int, mu: np.ndarray, conf: float) -> dict:
    x, y = from_norm(mu, max(volume.shape[1:]))
    lps = pixel_to_lps(meta["origin"][z], meta["row_dir"][z], meta["col_dir"][z], meta["spacing"][z], x, y)
    return {
        "token_id": token_id,
        "reason": "",
        "series_id": series_id,
        "slice": z,
        "x_can": float(x),
        "y_can": float(y),
        "lps_x": lps[0],
        "lps_y": lps[1],
        "lps_z": lps[2],
        "kpt_conf": float(conf),
    }


def _load_meta(cache: Path, cache_path: str) -> dict:
    return load_json((Path(cache) / cache_path).with_suffix(".json"))


@torch.no_grad()
def _locate_sagittal(role: str, series: pd.DataFrame, models: dict, cache: Path, device) -> list[dict]:
    slice_models, slice_cfg = models[SLICE_LOCALIZER[role]]
    best = None
    best_conf = None
    for s in series[series["role"] == role].itertuples():
        volume, lo, hi = load_volume(cache, s.cache_path)
        x = stack(volume, lo, hi, int(slice_cfg.size))[None].to(device)
        mask = torch.ones(1, len(volume), dtype=torch.bool, device=device)
        idx, conf = decode_slices([model(x, mask) for model in slice_models])
        mean_conf = conf.mean()
        if best is None or mean_conf > best_conf:  # several series: keep the most confident
            best_conf = mean_conf
            best = (s, volume, lo, hi, idx[0].cpu().numpy(), conf[0].cpu().numpy())
    if best is None:
        return []
    s, volume, lo, hi, idx, slice_conf = best
    meta = _load_meta(cache, s.cache_path)
    tokens = role_tokens(role)
    token_slice = {}
    for token in tokens:
        token_slice[token.id] = int(idx[target_index("slice", role, token)])
    kpt_models, kpt_cfg = models[KEYPOINT_LOCALIZER[role]]
    keypoints = predict_keypoints(kpt_models, kpt_cfg, volume, lo, hi, list(token_slice.values()), device)
    rows = []
    for token in tokens:
        z = token_slice[token.id]
        points, confs = keypoints[z]
        j = target_index("keypoint", role, token)
        row = _point_row(token.id, s.series_id, meta, volume, z, points[j], confs[j])
        row["slice_conf"] = float(slice_conf[target_index("slice", role, token)])
        rows.append(row)
    return rows


def _locate_axial(points: dict, series: pd.DataFrame, slices: pd.DataFrame, models: dict, cache: Path, axial_cfg,
                  device, offsets: dict | None) -> None:  # fmt: skip
    """Fill the axial tokens of ``points`` in place."""
    tokens = role_tokens("ax_t2")
    for token in tokens:
        points[token.id]["reason"] = "no_anchor"
    located = pd.DataFrame([row for row in points.values() if row["reason"] == ""])
    if located.empty:
        return
    assigned = assign_axial(level_anchors(located), series, slices, axial_cfg, offsets)
    kpt_models, kpt_cfg = models["llens_ax"]
    for series_id, group in assigned[assigned["accepted"]].groupby("series_id"):
        s = series[series["series_id"] == series_id].iloc[0]
        volume, lo, hi = load_volume(cache, s["cache_path"])
        meta = _load_meta(cache, s["cache_path"])
        zs = [int(z) for z in group["sorted_index"]]
        keypoints = predict_keypoints(kpt_models, kpt_cfg, volume, lo, hi, zs, device)
        for assignment in group.itertuples():
            z = int(assignment.sorted_index)
            mu, confs = keypoints[z]
            for token in tokens:
                if token.level != assignment.level:
                    continue
                j = target_index("keypoint", "ax_t2", token)
                points[token.id] = _point_row(token.id, int(series_id), meta, volume, z, mu[j], confs[j])
    rejected = set(assigned.loc[~assigned["accepted"].astype(bool), "level"])
    for token in tokens:
        if token.level in rejected:
            points[token.id]["reason"] = "not_covered_by_axial"


def localize_study(series: pd.DataFrame, slices: pd.DataFrame, models: dict, cache: Path, axial_cfg, device,
                   offsets: dict | None = None) -> pd.DataFrame:  # fmt: skip
    """One row per token from the usable ``series``; ``reason`` says why a token has no point."""
    points = {token.id: {"token_id": token.id, "reason": "no_series"} for token in TOKENS}
    if len(series):
        for role in ("sag_t2", "sag_t1"):
            for row in _locate_sagittal(role, series, models, cache, device):
                points[row["token_id"]] = row
        if (series["role"] == "ax_t2").any():
            _locate_axial(points, series, slices, models, cache, axial_cfg, device, offsets)
    return pd.DataFrame(list(points.values())).reindex(columns=["token_id", *POINT_COLS, "reason"])


# ---------------------------------------------------------------- many studies


def localize_studies(study_ids, series: pd.DataFrame, slices: pd.DataFrame, models: dict, cache: Path, axial_cfg,
                     device, offsets: dict | None) -> pd.DataFrame:  # fmt: skip
    """Points of every study, one row per study and token."""
    series = series[~series["excluded"]]
    series_of = dict(tuple(series.groupby("study_id")))
    slices_of = dict(tuple(slices.groupby("study_id")))
    parts = []
    for study_id in study_ids:
        study_series = series_of.get(study_id, series.iloc[:0])
        study_slices = slices_of.get(study_id, slices.iloc[:0])
        points = localize_study(study_series, study_slices, models, cache, axial_cfg, device, offsets)
        points.insert(0, "study_id", study_id)
        parts.append(points)
    return pd.concat(parts, ignore_index=True)


def keypoints_on_true_slices(truth: pd.DataFrame, models: dict, device) -> pd.DataFrame:
    """Keypoints on the annotated slices: the in-plane error without the slice error."""
    rows = []
    for path, group in truth.groupby("cache_path"):
        role = TOKEN_BY_ID[group["token_id"].iloc[0]].role
        kpt_models, kpt_cfg = models[KEYPOINT_LOCALIZER[role]]
        volume, lo, hi = load_volume(Path("/"), path)
        keypoints = predict_keypoints(kpt_models, kpt_cfg, volume, lo, hi, group["z"].tolist(), device)
        for point in group.itertuples():
            j = target_index("keypoint", role, TOKEN_BY_ID[point.token_id])
            x, y = from_norm(keypoints[point.z][0][j], max(volume.shape[1:]))
            row = {"study_id": point.study_id, "token_id": point.token_id}
            rows.append({**row, "x_on_slice": float(x), "y_on_slice": float(y)})
    return pd.DataFrame(rows)


def fit_axial_offsets(points: pd.DataFrame, study_ids) -> dict[str, float]:
    """Per level: median height (mm, + = up the spine) of the annotated axial points above their level anchor."""
    points = points[points["study_id"].isin(study_ids) & points["lps_z"].notna()]
    points = points[~points["flags"].str.contains("duplicate")]
    heights = {level: [] for level in LEVELS}
    for _, study in points.groupby("study_id"):
        anchors = level_anchors(study)
        for point in study.itertuples():
            token = TOKEN_BY_ID[point.token_id]
            if token.group != "subart" or token.level not in anchors:
                continue
            offset = np.array([point.lps_x, point.lps_y, point.lps_z]) - anchors[token.level]
            heights[token.level].append(float(offset @ spine_axis(anchors, token.level)))
    return {level: float(np.median(values)) if values else 0.0 for level, values in heights.items()}


# ---------------------------------------------------------------- quality control


def level_anchors(points: pd.DataFrame) -> dict[str, np.ndarray]:
    """Level -> anchor from one study's located canal / foramen points."""
    lps = {}
    for row in points[points["lps_x"].notna()].itertuples():
        lps[row.token_id] = np.array([row.lps_x, row.lps_y, row.lps_z], float)
    anchors = {}
    for level in LEVELS:
        anchor = level_anchor(
            lps.get(f"canal_none_{level}"), lps.get(f"foramen_left_{level}"), lps.get(f"foramen_right_{level}")
        )
        if anchor is not None:
            anchors[level] = anchor
    return anchors


def _study_flags(anchors: dict[str, np.ndarray], qc) -> list[str]:
    flags = []
    heights = [anchors[level][2] for level in LEVELS if level in anchors]
    if (np.diff(heights) >= 0).any():
        flags.append("qc_level_order")
    for upper, lower in pairwise(LEVELS):
        if upper not in anchors or lower not in anchors:
            continue
        gap = np.linalg.norm(anchors[upper] - anchors[lower])
        if not float(qc.spacing_min_mm) <= gap <= float(qc.spacing_max_mm):
            flags.append("qc_spacing")
            break
    if len(anchors) < int(qc.min_levels):
        flags.append("abstain")
    return flags


def _wrong_side_foramina(points: pd.DataFrame) -> set[str]:
    """Located foramen tokens of levels where left > canal > right (LPS x) does not hold."""
    located = points[points["lps_x"].notna()]
    x = dict(zip(located["token_id"], located["lps_x"], strict=True))
    bad = set()
    for level in LEVELS:
        left_id = f"foramen_left_{level}"
        right_id = f"foramen_right_{level}"
        left = x.get(left_id)
        middle = x.get(f"canal_none_{level}")
        right = x.get(right_id)
        for larger, smaller in ((left, middle), (middle, right), (left, right)):
            if larger is not None and smaller is not None and larger <= smaller:
                bad |= {left_id, right_id} & set(x)
    return bad


def qc_flags(points: pd.DataFrame, qc) -> pd.Series:
    """Comma-joined flags per row; study flags go on every token."""
    flags = pd.Series("", index=points.index, dtype=object)
    for _, study in points.groupby("study_id"):
        study_flags = _study_flags(level_anchors(study), qc)
        wrong_side = _wrong_side_foramina(study)
        for i, token_id in study["token_id"].items():
            own = ["qc_side"] if token_id in wrong_side else []
            flags[i] = ",".join(study_flags + own)
    return flags


def low_confidence(points: pd.DataFrame, tau: dict[str, float]) -> pd.Series:
    """Confidence below tau; an axial point also inherits the flag of its sagittal anchor."""
    low = pd.Series(False, index=points.index)
    for i, row in zip(points.index, points.itertuples(), strict=True):
        role = TOKEN_BY_ID[row.token_id].role
        slice_tau = tau.get(SLICE_LOCALIZER.get(role), -np.inf)
        kpt_tau = tau.get(KEYPOINT_LOCALIZER[role], -np.inf)
        low[i] = bool(row.slice_conf < slice_tau or row.kpt_conf < kpt_tau)

    for _, study in points[points["reason"].eq("")].groupby("study_id"):
        low_by_token = dict(zip(study["token_id"], low[study.index], strict=True))
        for i, token_id in study["token_id"].items():
            token = TOKEN_BY_ID[token_id]
            if token.role == "ax_t2" and _anchor_is_low(low_by_token, token.level):
                low[i] = True
    return low


def _anchor_is_low(low_by_token: dict[str, bool], level: str) -> bool:
    canal = low_by_token.get(f"canal_none_{level}")
    if canal is not None:
        return canal
    left = low_by_token.get(f"foramen_left_{level}")
    right = low_by_token.get(f"foramen_right_{level}")
    if left is None or right is None:
        return False
    return left or right
