"""DICOM study -> points -> crops -> findings per disc level, with calibrated probabilities."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from lumbarlens.data.crops import LevelCrops, collate_levels, complete_labels, localized_crops
from lumbarlens.data.ingest import ingest_study_dir
from lumbarlens.engine import amp_settings, predict_levels, resolve_device
from lumbarlens.findings import HEAD_SIDES, HEADS, IMAGE_ROLES, LEVELS, LOCALIZERS, N_CLASSES, TOKEN_BY_ID, is_side_head
from lumbarlens.localize import load_localizers, localize_study, low_confidence, qc_flags
from lumbarlens.metrics import P_COLS, calibrate_rows, positive_score
from lumbarlens.models.classifier import build_classifier
from lumbarlens.runs import WEIGHTS_FILE

NEW_STUDY = "study"  # dataset name of a new study: every head is reported


class LumbarLens:
    """The frozen pipeline: load once, then predict any number of studies."""

    def __init__(self, weights: str | Path, device: str = "auto"):
        weights = Path(weights)
        cfg = OmegaConf.load(weights / WEIGHTS_FILE)
        self.cfg = cfg
        self.device = resolve_device(device)
        self.amp, self.dtype = amp_settings(True, self.device)
        self.temperatures = OmegaConf.to_container(cfg.temperatures)
        self.thresholds = OmegaConf.to_container(cfg.thresholds)
        self.tau = OmegaConf.to_container(cfg.loc_tau)
        self.offsets = OmegaConf.to_container(cfg.axial_offsets_mm)
        self.priors = {head: np.asarray(p, float) for head, p in cfg.priors.items()}
        paths = {}
        for name in LOCALIZERS:
            paths[name] = [weights / name / f"fold{k}.pt" for k in cfg.folds]
        self.localizers = load_localizers(paths, cfg.localizers, self.device)
        self.classifiers = []
        for k in cfg.folds:
            model = build_classifier(cfg.classifier, self.priors, pretrained=False)
            state = torch.load(weights / "llens_cls" / f"fold{k}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            self.classifiers.append(model.to(self.device).eval())
        self.timing = {}

    def predict(self, study_dir: str | Path, series_roles: dict | None = None) -> dict:
        """``{study_dir}/{series}/*.dcm`` -> result dict.

        ``series_roles`` (series id -> sag_t1 | sag_t2 | ax_t2): needed when SeriesDescription is missing (RSNA).
        """
        study_dir = Path(study_dir)
        if series_roles is not None:
            series_roles = _check_roles(series_roles)
        study_id = 0
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="lumbarlens_") as tmp:
            cache = Path(tmp)
            rules = OmegaConf.to_container(self.cfg.series_rules)
            series, slices = ingest_study_dir(study_dir, cache, study_id, series_roles, rules)
            self.timing = {"ingest": time.perf_counter() - start}
            preds, points, crops = self.predict_ingested(series, slices, cache, study_id)
        result = self.report(study_dir.resolve().name, series, preds, points, crops)
        self.timing["total"] = time.perf_counter() - start
        result["timing_s"] = {stage: round(seconds, 2) for stage, seconds in self.timing.items()}
        return result

    def predict_ingested(self, series: pd.DataFrame, slices: pd.DataFrame, cache: Path, study_id,
                         dataset: str = NEW_STUDY, units: pd.DataFrame | None = None):  # fmt: skip
        """(predictions, points, crops) of one ingested study; ``dataset`` rsna / spider limits the heads."""
        start = time.perf_counter()
        usable = series[~series["excluded"]] if len(series) else series
        points = localize_study(
            usable, slices, self.localizers, cache, self.cfg.axial, self.device, self.offsets
        )
        points["study_id"] = study_id
        located = points["reason"].eq("")
        points["flags"] = ""
        points["low_loc_conf"] = False
        if located.any():
            points["flags"] = qc_flags(points, self.cfg.loc_qc)
            points["low_loc_conf"] = low_confidence(points, self.tau) & located
        self.timing["localize"] = time.perf_counter() - start

        start = time.perf_counter()
        crops = localized_crops(dataset, points, usable, cache)
        if units is None:
            units = pd.DataFrame({"dataset": dataset, "study_id": study_id, "level": list(LEVELS)})
            units = complete_labels(units)
        preds = self.classify(units, crops, only_dataset_heads=dataset != NEW_STUDY)
        self.timing["findings"] = time.perf_counter() - start
        return preds, points, crops

    def classify(self, units: pd.DataFrame, crops: pd.DataFrame, only_dataset_heads: bool) -> pd.DataFrame:
        """Each fold calibrated, then averaged."""
        dataset = LevelCrops(units, crops, self.cfg.classifier.geometry, train=False)
        # one level per batch: padding would make a level depend on its neighbours
        batches = [collate_levels([dataset[i]]) for i in range(len(dataset))]
        preds = None
        fold_probs = []
        for model in self.classifiers:
            fold_preds = predict_levels(
                model, batches, dataset.units, self.priors, self.device, self.amp, self.dtype, only_dataset_heads
            )
            fold_preds = calibrate_rows(fold_preds, self.temperatures)
            fold_probs.append(fold_preds[P_COLS].to_numpy(float))
            preds = fold_preds
        preds[P_COLS] = np.mean(fold_probs, axis=0)
        return preds

    # ---------------------------------------------------------------- result

    def report(self, study: str, series: pd.DataFrame, preds: pd.DataFrame, points: pd.DataFrame,
               crops: pd.DataFrame) -> dict:  # fmt: skip
        """Per level: findings, evidence (where the model looked) and localization flags."""
        roles = set(series.loc[~series["excluded"], "role"]) if len(series) else set()
        missing_roles = [role for role in IMAGE_ROLES if role not in roles]
        reasons = []
        if not roles:
            reasons.append("no_usable_series")
        if points["flags"].str.contains("abstain").all():
            reasons.append("too_few_levels")
        levels = {}
        for level in LEVELS:
            findings = {}
            for head in HEADS:
                if is_side_head(head):
                    findings[head] = {side: self._finding(preds, level, head, side) for side in HEAD_SIDES}
                else:
                    findings[head] = self._finding(preds, level, head, "")
            levels[level] = {
                "findings": findings,
                "evidence": _evidence(crops, level),
                "loc_flags": _level_flags(points, level),
            }
        return {
            "study": study,
            "model_version": str(self.cfg.model_version),
            "decision_threshold": str(self.cfg.decision_threshold),
            "missing_roles": missing_roles,
            "abstain": {"value": bool(reasons), "reasons": reasons},
            "levels": levels,
        }

    def _finding(self, preds: pd.DataFrame, level: str, head: str, side: str) -> dict:
        row = preds[(preds["level"] == level) & (preds["head"] == head) & (preds["side"] == side)]
        p = row[P_COLS[: N_CLASSES[head]]].to_numpy(float)
        p_positive = float(positive_score(p, head)[0])
        evidence_missing = bool(row["evidence_missing"].iloc[0])
        positive = None  # no crop: p is only the class prior
        if not evidence_missing:
            positive = p_positive >= float(self.thresholds[head][self.cfg.decision_threshold])
        return {
            "p": [round(float(v), 4) for v in p[0]],
            "p_positive": round(p_positive, 4),
            "positive": positive,
            "evidence_missing": evidence_missing,
        }


def _check_roles(series_roles: dict) -> dict:
    """Digit keys as ints (JSON keys are strings); unknown roles are an error."""
    out = {}
    for series_id, role in series_roles.items():
        if role not in (*IMAGE_ROLES, "other"):
            raise ValueError(f"series_roles: {role!r} is not one of {(*IMAGE_ROLES, 'other')}")
        out[int(series_id) if str(series_id).isdigit() else series_id] = role
    return out


def _evidence(crops: pd.DataFrame, level: str) -> dict:
    evidence = {}
    for crop in crops[crops["level"] == level].itertuples():
        evidence[crop.crop_type] = {
            "series_id": Path(crop.cache_path).stem,
            "slice_index": int(crop.z),
            "x": round(float(crop.x), 1),
            "y": round(float(crop.y), 1),
        }
    return evidence


def _level_flags(points: pd.DataFrame, level: str) -> list[str]:
    flags = set()
    for point in points.itertuples():
        if TOKEN_BY_ID[point.token_id].level != level:
            continue
        flags |= set(point.flags.split(","))
        if point.low_loc_conf:
            flags.add("low_loc_conf")
    return sorted(flags - {"", "abstain"})  # abstain is reported for the study
