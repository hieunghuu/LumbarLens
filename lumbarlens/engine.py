"""Device, mixed precision and prediction loop."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from lumbarlens.findings import HEAD_DATASET, HEADS, head_sides
from lumbarlens.metrics import P_COLS


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_settings(enabled: bool, device: torch.device) -> tuple[bool, torch.dtype | None]:
    """Mixed precision on CUDA only: bf16 when supported, else fp16."""
    if not (enabled and device.type == "cuda"):
        return False, None
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return True, dtype


@torch.no_grad()
def predict_levels(model, batches, units: pd.DataFrame, priors: dict, device, amp: bool, dtype,
                   only_dataset_heads: bool = True) -> pd.DataFrame:  # fmt: skip
    """One row per (level, head, side); a head without any crop gets its prior and ``evidence_missing``."""
    model.eval()
    rows = []
    for batch in batches:
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            logits, has = model(batch["crops"], len(batch["row"]))
        batch_units = [units.iloc[int(i)] for i in batch["row"]]
        for head in HEADS:
            # one row per (unit, side), whatever the head
            n_sides = len(head_sides(head))
            probs = logits[head].float().softmax(-1).cpu().numpy().reshape(len(batch_units), n_sides, -1)
            present = has[head].cpu().numpy().reshape(len(batch_units), n_sides)
            labels = batch["y"][head].numpy().reshape(len(batch_units), n_sides)
            for i, unit in enumerate(batch_units):
                if only_dataset_heads and unit["dataset"] != HEAD_DATASET[head]:
                    continue
                for s, side in enumerate(head_sides(head)):
                    p = probs[i, s] if present[i, s] else priors[head]
                    row = {
                        "dataset": unit["dataset"],
                        "study_id": unit["study_id"],
                        "level": unit["level"],
                        "head": head,
                        "side": side,
                        "label": int(labels[i, s]),
                        "evidence_missing": not bool(present[i, s]),
                    }
                    for column in P_COLS:
                        row[column] = np.nan
                    for column, value in zip(P_COLS, p, strict=False):
                        row[column] = float(value)
                    rows.append(row)
    return pd.DataFrame(rows)
