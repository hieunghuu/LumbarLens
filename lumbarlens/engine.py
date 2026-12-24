"""Device, mixed precision, training loop and prediction loop."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from timm.utils import ModelEmaV3
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from lumbarlens.findings import HEAD_DATASET, HEADS, head_sides
from lumbarlens.metrics import P_COLS
from lumbarlens.utils import save_json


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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- training


def make_loader(dataset: Dataset, batch_size: int, trainer, device, shuffle: bool, collate_fn=None) -> DataLoader:
    workers = int(trainer.num_workers)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        collate_fn=collate_fn,
    )


def build_optimizer(model: nn.Module, trainer) -> torch.optim.Optimizer:
    """AdamW: encoder_lr for ``model.cnn``, lr for the rest; no weight decay on 1-D parameters."""
    cnn_ids = {id(p) for p in model.cnn.parameters()}
    groups = {}
    for p in model.parameters():
        lr = float(trainer.encoder_lr) if id(p) in cnn_ids else float(trainer.lr)
        weight_decay = float(trainer.weight_decay) if p.ndim > 1 else 0.0
        groups.setdefault((lr, weight_decay), []).append(p)
    param_groups = []
    for (lr, weight_decay), params in groups.items():
        param_groups.append({"params": params, "lr": lr, "weight_decay": weight_decay})
    return torch.optim.AdamW(param_groups)


def cosine_with_warmup(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int) -> LambdaLR:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, factor)


def _save(state: dict, path: Path) -> None:
    """Write then rename: an interruption never leaves a broken checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(model: nn.Module, train_loader: DataLoader, loss_fn: Callable, evaluate: Callable, trainer, run_dir: Path,
        fold: int) -> None:  # fmt: skip
    """Train one fold; the best epoch goes to fold{k}.pt and is loaded back into ``model``.

    ``evaluate(model) -> (score tuple, logs)``, highest score wins. Resumes from last_fold{k}.pt.
    """
    device = next(model.parameters()).device
    amp, dtype = amp_settings(bool(trainer.amp), device)
    optimizer = build_optimizer(model, trainer)
    steps = len(train_loader)
    if trainer.max_steps:
        steps = min(steps, int(trainer.max_steps))
    epochs = int(trainer.epochs)
    scheduler = cosine_with_warmup(optimizer, epochs * steps, int(trainer.warmup_epochs) * steps)
    scaler = torch.amp.GradScaler(enabled=amp and dtype == torch.float16)
    ema = ModelEmaV3(model, decay=float(trainer.ema)) if trainer.ema else None
    best_path = run_dir / f"fold{fold}.pt"
    last_path = run_dir / f"last_fold{fold}.pt"
    start = 0
    best = None
    history = []
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if ema is not None:
            ema.module.load_state_dict(state["ema"])
        start = state["epoch"] + 1
        best = state["best"]
        history = state["history"]
        print(f"fold {fold}: resumed after epoch {state['epoch']}", flush=True)

    for epoch in range(start, epochs):
        model.train()
        started = time.time()
        losses = []
        for step, batch in enumerate(train_loader):
            if step >= steps:
                break
            with torch.autocast(device.type, dtype=dtype, enabled=amp):
                loss = loss_fn(model, batch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(trainer.grad_clip))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            losses.append(loss.item())
        eval_model = model if ema is None else ema.module
        score, logs = evaluate(eval_model)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), **logs, "seconds": time.time() - started}
        history.append(record)
        print(f"fold {fold}", {key: round(value, 4) for key, value in record.items()}, flush=True)
        if best is None or score > best:
            best = score
            _save(eval_model.state_dict(), best_path)
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best": best,
            "history": history,
        }
        if ema is not None:
            state["ema"] = ema.module.state_dict()
        _save(state, last_path)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    save_json(history, run_dir / f"history_fold{fold}.json")


# ---------------------------------------------------------------- prediction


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
