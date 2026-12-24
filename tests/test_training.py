"""Label parsing, point mapping and the resumable training loop, on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

import train
from lumbarlens.data.labels import canal_points, rsna_labels
from lumbarlens.data.splits import make_split, write_split
from lumbarlens.engine import fit
from lumbarlens.findings import LEVELS, SITE_CONDITION


def test_rsna_labels_mark_missing_grades():
    study = {"study_id": 1}
    for condition in SITE_CONDITION.values():
        for level in LEVELS:
            study[f"{condition}_{level}"] = "Severe"
    study["spinal_canal_stenosis_l1_l2"] = np.nan
    labels = rsna_labels(pd.DataFrame([study])).set_index("level")
    assert labels.loc["l1_l2", "y_canal"] == -1
    assert labels.loc["l2_l3", "y_canal"] == 2


def test_canal_point_is_level_with_the_disc():
    mask = np.zeros((40, 40, 5), dtype=np.uint8)  # (up, back, left)
    mask[:, 28:32, 2] = 100
    mask[18:22, 5:25, 1:4] = 201
    points = canal_points(mask, np.zeros(3), np.ones(3), np.eye(3))
    assert list(points) == ["l5_s1"]
    assert points["l5_s1"] == pytest.approx([2, 29.5, 19.5], abs=0.6)


def test_split_is_never_overwritten(tmp_path):
    strata = pd.Series(["a", "b"] * 30, index=range(60))
    split = make_split(strata, n_folds=5, seed=42, test_frac=0.2)
    assert split["study_id"].is_unique
    assert (split.loc[split["split"] == "test", "fold"] == -1).all()
    write_split(split, tmp_path / "split.parquet")
    with pytest.raises(FileExistsError):
        write_split(split, tmp_path / "split.parquet")


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = torch.nn.Linear(2, 2)
        self.head = torch.nn.Linear(2, 1)

    def forward(self, x):
        return self.head(self.cnn(x))


@pytest.mark.parametrize("ema", [0.0, 0.9])
def test_interrupted_training_resumes_to_the_same_weights(tmp_path, ema):
    trainer = OmegaConf.create({"epochs": 3, "lr": 0.01, "encoder_lr": 0.01, "weight_decay": 0.0, "warmup_epochs": 1,
                                "grad_clip": 1.0, "amp": False, "ema": ema, "max_steps": None})  # fmt: skip
    batches = [torch.ones(4, 2), torch.zeros(4, 2)]

    def loss_fn(model, x):
        return ((model(x) - 1) ** 2).mean()

    def run(folder, stop_after: int | None):
        folder.mkdir(exist_ok=True)
        torch.manual_seed(0)
        model = Tiny()
        done = []

        def evaluate(_):
            if len(done) == stop_after:
                raise KeyboardInterrupt
            done.append(1)
            return (float(len(done)),), {}

        fit(model, batches, loss_fn, evaluate, trainer, folder, 0)
        return model.state_dict()

    whole = run(tmp_path / "whole", None)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "cut", 1)
    # scores restart at 1 after the resume, so compare the last state, not the best epoch
    run(tmp_path / "cut", None)
    a = torch.load(tmp_path / "whole" / "last_fold0.pt", weights_only=False)
    b = torch.load(tmp_path / "cut" / "last_fold0.pt", weights_only=False)
    assert [r["epoch"] for r in b["history"]] == [0, 1, 2]
    for key in whole:
        assert torch.equal(a["model"][key], b["model"][key])


def test_run_refuses_other_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "split_hash", lambda cfg, dataset: "h")
    configs = train.resolve_configs("llens_sag", "t1", "exp", ["trainer.epochs=2"])
    assert list(configs) == ["exp_t1"]
    cfg = configs["exp_t1"]
    assert cfg.trainer.epochs == 2
    train.open_run(tmp_path, cfg)
    train.open_run(tmp_path, cfg)
    cfg.trainer.epochs = 3
    with pytest.raises(ValueError, match="other settings"):
        train.open_run(tmp_path, cfg)

