"""LLens-Cls: the crops of one disc level -> 11 findings."""

from __future__ import annotations

import copy
import math

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import nn

from lumbarlens.findings import (
    CROP_ROLE,
    CROP_TYPES,
    HEADS,
    IMAGE_ROLES,
    N_CLASSES,
    head_crops,
    head_sides,
    is_side_head,
    primary_crop,
)


class LLensCls(nn.Module):
    """Crop -> CNN per slice -> BiLSTM -> attention -> token; each head pools the tokens it may see."""

    def __init__(
        self,
        backbone: str,
        pretrained: bool,
        priors: dict[str, np.ndarray],
        dim: int = 256,
        dropout: float = 0.2,
        drop_path: float = 0.0,
    ):
        """priors: class frequencies per head; each head's bias starts at their log."""
        super().__init__()
        self.dim = dim
        self.cnn = timm.create_model(
            backbone, pretrained=pretrained, in_chans=1, num_classes=0, drop_path_rate=drop_path
        )
        # One stem per series role, kept inside ``cnn`` so they train at the encoder learning rate.
        self.cnn.stems = nn.ModuleDict()
        for role in sorted(IMAGE_ROLES):
            self.cnn.stems[role] = copy.deepcopy(self.cnn.stem)
        self.cnn.stem = nn.Identity()
        self.lstm = nn.LSTM(self.cnn.num_features, dim // 2, batch_first=True, bidirectional=True)
        self.attn_v = nn.Linear(dim, dim // 2)
        self.attn_u = nn.Linear(dim, dim // 2)
        self.attn_w = nn.Linear(dim // 2, 1)
        self.crop_embedding = nn.Embedding(len(CROP_TYPES), dim)
        self.key = nn.Linear(dim, dim)
        self.queries = nn.Parameter(torch.randn(len(HEADS), dim) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.out = nn.ModuleDict()
        for head in HEADS:
            linear = nn.Linear(2 * dim, N_CLASSES[head])
            with torch.no_grad():
                linear.bias.copy_(torch.as_tensor(np.log(priors[head]), dtype=torch.float32))
            self.out[head] = linear
        self.pool_masks = {}
        self.primary_index = {}
        for head in HEADS:
            for side in head_sides(head):
                allowed = head_crops(head, side)
                mask = [crop_type in allowed for crop_type in CROP_TYPES]
                self.pool_masks[(head, side)] = torch.tensor(mask)
                self.primary_index[(head, side)] = CROP_TYPES.index(primary_crop(head, side))

    def encode(self, crop_type: str, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [n, K, H, W], mask [n, K] (True = real slice) -> tokens [n, dim]."""
        n, k = x.shape[:2]
        images = x.reshape(n * k, 1, x.shape[2], x.shape[3])
        h = self.cnn.stems[CROP_ROLE[crop_type]](images)
        h = self.cnn.stages(h)
        h = self.cnn.norm_pre(h)
        features = self.cnn.forward_head(h, pre_logits=True).reshape(n, k, -1)
        h, _ = self.lstm(features)
        gate = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        score = self.attn_w(gate).squeeze(-1)
        score = score.masked_fill(~mask, float("-inf"))
        weights = score.softmax(-1)
        token = (weights.unsqueeze(-1) * h).sum(1)
        return token + self.crop_embedding.weight[CROP_TYPES.index(crop_type)]

    def pool(self, tokens: torch.Tensor, keys: torch.Tensor, allowed: torch.Tensor, query: torch.Tensor):
        """Attention over the allowed tokens -> (pooled [B, dim], has [B])."""
        score = (keys @ query) / math.sqrt(self.dim)
        has = allowed.any(1)
        score = score.masked_fill(~allowed, float("-inf"))
        # an all -inf row would give a NaN softmax
        score = torch.where(has.unsqueeze(1), score, torch.zeros_like(score))
        weights = score.softmax(-1) * allowed
        pooled = (weights.unsqueeze(-1) * tokens).sum(1)
        return pooled, has

    def forward(self, crops: dict, batch_size: int) -> tuple[dict, dict]:
        """crops: type -> {x, mask, pos}. Per head: logits [B, C] ([B, 2, C] if sided) and has ([B] / [B, 2])."""
        device = self.queries.device
        tokens = torch.zeros(batch_size, len(CROP_TYPES), self.dim, device=device)
        present = torch.zeros(batch_size, len(CROP_TYPES), dtype=torch.bool, device=device)
        for j, crop_type in enumerate(CROP_TYPES):
            if crop_type not in crops:
                continue
            c = crops[crop_type]
            pos = c["pos"].to(device)
            token = self.encode(crop_type, c["x"].to(device), c["mask"].to(device))
            tokens[pos, j] = token.to(tokens.dtype)
            present[pos, j] = True
        keys = self.key(tokens)
        logits = {}
        has = {}
        for head in HEADS:
            side_logits = []
            side_has = []
            for side in head_sides(head):
                one_logits, one_has = self.head_logits(head, side, tokens, keys, present)
                side_logits.append(one_logits)
                side_has.append(one_has)
            if is_side_head(head):
                logits[head] = torch.stack(side_logits, dim=1)
                has[head] = torch.stack(side_has, dim=1)
            else:
                logits[head] = side_logits[0]
                has[head] = side_has[0]
        return logits, has

    def head_logits(self, head: str, side: str, tokens, keys, present) -> tuple[torch.Tensor, torch.Tensor]:
        allowed = present & self.pool_masks[(head, side)].to(tokens.device)
        query = self.queries[HEADS.index(head)]
        pooled, has = self.pool(tokens, keys, allowed, query)
        primary_token = tokens[:, self.primary_index[(head, side)]]
        features = torch.cat([pooled, primary_token], dim=1)
        return self.out[head](self.drop(features)), has


def classifier_loss(logits: dict, has: dict, labels: dict) -> torch.Tensor:
    """Sum over heads of the cross-entropy; unknown labels and heads without crops are left out."""
    total = torch.zeros((), device=logits["canal"].device)
    for head, head_logits in logits.items():
        y = labels[head].to(head_logits.device)
        y = torch.where(has[head], y, torch.full_like(y, -1)).reshape(-1)
        flat_logits = head_logits.float().reshape(-1, head_logits.shape[-1])
        if (y >= 0).any():
            total = total + F.cross_entropy(flat_logits, y, ignore_index=-1)
        else:
            total = total + flat_logits.sum() * 0  # keeps every parameter in the graph
    return total


def build_classifier(cfg, priors: dict, pretrained: bool) -> LLensCls:
    return LLensCls(
        cfg.backbone,
        pretrained,
        priors,
        dim=int(cfg.dim),
        dropout=float(cfg.dropout),
        drop_path=float(cfg.drop_path),
    )
