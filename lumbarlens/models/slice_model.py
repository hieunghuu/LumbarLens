"""LLens-SSlice: which slice of a stack shows each target."""

from __future__ import annotations

import timm
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SliceModel(nn.Module):
    """2D CNN per slice -> BiGRU over slices -> one logit per target and slice."""

    def __init__(self, backbone: str, pretrained: bool, n_targets: int, hidden: int = 256):
        super().__init__()
        self.cnn = timm.create_model(backbone, pretrained=pretrained, in_chans=3, num_classes=0)
        self.gru = nn.GRU(self.cnn.num_features, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, n_targets)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [B, Z, 3, S, S], mask [B, Z] (True = real slice) -> logits [B, T, Z], -inf on padding."""
        b, z = mask.shape
        lengths = mask.sum(1).cpu()
        feats = x.new_zeros(b, z, self.cnn.num_features)
        feats[mask] = self.cnn(x[mask]).to(feats.dtype)
        packed = pack_padded_sequence(feats, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        h, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=z)
        logits = self.head(h).transpose(1, 2).float()
        return logits.masked_fill(~mask[:, None], float("-inf"))


def slice_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, sigma: float) -> torch.Tensor:
    """Cross-entropy against a Gaussian around the true slice; target [B, T], -1 = unknown."""
    logits = logits.float()
    valid = mask[:, None].expand_as(logits)
    known = target >= 0
    if not known.any():
        return logits[valid].sum() * 0
    z = torch.arange(mask.shape[1], device=logits.device)
    squared_distance = (z - target[..., None]) ** 2
    soft_target = torch.exp(-squared_distance / (2 * sigma**2)) * mask[:, None]
    soft_target = soft_target / soft_target.sum(-1, keepdim=True).clamp_min(1e-12)
    log_p = logits.log_softmax(-1).masked_fill(~valid, 0.0)
    ce = -(soft_target * log_p).sum(-1)
    return ce[known].mean()


def decode_slices(logits: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Average the fold probabilities -> (best slice, its probability), both [B, T]."""
    fold_probs = [fold_logits.float().softmax(-1) for fold_logits in logits]
    probs = torch.stack(fold_probs).mean(0)
    conf, idx = probs.max(-1)
    return idx, conf
