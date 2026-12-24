"""LLens-Sag and LLens-Ax: keypoints by heatmap regression with soft-argmax (DSNT)."""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-12


class KeypointModel(nn.Module):
    """timm features -> light top-down decoder -> one heatmap per keypoint at stride 4."""

    def __init__(self, backbone: str, pretrained: bool, n_kpt: int, dec_ch: int = 64):
        super().__init__()
        self.cnn = timm.create_model(backbone, pretrained=pretrained, features_only=True, in_chans=3)
        info = self.cnn.feature_info
        if info.reduction()[0] != 4:
            raise ValueError(f"{backbone}: first feature stride {info.reduction()[0]}, heatmaps need stride 4")
        self.lateral = nn.ModuleList(nn.Conv2d(c, dec_ch, 1) for c in info.channels())
        self.fuse = nn.ModuleList(
            nn.Sequential(nn.Conv2d(dec_ch, dec_ch, 3, padding=1), nn.BatchNorm2d(dec_ch), nn.GELU())
            for _ in info.channels()[:-1]
        )
        self.out = nn.Conv2d(dec_ch, n_kpt, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, 3, S, S] -> heatmap logits [B, J, S/4, S/4]."""
        feats = self.cnn(x)
        y = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            y = self.fuse[i](y + self.lateral[i](feats[i]))
        return self.out(y)


def _grid(n: int, device) -> torch.Tensor:
    """Pixel centres of an axis on [-1, 1]."""
    return (torch.arange(n, device=device) * 2 + 1) / n - 1


def dsnt(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Heatmaps [B, J, h, w] and their expected (x, y) [B, J, 2] in [-1, 1]."""
    b, j, h, w = logits.shape
    heat = logits.float().flatten(2).softmax(-1).view(b, j, h, w)
    p_x = heat.sum(2)
    p_y = heat.sum(3)
    mu_x = (p_x * _grid(w, heat.device)).sum(-1)
    mu_y = (p_y * _grid(h, heat.device)).sum(-1)
    return heat, torch.stack([mu_x, mu_y], -1)


def gaussian(mu: torch.Tensor, h: int, w: int, sigma: float) -> torch.Tensor:
    """Normalized Gaussian [B, J, h, w] around mu; sigma in heatmap pixels."""
    dx = (_grid(w, mu.device) - mu[..., 0:1]) * w / 2
    dy = (_grid(h, mu.device) - mu[..., 1:2]) * h / 2
    g = torch.exp(-(dy[..., :, None] ** 2 + dx[..., None, :] ** 2) / (2 * sigma**2))
    return g / g.sum((-2, -1), keepdim=True).clamp_min(EPS)


def keypoint_confidence(heat: torch.Tensor, mu: torch.Tensor, sigma: float) -> torch.Tensor:
    """Heatmap peak / peak of the target Gaussian: about 1 for a sharp prediction."""
    target_peak = gaussian(mu, *heat.shape[-2:], sigma).amax((-2, -1))
    return heat.amax((-2, -1)) / target_peak


def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p * ((p + EPS) / (q + EPS)).log()).sum((-2, -1))


def keypoint_loss(logits, target: torch.Tensor, mask: torch.Tensor, sigma: float, lam: float) -> torch.Tensor:
    """L1 on the points + lam x Jensen-Shannon to the target Gaussian; missing targets must be finite."""
    if not mask.any():
        return logits.float().sum() * 0
    heat, mu = dsnt(logits)
    g = gaussian(target, *heat.shape[-2:], sigma)
    middle = (heat + g) / 2
    js = 0.5 * _kl(heat, middle) + 0.5 * _kl(g, middle)
    l1 = (mu - target).abs().sum(-1)
    return (l1 + lam * js)[mask].mean()
