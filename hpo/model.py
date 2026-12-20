"""Model and learning-rate schedule. COMPLETE: you may use this module as it is."""

import math

import torch
from torch import nn

NORMS = {"layer": nn.LayerNorm, "batch": nn.BatchNorm1d}


class ResidualBlock(nn.Module):
    def __init__(self, width, norm, dropout):
        super().__init__()
        self.body = nn.Sequential(NORMS[norm](width), nn.Linear(width, width),
                                  nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.body(x) # skip connection


def build_model(cfg, n_features=28):
    w = cfg["width"]
    return nn.Sequential(
        nn.Linear(n_features, w),
        *[ResidualBlock(w, cfg["norm"], cfg["dropout"]) for _ in range(cfg["blocks"])],
        NORMS[cfg["norm"]](w),
        nn.Linear(w, 1)) # one logit


def warmup_cosine(optimizer, total_steps, warmup_frac):
    warm = round(warmup_frac * total_steps)

    def factor(step): # multiplies the peak lr
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def count_parameters(model):
    """Number of trainable parameters. Useful for the memory analysis."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
