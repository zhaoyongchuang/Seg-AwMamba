"""Seg-AwMamba branch and critic interfaces."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn


@dataclass
class DFCNOutput:
    """A voxel logit map and optional differentiable [B,K,D,H,W] memberships."""
    logits: Tensor
    memberships: Optional[Tensor] = None


class SegAwMamba(nn.Module):
    """Fuse the MambaSeg and V-Net foreground probabilities at inference."""

    def __init__(self, mambaseg: nn.Module, vnet: nn.Module):
        super().__init__()
        self.mambaseg = mambaseg
        self.vnet = vnet

    def branch_logits(self, x):
        if x.ndim != 5:
            raise ValueError("Expected a volumetric input [B,C,D,H,W].")
        first, second = self.mambaseg(x), self.vnet(x)
        if first.shape != (x.size(0), 1, *x.shape[2:]) or second.shape != first.shape:
            raise ValueError("Each branch must return voxel logits [B,1,D,H,W].")
        return first, second

    def forward(self, x):
        first, second = self.branch_logits(x)
        return (torch.sigmoid(first) + torch.sigmoid(second)) * 0.5
