"""Bonus step: data augmentation, applied on the GPU to one batch at a time.

Each choice follows from how endoscopy images are taken:
  * flips and rotation  - the endoscope turns freely, so no direction is "up";
  * zoom and shift      - the distance to the tissue changes all the time;
  * brightness/contrast - the lamp is on the endoscope tip, so light varies.
Hue is NOT changed, because colour is diagnostic here (blue dye, red mucosa).
"""
import math

import torch
import torch.nn.functional as F


def augment_batch(x, max_deg=30, zoom=(0.85, 1.20), shift=0.08, light=0.20):
    """x: float tensor (N, 3, H, W) in 0..1. Every image gets its own random change."""
    n, dev = x.size(0), x.device

    def rand(lo, hi):
        return torch.empty(n, device=dev).uniform_(lo, hi)

    # 1) geometry: one 2x3 matrix per image = rotation * zoom * flips + shift
    angle = rand(-max_deg, max_deg) * math.pi / 180
    scale = 1 / rand(*zoom)
    flip_h = torch.where(rand(0, 1) < 0.5, -1.0, 1.0)
    flip_v = torch.where(rand(0, 1) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    row1 = torch.stack([cos * flip_h, -sin * flip_v, rand(-shift, shift) * 2], dim=1)
    row2 = torch.stack([sin * flip_h, cos * flip_v, rand(-shift, shift) * 2], dim=1)
    grid = F.affine_grid(torch.stack([row1, row2], dim=1), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # 2) light: brightness, then contrast, then colour strength
    x = x * rand(1 - light, 1 + light).view(n, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * rand(1 - light, 1 + light).view(n, 1, 1, 1) + mean
    gray = x.mean(dim=1, keepdim=True)
    x = (x - gray) * rand(1 - light, 1 + light).view(n, 1, 1, 1) + gray
    return x.clamp(0, 1)
