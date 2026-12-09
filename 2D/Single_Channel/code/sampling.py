"""Sampling utilities to extract coordinate-intensity pairs from multi-channel 2D images."""

from math import ceil
from typing import Dict, Iterable, List, Literal, Optional, Tuple

import torch

Mode = Literal["full", "partial"]


def _normalize_coords(indices: torch.Tensor, sizes: Tuple[int, int]) -> torch.Tensor:
    h_size, w_size = sizes
    y = 2.0 * indices[:, 0] / max(h_size - 1, 1) - 1.0
    x = 2.0 * indices[:, 1] / max(w_size - 1, 1) - 1.0
    return torch.stack([x, y], dim=-1)


def _coverage_indices(shape: Tuple[int, int], target: int) -> torch.Tensor:
    h, w = shape
    steps = max(1, round(target ** 0.5))
    y_lin = torch.linspace(0, h - 1, steps=min(h, steps)).round().long()
    x_lin = torch.linspace(0, w - 1, steps=min(w, steps)).round().long()
    yy, xx = torch.meshgrid(y_lin, x_lin, indexing="ij")
    return torch.stack([yy.flatten(), xx.flatten()], dim=1)


def sample_image(
    image: torch.Tensor,
    mode: Mode = "full",
    partial_fraction: float = 0.1,
    min_partial: int = 2048,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Return sampled points as [x, y, intensities...]."""
    if image.dim() != 3:
        raise ValueError(f"Expected image shape (C,H,W), got {tuple(image.shape)}")

    c, h, w = image.shape
    total = h * w
    flat_channels = image.reshape(c, -1).transpose(0, 1)

    if mode == "full":
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        indices = torch.stack([yy.flatten(), xx.flatten()], dim=1)
    elif mode == "partial":
        target = max(min_partial, ceil(total * partial_fraction))
        target = min(target, total)
        base = _coverage_indices((h, w), target)
        need_extra = max(0, target - base.shape[0])
        if need_extra > 0:
            perm = torch.randperm(total, generator=generator)[:need_extra]
            rand_idx = torch.stack([perm // w, perm % w], dim=1)
            indices = torch.cat([base, rand_idx], dim=0)
        else:
            indices = base
        indices = torch.unique(indices, dim=0)
        if indices.shape[0] > target:
            perm = torch.randperm(indices.shape[0], generator=generator)[:target]
            indices = indices[perm]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    coords = _normalize_coords(indices, (h, w))
    flat_idx = indices[:, 0] * w + indices[:, 1]
    sampled = flat_channels[flat_idx]
    return torch.cat([coords, sampled], dim=-1)


def sample_dataset(
    dataset: Iterable[Dict[str, object]],
    mode: Mode = "full",
    partial_fraction: float = 0.1,
    min_partial: int = 2048,
    generator: Optional[torch.Generator] = None,
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for sample in dataset:
        points = sample_image(sample["image"], mode=mode, partial_fraction=partial_fraction, min_partial=min_partial, generator=generator)
        results.append({"pID": sample.get("pID"), "file_path": sample.get("file_path"), "points": points})
    return results
