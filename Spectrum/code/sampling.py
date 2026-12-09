"""Sampling utilities to extract coordinate-intensity pairs from multi-channel 2D images."""

from math import ceil
from typing import Dict, Iterable, List, Literal, Optional, Tuple

import torch

Mode = Literal["full", "partial"]


def _normalize_coords(indices: torch.Tensor, size: int) -> torch.Tensor:
    x = 2.0 * indices[:, 0] / max(size - 1, 1) - 1.0
    return torch.stack([x], dim=-1)


def _coverage_indices(size: int, target: int) -> torch.Tensor:
    steps = min(size, target)
    x_lin = torch.linspace(0, size - 1, steps=steps).round().long()
    return torch.stack([x_lin], dim=1)


def sample_image(
    image: torch.Tensor,
    coords: Optional[torch.Tensor] = None,
    mode: Mode = "full",
    partial_fraction: float = 0.1,
    min_partial: int = 2048,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Return sampled points as [x, intensities...]."""
    if image.dim() != 2:
        raise ValueError(f"Expected array shape (C,N), got {tuple(image.shape)}")

    c, n = image.shape
    total = n
    flat_channels = image.reshape(c, -1).transpose(0, 1)

    if mode == "full":
        indices = torch.arange(n).unsqueeze(1)
    elif mode == "partial":
        target = max(min_partial, ceil(total * partial_fraction))
        target = min(target, total)
        base = _coverage_indices(n, target)
        need_extra = max(0, target - base.shape[0])
        if need_extra > 0:
            perm = torch.randperm(total, generator=generator)[:need_extra]
            rand_idx = perm.unsqueeze(1)
            indices = torch.cat([base, rand_idx], dim=0)
        else:
            indices = base
        indices = torch.unique(indices, dim=0)
        if indices.shape[0] > target:
            perm = torch.randperm(indices.shape[0], generator=generator)[:target]
            indices = indices[perm]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    flat_idx = indices[:, 0]
    if coords is not None:
        flat_coords = coords.reshape(1, -1).transpose(0, 1)
        sampled_coords = flat_coords[flat_idx]
    else:
        sampled_coords = _normalize_coords(indices, n)

    sampled = flat_channels[flat_idx]
    return torch.cat([sampled_coords, sampled], dim=-1)


def sample_dataset(
    dataset: Iterable[Dict[str, object]],
    mode: Mode = "full",
    partial_fraction: float = 0.1,
    min_partial: int = 2048,
    generator: Optional[torch.Generator] = None,
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for sample in dataset:
        points = sample_image(
            sample["image"], 
            coords=sample.get("coords"),
            mode=mode, 
            partial_fraction=partial_fraction, 
            min_partial=min_partial, 
            generator=generator
        )
        results.append({"pID": sample.get("pID"), "file_path": sample.get("file_path"), "points": points, "coords_raw": sample.get("coords_raw"), "coords": sample.get("coords")})
    return results
