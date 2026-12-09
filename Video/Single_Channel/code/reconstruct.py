"""Utilities to reconstruct multi-channel 2D images from INR models."""

from typing import Tuple

import torch


def _get_device(model: torch.nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def _prepare_coords(resolution: Tuple[int, int, int]) -> torch.Tensor:
    d, h, w = resolution
    z_lin = torch.linspace(-1.0, 1.0, steps=d)
    y_lin = torch.linspace(-1.0, 1.0, steps=h)
    x_lin = torch.linspace(-1.0, 1.0, steps=w)
    zz, yy, xx = torch.meshgrid(z_lin, y_lin, x_lin, indexing="ij")
    coords = torch.stack([xx, yy, zz], dim=-1)
    return coords.reshape(-1, 3)

def reconstruct_image(
    model: torch.nn.Module,
    resolution: Tuple[int, int, int],
    out_channels: int,
    batch_size: int = 65536,
    device: torch.device = None,
) -> torch.Tensor:
    """Returns tensor shaped (C, D, H, W)."""
    device = device or _get_device(model)
    coords = _prepare_coords(resolution).to(device)
    outputs = []

    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, coords.shape[0], batch_size):
            chunk = coords[start : start + batch_size]
            pred = model(chunk)
            if pred.dim() == 1:
                pred = pred.unsqueeze(-1)
            outputs.append(pred)

    if was_training:
        model.train()

    flat = torch.cat(outputs, dim=0)
    if flat.shape[1] != out_channels:
        raise ValueError(f"Model output channels {flat.shape[1]} != expected {out_channels}")

    img = flat.reshape(resolution[0], resolution[1], resolution[2], out_channels)
    return img.permute(3, 0, 1, 2).contiguous()
