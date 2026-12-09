"""Utilities to reconstruct 1D tabular from INR models."""

from typing import Tuple
import torch

def _get_device(model: torch.nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    return torch.device("cpu")

def _prepare_coords(resolution: int) -> torch.Tensor:
    x_lin = torch.linspace(-1.0, 1.0, steps=resolution)
    coords = torch.stack([x_lin], dim=-1)
    return coords.reshape(-1, 1)

def reconstruct_image(
    model: torch.nn.Module,
    resolution: int,
    out_channels: int,
    coords: torch.Tensor = None,
    batch_size: int = 65536,
    device: torch.device = None,
) -> torch.Tensor:
    """Returns tensor shaped (C, N)."""
    device = device or _get_device(model)
    if coords is None:
        coords = _prepare_coords(resolution).to(device)
    else:
        coords = coords.reshape(-1, 1).to(device)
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

    img = flat.reshape(resolution, out_channels)
    return img.permute(1, 0).contiguous()
