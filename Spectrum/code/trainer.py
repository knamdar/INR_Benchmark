"""Trainer for 2D multi-channel INR models."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, TensorDataset

from DataLoading import MultiChannelImageDataset
from models import MODEL_REGISTRY, get_model
from sampling import sample_image


def build_point_dataloader(
    data_dir: Path,
    mode: str = "full",
    partial_fraction: float = 0.05,
    min_partial: int = 2048,
    batch_size: int = 8192,
    preprocess: str = "none",
    generator: Optional[torch.Generator] = None,
) -> tuple[DataLoader, int]:
    ds = MultiChannelImageDataset(data_dir, preprocess=preprocess)
    all_coords = []
    all_intensity = []
    num_channels = None

    for sample in ds:
        image = sample["image"]
        if num_channels is None:
            num_channels = int(image.shape[0])
        coords_tensor = sample.get("coords")
        points = sample_image(
            image,
            coords=coords_tensor,
            mode=mode,
            partial_fraction=partial_fraction,
            min_partial=min_partial,
            generator=generator,
        )
        all_coords.append(points[:, :1])
        all_intensity.append(points[:, 1:])

    coords = torch.cat(all_coords, dim=0)
    inten = torch.cat(all_intensity, dim=0)
    dataset = TensorDataset(coords, inten)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False), int(num_channels)


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_fn: torch.nn.Module,
) -> float:
    model.train()
    total_loss = 0.0
    count = 0
    for coords, target in dataloader:
        coords = coords.to(device)
        target = target.to(device)
        optimizer.zero_grad(set_to_none=True)
        preds = model(coords)
        loss = loss_fn(preds, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * coords.shape[0]
        count += coords.shape[0]
    return total_loss / max(count, 1)


def default_save_path(models_dir: Path, model_name: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return models_dir / f"{model_name}_{ts}.pt"


def save_training_record(record_path: Path, row: dict) -> None:
    record_path.parent.mkdir(parents=True, exist_ok=True)
    if record_path.exists():
        data = json.loads(record_path.read_text())
        if not isinstance(data, list):
            data = []
    else:
        data = []
    data.append(row)
    record_path.write_text(json.dumps(data, indent=2))


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(args.seed)

    dataloader, num_channels = build_point_dataloader(
        data_dir=args.data_dir,
        mode=args.mode,
        partial_fraction=args.partial_fraction,
        min_partial=args.min_partial,
        batch_size=args.batch_size,
        preprocess=args.preprocess,
        generator=gen,
    )

    model_kwargs = {
        "hidden_dim": args.hidden_dim, 
        "depth": args.depth, 
        "out_dim": num_channels
    }
    if args.model == "siren":
        model_kwargs["w0"] = args.w0
        model_kwargs["w0_hidden"] = args.w0_hidden
    elif args.model == "wire":
        model_kwargs["omega0"] = args.omega0
        model_kwargs["sigma0"] = args.sigma0
    elif args.model == "ffn":
        model_kwargs["num_frequencies"] = args.num_frequencies

    model = get_model(args.model, **model_kwargs).to(device)

    loss_fn = torch.nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    train_start = time.perf_counter()
    final_loss = float("nan")
    for epoch in range(1, args.epochs + 1):
        final_loss = train_one_epoch(model, dataloader, optimizer, device, loss_fn)
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]
        print(f"[{args.model}] Epoch {epoch}/{args.epochs} - loss: {final_loss:.6f} - lr: {lr_now:.6e}")
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - train_start

    models_dir = Path(__file__).resolve().parent.parent / "models"
    if args.save_path is None:
        save_path = default_save_path(models_dir, args.model)
    else:
        save_path = args.save_path
    save_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_name": args.model,
        "model_kwargs": {"hidden_dim": args.hidden_dim, "depth": args.depth, "out_dim": num_channels},
        "train_args": {
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "mode": args.mode,
            "partial_fraction": args.partial_fraction,
            "min_partial": args.min_partial,
            "preprocess": args.preprocess,
            "seed": args.seed,
        },
        "num_channels": num_channels,
        "training_seconds": train_seconds,
        "final_loss": final_loss,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, save_path)
    print(f"Saved model to {save_path}")
    print(f"Training time (s): {train_seconds:.4f}")

    if args.record_file is not None:
        row = {
            "checkpoint": str(save_path),
            "model_name": args.model,
            "training_seconds": train_seconds,
            "final_loss": final_loss,
        }
        save_training_record(args.record_file, row)
        print(f"Updated training record: {args.record_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a 2D multi-channel INR model.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), default="siren")
    parser.add_argument("--mode", choices=["full", "partial"], default="full")
    parser.add_argument("--partial-fraction", type=float, default=0.05)
    parser.add_argument("--min-partial", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument(
        "--preprocess",
        choices=["none", "images-based-minmax", "images-based-zscore", "voxel-wise-minmax", "voxel-wise-zscore", "ref-mean"],
        default="images-based-minmax",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-path", type=Path, default=None)
    parser.add_argument("--w0", type=float, default=30.0)
    parser.add_argument("--w0-hidden", type=float, default=30.0)
    parser.add_argument("--omega0", type=float, default=30.0)
    parser.add_argument("--sigma0", type=float, default=10.0)
    parser.add_argument("--num-frequencies", type=int, default=10)
    parser.add_argument("--record-file", type=Path, default=Path(__file__).resolve().parent.parent / "outputs" / "training_times.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
