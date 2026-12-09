"""Reconstruct multi-channel 2D images, compute metrics, and compare models."""

import argparse
import csv
import json
import math
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image

from DataLoading import MultiChannelImageDataset
from models import SirenINR, get_model
from reconstruct import reconstruct_image


def load_checkpoint(path: Path, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, object]]:
    blob = torch.load(path, map_location=device)
    if isinstance(blob, dict) and "state_dict" in blob and "model_name" in blob:
        model_name = str(blob["model_name"])
        model_kwargs = dict(blob.get("model_kwargs", {}))
        model = get_model(model_name, **model_kwargs).to(device)
        model.load_state_dict(blob["state_dict"])
        meta = {
            "model_name": model_name,
            "num_channels": int(blob.get("num_channels", model_kwargs.get("out_dim", 3))),
            "training_seconds": float(blob.get("training_seconds", float("nan"))),
            "checkpoint": str(path),
        }
        return model, meta

    model = SirenINR(out_dim=3).to(device)
    model.load_state_dict(blob)
    return model, {"model_name": "siren", "num_channels": 3, "training_seconds": float("nan"), "checkpoint": str(path)}


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    diff = pred - target
    mae = torch.mean(torch.abs(diff)).item()
    mse = torch.mean(diff * diff).item()
    rmse = math.sqrt(max(mse, 0.0))

    dynamic_range = (target.max() - target.min()).item()
    if mse <= 1e-12:
        psnr = float("inf")
    elif dynamic_range <= 1e-12:
        psnr = float("nan")
    else:
        psnr = 20.0 * math.log10(dynamic_range) - 10.0 * math.log10(mse)

    mu_x = pred.mean()
    mu_y = target.mean()
    sigma_x = pred.var(unbiased=False)
    sigma_y = target.var(unbiased=False)
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean()
    c1 = (0.01 * max(dynamic_range, 1e-6)) ** 2
    c2 = (0.03 * max(dynamic_range, 1e-6)) ** 2
    ssim_num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    ssim_den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    ssim = (ssim_num / ssim_den).item() if torch.abs(ssim_den) > 0 else float("nan")

    return {"mae": mae, "mse": mse, "rmse": rmse, "psnr": psnr, "ssim": ssim}


def resolve_checkpoints(args: argparse.Namespace) -> List[Path]:
    ckpts: List[Path] = []
    if args.checkpoint is not None:
        ckpts.append(args.checkpoint.resolve())
    if args.checkpoints:
        ckpts.extend([Path(p).resolve() for p in args.checkpoints])

    models_dir = args.models_dir.resolve()
    if args.use_latest:
        all_ckpts = sorted(models_dir.glob("*.pt"))
        if not all_ckpts:
            raise FileNotFoundError(f"No checkpoints found under {models_dir}")
        ckpts.append(all_ckpts[-1])
    if args.use_all:
        all_ckpts = sorted(models_dir.glob("*.pt"))
        if not all_ckpts:
            raise FileNotFoundError(f"No checkpoints found under {models_dir}")
        ckpts.extend(all_ckpts)

    if not ckpts:
        raise ValueError("No checkpoints provided.")

    seen = set()
    unique = []
    for p in ckpts:
        sp = str(p)
        if sp not in seen:
            unique.append(p)
            seen.add(sp)
    return unique


import cv2

def save_video(image_cdhw: torch.Tensor, out_path: Path, fps: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = image_cdhw.detach().cpu().float()
    
    if img.shape[0] == 1:
        arr = img[0].numpy()
        mn, mx = arr.min(), arr.max()
        if mx - mn > 0:
            arr = (arr - mn) / (mx - mn)
        arr = (arr * 255.0).astype(np.uint8)
        
        T, H, W = arr.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') if out_path.suffix == '.mp4' else cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(str(out_path), fourcc, float(fps), (W, H), isColor=False)
        
        for t in range(T):
            out.write(arr[t])
            
        out.release()
    else:
        # Expected (3, T, H, W)
        arr = img.permute(1, 2, 3, 0).numpy() # (T, H, W, 3)
        mn, mx = arr.min(), arr.max()
        if mx - mn > 0:
            arr = (arr - mn) / (mx - mn)
        arr = (arr * 255.0).astype(np.uint8)
        
        T, H, W, C = arr.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') if out_path.suffix == '.mp4' else cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(str(out_path), fourcc, float(fps), (W, H), isColor=True)
        
        for t in range(T):
            # Convert RGB to BGR for cv2
            frame_bgr = cv2.cvtColor(arr[t], cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
            
        out.release()


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = resolve_checkpoints(args)

    ds = MultiChannelImageDataset(args.data_dir.resolve(), preprocess=args.preprocess)
    first = ds[0]
    target = first["image"].float()
    channel_names = list(first["channel_names"])
    resolution = tuple(target.shape[1:])

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_video(target, out_dir / "reference.avi")

    rows: List[Dict[str, object]] = []
    for ckpt in ckpts:
        model, meta = load_checkpoint(ckpt, device)
        out_channels = int(meta["num_channels"])
        recon = reconstruct_image(model, resolution=resolution, out_channels=out_channels, batch_size=args.batch_size, device=device)

        overall = compute_metrics(recon, target.to(recon.device))
        row: Dict[str, object] = {
            "checkpoint": str(ckpt),
            "model_name": meta["model_name"],
            "training_seconds": meta["training_seconds"],
            **overall,
        }

        for c in range(out_channels):
            ch_metrics = compute_metrics(recon[c], target[c].to(recon.device))
            ch = channel_names[c] if c < len(channel_names) else f"ch{c}"
            row[f"mae_{ch}"] = ch_metrics["mae"]
            row[f"mse_{ch}"] = ch_metrics["mse"]
            row[f"rmse_{ch}"] = ch_metrics["rmse"]
            row[f"psnr_{ch}"] = ch_metrics["psnr"]
            row[f"ssim_{ch}"] = ch_metrics["ssim"]

        rows.append(row)

        save_video(recon, out_dir / f"reconstructed_{ckpt.stem}.avi")
        t = row["training_seconds"]
        ttxt = f"{t:.4f}" if isinstance(t, float) and math.isfinite(t) else "nan"
        print(
            f"{ckpt.name} | model={row['model_name']} | train_s={ttxt} | "
            f"MAE={row['mae']:.6f} MSE={row['mse']:.6f} RMSE={row['rmse']:.6f} PSNR={row['psnr']:.4f} SSIM={row['ssim']:.4f}"
        )

    if args.metrics_json is not None:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(rows, indent=2))
        print(f"Saved metrics JSON: {args.metrics_json}")

    if args.metrics_csv is not None:
        args.metrics_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames: List[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with args.metrics_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved metrics CSV: {args.metrics_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconstruct and evaluate 2D multi-channel INR checkpoints.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parent.parent / "models")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent.parent / "reconstructed_images")

    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument(
        "--preprocess",
        choices=["none", "images-based-minmax", "images-based-zscore", "voxel-wise-minmax", "voxel-wise-zscore"],
        default="images-based-minmax",
    )
    parser.add_argument("--use-latest", action="store_true")
    parser.add_argument("--use-all", action="store_true")

    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--metrics-json", type=Path, default=Path(__file__).resolve().parent.parent / "outputs" / "metrics_summary.json")
    parser.add_argument("--metrics-csv", type=Path, default=Path(__file__).resolve().parent.parent / "outputs" / "metrics_summary.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
