"""Utilities for loading multi-channel 2D images."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class MultiChannelImageDataset(Dataset):
    """Dataset that loads one RGB/multi-channel image per file."""

    def __init__(self, data_root: Path, preprocess: str = "none") -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        if not self.data_root.exists():
            raise FileNotFoundError(f"Data root does not exist: {self.data_root}")

        valid = {
            "none",
            "images-based-minmax",
            "images-based-zscore",
            "voxel-wise-minmax",
            "voxel-wise-zscore",
        }
        if preprocess not in valid:
            raise ValueError(f"preprocess must be one of {valid}, got {preprocess}")
        self.preprocess = preprocess

        self.samples = self._gather_samples()
        if not self.samples:
            raise RuntimeError(f"No image files found under {self.data_root}")

    def _gather_samples(self) -> List[Path]:
        exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
        files: List[Path] = []
        for ext in exts:
            files.extend(self.data_root.rglob(ext))
        return sorted(files)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> torch.Tensor:
        arr = np.array(Image.open(path).convert("L"), dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[..., None]
        # (H, W, C) -> (C, H, W)
        return torch.from_numpy(arr).permute(2, 0, 1)

    def _preprocess(self, image: torch.Tensor) -> torch.Tensor:
        img = image.float()
        if self.preprocess == "voxel-wise-minmax":
            ch_min = img.amin(dim=(1, 2), keepdim=True)
            ch_max = img.amax(dim=(1, 2), keepdim=True)
            denom = ch_max - ch_min
            img = torch.where(denom > 0, (img - ch_min) / denom, torch.zeros_like(img))
        elif self.preprocess == "voxel-wise-zscore":
            mean = img.mean(dim=(1, 2), keepdim=True)
            std = img.std(dim=(1, 2), keepdim=True)
            img = torch.where(std > 0, (img - mean) / std, img - mean)
        elif self.preprocess == "images-based-minmax":
            mn = img.min()
            mx = img.max()
            img = (img - mn) / (mx - mn) if (mx - mn) > 0 else torch.zeros_like(img)
        elif self.preprocess == "images-based-zscore":
            mean = img.mean()
            std = img.std()
            img = (img - mean) / std if std > 0 else img - mean
        return img

    def __getitem__(self, index: int) -> Dict[str, object]:
        path = self.samples[index]
        image = self._load_image(path)
        if self.preprocess != "none":
            image = self._preprocess(image)

        channels = int(image.shape[0])
        channel_names = [f"ch{i}" for i in range(channels)]
        return {
            "pID": path.stem,
            "image": image,
            "file_path": str(path),
            "channel_names": channel_names,
        }


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    ds = MultiChannelImageDataset(data_dir, preprocess="none")
    first = ds[0]
    print(f"Dataset size: {len(ds)}")
    print(f"Image shape (C,H,W): {tuple(first['image'].shape)}")
