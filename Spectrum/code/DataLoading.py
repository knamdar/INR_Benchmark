"""Utilities for loading multi-channel 2D images."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


import pandas as pd

class MultiChannelImageDataset(Dataset):
    """Dataset that loads 2-column txt spectrum files as 1D tensors (1, N)."""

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
            "ref-mean",
        }
        if preprocess not in valid:
            raise ValueError(f"preprocess must be one of {valid}, got {preprocess}")
        self.preprocess = preprocess

        # We assume all .nii.gz in this directory belong to the same single subject
        self.samples = self._gather_samples()
        if not self.samples:
            raise RuntimeError(f"No NIfTI files found under {self.data_root}")

    def _gather_samples(self) -> List[Path]:
        files: List[Path] = list(self.data_root.rglob("*.txt"))
        sorted_files = sorted(files)
        return [sorted_files[0]] if sorted_files else []

    def __len__(self) -> int:
        return 1

    def _load_volume(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path = self.samples[0]
        df = pd.read_csv(str(path), sep=None, engine='python', header=None)
        
        coords_raw = df.iloc[:, 0].values.astype(np.float32)
        c_min, c_max = coords_raw.min(), coords_raw.max()
        if c_max > c_min:
            coords_norm = 2.0 * (coords_raw - c_min) / (c_max - c_min) - 1.0
        else:
            coords_norm = coords_raw - c_min
        coords_tensor = torch.from_numpy(coords_norm).unsqueeze(0)
        
        coords_original = torch.from_numpy(coords_raw).unsqueeze(0)
        
        intensity = df.iloc[:, 1].values.astype(np.float32)
        vol = torch.from_numpy(intensity).unsqueeze(0)
        
        return coords_tensor, vol, coords_original

    def _preprocess(self, image: torch.Tensor) -> torch.Tensor:
        img = image.float()
        if self.preprocess == "voxel-wise-minmax":
            ch_min = img.amin(dim=(1,), keepdim=True)
            ch_max = img.amax(dim=(1,), keepdim=True)
            denom = ch_max - ch_min
            img = torch.where(denom > 0, (img - ch_min) / denom, torch.zeros_like(img))
        elif self.preprocess == "voxel-wise-zscore":
            mean = img.mean(dim=(1,), keepdim=True)
            std = img.std(dim=(1,), keepdim=True)
            img = torch.where(std > 0, (img - mean) / std, img - mean)
        elif self.preprocess == "images-based-minmax":
            mn = img.min()
            mx = img.max()
            img = (img - mn) / (mx - mn) if (mx - mn) > 0 else torch.zeros_like(img)
        elif self.preprocess == "images-based-zscore":
            mean = img.mean()
            std = img.std()
            img = (img - mean) / std if std > 0 else img - mean
        elif self.preprocess == "ref-mean":
            ref_path = self.data_root / "Ref.csv"
            if ref_path.exists():
                ref_df = pd.read_csv(str(ref_path))
                ref_mean = ref_df.mean(numeric_only=True).values.astype(np.float32)
                ref_mean_tensor = torch.from_numpy(ref_mean).unsqueeze(0)
                denom = torch.where(ref_mean_tensor != 0, ref_mean_tensor, torch.ones_like(ref_mean_tensor))
                img = img / denom
            else:
                raise FileNotFoundError(f"ref-mean preprocessing requires {ref_path}")
        return img

    def __getitem__(self, index: int) -> Dict[str, object]:
        if index >= len(self):
            raise IndexError("Index out of bounds")
        coords, image, coords_raw = self._load_volume()
        if self.preprocess != "none":
            image = self._preprocess(image)

        channels = int(image.shape[0])
        channel_names = ["intensity"]
        return {
            "pID": "Spectrum",
            "image": image,
            "coords": coords,
            "coords_raw": coords_raw,
            "channel_names": channel_names,
        }


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    ds = MultiChannelImageDataset(data_dir, preprocess="none")
    first = ds[0]
    print(f"Dataset size: {len(ds)}")
    print(f"Data shape (C,N): {tuple(first['image'].shape)}")
