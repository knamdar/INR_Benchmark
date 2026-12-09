"""Utilities for loading multi-channel 2D images."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


import cv2

class MultiChannelImageDataset(Dataset):
    """Dataset that loads a single video file as a single-channel 3D volume (1, T, H, W)."""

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

        # We assume all .nii.gz in this directory belong to the same single subject
        self.samples = self._gather_samples()
        if not self.samples:
            raise RuntimeError(f"No NIfTI files found under {self.data_root}")

    def _gather_samples(self) -> List[Path]:
        files: List[Path] = list(self.data_root.rglob("*.avi"))
        if not files:
            files = list(self.data_root.rglob("*.mp4"))
        sorted_files = sorted(files)
        return [sorted_files[0]] if sorted_files else []

    def __len__(self) -> int:
        return 1

    def _load_volume(self) -> torch.Tensor:
        path = self.samples[0]
        cap = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(gray)
        cap.release()
        
        # Stack into (T, H, W)
        arr = np.stack(frames, axis=0).astype(np.float32)
        vol = torch.from_numpy(arr)
        # Return as (1, T, H, W)
        return vol.unsqueeze(0)

    def _preprocess(self, image: torch.Tensor) -> torch.Tensor:
        img = image.float()
        if self.preprocess == "voxel-wise-minmax":
            ch_min = img.amin(dim=(1, 2, 3), keepdim=True)
            ch_max = img.amax(dim=(1, 2, 3), keepdim=True)
            denom = ch_max - ch_min
            img = torch.where(denom > 0, (img - ch_min) / denom, torch.zeros_like(img))
        elif self.preprocess == "voxel-wise-zscore":
            mean = img.mean(dim=(1, 2, 3), keepdim=True)
            std = img.std(dim=(1, 2, 3), keepdim=True)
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
        if index >= len(self):
            raise IndexError("Index out of bounds")
        image = self._load_volume()
        if self.preprocess != "none":
            image = self._preprocess(image)

        channels = int(image.shape[0])
        channel_names = [p.stem for p in self.samples]
        return {
            "pID": "3D_subject_1",
            "image": image,
            "channel_names": channel_names,
        }


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    ds = MultiChannelImageDataset(data_dir, preprocess="none")
    first = ds[0]
    print(f"Dataset size: {len(ds)}")
    print(f"Image shape (C,H,W): {tuple(first['image'].shape)}")
