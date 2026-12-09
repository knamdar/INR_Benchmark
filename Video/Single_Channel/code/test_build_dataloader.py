import sys
from pathlib import Path
import torch
sys.path.append(str(Path(__file__).resolve().parent))
from trainer import build_point_dataloader

data_dir = "/home/ernest/Desktop/Projects/INR/3D/Multi_Channel/data"
gen = torch.Generator().manual_seed(42)
dl, ch = build_point_dataloader(data_dir, mode="partial", partial_fraction=0.01, min_partial=1024, batch_size=8192, preprocess="images-based-minmax", generator=gen)
print("Channels:", ch)
for coords, target in dl:
    print(coords.shape, target.shape)
    break
