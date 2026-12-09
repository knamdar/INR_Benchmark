import sys
from pathlib import Path
import torch
sys.path.append(str(Path(__file__).resolve().parent))
from DataLoading import MultiChannelImageDataset
from sampling import sample_image

data_dir = "/home/ernest/Desktop/Projects/INR/3D/Multi_Channel/data"
ds = MultiChannelImageDataset(data_dir, preprocess="images-based-minmax")
item = ds[0]
print("Image shape:", item['image'].shape)
gen = torch.Generator().manual_seed(0)
pts = sample_image(item['image'], mode="partial", partial_fraction=0.01, min_partial=1024, generator=gen)
print("Points shape:", pts.shape)
