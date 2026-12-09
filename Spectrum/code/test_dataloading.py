import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
from DataLoading import MultiChannelImageDataset

data_dir = "/home/ernest/Desktop/Projects/INR/3D/Multi_Channel/data"
ds = MultiChannelImageDataset(data_dir, preprocess="images-based-minmax")
item = ds[0]
print("Image shape:", item['image'].shape)
print("Channels:", item['channel_names'])
