import torch
from models import SirenINR, FeedForwardINR, WireINR
from DataLoading import MultiChannelImageDataset
from trainer import build_point_dataloader
from pathlib import Path

torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_dir = Path("/home/ernest/Desktop/Projects/INR/2D/Multi_Channel/data")

# Test with default parser behavior to make sure defaults work out of the box
import argparse
from trainer import parse_args
args = parse_args()
args.data_dir = data_dir
args.mode = "partial"
args.partial_fraction = 0.01

print(f"Default preprocess: {args.preprocess}")

dl, num_ch = build_point_dataloader(args.data_dir, mode=args.mode, partial_fraction=args.partial_fraction, preprocess=args.preprocess)
coords, target = next(iter(dl))
coords, target = coords.to(device), target.to(device)

print(f"Target min: {target.min():.4f}, max: {target.max():.4f}")

for name, ModelClass in [("FFN", FeedForwardINR), ("Siren", SirenINR), ("Wire", WireINR)]:
    model = ModelClass(hidden_dim=256, depth=4, out_dim=num_ch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.SmoothL1Loss()
    
    for i in range(200):
        opt.zero_grad()
        out = model(coords)
        loss = loss_fn(out, target)
        loss.backward()
        opt.step()
    
    print(f"{name} final loss: {loss.item():.6f}")

