import torch
import torch.nn as nn
from models import SirenINR, FeedForwardINR, WireINR
from DataLoading import MultiChannelImageDataset
from trainer import build_point_dataloader
from pathlib import Path

torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_dir = Path("/home/ernest/Desktop/Projects/INR/2D/Multi_Channel/data")

# Test 1: No pre-processing (Intensity range 0 - 255)
dl, num_ch = build_point_dataloader(data_dir, mode="partial", partial_fraction=0.01, preprocess="none")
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
    
    print(f"[No Prep] {name} final loss: {loss.item():.4f}, out map: {out.mean().item():.4f}")

# Test 2: Minmax pre-processing (Intensity range 0 - 1)
dl2, num_ch2 = build_point_dataloader(data_dir, mode="partial", partial_fraction=0.01, preprocess="images-based-minmax")
coords2, target2 = next(iter(dl2))
coords2, target2 = coords2.to(device), target2.to(device)

print(f"\nTarget2 min: {target2.min():.4f}, max: {target2.max():.4f}")

for name, ModelClass in [("FFN", FeedForwardINR), ("Siren", SirenINR), ("Wire", WireINR)]:
    model = ModelClass(hidden_dim=256, depth=4, out_dim=num_ch2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.SmoothL1Loss()
    
    for i in range(200):
        opt.zero_grad()
        out = model(coords2)
        loss = loss_fn(out, target2)
        loss.backward()
        opt.step()
    
    print(f"[MinMax] {name} final loss: {loss.item():.6f}, out map: {out.mean().item():.4f}")
