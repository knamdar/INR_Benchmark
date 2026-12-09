import torch
from trainer import build_point_dataloader
from models import get_model
from reconstruct_and_eval import reconstruct_image, compute_metrics
from pathlib import Path

torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_dir = Path("/home/ernest/Desktop/Projects/INR/2D/Multi_Channel/data")

# 1. Train models on full image to overfit properly
dl, num_ch = build_point_dataloader(data_dir, mode="full", preprocess="images-based-minmax")
coords, target = next(iter(dl))
coords, target = coords.to(device), target.to(device)

print(f"Target min: {target.min():.4f}, max: {target.max():.4f}")

models = {}
for name in ["siren", "wire"]:
    model = get_model(name, hidden_dim=256, depth=4, out_dim=num_ch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.SmoothL1Loss()
    
    for i in range(200):
        opt.zero_grad()
        out = model(coords)
        loss = loss_fn(out, target)
        loss.backward()
        opt.step()
    
    print(f"{name} final train loss: {loss.item():.6f}")
    models[name] = model

# 2. Reconstruct the whole image
from DataLoading import MultiChannelImageDataset
ds = MultiChannelImageDataset(data_dir, preprocess="images-based-minmax")
first_image = ds[0]["image"].to(device)
_, h, w = first_image.shape

for name, model in models.items():
    recon = reconstruct_image(model, resolution=(h, w), out_channels=num_ch, device=device)
    metrics = compute_metrics(recon, first_image)
    print(f"Reconstruction {name} PSNR: {metrics['psnr']:.2f}, SSIM: {metrics['ssim']:.2f}")

