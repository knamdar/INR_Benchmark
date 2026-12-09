import torch
from trainer import build_point_dataloader
from models import get_model
from reconstruct_and_eval import reconstruct_image, compute_metrics
from DataLoading import MultiChannelImageDataset
from pathlib import Path
import math

torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_dir = Path("/home/ernest/Desktop/Projects/INR/2D/Multi_Channel/data")

dl, num_ch = build_point_dataloader(data_dir, mode="full", batch_size=65536, preprocess="images-based-minmax")

ds = MultiChannelImageDataset(data_dir, preprocess="images-based-minmax")
first_image = ds[0]["image"].to(device)
_, h, w = first_image.shape

for name in ["siren", "wire"]:
    model = get_model(name, hidden_dim=256, depth=4, out_dim=num_ch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.SmoothL1Loss()
    
    # Train 50 epochs over all batches
    for epoch in range(15):
        epoch_loss = 0
        count = 0
        for coords, target in dl:
            coords, target = coords.to(device), target.to(device)
            opt.zero_grad()
            out = model(coords)
            loss = loss_fn(out, target)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(coords)
            count += len(coords)
        
    print(f"{name} final train loss: {epoch_loss/max(count, 1):.6f}")

    recon = reconstruct_image(model, resolution=(h, w), out_channels=num_ch, device=device)
    metrics = compute_metrics(recon, first_image)
    print(f"Reconstruction {name} PSNR: {metrics['psnr']:.2f}, SSIM: {metrics['ssim']:.2f}")

