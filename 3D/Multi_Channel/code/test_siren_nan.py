import torch
from models import get_model
from trainer import build_point_dataloader
from pathlib import Path

torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_dir = Path("/home/ernest/Desktop/Projects/INR/2D/Multi_Channel/data")

dl, num_ch = build_point_dataloader(data_dir, mode="partial", partial_fraction=0.01, preprocess="images-based-minmax")
coords, target = next(iter(dl))
coords, target = coords.to(device), target.to(device)

model = get_model("siren", hidden_dim=256, depth=8, out_dim=num_ch, w0=22.6, w0_hidden=36.2).to(device)
opt = torch.optim.Adam(model.parameters(), lr=3.6e-5)
loss_fn = torch.nn.SmoothL1Loss()

for i in range(10):
    opt.zero_grad()
    out = model(coords)
    loss = loss_fn(out, target)
    loss.backward()
    opt.step()
    print(f"Step {i}: loss {loss.item():.4f}, out max {out.max().item():.4f}")
    if torch.isnan(loss):
        print("NAN DETECTED")
        break
