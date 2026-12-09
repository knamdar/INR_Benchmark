import torch
import torch.nn as nn
from models import SirenINR, FeedForwardINR, WireINR

torch.manual_seed(0)
coords = torch.rand(100, 2) * 2 - 1
# Let's try to fit a simple function: sum of coordinates
target = coords.sum(dim=-1, keepdim=True).expand(-1, 3)

siren = SirenINR(hidden_dim=256, depth=4, out_dim=3)
ffn = FeedForwardINR(hidden_dim=256, depth=4, out_dim=3)
wire = WireINR(hidden_dim=256, depth=4, out_dim=3)

loss_fn = torch.nn.SmoothL1Loss()
for name, model in [("FFN", ffn), ("Siren", siren), ("Wire", wire)]:
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for i in range(500):
        opt.zero_grad()
        out = model(coords)
        loss = loss_fn(out, target)
        loss.backward()
        opt.step()
    print(f"{name} final loss: {loss.item():.6f}")

