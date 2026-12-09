import torch
import torch.nn as nn
from models import SirenINR, FeedForwardINR, WireINR

torch.manual_seed(0)
coords = torch.rand(1000, 2) * 2 - 1
target = torch.rand(1000, 3) * 255.0

siren = SirenINR(hidden_dim=256, depth=4, out_dim=3)
ffn = FeedForwardINR(hidden_dim=256, depth=4, out_dim=3)
wire = WireINR(hidden_dim=256, depth=4, out_dim=3)

loss_fn = torch.nn.SmoothL1Loss()
for name, model in [("FFN", ffn), ("Siren", siren), ("Wire", wire)]:
    out = model(coords)
    loss = loss_fn(out, target)
    loss.backward()
    
    grad_norm = sum(p.grad.detach().data.norm(2).item()**2 for p in model.parameters() if p.grad is not None)**0.5
    print(f"{name} init loss: {loss.item():.4f}, grad norm: {grad_norm:.4f}, out min: {out.min():.4f}, max: {out.max():.4f}")

