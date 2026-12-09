import torch
from models import SirenINR

model = SirenINR(hidden_dim=256, depth=8, out_dim=3, w0=22.6, w0_hidden=36.2)
x = torch.randn(10, 2)
for i, layer in enumerate(model.hidden):
    x = layer(x)
    print(f"Layer {i}: max {x.max().item():.4f}, min {x.min().item():.4f}, std {x.std().item():.4f}")

out = model.final(x)
print(f"Final out max {out.max().item():.4f}, min {out.min().item():.4f}, std {out.std().item():.4f}")

