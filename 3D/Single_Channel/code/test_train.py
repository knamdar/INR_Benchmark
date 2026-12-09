import torch
from models import SirenINR, FeedForwardINR, WireINR

torch.manual_seed(0)
siren = SirenINR(hidden_dim=256, depth=4).cuda()
ffn = FeedForwardINR(hidden_dim=256, depth=4).cuda()
wire = WireINR(hidden_dim=256, depth=4).cuda()

x = torch.rand(1000, 2).cuda() * 2 - 1
y = torch.rand(1000, 3).cuda()

def get_grad_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.detach().data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5

loss_fn = torch.nn.SmoothL1Loss()
for name, model in [("FFN", ffn), ("Siren", siren), ("Wire", wire)]:
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = loss_fn(model(x), y)
    loss.backward()
    print(f"{name} init loss: {loss.item():.4f}, grad norm: {get_grad_norm(model):.4f}")
