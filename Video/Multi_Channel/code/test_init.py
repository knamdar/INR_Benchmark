import torch
from models import SirenINR, FeedForwardINR, WireINR

siren = SirenINR()
ffn = FeedForwardINR()
wire = WireINR()

print(f"Siren final weight std: {siren.final.weight.std().item():.6f}")
print(f"FFN final weight std: {ffn.net[-1].weight.std().item():.6f}")
print(f"Wire final weight std: {wire.final.weight.std().item():.6f}")

x = torch.randn(10, 2)
print(f"Siren output std: {siren(x).std().item():.6f}")
print(f"FFN output std: {ffn(x).std().item():.6f}")
print(f"Wire output std: {wire(x).std().item():.6f}")
