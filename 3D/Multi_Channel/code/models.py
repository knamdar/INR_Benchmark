"""Model definitions for 2D multi-channel INR experiments."""

from typing import Dict

import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, in_features: int, num_frequencies: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_frequencies = num_frequencies
        self.out_dim = in_features + 2 * in_features * num_frequencies

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        out = [coords]
        for i in range(self.num_frequencies):
            freq = 2.0 ** i * math.pi
            out.append(torch.sin(freq * coords))
            out.append(torch.cos(freq * coords))
        return torch.cat(out, dim=-1)


class FeedForwardINR(nn.Module):
    def __init__(self, in_dim: int = 3, hidden_dim: int = 256, depth: int = 6, out_dim: int = 3, num_frequencies: int = 10) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
            
        self.pe = PositionalEncoding(in_dim, num_frequencies)
        pe_dim = self.pe.out_dim
        
        layers = [nn.Linear(pe_dim, hidden_dim), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        encoded = self.pe(coords)
        return self.net(encoded)


class SineLayer(nn.Linear):
    def __init__(self, in_features: int, out_features: int, w0: float = 30.0, c: float = 6.0, is_first: bool = False):
        self.w0 = w0
        self.is_first = is_first
        self.c = c
        super().__init__(in_features, out_features)

    def reset_parameters(self) -> None:
        with torch.no_grad():
            if self.is_first:
                bound = 1 / self.in_features
                self.weight.uniform_(-bound, bound)
            else:
                bound = (self.c / self.in_features) ** 0.5 / self.w0
                self.weight.uniform_(-bound, bound)
            
            if self.bias is not None:
                b_bound = (self.c / self.in_features) ** 0.5
                self.bias.uniform_(-b_bound, b_bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * super().forward(x))


class SirenINR(nn.Module):
    def __init__(
        self,
        in_dim: int = 3,
        hidden_dim: int = 256,
        depth: int = 6,
        out_dim: int = 3,
        w0: float = 30.0,
        w0_hidden: float = 30.0,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
        layers = [SineLayer(in_dim, hidden_dim, w0=w0, is_first=True)]
        for _ in range(depth - 2):
            layers.append(SineLayer(hidden_dim, hidden_dim, w0=w0_hidden, is_first=False))
        self.hidden = nn.Sequential(*layers)
        self.final = nn.Linear(hidden_dim, out_dim)
        with torch.no_grad():
            bound = (6 / hidden_dim) ** 0.5
            self.final.weight.uniform_(-bound, bound)
            nn.init.zeros_(self.final.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.final(self.hidden(coords))


class WireLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, omega0: float = 30.0, sigma0: float = 10.0) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.omega0 = omega0
        self.sigma0 = sigma0
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            bound = 1.0 / max(self.linear.in_features, 1)
            self.linear.weight.uniform_(-bound, bound)
            if self.linear.bias is not None:
                self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.linear(x)
        return torch.sin(self.omega0 * z) * torch.exp(-((self.sigma0 * z) ** 2))


class WireINR(nn.Module):
    def __init__(
        self,
        in_dim: int = 3,
        hidden_dim: int = 256,
        depth: int = 6,
        out_dim: int = 3,
        omega0: float = 30.0,
        sigma0: float = 10.0,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
        layers = [WireLayer(in_dim, hidden_dim, omega0=omega0, sigma0=sigma0)]
        for _ in range(depth - 2):
            layers.append(WireLayer(hidden_dim, hidden_dim, omega0=omega0, sigma0=sigma0))
        self.hidden = nn.Sequential(*layers)
        self.final = nn.Linear(hidden_dim, out_dim)
        with torch.no_grad():
            bound = 1.0 / max(hidden_dim, 1)
            self.final.weight.uniform_(-bound, bound)
            nn.init.zeros_(self.final.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.final(self.hidden(coords))


MODEL_REGISTRY = {"ffn": FeedForwardINR, "siren": SirenINR, "wire": WireINR}


def get_model(model_name: str, **kwargs: Dict) -> nn.Module:
    key = model_name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key](**kwargs)


__all__ = ["FeedForwardINR", "SirenINR", "WireINR", "MODEL_REGISTRY", "get_model"]
