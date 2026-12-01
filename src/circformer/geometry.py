"""Cyclic geometry. Token zero is a storage coordinate, not a biological boundary."""
import math

import torch
from torch import nn


class HarmonicRoPE(nn.Module):
    def __init__(self, head_dim: int, min_wavelength: float = 3, max_wavelength: float = 8192):
        super().__init__()
        if head_dim < 4 or head_dim % 2:
            raise ValueError("RoPE head dimension must be even and at least four")
        exponent = torch.linspace(0, 1, head_dim // 2 - 1, dtype=torch.float64)
        self.register_buffer("wavelengths", min_wavelength * (max_wavelength / min_wavelength) ** exponent,
                             persistent=False)

    def forward(self, position, extent, mode="harmonic"):
        if mode == "linear_rope":
            n = self.wavelengths.numel() + 1
            frequency = 10000.0 ** (-torch.arange(n, device=position.device, dtype=torch.float64) / n)
            angles = position[:, None] * frequency
        else:
            length = extent[:, None]
            nyquist = length // 2
            frequency = torch.minimum((length / self.wavelengths.double()).round().long(), nyquist)
            fundamental = torch.minimum(torch.ones_like(nyquist), nyquist)
            frequency = torch.cat((frequency, fundamental), dim=-1)
            # Integer residues evaluate an identical sampled phase at equivalent coordinates.
            residue = (position[:, None] * frequency).remainder(length)
            angles = residue.double() * (2 * math.pi / length.double())
        return angles.cos().float(), angles.sin().float()


def rotate_pairs(x, cosine, sine):
    pairs = x.float().unflatten(-1, (-1, 2))
    a, b = pairs.unbind(-1)
    cs, sn = cosine[:, None, :], sine[:, None, :]
    return torch.stack((a * cs - b * sn, b * cs + a * sn), dim=-1).flatten(-2).to(x.dtype)


def signed_distance(source, target, length):
    """Even-length antipodes always use the negative representative."""
    return (source - target + length // 2).remainder(length) - length // 2


def shift_window(sequence, start, extent, circular):
    if circular:
        return (start + torch.arange(extent, device=sequence.device)).remainder(len(sequence))
    return torch.arange(max(0, start), min(len(sequence), start + extent), device=sequence.device)
