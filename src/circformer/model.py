"""Packed transformer encoder with optional directed sparse structure messages."""
from dataclasses import dataclass
import importlib

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .geometry import HarmonicRoPE, rotate_pairs, signed_distance


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 16
    width: int = 768
    heads: int = 12
    layers: int = 12
    ffn_width: int = 3072
    dropout: float = 0.1
    layer_norm_eps: float = 1e-12
    position: str = "harmonic"
    structure: bool = True
    checkpointing: bool = True
    attention_backend: str = "sdpa"
    max_absolute_positions: int = 514

    def __post_init__(self):
        if self.heads < 1 or self.width % self.heads or self.width // self.heads % 2 or self.width // self.heads < 4:
            raise ValueError("Attention requires integral even head dimensions")
        if self.position not in {"harmonic", "absolute", "linear_rope", "none", "local"}:
            raise ValueError(f"Unknown position encoding {self.position}")
        if self.attention_backend not in {"sdpa", "flash_varlen"}:
            raise ValueError(f"Unknown backend {self.attention_backend}")


@dataclass
class PackedBatch:
    tokens: torch.Tensor
    lengths: tuple[int, ...]
    circular: tuple[bool, ...]
    edge_index: torch.Tensor
    edge_probability: torch.Tensor

    def __post_init__(self):
        if not self.lengths or min(self.lengths) < 1 or sum(self.lengths) != len(self.tokens):
            raise ValueError("Packed lengths must describe every token")
        if len(self.circular) != len(self.lengths):
            raise ValueError("Topology required for each sequence")

    def to(self, device):
        return PackedBatch(self.tokens.to(device), self.lengths, self.circular,
                           self.edge_index.to(device), self.edge_probability.to(device))

    @property
    def pointers(self):
        offsets = [0]
        for length in self.lengths:
            offsets.append(offsets[-1] + length)
        return offsets

    def positions(self):
        dev = self.tokens.device
        position = torch.cat([torch.arange(n, device=dev) for n in self.lengths])
        extent = torch.cat([torch.full((n,), n if c else 2 * n, device=dev, dtype=torch.long)
                            for n, c in zip(self.lengths, self.circular)])
        return position, extent


class PackedAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.width // config.heads
        self.query = nn.Linear(config.width, config.width)
        self.key = nn.Linear(config.width, config.width)
        self.value = nn.Linear(config.width, config.width)
        self.output = nn.Linear(config.width, config.width)
        self.dropout = config.dropout
        self.backend = config.attention_backend
        self.causal = config.position == "linear_rope"

    def forward(self, h, batch, phase):
        q, k, v = (layer(h).reshape(len(h), self.heads, self.head_dim)
                   for layer in (self.query, self.key, self.value))
        if phase is not None:
            q, k = rotate_pairs(q, *phase), rotate_pairs(k, *phase)
        dropout = self.dropout if self.training else 0.
        if self.backend == "flash_varlen":
            if not q.is_cuda or q.dtype not in {torch.bfloat16, torch.float16}:
                raise RuntimeError("flash_varlen requires CUDA and fp16/bf16 autocast")
            flash = importlib.import_module("flash_attn").flash_attn_varlen_func
            cu = torch.tensor(batch.pointers, dtype=torch.int32, device=q.device)
            result = flash(q, k, v, cu, cu, max(batch.lengths), max(batch.lengths),
                           dropout_p=dropout, causal=self.causal)
        else:
            result = torch.cat([
                F.scaled_dot_product_attention(q[a:b].transpose(0, 1)[None],
                    k[a:b].transpose(0, 1)[None], v[a:b].transpose(0, 1)[None],
                    dropout_p=dropout, is_causal=self.causal)[0].transpose(0, 1)
                for a, b in zip(batch.pointers, batch.pointers[1:])
            ])
        return self.output(result.reshape_as(h))


class SparsePairMessages(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=eps)
        self.edge = nn.Linear(width + 32, width)
        self.out = nn.Linear(width, width, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
        self.register_buffer("centers", torch.linspace(0, 1, 12), persistent=False)
        self.register_buffer("distance_centers", torch.linspace(0, 1, 8), persistent=False)

    def forward(self, h, batch, position, extent):
        if batch.edge_index.numel() == 0:
            return h
        target, source = batch.edge_index
        p = batch.edge_probability.float()
        delta = signed_distance(position[source], position[target], extent[target]).float()
        rbf_probability = torch.exp(-32 * (p[:, None] - self.centers).square())
        rbf_direction = torch.exp(-32 * ((delta / extent[target] + .5)[:, None] - self.centers).square())
        distance = (delta.abs() / 500).clamp(max=1)
        rbf_distance = torch.exp(-32 * (distance[:, None] - self.distance_centers).square())
        edge_input = torch.cat((self.norm(h)[source], rbf_probability, rbf_direction, rbf_distance), dim=-1)
        weighted = F.silu(self.edge(edge_input)) * p[:, None]
        aggregated = torch.zeros_like(h).index_add(0, target, weighted.to(h.dtype))
        return h + self.gate.tanh() * self.out(aggregated)


class EncoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = PackedAttention(config)
        self.attention_norm = nn.LayerNorm(config.width, eps=config.layer_norm_eps)
        self.ffn_in = nn.Linear(config.width, config.ffn_width)
        self.ffn_out = nn.Linear(config.ffn_width, config.width)
        self.output_norm = nn.LayerNorm(config.width, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)
        self.structure = SparsePairMessages(config.width, config.layer_norm_eps) if config.structure else None

    def forward(self, h, batch, phase, position, extent, use_structure):
        h = self.attention_norm(h + self.dropout(self.attention(h, batch, phase)))
        h = self.output_norm(h + self.dropout(self.ffn_out(F.gelu(self.ffn_in(h)))))
        if use_structure and self.structure is not None:
            h = self.structure(h, batch, position, extent)
        return h


class CircularEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.type_embedding = nn.Parameter(torch.zeros(config.width))
        self.embedding_norm = nn.LayerNorm(config.width, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(EncoderBlock(config) for _ in range(config.layers))
        self.rope = HarmonicRoPE(config.width // config.heads)
        self.absolute = nn.Embedding(config.max_absolute_positions, config.width) if config.position == "absolute" else None
        self.local = nn.Conv1d(config.width, config.width, 3, groups=config.width) if config.position == "local" else None

    def forward(self, batch, use_structure=True):
        pos, extent = batch.positions()
        h = self.embedding(batch.tokens) + self.type_embedding
        if self.absolute is not None:
            if max(batch.lengths) > self.config.max_absolute_positions:
                raise ValueError("Absolute-position reference needs explicit windowing or truncation")
            h = h + self.absolute(pos)
        h = self.dropout(self.embedding_norm(h))
        if self.local is not None:
            h = h + torch.cat([
                self.local(F.pad(row.T[None], (1, 1), mode="circular" if circle else "constant"))[0].T
                for row, circle in zip(h.split(batch.lengths), batch.circular)
            ])
        phase = self.rope(pos, extent, self.config.position) if self.config.position in {"harmonic", "linear_rope"} else None
        for layer in self.blocks:
            arguments = (h, batch, phase, pos, extent, use_structure)
            h = checkpoint(layer, *arguments, use_reentrant=False) if self.config.checkpointing and self.training else layer(*arguments)
        return h
