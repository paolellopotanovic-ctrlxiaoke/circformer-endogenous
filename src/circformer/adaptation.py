"""Trainable parameter selection and low-rank attention adaptation."""
import torch
from torch import nn
from torch.nn import functional as F


class LowRankLinear(nn.Linear):
    def __init__(self, in_features, out_features, rank, bias):
        super().__init__(in_features, out_features, bias=bias)
        self.down = nn.Parameter(torch.empty(rank, in_features))
        self.up = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=5 ** .5)

    def forward(self, x):
        return super().forward(x) + F.linear(F.linear(x, self.down), self.up)


def add_lora(encoder, rank):
    for block in encoder.blocks:
        for name in ('query', 'key', 'value', 'output'):
            old = getattr(block.attention, name)
            layer = LowRankLinear(old.in_features, old.out_features, rank, old.bias is not None)
            with torch.no_grad():
                layer.weight.copy_(old.weight)
                if old.bias is not None:
                    layer.bias.copy_(old.bias)
            layer.weight.requires_grad_(False)
            if layer.bias is not None:
                layer.bias.requires_grad_(False)
            setattr(block.attention, name, layer)


def select_parameters(model, mode, rank=32):
    if mode == 'full':
        return
    if mode == 'cpt_a':
        model.encoder.embedding.requires_grad_(False)
        model.encoder.type_embedding.requires_grad_(False)
        model.encoder.embedding_norm.requires_grad_(False)
        for layer in model.encoder.blocks[:len(model.encoder.blocks) // 2]:
            layer.ffn_in.requires_grad_(False)
            layer.ffn_out.requires_grad_(False)
        return
    model.encoder.requires_grad_(False)
    if mode == 'lora':
        add_lora(model.encoder, rank)
    elif mode != 'frozen':
        raise ValueError(f'Unknown adaptation mode {mode}')
