"""Reference PyTorch module for the proposed discriminative experiments.

Inputs are per-position features for one observed molecule, without padding.
This is a shape and symmetry prototype. It is not a trained checkpoint.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def neighborhood(x, radius, circular):
    """Ordered, signed offsets with no replicated positions for short circles."""
    n = len(x)
    if n < 1 or radius < 0:
        raise ValueError("A nonempty molecule and a nonnegative radius are required")
    i = torch.arange(n, device=x.device)
    offsets = torch.arange(-radius, radius+1, device=x.device)
    raw = i[:, None] + offsets
    if circular:
        # Exactly one displacement per residue at most. Positive offset wins
        # the tie at the antipode of an even-length ring.
        keep = (offsets >= -((n-1)//2)) & (offsets <= n//2)
        valid = keep.expand(n, -1)
    else:
        valid = (raw >= 0) & (raw < n)
    return x[raw.remainder(n)], valid


def region_mean(x, starts, lengths, circular=True):
    """Pool arbitrary intervals after a single prefix sum. Starts are zero based."""
    n = len(x)
    if n == 0 or starts.shape != lengths.shape:
        raise ValueError("Invalid region batch")
    if ((starts < 0) | (starts >= n) | (lengths <= 0) | (lengths > n)).any():
        raise ValueError("Out of range")
    if not circular and (starts + lengths > n).any():
        raise ValueError("A linear interval cannot wrap")
    y = torch.cat((x, x)) if circular else x
    c = torch.cat([x.new_zeros(1, x.shape[-1]), y.cumsum(0)])
    return (c[starts + lengths] - c[starts]) / lengths[:, None]


def assignment_margin(score, a, b, p, q):
    return (score[a, p]-score[b, p]) - (score[a, q]-score[b, q])


class CircularBlock(nn.Module):
    """Relative local mixing and a fixed number of global content queries."""
    def __init__(self, width, radius, slots):
        super().__init__()
        self.radius = radius
        self.relative = nn.Parameter(torch.zeros(2*radius+1))
        self.slot_queries = nn.Parameter(torch.randn(slots, width)/math.sqrt(width))
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.combine = nn.Linear(2*width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, circular=True):
        q,k,v = self.qkv(x).chunk(3, dim=-1)
        scale = math.sqrt(q.shape[-1])
        kv, mask = neighborhood(torch.cat((k,v), -1), self.radius, circular)
        key, value = kv.chunk(2, dim=-1)
        sim = (q[:, None] * key).sum(-1)/scale + self.relative
        alpha = sim.masked_fill(~mask, -torch.inf).softmax(-1)
        local = (alpha[..., None]*value).sum(1)
        # The global summaries are invariant to permutations of their inputs.
        slots = (self.slot_queries @ k.T / scale).softmax(-1) @ v
        context = (q @ slots.T / scale).softmax(-1) @ slots
        return self.norm(x + self.combine(torch.cat((local,context), -1)))


class DiscriminativeModel(nn.Module):
    def __init__(self, input_dim, width=48, tracks=30, radius=6, slots=8):
        super().__init__()
        self.embed = nn.Linear(input_dim, width)
        self.block = CircularBlock(width, radius, slots)
        self.landmark = nn.Linear(3, width, bias=False)
        self.protein = nn.Parameter(torch.randn(tracks, width)/math.sqrt(width))
        self.interaction = nn.Sequential(nn.Linear(2*width, width), nn.GELU())
        self.ring_bias = nn.Linear(width, tracks)
        self.region_bias = nn.Linear(width, 1)
        self.site = nn.Linear(width, 3)  # m6A, TIS and stop-site logits
        self.activity = nn.Linear(width, 3)  # binary logit, mean and log scale
        self.rpf = nn.Linear(width, 1)
        self.contacts = nn.Linear(width, 2*width, bias=False)

    def forward(self, x, starts, lengths, *, circular=True, bsj=None, contact_pairs=None):
        n = len(x)
        h = self.embed(x)
        if bsj is not None:
            if not circular or not (0 <= bsj < n):
                raise ValueError("Unknown or invalid circular landmark")
            d = (torch.arange(n,device=x.device)-bsj).remainder(n).to(h.dtype)
            angle = (2*math.pi/n)*d
            tag = torch.stack((angle.sin(), angle.cos(), torch.exp(-torch.minimum(d,n-d)/16)), -1)
            h = h + self.landmark(tag)
        context = self.block(h, circular)
        pooled = context.mean(0)
        z = region_mean(context, starts, lengths, circular)
        base = region_mean(h, starts, lengths, circular)
        # Only this term can change a two-region, two-protein assignment.
        specific = self.interaction(torch.cat((base,z), -1)) @ self.protein.T
        scores = specific + self.ring_bias(pooled)[None, :] + self.region_bias(z)
        out = dict(site=self.site(context), rbp=scores, specific=specific,
                   activity=self.activity(pooled), rpf=self.rpf(pooled))
        if contact_pairs is not None:
            if ((contact_pairs < 0) | (contact_pairs >= n)).any():
                raise ValueError("Invalid candidate contact")
            i,j = contact_pairs.unbind(1)
            q,k = self.contacts(context).chunk(2,-1)
            out['contact'] = (q[i]*k[j]+q[j]*k[i]).sum(-1)/(2*math.sqrt(q.shape[-1]))
        return out
