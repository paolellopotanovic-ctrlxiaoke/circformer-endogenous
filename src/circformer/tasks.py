"""Task heads and evidence-specific losses for observed endogenous sequences."""
from dataclasses import dataclass
from math import gcd

import torch
from torch import nn
from torch.nn import functional as F

from .model import CircularEncoder


@dataclass(frozen=True)
class ORF:
    start: int
    stop: int | None
    extent: int | None
    crosses_bsj: bool
    rolling: bool


def observed_orfs(sequence: str, circular: bool, bsj: int | None = None):
    """Enumerate candidates in an observed input, without altering its sequence."""
    n = len(sequence)
    stops = {"UAA", "UAG", "UGA"}
    bases = sequence * 4 + sequence[:2] if circular else sequence
    max_start = len(bases) - 3
    next_stop = [None] * (max_start + 4)
    for i in range(max_start, -1, -1):
        next_stop[i] = i if bases[i:i + 3] in stops else next_stop[i + 3]
    period = 3 * n // gcd(n, 3)
    results = []
    for i in range(n if circular else max(0, n - 2)):
        if bases[i:i + 3] != "AUG":
            continue
        j = next_stop[i + 3]
        if j is not None and (not circular or j - i < period):
            extent = j + 3 - i
            crossing = circular and bsj is not None and 0 < (bsj - i - 1) % n + 1 < extent
            results.append(ORF(i, j % n, extent, crossing, False))
        elif circular:
            results.append(ORF(i, None, None, bsj is not None, True))
    return results


class ReporterHead(nn.Module):
    def __init__(self, width, pooling):
        super().__init__()
        self.pooling = pooling
        self.queries = nn.Parameter(torch.randn(4, width) * .02)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.beta = nn.Parameter(torch.zeros(()))
        n = width if pooling == "mean" else 4 * width
        self.output = nn.Sequential(nn.Linear(n, width), nn.GELU(), nn.Linear(width, 4))

    def query_logits(self, h, opening):
        return self.queries @ self.key(h).T / h.shape[-1] ** .5 + self.beta * opening[None]

    def forward(self, h, opening):
        if self.pooling == "mean":
            return self.output(h.mean(0))
        logits = self.query_logits(h, opening)
        return self.output((logits.softmax(-1) @ self.value(h)).flatten())


class SiteHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.ModuleList(nn.Conv1d(width, width, 3, groups=width, dilation=d) for d in (1, 3, 9))
        self.mix = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in (1, 3, 9))
        self.output = nn.Linear(width, 4)

    def forward(self, h, circular):
        x = h.T[None]
        for conv, mix in zip(self.depthwise, self.mix):
            d = conv.dilation[0]
            if circular:
                inds = torch.arange(-d, x.shape[-1] + d, device=x.device) % x.shape[-1]
                padded = x[..., inds]
            else:
                padded = F.pad(x, (d, d))
            x = x + F.silu(mix(conv(padded)))
        return self.output(x[0].T)


class CircFormer(nn.Module):
    def __init__(self, config, pooling="queries", couple=True):
        super().__init__()
        self.encoder = CircularEncoder(config)
        self.mlm = nn.Linear(config.width, config.vocab_size)
        self.opening = nn.Linear(config.width, 1)
        self.reporter = ReporterHead(config.width, pooling)
        self.sites = SiteHead(config.width)
        self.initiation = nn.Linear(config.width, 1)
        self.orf_weight = nn.Parameter(torch.zeros(4))
        self.distance_decay = nn.Parameter(torch.tensor(-3.))
        self.couple = couple

    def forward(self, batch, use_structure=True, task=None):
        h = self.encoder(batch, use_structure)
        output = {}
        if task in (None, 'mlm', 'reporter', 'rpf'):
            opening = self.opening(h).squeeze(-1).sigmoid()
            output['opening'] = opening
        if task in (None, 'mlm'):
            output['mlm'] = self.mlm(h)
        if task in (None, 'sites', 'rpf'):
            output['site'] = torch.cat([self.sites(x, c) for x, c in zip(h.split(batch.lengths), batch.circular)])
        if task in (None, 'reporter'):
            output['reporter'] = torch.stack([self.reporter(x, o) for x, o in zip(h.split(batch.lengths), opening.split(batch.lengths))])
        if task in (None, 'rpf') and self.couple:
            local_query = self.reporter.query_logits(h, opening).logsumexp(dim=0)
            output.update(initiation=self.initiation(h).squeeze(-1) + local_query, orf_weight=self.orf_weight,
                          distance_decay=self.distance_decay)
        return output


def score_observed_orfs(output, records, batch, *, couple=True):
    for record, a, b in zip(records, batch.pointers, batch.pointers[1:]):
        device = output["site"].device
        candidates = observed_orfs(record["sequence_rna"], record["topology"] == "circular", record.get("bsj0"))
        site = output["site"][a:b].float()
        length = len(site)
        if not candidates:
            yield candidates, site.new_empty(0)
            continue
        start = torch.tensor([orf.start for orf in candidates], device=device)
        stop = torch.tensor([orf.stop or 0 for orf in candidates], device=device)
        finite = torch.tensor([not orf.rolling for orf in candidates], device=device)
        boundary = site[start, 1] + torch.where(finite, site[stop, 2], 0.)
        if not couple:
            yield candidates, boundary
            continue
        accessibility, initiation = (output[key][a:b].float() for key in ("opening", "initiation"))
        coding = site[:, 3]
        local = (start[:, None] + torch.arange(-15, 16, device=device)).remainder(length)
        exposure = accessibility[local].mean(-1)
        distances = torch.arange(min(200, length), device=device)
        upstream = (start[:, None] - distances).remainder(length)
        association = torch.logsumexp(initiation[upstream] - F.softplus(output['distance_decay']) * distances, -1)
        unfolded = coding.repeat(5)
        prefix = F.pad(unfolded.reshape(-1)[:len(unfolded) // 3 * 3].reshape(-1, 3).cumsum(0), (0, 0, 1, 0))
        size = torch.tensor([(orf.extent or 3 * length // gcd(length, 3)) // 3 for orf in candidates], device=device)
        shifts = start[:, None] + torch.arange(3, device=device)
        offset, frame = shifts.div(3, rounding_mode='floor'), shifts.remainder(3)
        means = (prefix[offset + size[:, None], frame] - prefix[offset, frame]) / size.clamp_min(1)[:, None]
        coding_score = means[:, 0] - means[:, 1:].mean(-1)
        channels = torch.stack((boundary, coding_score, exposure, association), -1)
        yield candidates, channels @ F.softplus(output['orf_weight']).float()
