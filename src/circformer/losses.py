"""Losses preserve assay scope. Missing measurements do not become negatives."""
import torch
from torch.nn import functional as F

from .tasks import score_observed_orfs


def mask_tokens(batch, rows, mask_id, generator, fraction=.15, mean_span=6):
    tokens = batch.tokens.clone()
    targets = torch.full_like(tokens, -100)
    for row, a, b in zip(rows, batch.pointers, batch.pointers[1:]):
        n = b - a
        budget = max(1, min(n, round(fraction * n)))
        candidates = []
        boundary = row.get('bsj0') or 0
        if row['topology'] == 'circular' and n > 1 and budget > 1 and torch.rand((), generator=generator).item() < .5:
            candidates.extend([(boundary - 1) % n, boundary % n])
        permutation = torch.randperm(n, generator=generator).tolist()
        # The first coordinate comes from the fixed source record, and span masks may wrap on rings.
        selected = set(candidates)
        for start in permutation if len(selected) < budget else []:
            span = 1 + int(torch.empty(()).exponential_(1/max(1, mean_span-1), generator=generator).item())
            for offset in range(min(span, n)):
                j = start + offset
                if row['topology'] == 'linear' and j >= n:
                    break
                selected.add(j % n)
                if len(selected) >= budget:
                    break
            if len(selected) >= budget:
                break
        idx = torch.tensor(sorted(selected), device=tokens.device) + a
        targets[idx] = tokens[idx]
        tokens[idx] = mask_id
    return tokens, targets


def opening_loss(prediction, rows):
    values = [x for r in rows for x in (r.get('opening_target') or [None] * len(r['sequence_rna']))]
    mask = torch.tensor([x is not None for x in values], device=prediction.device)
    target = torch.tensor([0. if x is None else x for x in values], device=prediction.device)
    return F.huber_loss(prediction[mask].float(), target[mask]) if mask.any() else prediction.sum() * 0


def soft_rank_loss(prediction, target, temperature=.15):
    if target.numel() < 3 or target.unique().numel() < 2:
        return prediction.sum() * 0
    # Tied targets receive equal ranks; predictions use differentiable soft ranks.
    ranks = (prediction[:, None] - prediction[None, :]).div(temperature).sigmoid().sum(-1)
    truth = (target[:, None] > target[None, :]).float().sum(-1) + .5 * (target[:, None] == target[None, :]).float().sum(-1)
    return 1 - F.cosine_similarity(ranks - ranks.mean(), truth - truth.mean(), dim=0)


def reporter_loss(output, rows, mode):
    active = []
    for col, key in enumerate(('circ_value', 'circ_class', 'linear_value', 'linear_class')):
        continuous = col in (0, 2)
        if (continuous and mode == 'binary') or (col >= 2 and mode != 'dual'):
            continue
        pairs = [(i, r[key]) for i, r in enumerate(rows) if r.get(key) is not None]
        if not pairs:
            continue
        indexes, values = zip(*pairs)
        y = output[list(indexes), col].float()
        target = torch.tensor(values, device=y.device, dtype=torch.float32)
        if continuous:
            active.append(F.huber_loss(y, target) + .3 * soft_rank_loss(y, target))
        else:
            active.append(F.binary_cross_entropy_with_logits(y, target))
    if mode == 'dual':
        subset = [(i, r['circ_value'] - r['linear_value']) for i, r in enumerate(rows)
                  if r.get('paired_normalization_id') and r.get('circ_value') is not None and r.get('linear_value') is not None]
        if subset:
            ix, values = zip(*subset)
            delta = output[list(ix), 0].float() - output[list(ix), 2].float()
            active.append(F.huber_loss(delta, torch.tensor(values, device=delta.device)))
    return torch.stack(active).mean() if active else None


def site_loss(logits, rows):
    labels = torch.tensor([y for r in rows for y in (r.get('position_labels') or [-100] * len(r['sequence_rna']))], device=logits.device)
    mask = labels != -100
    parts = []
    if mask.any():
        base = F.cross_entropy(logits[mask, :3].float(), labels[mask], reduction='none', weight=logits.new_tensor([.25, 1., 1.]).float())
        probability = logits[mask, :3].float().softmax(-1).gather(1, labels[mask][:, None]).squeeze(1)
        parts.append(((1 - probability).square() * base).mean())
    coding = [y for r in rows for y in (r.get('coding_labels') or [None] * len(r['sequence_rna']))]
    coding_mask = torch.tensor([y is not None for y in coding], device=logits.device)
    if coding_mask.any():
        target = logits.new_tensor([0. if x is None else x for x in coding]).float()
        parts.append(F.binary_cross_entropy_with_logits(logits[coding_mask, 3].float(), target[coding_mask]))
    return torch.stack(parts).mean() if parts else None


def rpf_bags(output, rows, batch, couple, temperature, pool='logsumexp'):
    results = []
    for (candidates, scores), record in zip(score_observed_orfs(output, rows, batch, couple=couple), rows):
        eligible = [i for i, candidate in enumerate(candidates) if candidate.crosses_bsj]
        if not eligible:
            continue
        z = scores[eligible] / temperature
        if pool == 'noisy_or':
            # P(no candidate detected) is the product of candidate failure probabilities.
            log_negative = F.logsigmoid(-z).sum().clamp(max=-torch.finfo(z.dtype).tiny)
            logit = (-log_negative.expm1()).log() - log_negative
        elif pool == 'logsumexp':
            logit = temperature * torch.logsumexp(z, dim=0)
        else:
            raise ValueError(f'Unknown bag pool {pool}')
        results.append((record, logit))
    return results


def task_loss(output, rows, batch, task, training, mlm_targets=None):
    if task == 'mlm':
        value = F.cross_entropy(output['mlm'].float(), mlm_targets, ignore_index=-100)
        return value + training.get('opening_weight', 0.) * opening_loss(output['opening'], rows)
    if task == 'reporter':
        return reporter_loss(output['reporter'], rows, training.get('reporter_loss', 'binary'))
    if task == 'sites':
        return site_loss(output['site'], rows)
    bags = rpf_bags(output, rows, batch, training.get('couple', True), training.get('bag_temperature', .5), training.get('bag_pool', 'logsumexp'))
    bags = [(row, logit) for row, logit in bags if row.get('rpf_detection') is not None]
    if bags:
        return F.binary_cross_entropy_with_logits(torch.stack([z for _, z in bags]),
                output['site'].new_tensor([r['rpf_detection'] for r, _ in bags]).float())
    return None
