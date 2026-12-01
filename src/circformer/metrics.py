"""Prediction joins, grouped intervals, and diagnostic slices."""
from collections import defaultdict
from math import comb

import numpy as np

from .config import write_json
from .firewall import rows
from .tasks import observed_orfs


def ranks(values):
    values = np.asarray(values)
    indexes = np.argsort(values, kind='stable')
    answer = np.empty(len(values))
    _, counts = np.unique(values[indexes], return_counts=True)
    end = 0
    for count in counts:
        start, end = end, end + count
        answer[indexes[start:end]] = .5 * (start + end - 1) + 1
    return answer


def correlation(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def binary_metrics(y, score):
    total = int(y.sum())
    if total == 0 or total == len(y):
        return {'auroc': None, 'auprc': None}
    rank_auc = (ranks(score)[y == 1].sum() - total * (total + 1) / 2) / (total * (len(y) - total))
    order = np.argsort(-score, kind='stable')
    cuts = np.r_[np.flatnonzero(np.diff(score[order])), len(order) - 1]
    tp = np.cumsum(y[order])[cuts]
    ap = np.dot(np.diff(np.r_[0, tp]) / total, tp / (cuts + 1))
    return {'auroc': float(rank_auc), 'auprc': float(ap)}


def endpoint(pairs, kind):
    if not pairs:
        return {}
    y, score = np.asarray(pairs).T
    if kind == 'binary':
        return binary_metrics(y, score)
    return {'pearson': correlation(y, score), 'spearman': correlation(ranks(y), ranks(score)),
            'mae': float(np.abs(y - score).mean())}


def exact_orf_hits(row, prediction):
    truth = {(r['start'], r.get('stop')) for r in row.get('compatible_orfs', [])}
    if not truth:
        return None
    ordered = sorted(prediction.get('orfs', []), key=lambda r: -r['score'])
    result = {1: 0., 3: 0., 'mrr': 0.}
    for candidate in ordered:
        if (candidate['start'], candidate.get('stop')) in truth:
            lower = sum(r['score'] > candidate['score'] for r in ordered)
            ties = sum(r['score'] == candidate['score'] for r in ordered)
            compatible = sum(r['score'] == candidate['score'] and (r['start'], r.get('stop')) in truth for r in ordered)
            possible = comb(ties, compatible)
            first = range(1, ties - compatible + 2)
            weighted = [(lower + offset, comb(ties - offset, compatible - 1) / possible) for offset in first]
            result = {k: sum(p for rank, p in weighted if rank <= k) for k in (1, 3)}
            result['mrr'] = sum(p / rank for rank, p in weighted)
            break
    return result


def summarize(joins):
    output = {'observations': len(joins), 'groups': len({r['group_id'] for r, _ in joins})}
    keys = ('circ_value', 'circ_class', 'linear_value', 'linear_class')
    for index, key in enumerate(keys):
        pairs = [(r[key], p['reporter_scores'][index]) for r, p in joins
                 if r.get(key) is not None and p.get('reporter_scores') and p['reporter_scores'][index] is not None]
        output[key] = {'n': len(pairs), **endpoint(pairs, 'binary' if key.endswith('class') else 'continuous')}
    for a, b in ((1, 0), (0, 1)):
        matches = [((p['reporter_scores'][1] >= 0) == bool(a) and (p['reporter_scores'][3] >= 0) == bool(b))
                   for r, p in joins if r.get('circ_class') == a and r.get('linear_class') == b
                   and p.get('reporter_scores') and all(p['reporter_scores'][i] is not None for i in (1, 3))]
        output[f'disagreement_{a}{b}'] = {'n': len(matches), 'both_correct': float(np.mean(matches)) if matches else None}
    pairs = [(r['rpf_detection'], p['rpf_score']) for r, p in joins
             if r.get('rpf_detection') is not None and p.get('rpf_score') is not None]
    output['rpf'] = {'n': len(pairs), **endpoint(pairs, 'binary')}
    for key, label in (('tis', 1), ('tts', 2), ('coding', 3)):
        values = []
        for row, prediction in joins:
            if 'site_scores' not in prediction:
                continue
            labels = row.get('coding_labels' if label == 3 else 'position_labels')
            if labels:
                values.extend((int(y == (1 if label == 3 else label)), scores[label])
                              for y, scores in zip(labels, prediction['site_scores']) if y not in (None, -100))
        output[key] = {'n': len(values), **endpoint(values, 'binary')}
    hits = [result for r, p in joins if (result := exact_orf_hits(r, p)) is not None]
    output['orf'] = {'n': len(hits)}
    if hits:
        output['orf'].update(top1=float(np.mean([h[1] for h in hits])), top3=float(np.mean([h[3] for h in hits])),
                             mrr=float(np.mean([h['mrr'] for h in hits])))
    return output


def join_predictions(dataset, prediction_path):
    predictions = {}
    for prediction in rows(prediction_path):
        if not prediction.get('id') or prediction['id'] in predictions:
            raise ValueError('Predictions require nonempty unique observation IDs')
        predictions[prediction['id']] = prediction
    result = []
    for row in rows(dataset):
        if row['id'] in predictions:
            prediction = predictions.pop(row['id'])
            if prediction.get('group_id', row['group_id']) != row['group_id']:
                raise ValueError(f"Group mismatch on {row['id']}")
            result.append((row, prediction))
    if predictions or not result:
        raise ValueError('Prediction IDs must resolve in the dataset')
    return result


def paired_intervals(left, right, samples=1000, seed=42):
    a, b = ({r['id']: (r, p) for r, p in side} for side in (left, right))
    if a.keys() != b.keys():
        raise ValueError('Paired metrics require identical observation IDs')
    grouped = defaultdict(list)
    for key, (row, pred) in a.items():
        grouped[row['group_id']].append(((row, pred), b[key]))
    groups = list(grouped.values())
    if len(groups) < 2:
        return {}
    generator = np.random.default_rng(seed)
    deltas = defaultdict(list)
    for _ in range(samples):
        indexes = generator.integers(len(groups), size=len(groups))
        lhs, rhs = zip(*(pair for index in indexes for pair in groups[index]))
        p, q = summarize(lhs), summarize(rhs)
        for field, entries in p.items():
            if isinstance(entries, dict):
                for name, value in entries.items():
                    other = q[field].get(name)
                    if name != 'n' and value is not None and other is not None:
                        deltas[f'{field}.{name}'].append(value - other)
    return {key: {'low': float(np.quantile(d, .025)), 'high': float(np.quantile(d, .975)), 'valid_resamples': len(d)}
            for key, d in deltas.items()}


def diagnostics(joins, candidate_threshold=None):
    partitions = defaultdict(list)
    lengths = np.quantile([len(r['sequence_rna']) for r, _ in joins], [.25, .5, .75])
    density = [r['cross_bsj_pair_density'] for r, _ in joins if r.get('cross_bsj_pair_density') is not None]
    density_cut = float(np.median(density)) if density else None
    for row, prediction in joins:
        distance = row.get('distance_to_storage_cut')
        limit = int(np.searchsorted([50, 250, 1000], distance, side='right')) if distance is not None else -1
        length = int(np.searchsorted(lengths, len(row['sequence_rna']), side='right'))
        d = row.get('cross_bsj_pair_density')
        density_bin = 'unknown' if d is None else 'low' if d < density_cut else 'high'
        aug_count = len(observed_orfs(row['sequence_rna'], row['topology'] == 'circular', row.get('bsj0')))
        for name, value in [('cut_distance_bin', limit), ('length_quartile', length), ('length_density', f'{length}/{density_bin}'),
                            ('orf_topology', row.get('orf_topology', 'unknown')),
                            ('chromosome_partition', row.get('chromosome_partition', 'unknown')),
                            ('single_aug', str(aug_count == 1))]:
            partitions[f'{name}/{value}'].append((row, prediction))
    atlas = []
    if candidate_threshold is not None:
        for row, prediction in joins:
            if not row.get('l0_annotation_complete'):
                continue
            known = {(o['start'], o.get('stop')) for o in row.get('l0_orfs', [])}
            for candidate in prediction.get('orfs', []):
                identity = candidate['start'], candidate.get('stop')
                if candidate['crosses_bsj'] and candidate['score'] >= candidate_threshold and identity not in known:
                    atlas.append(dict(id=row['id'], source_id=row['source_id'], **candidate))
    return {'length_quartile_boundaries': lengths.tolist(), 'density_median': density_cut,
            'strata': {name: summarize(group) for name, group in sorted(partitions.items())},
            'atlas_threshold': candidate_threshold, 'atlas_candidates': atlas}


def report(dataset, predictions, output, *, baseline=None, samples=1000, threshold=None):
    joins = join_predictions(dataset, predictions)
    data = {'overall': summarize(joins), 'diagnostics': diagnostics(joins, threshold)}
    if baseline:
        other = join_predictions(dataset, baseline)
        data['baseline'] = summarize(other)
        data['paired_group_bootstrap'] = paired_intervals(joins, other, samples)
    write_json(output, data)
    return data
