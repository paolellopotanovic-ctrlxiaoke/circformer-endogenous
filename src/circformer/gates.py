"""Measured gate receipts and rotation checks, separate from research claims."""
import random
import time

import torch

from .config import write_json
from .data import pack
from .engine import load_model
from .tasks import score_observed_orfs


from .rotation import rotate_row


def make_row(length, generator):
    return {'sequence_rna': ''.join(generator.choices('ACGU', k=length)), 'topology': 'circular',
            'bsj0': generator.randrange(length),
            'structure_edges': [[i, (i + max(1, length // 3)) % length, .75] for i in range(length) if length > 1]}


@torch.inference_mode()
def rotation_gate(config, output, *, checkpoint=None, bert=None, production=False, stress_structure=False):
    generator = random.Random(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if production and (torch.cuda.device_count() != 3 or any('3090' not in torch.cuda.get_device_name(i) for i in range(3))):
        raise RuntimeError('Production Gate 0 requires three visible RTX 3090 devices')
    if production and not (checkpoint or bert):
        raise ValueError('Production Gate 0 requires the pinned initialization')
    device = torch.device('cuda' if production else 'cpu')
    definition = {**config, 'model': {**config['model'], 'attention_backend': 'sdpa'}}
    model, vocabulary, _ = load_model(definition, checkpoint, bert, evaluation=bool(checkpoint))
    model = model.to(device).eval()
    # Exercise the graph independently of the zero-initialization check.
    graph_probe = stress_structure or not (production or checkpoint or bert)
    if graph_probe:
        for block in model.encoder.blocks:
            if block.structure is not None and block.structure.gate == 0:
                block.structure.gate.fill_(.25)
    if production:
        lengths = [174, 8192] + generator.choices(range(174, 8193), k=62)
    elif checkpoint or bert:
        lengths = [174, 256, 384, 512, 640, 768, 896, 1024]
    else:
        lengths = [1, 2, 3, 9, 22, 31, 64, 75]
    errors = {'site': 0., 'opening': 0., 'reporter': 0., 'orf': 0.}
    peak_intersection, peak_union = 0, 0
    failures = []
    for length in lengths:
        row = make_row(length, generator)
        offset = generator.randrange(1, length) if length > 1 else 0
        rotated = rotate_row(row, offset)
        first, second = [pack([x], vocabulary).to(device) for x in (row, rotated)]
        a, b = [model(batch) for batch in (first, second)]
        for key in ('site', 'opening', 'reporter'):
            changed = b[key] if key == 'reporter' else b[key].roll(-offset, dims=0)
            errors[key] = max(errors[key], float((a[key] - changed).abs().max()))
        a_sites, b_sites = a['site'][:, 1], b['site'][:, 1].roll(-offset)
        pa, pb = a_sites >= a_sites.max() - 1e-6, b_sites >= b_sites.max() - 1e-6
        peak_intersection += int((pa & pb).sum())
        peak_union += int((pa | pb).sum())
        orfs_a, scores_a = next(score_observed_orfs(a, [row], first, couple=model.couple))
        orfs_b, scores_b = next(score_observed_orfs(b, [rotated], second, couple=model.couple))
        lookup = {r.start: (r, z) for r, z in zip(orfs_b, scores_b)}
        if len(orfs_a) != len(orfs_b):
            failures.append({'length': length, 'error': 'candidate_count'})
        for candidate, score in zip(orfs_a, scores_a):
            key = (candidate.start + offset) % length
            other = lookup.get(key)
            stop = (candidate.stop + offset) % length if candidate.stop is not None else None
            if other is None or (other[0].stop, other[0].extent, other[0].crosses_bsj) != (stop, candidate.extent, candidate.crosses_bsj):
                failures.append({'length': length, 'error': 'candidate_mapping'})
            else:
                errors['orf'] = max(errors['orf'], float((score - other[1]).abs()))
    performance = []
    length_sweep = [512, 2048, 4096, 8192] if production else [32, 128]
    if production and config['model']['attention_backend'] != 'flash_varlen':
        raise ValueError('Production performance sweep needs the configured FlashAttention varlen backend')
    if production:
        for block in model.encoder.blocks:
            block.attention.backend = 'flash_varlen'
    for length in length_sweep:
        batch = pack([make_row(length, generator)], vocabulary).to(device)
        if production:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if production:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                model(batch)
            torch.cuda.synchronize()
        else:
            model(batch)
        duration = time.perf_counter() - start
        performance.append({'length': length, 'seconds': duration, 'tokens_per_second': length / duration,
                            'peak_cuda_bytes': torch.cuda.max_memory_allocated() if production else None})
    peak_iou = peak_intersection / peak_union
    passed = errors['site'] < 1e-5 and errors['opening'] < 1e-5 and errors['reporter'] < 1e-6 and peak_iou == 1 and not failures
    scope = ('production_geometry' if not graph_probe else 'production_structure_stress') if production else (
        'cpu_initialized_backbone' if checkpoint or bert else 'cpu_fixture')
    result = {'status': 'passed' if passed else 'failed', 'scope': scope, 'structure_stress': graph_probe,
              'records': len(lengths), 'length_range': [min(lengths), max(lengths)],
              'device': str(device), 'rotation_max_abs_error': errors, 'peak_iou': peak_iou,
              'candidate_mapping_failures': failures, 'benchmark': performance}
    write_json(output, result)
    return result
