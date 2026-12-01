"""Command-line toolkit for scoped CircFormer experiments."""
import argparse
import json
from pathlib import Path

from .adapter import normalize
from .baselines import run_heuristic
from .config import read_config, training_plan, write_json
from .engine import evaluate, train
from .firewall import audit
from .gates import rotation_gate
from .homology import search
from .metrics import report
from .structure import cache_dataset


def parser():
    root = argparse.ArgumentParser(prog='circformer')
    sub = root.add_subparsers(dest='command', required=True)
    adapters = sub.add_parser('normalize')
    for name in ('input', 'mapping', 'output'):
        adapters.add_argument('--' + name, required=True)
    structure = sub.add_parser('structure-cache')
    for name in ('dataset', 'output'):
        structure.add_argument('--' + name, required=True)
    structure.add_argument('--mode', action='append', choices=['circular_bpp', 'linear_bpp'], required=True)
    structure.add_argument('--allow-lonely-pairs', action='store_true')
    structure.add_argument('--max-length', type=int, default=8192)
    homology = sub.add_parser('homology')
    for name in ('dataset', 'seeds', 'hits', 'output'):
        homology.add_argument('--' + name, required=True)
    homology.add_argument('--threads', type=int, default=12)
    firewall = sub.add_parser('audit')
    for name in ('dataset', 'seeds', 'hits', 'search-receipt', 'output'):
        firewall.add_argument('--' + name, required=True)
    firewall.add_argument('--fixture', action='store_true')
    gate = sub.add_parser('rotation-gate')
    gate.add_argument('--config', required=True)
    gate.add_argument('--output', required=True)
    gate.add_argument('--init-bert')
    gate.add_argument('--checkpoint')
    gate.add_argument('--production', action='store_true')
    gate.add_argument('--stress-structure', action='store_true')
    run = sub.add_parser('train')
    for name in ('config', 'dataset', 'eligibility', 'output'):
        run.add_argument('--' + name, required=True)
    run.add_argument('--checkpoint')
    run.add_argument('--init-bert')
    run.add_argument('--reporter-init')
    run.add_argument('--fixture', action='store_true')
    prediction = sub.add_parser('predict')
    for name in ('checkpoint', 'dataset', 'eligibility', 'output'):
        prediction.add_argument('--' + name, required=True)
    prediction.add_argument('--fixture', action='store_true')
    prediction.add_argument('--config')
    prediction.add_argument('--split', choices=['train', 'validation', 'test'], default='test')
    prediction.add_argument('--backend', choices=['sdpa', 'flash_varlen'])
    heuristic = sub.add_parser('heuristic')
    for name in ('method', 'dataset', 'output'):
        heuristic.add_argument('--' + name, required=True)
    heuristic.add_argument('--split', choices=['train', 'validation', 'test'], default='test')
    metric = sub.add_parser('report')
    for name in ('dataset', 'predictions', 'output'):
        metric.add_argument('--' + name, required=True)
    metric.add_argument('--baseline')
    metric.add_argument('--samples', type=int, default=1000)
    metric.add_argument('--threshold', type=float)
    plan = sub.add_parser('plan')
    plan.add_argument('--matrix', default='configs/experiment_matrix.yaml')
    plan.add_argument('--active', default='configs/active_experiment.yaml')
    plan.add_argument('--family', choices=[f'M{i}' for i in range(1, 6)])
    plan.add_argument('--output')
    arm = sub.add_parser('arm-config')
    arm.add_argument('--matrix', default='configs/experiment_matrix.yaml')
    arm.add_argument('--id', required=True)
    arm.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
    arm.add_argument('--output', required=True)
    return root


def run(args):
    c = args.command
    if c == 'normalize':
        return normalize(args.input, args.mapping, args.output)
    if c == 'structure-cache':
        return cache_dataset(args.dataset, args.output, args.mode, not args.allow_lonely_pairs, args.max_length)
    if c == 'homology':
        return search(args.dataset, args.seeds, args.hits, args.output, args.threads)
    if c == 'audit':
        result = audit(args.dataset, args.seeds, args.hits, args.output, args.search_receipt, fixture=args.fixture)
        return {key: value for key, value in result.items() if key != 'train_allowed_ids'}
    if c == 'rotation-gate':
        result = rotation_gate(read_config(args.config), args.output, checkpoint=args.checkpoint,
                               bert=args.init_bert, production=args.production, stress_structure=args.stress_structure)
        if result['status'] != 'passed':
            raise SystemExit(f'Rotation gate failed. See {args.output}')
        return result
    if c == 'train':
        return train(read_config(args.config), args.dataset, args.eligibility, args.output,
                     checkpoint=args.checkpoint, bert=args.init_bert, reporter_init=args.reporter_init, fixture=args.fixture)
    if c == 'predict':
        return evaluate(args.checkpoint, args.dataset, args.eligibility, args.split, args.output,
                        fixture=args.fixture, backend=args.backend,
                        config_override=read_config(args.config) if args.config else None)
    if c == 'heuristic':
        return run_heuristic(args.dataset, args.output, args.method, args.split)
    if c == 'report':
        return report(args.dataset, args.predictions, args.output, baseline=args.baseline,
                      samples=args.samples, threshold=args.threshold)
    matrix = read_config(args.matrix)
    if c == 'plan':
        active = read_config(args.active) if Path(args.active).is_file() else {}
        result = training_plan(matrix, args.family or active.get('family'))
        if args.output:
            write_json(args.output, result)
            return {'runs': len(result), 'path': str(args.output)}
        return result
    arm = next((arm for arm in matrix['arms'] if arm['id'] == args.id), None)
    if arm is None or 'config' not in arm:
        raise ValueError(f'{args.id} is an external, diagnostic, or unknown arm')
    config_path = Path(args.matrix).parent / arm['config']
    config = read_config(config_path)
    for section in ('model', 'training'):
        config[section].update(arm.get(section, {}))
    config['training']['seed'] = args.seed
    write_json(args.output, config)
    return {'arm': args.id, 'path': str(args.output), 'requirements': arm.get('requires', [])}


def main():
    result = run(parser().parse_args())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
