"""Training and evaluation of audited, observed records."""
from contextlib import closing, nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .adaptation import select_parameters
from .checkpoint import checkpoint_vocab, import_bert, save_state
from .config import DEFAULT_VOCABULARY, write_json
from .data import IndexedRows, file_sha, pack, token_batches
from .losses import mask_tokens, rpf_bags, task_loss
from .model import ModelConfig
from .rotation import rotate_row
from .tasks import CircFormer, score_observed_orfs


def eligible_ids(dataset, receipt_path, fixture):
    if not receipt_path:
        raise ValueError('An eligibility receipt is required')
    receipt = json.loads(Path(receipt_path).read_text())
    if receipt.get('status') != 'passed' or receipt.get('input_sha256') != file_sha(dataset):
        raise ValueError('Eligibility receipt does not match this dataset')
    if receipt.get('fixture') is not fixture:
        raise ValueError('Fixture and research receipts cannot be interchanged')
    return set(receipt['train_allowed_ids'])


def load_model(config, checkpoint=None, bert=None, *, evaluation=False):
    if checkpoint and bert:
        raise ValueError('Choose a BERT import or an earlier checkpoint')
    training = config['training']
    prior = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint else None
    model_config = ModelConfig(**config['model'])
    if prior and prior['report']['fixture'] != training.get('_fixture_scope', prior['report']['fixture']):
        raise ValueError('Cannot initialize from a checkpoint using a different data scope')
    model = CircFormer(model_config, training.get('pooling', 'queries'), training.get('couple', True))
    vocabulary = (prior['vocabulary'] if prior else checkpoint_vocab(bert) if bert else DEFAULT_VOCABULARY)
    receipt = import_bert(model.encoder, bert) if bert else (prior.get('initialization') if prior else None)
    mode = training.get('adaptation', 'full')
    select_parameters(model, mode, training.get('lora_rank', 32))
    if prior and evaluation:
        model.load_state_dict(prior['model'])
    elif prior:
        current = model.state_dict()
        compatible = {k: v for k, v in prior['model'].items() if k in current and v.shape == current[k].shape}
        required = [k for k in current if k.startswith('encoder.') and not
                    any(part in k for part in ('.structure.', '.local.', '.absolute.', '.down', '.up'))]
        if set(required) - compatible.keys():
            raise ValueError('Earlier checkpoint has an incompatible encoder')
        old_mode = prior['config']['training'].get('adaptation')
        if old_mode == 'lora' and mode != 'lora':
            for key, value in list(compatible.items()):
                prefix, suffix = key.rsplit('.', 1)
                if suffix == 'weight' and prefix + '.up' in prior['model']:
                    compatible[key] = value + prior['model'][prefix + '.up'] @ prior['model'][prefix + '.down']
        model.load_state_dict(compatible, strict=False)
    return model, vocabulary, receipt


def distributed_device():
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    cuda = torch.cuda.is_available()
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0'))) if cuda else torch.device('cpu')
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group(backend='nccl' if cuda else 'gloo')
    return device, rank, world


def precision(config, device):
    if config.get('bf16', False):
        if device.type != 'cuda' or not torch.cuda.is_bf16_supported():
            raise RuntimeError('This config requires native CUDA bf16')
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return nullcontext()


def batches(dataset, training, seed, split):
    return list(token_batches(dataset, training['token_budget'], seed, split == 'train'))


def open_split(dataset, training, split, allowed=None):
    return IndexedRows(dataset, training['task'], split, training['max_length'], allowed_ids=allowed)


def pack_on(records, vocabulary, training, device, *, evaluation=False):
    mode = training.get('eval_structure_mode' if evaluation else 'structure_mode', training.get('structure_mode'))
    if mode == 'mixed_bpp':
        records = [{**r, 'structure_edges': r['structure_edges_by_mode'][
            'circular_bpp' if r['topology'] == 'circular' else 'linear_bpp']} for r in records]
        return pack(records, vocabulary, training.get('top_k', 8)).to(device), True
    return pack(records, vocabulary, training.get('top_k', 8) if mode else 0, mode).to(device), bool(mode)


def train(config, dataset_path, receipt_path, output, *, checkpoint=None, bert=None, reporter_init=None, fixture=False):
    training = config['training']
    device, rank, world = distributed_device()
    dataset = None
    try:
        allowed = eligible_ids(dataset_path, receipt_path, fixture)
        dataset = open_split(dataset_path, training, 'train', allowed)
        seed = training.get('seed', 42)
        torch.manual_seed(seed)
        if not fixture and not checkpoint and not bert and not training.get('scratch', False):
            raise ValueError('Supply the pinned initial backbone or a prior stage checkpoint')
        config = {**config, 'training': {**training, '_fixture_scope': fixture}}
        model, vocabulary, initialization = load_model(config, checkpoint, bert)
        reporter_receipt = None
        if reporter_init:
            payload = torch.load(reporter_init, map_location='cpu', weights_only=True)
            if training['task'] != 'rpf' or not model.couple or payload['report']['task'] != 'reporter':
                raise ValueError('A reporter head can initialize a coupled RPF run from a reporter checkpoint')
            if payload['report']['fixture'] is not fixture or payload['vocabulary'] != vocabulary:
                raise ValueError('Reporter checkpoint must match vocabulary and data scope')
            if payload['config']['training'].get('pooling', 'queries') != 'queries':
                raise ValueError('Coupled RPF requires the trained query pooling head')
            head = {name.removeprefix('reporter.'): value for name, value in payload['model'].items() if name.startswith('reporter.')}
            model.reporter.load_state_dict(head)
            reporter_receipt = {'sha256': file_sha(reporter_init), 'scope': 'reporter_head'}
        model.to(device)
        wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None,
                                          find_unused_parameters=True) if world > 1 else model
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=training['learning_rate'])
        batch_seed = torch.Generator().manual_seed(seed + rank)
        steps, skips, total_loss = 0, 0, 0.
        task = training['task']
        accumulation = training.get('gradient_accumulation', 1)
        if accumulation < 1:
            raise ValueError('Gradient accumulation must be positive')
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        for epoch in range(training.get('epochs', 1)):
            epoch_batches = batches(dataset, training, seed + epoch, 'train')
            rank_batches = epoch_batches[:len(epoch_batches) // world * world][rank::world]
            for index, indices in enumerate(rank_batches):
                records = [dataset[i] for i in indices]
                batch, structure = pack_on(records, vocabulary, training, device)
                target = None
                if task == 'mlm':
                    batch.tokens, target = mask_tokens(batch, records, vocabulary['MASK'], batch_seed)
                with precision(training, device):
                    result = wrapped(batch, structure, task)
                    loss = task_loss(result, records, batch, task, training, target)
                    # Every DDP forward receives a backward even for bins with no measured labels.
                    anchor = sum(value.float().sum() * 0 for value in result.values())
                has_loss = torch.tensor(int(loss is not None), device=device)
                if world > 1:
                    dist.all_reduce(has_loss)
                active = int(has_loss)
                if loss is not None and not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                (anchor if loss is None else anchor + loss * world / active / accumulation).backward()
                if active:
                    pending += 1
                    steps += 1
                    total_loss += float(loss.detach()) if loss is not None else 0.
                else:
                    skips += 1
                stop = training.get('max_steps') and steps >= training['max_steps']
                if pending == accumulation or pending and (stop or index + 1 == len(rank_batches)):
                    if pending != accumulation:
                        for parameter in model.parameters():
                            if parameter.grad is not None:
                                parameter.grad.mul_(accumulation / pending)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), training.get('clip_grad', 1.))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
                if stop:
                    break
            if training.get('max_steps') and steps >= training['max_steps']:
                break
        if not steps:
            raise ValueError('No batches supplied usable supervision')
        report = {'task': task, 'seed': seed, 'world_size': world, 'steps_per_rank': steps, 'empty_batches_per_rank': skips,
                  'dataset_sha256': file_sha(dataset_path), 'eligibility_sha256': file_sha(receipt_path),
                  'fixture': fixture, 'reporter_initialization': reporter_receipt}
        aggregate = torch.tensor(total_loss, dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(aggregate)
        report['mean_loss_per_rank_batch'] = float(aggregate) / (world * steps)
        if rank == 0:
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            save_state(output / 'checkpoint.pt', {'model': model.state_dict(), 'config': config, 'vocabulary': vocabulary,
                                                 'initialization': initialization, 'report': report})
            write_json(output / 'training.json', report)
        return report
    finally:
        if dataset is not None:
            dataset.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def predict_batch(model, records, vocabulary, training, device):
    batch, structure = pack_on(records, vocabulary, training, device, evaluation=True)
    task = training['task']
    repetitions = training.get('rotation_tta', 1)
    with precision(training, device):
        reference = model(batch, structure, task)
        for step in range(1, repetitions):
            offsets = [n * step // repetitions if circle else 0 for n, circle in zip(batch.lengths, batch.circular)]
            shifted = [rotate_row(row, offset) for row, offset in zip(records, offsets)]
            shifted_batch, _ = pack_on(shifted, vocabulary, training, device, evaluation=True)
            prediction = model(shifted_batch, structure, task)
            for key, current in prediction.items():
                if key in ('opening', 'site', 'initiation'):
                    current = torch.cat([chunk.roll(-offset, dims=0) for chunk, offset in zip(current.split(batch.lengths), offsets)])
                if key not in ('orf_weight', 'distance_decay'):
                    reference[key] = reference[key].float() + current.float()
    return batch, {k: v if k in ('orf_weight', 'distance_decay') else v / repetitions for k, v in reference.items()}


@torch.inference_mode()
def evaluate(checkpoint, dataset_path, receipt_path, split, output, *, fixture=False, backend=None, config_override=None):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload['report']['fixture'] is not fixture:
        raise ValueError('Checkpoint data scope differs from requested evaluation scope')
    config = config_override or payload['config']
    if backend:
        config['model']['attention_backend'] = backend
    training = config['training']
    task = training['task']
    if task == 'mlm':
        raise ValueError('Use supervised checkpoints for this prediction command')
    allowed = eligible_ids(dataset_path, receipt_path, fixture)
    dataset = open_split(dataset_path, training, split, allowed if split == 'train' else None)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, vocabulary, _ = load_model(config, checkpoint, evaluation=config_override is None)
    model = model.to(device).eval()
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(dataset), path.open('w') as stream:
        for indices in batches(dataset, training, 42, split):
            records = [dataset[i] for i in indices]
            batch, results = predict_batch(model, records, vocabulary, training, device)
            if task == 'reporter':
                mode = training.get('reporter_loss', 'binary')
                available = {'binary': {1}, 'joint': {0, 1}, 'dual': {0, 1, 2, 3}}[mode]
                scores = [{'reporter_scores': [float(z) if j in available else None for j, z in enumerate(x)]}
                          for x in results['reporter'].float().cpu()]
            else:
                scores = [{'site_scores': x.tolist()} for x in results['site'].float().cpu().split(batch.lengths)]
            if task == 'rpf':
                couple = training.get('couple', True)
                for prediction, (orf, score) in zip(scores, score_observed_orfs(results, records, batch, couple=couple)):
                    prediction['orfs'] = [dict(asdict(candidate), score=value) for candidate, value in zip(orf, score.tolist())]
                bags = {r['id']: float(z) for r, z in rpf_bags(results, records, batch, couple, training.get('bag_temperature', .5), training.get('bag_pool', 'logsumexp'))}
                for row, prediction in zip(records, scores):
                    prediction['rpf_score'] = bags.get(row['id'])
            for row, prediction in zip(records, scores):
                stream.write(json.dumps(dict(id=row['id'], group_id=row['group_id'], **prediction), allow_nan=False) + '\n')
    return {'rows': len(dataset), 'task': task, 'split': split, 'path': str(path), 'fixture': fixture}
