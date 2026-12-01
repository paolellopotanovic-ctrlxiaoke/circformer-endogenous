"""Streaming JSONL contract and packed batching. Unlabelled observations remain null."""
import hashlib
import json
import math
from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from .model import PackedBatch


SOURCES = {"endogenous_eukaryotic", "nonpathogenic_reporter"}
TASKS = {"mlm", "reporter", "sites", "rpf"}


def validate_record(row):
    for key in ("id", "source_id", "scope", "sequence_rna", "topology", "task", "split", "group_id"):
        if not row.get(key):
            raise ValueError(f"Missing required {key}")
    if row['scope'] not in SOURCES or row.get('exclude_viral_ires') is not True or row.get('unresolved_plasmid_mapping') is not False:
        raise ValueError(f"Unapproved source scope: {row['id']}")
    sequence = row['sequence_rna']
    if not isinstance(sequence, str) or set(sequence) - set('ACGU'):
        raise ValueError(f"Invalid RNA record: {row['id']}")
    if row['task'] not in TASKS or row['split'] not in {'train', 'validation', 'test'} or row['topology'] not in {'linear','circular'}:
        raise ValueError(f"Unknown task / topology / split: {row['id']}")
    if row['task'] == 'rpf' and (row['scope'] != 'endogenous_eukaryotic' or row['topology'] != 'circular'):
        raise ValueError("RPF assay requires an endogenous complete ring")
    label = row.get('rpf_detection')
    if label is not None and (label not in {0,1} or not isinstance(row.get('bsj0'), int) or not 0 <= row['bsj0'] < len(sequence)):
        raise ValueError("A measured RPF row needs a valid, explicit biological BSJ")
    if label == 0 and row.get('verified_assay_negative') is not True:
        raise ValueError("Unmeasured RPF records must carry null, not a negative label")
    allowed = {'position_labels': {-100, 0, 1, 2}, 'coding_labels': {None, 0, 1}}
    for key in (*allowed, 'opening_target'):
        values = row.get(key)
        if values is None:
            continue
        if not isinstance(values, list) or len(values) != len(sequence):
            raise ValueError(f"{key} must share sequence coordinates")
        if key in allowed and any(x not in allowed[key] for x in values):
            raise ValueError(f"Invalid label in {key}")
        if key == 'opening_target' and any(x is not None and not 0 <= x <= 1 for x in values):
            raise ValueError('Invalid opening probability')
    for key in ('circ_value', 'linear_value'):
        if row.get(key) is not None and not math.isfinite(row[key]):
            raise ValueError(f"Invalid measurement in {key}")
    for key in ('circ_class', 'linear_class'):
        if row.get(key) not in {None, 0, 1}:
            raise ValueError(f"Invalid binary measurement in {key}")
    return row


class IndexedRows(Dataset):
    def __init__(self, path, task, split, max_length, require_structure=False, allowed_ids=None):
        self.path = Path(path)
        self.records = []
        with self.path.open('rb') as f:
            while line := f.readline():
                offset = f.tell() - len(line)
                row = json.loads(line)
                if row['task'] != task or row['split'] != split or (allowed_ids is not None and row['id'] not in allowed_ids):
                    continue
                validate_record(row)
                n = len(row['sequence_rna'])
                if n <= max_length:
                    if require_structure and ('structure_edges' not in row or row.get('structure_mode') not in {'linear_bpp','circular_bpp'}):
                        raise ValueError(f"Missing explicit BPP cache: {row['id']}")
                    self.records.append((offset, n))
        if not self.records:
            raise ValueError(f"No eligible records for {task}/{split} at max length {max_length}")
        self._stream = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if self._stream is None:
            self._stream = self.path.open('rb')
        self._stream.seek(self.records[index][0])
        return json.loads(self._stream.readline())

    def close(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def __getstate__(self):
        return {**self.__dict__, '_stream': None}


def token_batches(dataset, budget, seed, shuffle=True):
    indexes = list(range(len(dataset)))
    if shuffle:
        random.Random(seed).shuffle(indexes)
    batch, size = [], 0
    for index in indexes:
        length = dataset.records[index][1]
        if length > budget:
            raise ValueError(f"One record ({length} tokens) exceeds the batch budget {budget}")
        if batch and size + length > budget:
            yield batch
            batch, size = [], 0
        batch.append(index)
        size += length
    if batch:
        yield batch


def pack(rows, vocabulary, top_k=8, structure_mode=None):
    tokens, lengths, circle, indices, probabilities = [], [], [], [], []
    for row in rows:
        seq = row['sequence_rna']
        is_ring = row['topology'] == 'circular'
        start, n = len(tokens), len(seq)
        tokens.extend(vocabulary[c] for c in seq)
        lengths.append(n)
        circle.append(is_ring)
        edges_by_target = {}
        raw_edges = (row.get('structure_edges_by_mode', {}).get(structure_mode, row.get('structure_edges', []) if row.get('structure_mode') == structure_mode else [])
                     if structure_mode else row.get('structure_edges', []))
        if structure_mode and structure_mode not in row.get('structure_edges_by_mode', {}) and row.get('structure_mode') != structure_mode:
            raise ValueError(f"Requested structure mode {structure_mode} missing for {row['id']}")
        for target, source, probability in raw_edges:
            if not (0 <= target < n and 0 <= source < n and target != source and 0 <= probability <= 1):
                raise ValueError(f"Invalid graph edge in {row['id']}")
            if probability > .01:
                edges_by_target.setdefault(target, []).append((source, probability))
        for target, edges in edges_by_target.items():
            order = lambda e: (-e[1], (e[0] - target) % n if is_ring else e[0] - target)
            for source, probability in sorted(edges, key=order)[:top_k]:
                indices.append((target + start, source + start))
                probabilities.append(probability)
    return PackedBatch(torch.tensor(tokens), tuple(lengths), tuple(circle),
                       torch.tensor(indices, dtype=torch.long).reshape(-1, 2).T.contiguous(),
                       torch.tensor(probabilities, dtype=torch.float32))


def file_sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
