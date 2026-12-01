"""Explicit BERT checkpoint conversion with an auditable mapping receipt."""
import json
from pathlib import Path

import torch

from .data import file_sha


def checkpoint_vocab(directory):
    directory = Path(directory)
    if (directory / 'tokenizer.json').is_file():
        vocab = json.loads((directory / 'tokenizer.json').read_text())['model']['vocab']
    else:
        vocab = {token: i for i, token in enumerate((directory / 'vocab.txt').read_text().splitlines())}
    rna = {c: vocab[c] for c in 'ACG'}
    rna['U'] = vocab['U'] if 'U' in vocab else vocab['T']
    rna['MASK'] = vocab['[MASK]']
    return rna


def import_bert(encoder, path):
    from safetensors.torch import load_file
    path = Path(path)
    config = json.loads((path / 'config.json').read_text())
    expected = {'hidden_size': encoder.config.width, 'num_hidden_layers': encoder.config.layers,
                'intermediate_size': encoder.config.ffn_width, 'num_attention_heads': encoder.config.heads,
                'vocab_size': encoder.config.vocab_size}
    for key, val in expected.items():
        if config.get(key) != val:
            raise ValueError(f'Checkpoint mismatch: {key}={config.get(key)}, expected {val}')
    source = path / 'model.safetensors'
    weights = load_file(source)
    prefix = 'bert.' if 'bert.embeddings.word_embeddings.weight' in weights else ''
    mapping = {'embedding.weight': 'embeddings.word_embeddings.weight', 'type_embedding': 'embeddings.token_type_embeddings.weight',
               'embedding_norm.weight': 'embeddings.LayerNorm.weight', 'embedding_norm.bias': 'embeddings.LayerNorm.bias'}
    if encoder.absolute is not None:
        mapping['absolute.weight'] = 'embeddings.position_embeddings.weight'
    for i in range(encoder.config.layers):
        early, late = f'encoder.layer.{i}.', f'blocks.{i}.'
        fields = {'attention.query': 'attention.self.query', 'attention.key': 'attention.self.key',
                  'attention.value': 'attention.self.value', 'attention.output': 'attention.output.dense',
                  'attention_norm': 'attention.output.LayerNorm', 'ffn_in': 'intermediate.dense',
                  'ffn_out': 'output.dense', 'output_norm': 'output.LayerNorm'}
        for new, old in fields.items():
            for prop in ['weight', 'bias']:
                mapping[late+new+'.'+prop] = early+old+'.'+prop
    current = encoder.state_dict()
    converted = {}
    for new, old in mapping.items():
        value = weights[prefix+old]
        if new == 'type_embedding':
            value = value[0]
        if value.shape != current[new].shape:
            raise ValueError(f'Checkpoint tensor mismatch: {old} -> {new}')
        converted[new] = value
    encoder.load_state_dict(converted, strict=False)
    return {'source': str(source), 'sha256': file_sha(source), 'mapped_tensors': len(converted),
            'absolute_position_kept': encoder.absolute is not None, 'vocabulary': checkpoint_vocab(path)}


def save_state(path, payload):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)
