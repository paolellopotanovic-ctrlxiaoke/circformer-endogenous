"""Fold-specific provenance checks and one-way exclusion propagation."""
from collections import Counter
import csv
import json
from pathlib import Path

from .data import file_sha, validate_record


def rows(path):
    with open(path) as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def audit(input_path, seeds_path, hits_path, output_path, search_receipt, *, fixture=False):
    receipt = json.loads(Path(search_receipt).read_text())
    source_hash = file_sha(input_path)
    if receipt.get('input_sha256') != source_hash or receipt.get('hits_sha256') != file_sha(hits_path):
        raise ValueError('Homology receipt must bind the input and hits by hash')
    if not fixture and receipt.get('seed_sha256') != file_sha(seeds_path):
        raise ValueError('Search receipt must bind the seed list by hash')
    if not fixture and (receipt.get('executed') is not True or receipt.get('min_identity') != .8 or
                        receipt.get('min_coverage') != .8 or not receipt.get('command') or not receipt.get('tool_version')):
        raise ValueError('Expected an executed, versioned 80% identity / coverage search receipt')
    with open(seeds_path) as file:
        seeds = list(csv.DictReader(file, delimiter='\t'))
    blocked_gene = {r['host_gene_id'].split('.')[0] for r in seeds if r.get('host_gene_id')}
    blocked_transcript = {r['transcript_id'].split('.')[0] for r in seeds if r.get('transcript_id')}
    blocked_orf = {r['orf_id'] for r in seeds if r.get('orf_id')}
    blocked_ids = {r['record_id'] for r in seeds if r.get('record_id')}
    groups, signatures, identity = {}, {}, {}
    for row in rows(input_path):
        validate_record(row)
        if row['id'] in identity:
            raise ValueError(f"Duplicate observation ID {row['id']}")
        sig = row.get('sequence_sha256')
        if sig is not None and sig != sequence_digest(row['sequence_rna'], row['topology'] == 'circular'):
            raise ValueError(f"Canonical sequence digest mismatch for {row['id']}")
        sig = sequence_digest(row['sequence_rna'], row['topology'] == 'circular') if sig is None else sig
        identity[row['id']] = row['split']
        if row['split'] != 'train':
            for collection, key in ((groups, row['group_id']), (signatures, sig)):
                if collection.setdefault(key, row['split']) != row['split']:
                    raise ValueError(f"Heldout split leakage on {key}")
            if row.get('host_gene_id'):
                blocked_gene.add(row['host_gene_id'].split('.')[0])
    similar = set()
    with open(hits_path) as file:
        for rec in csv.DictReader(file, delimiter='\t'):
            if rec['query'] in blocked_ids or identity.get(rec['query']) in {'validation','test'}:
                if float(rec['identity']) >= .8 and float(rec['coverage']) >= .8:
                    similar.add(rec['target'])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    exclusions = Counter()
    allowed = []
    ledger = out.with_suffix('.excluded.jsonl')
    with ledger.open('w') as f:
        for row in rows(input_path):
            if row['split'] != 'train':
                continue
            reasons = [name for name, condition in {
                'seed_record': row['id'] in blocked_ids, 'homology_hit': row['id'] in similar,
                'host_gene': str(row.get('host_gene_id', '')).split('.')[0] in blocked_gene,
                'transcript': str(row.get('transcript_id', '')).split('.')[0] in blocked_transcript,
                'orf': row.get('orf_id') in blocked_orf,
                'group': row['group_id'] in groups,
                'sequence_hash': (row.get('sequence_sha256') or
                                  sequence_digest(row['sequence_rna'], row['topology'] == 'circular')) in signatures,
            }.items() if condition]
            if reasons:
                exclusions.update(reasons)
                f.write(json.dumps({'id':row['id'], 'reasons':reasons})+'\n')
            else:
                allowed.append(row['id'])
    result = {'status': 'passed', 'fixture': fixture, 'input_sha256': source_hash, 'train_allowed_ids': allowed,
              'excluded_by_reason': dict(exclusions), 'requested_homology_scope': receipt,
              'blocked_id_count': len(blocked_ids), 'heldout_group_count': len(groups),
              'seed_sha256': file_sha(seeds_path), 'exclusions_sha256': file_sha(ledger)}
    out.write_text(json.dumps(result, indent=2)+'\n')
    return result


def sequence_digest(sequence, circular):
    """Hash the least cyclic rotation with Booth's linear-time algorithm."""
    if circular:
        n = len(sequence)
        doubled = sequence + sequence
        a, b, offset = 0, 1, 0
        while a < n and b < n and offset < n:
            left, right = doubled[a + offset], doubled[b + offset]
            if left == right:
                offset += 1
            else:
                if left > right:
                    a += offset + 1
                    if a == b:
                        a += 1
                else:
                    b += offset + 1
                    if a == b:
                        b += 1
                offset = 0
        first = min(a, b)
        sequence = doubled[first:first + n]
    import hashlib
    return hashlib.sha256(sequence.encode('ascii')).hexdigest()
