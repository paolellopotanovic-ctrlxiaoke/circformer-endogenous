"""Run a fold-specific nucleotide homology search and bind its artifacts."""
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .config import write_json
from .data import file_sha, validate_record
from .firewall import rows


def search(dataset, seeds, hits_path, receipt_path, threads=12):
    hits_path = Path(hits_path)
    hits_path.parent.mkdir(parents=True, exist_ok=True)
    with open(seeds) as stream:
        seed_ids = {row['record_id'] for row in csv.DictReader(stream, delimiter='\t') if row.get('record_id')}
    version = subprocess.run(['mmseqs', 'version'], check=True, capture_output=True, text=True).stdout.strip()
    with TemporaryDirectory(prefix='circformer-mmseqs-') as tmp:
        tmp = Path(tmp)
        known, queries, targets = set(), 0, 0
        query, target, hits = tmp / 'query.fa', tmp / 'train.fa', tmp / 'raw.tsv'
        with query.open('w') as a, target.open('w') as b:
            for row in rows(dataset):
                validate_record(row)
                key = row['id']
                if any(c.isspace() for c in key) or key in known:
                    raise ValueError(f'Nonunique or invalid FASTA observation ID {key}')
                known.add(key)
                seq = row['sequence_rna'].replace('U', 'T')
                if key in seed_ids or row['split'] != 'train':
                    a.write(f'>{key}\n{seq}\n')
                    queries += 1
                elif row['split'] == 'train':
                    b.write(f'>{key}\n{seq}\n')
                    targets += 1
        if seed_ids - known:
            raise ValueError(f'{len(seed_ids - known)} seed record IDs are absent from the normalized input')
        if not queries or not targets:
            raise ValueError('Homology search requires both a heldout query set and a train pool')
        command = ['mmseqs', 'easy-search', str(query), str(target), str(hits), str(tmp / 'work'),
                   '--search-type', '3', '--min-seq-id', '0.8', '-c', '0.8', '--cov-mode', '0',
                   '--format-output', 'query,target,fident,qcov,tcov', '--threads', str(threads),
                   '--max-seqs', str(targets)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        temp_hits = hits_path.with_suffix(hits_path.suffix + '.tmp')
        with hits.open() as source, temp_hits.open('w') as result:
            result.write('query\ttarget\tidentity\tcoverage\n')
            for line in source:
                q, t, identity, qcov, tcov = line.rstrip().split('\t')
                result.write(f'{q}\t{t}\t{float(identity)}\t{min(float(qcov), float(tcov))}\n')
        temp_hits.replace(hits_path)
    receipt = {'executed': True, 'command': command, 'tool_version': version, 'min_identity': .8, 'min_coverage': .8,
               'input_sha256': file_sha(dataset), 'hits_sha256': file_sha(hits_path), 'seed_sha256': file_sha(seeds),
               'query_count': queries, 'target_count': targets, 'scope': 'nucleotide_bilateral'}
    write_json(receipt_path, receipt)
    return receipt
