"""Stream a versioned server export into the canonical training contract."""
import json
from pathlib import Path

from .config import read_config
from .data import validate_record
from .firewall import rows


def source_rows(path):
    if Path(path).suffix == '.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            yield from batch.to_pylist()
    else:
        yield from rows(path)


def normalize(dataset, mapping, output):
    mapping = read_config(mapping)
    source_columns = mapping.get('columns', {})
    constants = mapping.get('constants', {})
    if source_columns.keys() & constants.keys():
        raise ValueError('One mapping field cannot be both a constant and a column')
    path = Path(output)
    if path.resolve() == Path(dataset).resolve():
        raise ValueError('Write the normalized export to a separate path')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    count = 0
    with tmp.open('w') as stream:
        for source in source_rows(dataset):
            if not all(source.get(k) in values for k, values in mapping.get('include_if', {}).items()):
                continue
            row = {**constants, **{key: source[col] for key, col in source_columns.items()}}
            if mapping.get('uppercase_dna_to_rna'):
                row['sequence_rna'] = row['sequence_rna'].upper().replace('T', 'U')
            validate_record(row)
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            count += 1
    if not count:
        raise ValueError('Mapping exported no eligible rows')
    tmp.replace(path)
    return {'rows': count, 'path': str(path)}
