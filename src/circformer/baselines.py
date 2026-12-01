"""Score baselines on the same measured instances and coordinate system."""
import json
from pathlib import Path

from .data import validate_record
from .firewall import rows
from .tasks import observed_orfs


def run_heuristic(dataset, output, method, split='test'):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open('w') as out:
        for row in rows(dataset):
            if row['task'] != 'rpf' or row['split'] != split:
                continue
            validate_record(row)
            sequence = row['sequence_rna']
            candidates = observed_orfs(sequence, True, row.get('bsj0'))
            if method == 'longest':
                scores = [float(candidate.extent or 0) for candidate in candidates]
            elif method == 'uniform':
                scores = [0.] * len(candidates)
            else:
                raise ValueError(f'Unknown heuristic {method}')
            crossing = [s for candidate, s in zip(candidates, scores) if candidate.crosses_bsj]
            prediction = {'id': row['id'], 'group_id': row['group_id'],
                          'rpf_score': max(crossing) if crossing else None,
                          'orfs': [dict(start=o.start, stop=o.stop, crosses_bsj=o.crosses_bsj,
                                        extent=o.extent, rolling=o.rolling, score=s) for o, s in zip(candidates, scores)]}
            out.write(json.dumps(prediction) + '\n')
            n += 1
    if not n:
        raise ValueError(f'No RPF observations for {split}')
    return {'rows': n, 'method': method, 'path': str(output)}
