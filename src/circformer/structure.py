"""ViennaRNA BPP cache for scoped observational records."""
import json
from pathlib import Path

from .data import validate_record
from .firewall import rows


def fold(sequence, mode, no_lonely_pairs, cutoff):
    import RNA
    md = RNA.md()
    md.circ = int(mode == 'circular_bpp')
    md.noLP = int(no_lonely_pairs)
    fc = RNA.fold_compound(sequence, md)
    fc.pf()
    n = len(sequence)
    bpp = fc.bpp()
    opening = [1.] * n
    edges = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            p = float(bpp[i][j])
            opening[i - 1] -= p
            opening[j - 1] -= p
            if p > cutoff:
                edges.extend(((i - 1, j - 1, p), (j - 1, i - 1, p)))
    return edges, [max(0., min(1., x)) for x in opening]


def cache_dataset(dataset, output, modes, no_lonely_pairs=True, max_length=8192):
    import RNA
    if set(modes) - {'circular_bpp', 'linear_bpp'}:
        raise ValueError('Unknown BPP mode')
    path = Path(output)
    if path.resolve() == Path(dataset).resolve():
        raise ValueError('Provide a distinct output path for the structure cache')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    count = 0
    with tmp.open('w') as stream:
        for row in rows(dataset):
            validate_record(row)
            seq = row['sequence_rna']
            if len(seq) <= max_length:
                graphs = dict(row.get('structure_edges_by_mode', {}))
                for mode in modes:
                    if row['topology'] == 'linear' and mode == 'circular_bpp':
                        continue
                    graphs[mode], opening = fold(seq, mode, no_lonely_pairs, .01)
                    if mode == ('circular_bpp' if row['topology'] == 'circular' else 'linear_bpp'):
                        row['opening_target'] = opening
                row['structure_edges_by_mode'] = graphs
                row['structure_cache'] = {'tool': 'ViennaRNA', 'version': RNA.__version__, 'noLP': no_lonely_pairs}
                count += 1
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    tmp.replace(path)
    return {'folded_rows': count, 'output': str(path), 'modes': modes, 'tool_version': RNA.__version__}
