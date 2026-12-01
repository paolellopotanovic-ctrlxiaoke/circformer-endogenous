"""Storage coordinate transforms used by geometry gates and rotation TTA."""


def rotate_row(row, offset):
    sequence = row['sequence_rna']
    length = len(sequence)
    offset %= length
    def shift(i):
        return (i + offset) % length
    def rotate_edges(edges):
        return [[shift(a), shift(b), p] for a, b, p in edges]
    result = {**row, 'sequence_rna': sequence[-offset:] + sequence[:-offset] if offset else sequence}
    if row.get('bsj0') is not None:
        result['bsj0'] = shift(row['bsj0'])
    if 'structure_edges' in row:
        result['structure_edges'] = rotate_edges(row['structure_edges'])
    if 'structure_edges_by_mode' in row:
        result['structure_edges_by_mode'] = {mode: rotate_edges(edges) for mode, edges in row['structure_edges_by_mode'].items()}
    return result
