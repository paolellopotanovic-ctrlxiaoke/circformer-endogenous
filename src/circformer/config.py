"""Structured configuration for entry points and staged experiment plans."""
import json
from pathlib import Path


DEFAULT_VOCABULARY = dict(zip(('A', 'C', 'G', 'U', 'MASK'), range(5)))


def read_config(path):
    contents = Path(path).read_text()
    try:
        return json.loads(contents)
    except json.JSONDecodeError:
        import yaml
        return yaml.safe_load(contents)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def training_plan(matrix, family=None):
    selected = [arm for arm in matrix['arms'] if family is None or arm['id'].split('-')[0] == family]
    if not selected:
        raise ValueError(f'Unknown experiment family {family}')
    return [{**arm, 'seed': seed} for arm in selected for seed in matrix['seeds']]
