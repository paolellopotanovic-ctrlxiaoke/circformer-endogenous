"""Count historical selection overlap using the published 13 package IDs."""
import json
import csv
from pathlib import Path
from argparse import ArgumentParser


def check(root, out):
    def read(p):
        return json.loads(p.read_text())
    base = next((root / 'work/13').glob('*/confirmation')).parent
    arm = 'all_lora32_cos12'
    screen = read(base / 'screen' / arm / 'split.json')
    rows = []
    tested = set()
    for f in range(5):
        run = base / 'confirmation' / arm / f'fold{f}'
        split = read(run / 'split.json')
        control = run.parents[1] / 'raw12' / f'fold{f}'
        assert split == read(control / 'split.json')
        c1, c0 = [read(folder / 'configuration.json') for folder in (run, control)]
        for field in ('plan_sha256','split_sha256','labels_sha256','epochs','planned_optimizer_steps'):
            assert c1[field] == c0[field]
        assert set(split['training_genes']).isdisjoint(split['development_genes'])
        ids = set(split['development_ids'])
        assert tested.isdisjoint(ids)
        tested.update(ids)
        rows.append(dict(fold=f, n_test=len(ids),
            screen_fit=len(ids.intersection(screen['training_ids'])),
            screen_validation=len(ids.intersection(screen['development_ids'])),
            screen_validation_hosts=len(set(split['development_genes']).intersection(screen['development_genes']))))
    assert len(tested)==4410
    assert sum(r['screen_fit'] for r in rows)==len(screen['training_ids'])==2427
    assert sum(r['screen_validation'] for r in rows)==len(screen['development_ids'])==378
    out.mkdir(parents=True,exist_ok=True)
    with (out / 'h4_overlap.csv').open('w',newline='') as h:
        w=csv.DictWriter(h, fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(rows)


if __name__ == '__main__':
    p=ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('results'))
    args=p.parse_args()
    check(args.root,args.out)
