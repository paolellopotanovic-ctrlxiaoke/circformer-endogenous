"""Independent archival audit of label sources and cut confounding. No raw sequences exported."""
import csv, json, argparse, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.metrics import roc_auc_score
from pyarrow.parquet import read_table
from prepare import canonical


def norm(s):
    return s.upper().replace("T","U")


def source_tables(root):
    folder = next((root/"work/13").glob("*/cpu_probes/calibrated/M1"))
    def table(name):
        rows=read_table(folder/(name+"_predictions.parquet")).to_pylist()
        for r in rows:
            r['sequence_rna']=norm(r['sequence_rna'])
            r['key']=canonical(r['sequence_rna'])
        return rows
    a,b,e = map(table, ["Table3A","Bg2","CrossSpecies"])
    ref = {r['record_id']:r for r in read_table(next((root/'work/02').rglob('ribocirc2_sequence_evidence/records.parquet')),
                                          columns=['record_id','species','sequence_rna']).to_pylist()}
    links=defaultdict(set)
    with open(root/'work/02/phase1-gate/ring_hosts.tsv') as h:
        for r in csv.DictReader(h,delimiter='\t'):
            links[r['sequence_id']].add(r['source_record_id'])
    for r in a+b:
        if r['label']:
            ids=links[r['sample_id']]
            assert ids and all(canonical(norm(ref[k]['sequence_rna']))==r['key'] for k in ids)
            r['source']='+'.join(sorted({ref[k]['species'] for k in ids}))
        else:
            assert r['sample_id'].startswith("circasbase:Homo_sapiens:")
            r['source']='human'
    assert {r['key'] for r in a if r['label']} == {r['key'] for r in b if r['label']}
    return a,b,e


def run(root,out):
    a,b,e=source_tables(root)
    sources=Counter(r['source'] for r in a if r['label'])
    print('species',sources,flush=True)
    single=[r for r in a if r['source']=='human']
    raw={r['sequence_rna'] for r in a+b}
    seen={r['key'] for r in a+b}
    clean={r['key'] for r in a+b if r['source']=='human'}
    conflicts=defaultdict(set)
    for r in e:
        conflicts[r['key']].add(r['label'])
    def status(r):
        if len(conflicts[r['key']])>1:return 'label_conflict'
        if r['key'] in clean:return 'exact_overlap'
        return 'keep'
    report=dict(positive_sources=sources,
        table3a_negative=len(a)-sum(r['label'] for r in a),
        bg2_negative=len(b)-sum(r['label'] for r in b),
        shared_background=len({r['key'] for r in a if not r['label']}&{r['key'] for r in b if not r['label']}),
        historical_raw_overlap=sum(r['sequence_rna'] in raw for r in e),
        historical_rotation_overlap=sum(r['key'] in seen for r in e),
        human_n=len(single),human_rotation_overlap=sum(r['key'] in clean for r in e),
        M1_mixed_auc=roc_auc_score([r['label'] for r in a],[r['score'] for r in a]),
        M1_human_filter_only_auc=roc_auc_score([r['label'] for r in single],[r['score'] for r in single]),
        e5={})
    out.mkdir(exist_ok=True,parents=True)
    for sp in sorted(set(r['species'] for r in e)):
        group=[r for r in e if r['species']==sp]
        seq=[r for r in group if status(r)=='keep']
        y=[int(r['label']) for r in seq]
        score=[int(r['sequence_rna']!=r['key']) for r in seq]
        report['e5'][sp]=dict(n=len(group),conflicting_groups=len({r['key'] for r in group if status(r)=='label_conflict'}),
            retained_positive=sum(y),retained_bg=len(y)-sum(y),uncanonical_pos=sum(a*b for a,b in zip(y,score)),
            uncanonical_bg=sum((1-a)*b for a,b in zip(y,score)),cut_auc=roc_auc_score(y,score) if len(set(y))==2 else None)
    (out/'species.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (out/'source_registry.csv').open('w',newline='') as fh:
        writer=csv.writer(fh,lineterminator='\n')
        writer.writerow(['table','id','label','species','fold','rotation_sha256','canonical','decision'])
        for table,rows in zip(['Table3A','Bg2','E5'],[a,b,e]):
            for r in rows:
                decision=status(r) if table=='E5' else ('keep' if r['source']=='human' else 'species_exclusion')
                writer.writerow([table,r['sample_id'],r['label'],r.get('source',r['species']),r['fold'],
                    hashlib.sha256(r['key'].encode()).hexdigest(),int(r['sequence_rna']==r['key']),decision])
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args()
    run(a.root,a.out)
