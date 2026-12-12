"""Independent rerun from the archival description. Historical cache protocol, not a new benchmark."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from species import source_tables


def run(root, out):
    a, b, e = source_tables(root)
    valid = lambda r:r['source']=='human'
    human = [r for r in a if valid(r)]
    folds = {r['key']:r['fold'] for r in human}
    bg = [r for r in b if valid(r)]
    for r in bg:
        h = int(hashlib.sha256(r['key'].encode()).hexdigest(),16)
        r['fold'] = folds.get(r['key'],h%5)
    conflicts = {r['key'] for r in e if r['label']} & {r['key'] for r in e if not r['label']}
    external = [r for r in e if r['key'] not in conflicts and r['species'] in ('mouse','rat')]
    assert set(folds).isdisjoint({r['key'] for r in external})
    canonical_lookup = {r['sequence_rna']:r['sample_id'] for r in a+b+e}
    paired = [dict(r, sample_id=canonical_lookup[r['key']]) for r in external if r['key'] in canonical_lookup]
    paired_source = [r for r in external if r['key'] in canonical_lookup]
    order = human+bg+external+paired
    ids = [r['sample_id'] for r in order]
    label = np.array([r['label'] for r in order])
    split = np.array([r['fold'] if i<len(human)+len(bg) else -1 for i,r in enumerate(order)])
    original = np.arange(len(order))<len(human)
    assert len(human)==4307 and len(bg)==4305 and len(external)==1012
    assert all(len({r['fold'] for r in human if r['component']==g})==1 for g in {r['component'] for r in human})
    direct = {r['sample_id']:j for j,r in enumerate(human+bg+external)}
    ranges = {'Table3A':np.arange(len(human)), 'Bg2':np.arange(len(bg))+len(human),
        'Bg2clean':np.where([r['clean_no_ext_exact'] for r in bg])[0]+len(human)}
    for sp in ['mouse','rat']:
        ranges[sp] = [direct[r['sample_id']] for r in external if r['species']==sp]
        ranges[sp+'_paired_original'] = [direct[r['sample_id']] for r in paired_source if r['species']==sp]
        ranges[sp+'_paired_canonical'] = [len(order)-len(paired)+j for j,r in enumerate(paired) if r['species']==sp]
    cache = root/'work/02/phase1-experiments/runs'
    predictions = {}
    tuning = {}
    for name,pat in [('EVA','*/eva145m_t3a*.npz'),('L0','*/l0_scratch*.npz'),('L2','*/l2_pure*.npz')]:
        with np.load(next(cache.glob(pat))) as z:
            if name=='EVA':
                index = {s:j for j,s in enumerate(z['sids'])}
                x = z['X'][[index[t] for t in ids]].astype(float)
            else:
                x = np.stack([z[t] for t in ids]).astype(float)
        yhat = np.zeros(len(ids)); tuning[name]=[]
        for f in range(5):
            train = original & (split!=f) & (split!=(f+1)%5)
            val = original & (split==(f+1)%5)
            x1 = StandardScaler().fit(x[train]).transform(x)
            best=-np.inf
            for c in [1e-4,1e-3,.01,.1]:
                model = LogisticRegression(C=c,max_iter=1000,tol=1e-6).fit(x1[train],label[train])
                auc = roc_auc_score(label[val], model.decision_function(x1[val]))
                if auc>best:
                    best,chosen,win=auc,c,model
            logits = win.decision_function(x1)[:,None]
            calibrator = LogisticRegression(C=1.,max_iter=1000,tol=1e-6).fit(logits[val],label[val])
            pr = calibrator.predict_proba(logits)[:,1]
            yhat[split==f] = pr[split==f]
            yhat[split<0] += pr[split<0]/5
            tuning[name].append(dict(fold=f,C=chosen,val_auc=best))
        predictions[name]=yhat
    predictions['mean'] = np.stack(list(predictions.values())).mean(0)
    values={}
    for k,ii in ranges.items():
        values[k]=dict(n=len(ii),**{name:roc_auc_score(label[ii],v[ii]) for name,v in predictions.items()})
    out.mkdir(parents=True,exist_ok=True)
    (out/'human_rerun.json').write_text(json.dumps(dict(metrics=values,validation=tuning),indent=2)+'\n')
    with (out/'human_scores.csv').open('w',newline='') as h:
        w=csv.writer(h,lineterminator='\n')
        w.writerow(['set','id','fold','label',*predictions.keys()])
        for name,ii in ranges.items():
            for j in ii:
                w.writerow([name,ids[j],split[j],label[j],*[s[j] for s in predictions.values()]])
    print(json.dumps(values,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args()
    run(a.root,a.out)
