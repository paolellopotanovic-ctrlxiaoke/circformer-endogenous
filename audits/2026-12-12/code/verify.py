"""Check the full-context + k-mer model, recompute the key paired deltas and save fold readouts."""
import json,numpy as np
from challenge import features
from common import write
from paired import summarize
from sklearn.metrics import roc_auc_score,average_precision_score
from score import auc_ap
from prepare import canonical
def verify():
    rng=np.random.default_rng(825)
    for _ in range(200):
        a=rng.integers(0,2,110);b=rng.integers(-4,9,110)
        assert np.allclose(auc_ap(a,b),[roc_auc_score(a,b),average_precision_score(a,b)])
        s=''.join(rng.choice(list('ACGU'),size=60));assert canonical(s)==min(s[i:]+s[:i] for i in range(len(s)))
    rows=json.load(open('work/dataset.json'));host=np.array([r['host'] for r in rows])
    files=np.load('results/fair_pairs.npz');z=files['scores'];idx=files['ids'];ks=list(files['cols'])
    primary='kmer3_raw';arms=[primary,'H4','kmer3','kmer4','kmer4_within','raw','kmer3_segment','kmer3_segment_within']
    ids=np.load('work/emb.npz')['index'];target=np.load('work/cluster_predictions.npz')['truth']
    feat=[]
    for i,j in ids:
        a,b,_=rows[i]['clusters'][j]
        feat.append(features(rows[i]['x'],a,b)[0])
    x=np.c_[feat,np.load('work/emb.npz')['raw']];fold=np.array([rows[i]['fold'] for i in ids[:,0]])
    assert x.shape==(11970,852)
    selected=json.load(open('results/nested_selection.json'))['arms'][primary]
    pred=np.zeros_like(target);export={}
    for f in range(5):
        tr=(fold!=f)&(fold!=(f+1)%5);te=fold==f
        alpha=selected[f]['selected'];mu=x[tr].mean(0);sd=np.maximum(x[tr].std(0),1e-6)
        a=(x[tr]-mu)/sd;y=target[tr]
        w=np.linalg.solve(a.T@a+len(a)*alpha*np.eye(a.shape[1]),a.T@y)
        pred[te]=(x[te]-mu)/sd@w
        export[f'weight_{f}']=w;export[f'mean_{f}']=mu;export[f'scale_{f}']=sd
    index={tuple(ij):k for k,ij in enumerate(ids)}
    vals=[]
    for i,j,k in idx:
        a=index[i,j];b=index[i,k];diff=pred[a]-pred[b]
        margins=np.subtract.outer(diff[target[a]>target[b]],diff[target[b]>target[a]])
        vals.append((.5+.5*np.sign(margins)).mean())
    assert np.allclose(vals,z[:,ks.index(primary)],atol=1e-9)
    np.savez_compressed('results/hybrid_readouts.npz',**export,ids=ids,oof_score=pred,tracks=json.load(open('results/manifest.json'))['tracks'])
    out={}
    for key in ['all','edge','interior','comparable','edge_comparable']:
        subset=np.load('results/ring_stats.npz')['match_'+key]
        want={tuple(q) for q in subset[:,:3].astype(int)}
        sel=np.array([tuple(q) in want for q in idx])
        ring,inv,n=np.unique(idx[sel,0],return_inverse=True,return_counts=True)
        scores=np.zeros((len(ring),len(arms)))
        np.add.at(scores,inv,z[sel][:,[ks.index(k) for k in arms]])
        scores/=n[:,None]
        out[key]=summarize(scores,host[ring],arms)
    write(out,'hybrid')
    lab=np.load('work/labels.npz');labels=lab['y'];off=lab['offset'];n=np.diff(off)
    take=np.repeat([r['r'] for r in rows],n)
    logits=np.vstack([np.load(f'work/out{j}.npz')['raw'] for j in range(5)])
    decomp=json.load(open('results/decomposition.json'))['all']['by_track']
    for j in [1,11,30]:
        means=np.array([v.mean(dtype=np.float64) for v in np.split(logits[:,j],off[1:-1])])
        old=roc_auc_score(labels[take,j],np.repeat(means,n)[take])
        assert np.isclose(old,decomp[j-1][3])
    print('passed: 200 tie-aware AUROC/AP checks, 200 rotation checks, all hybrid pair scores, three constant-score tracks')
    for k,v in out['all']['scores'].items():print(k,v['mean'],v['raw_minus'],v['delta_ci'])
if __name__=='__main__':verify()
