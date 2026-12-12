"""Evaluate representations on identical host splits, using identical nested ridge readouts."""
import json,itertools
import numpy as np
from pathlib import Path
from challenge import features
from paired import summarize
from common import write
def main():
    rows=json.load(open('work/dataset.json'))
    emb=np.load('work/emb.npz');data=np.load('work/cluster_predictions.npz')
    assert np.array_equal(data['ids'],emb['index'])
    targets=data['truth'];ids=data['ids']
    rid=ids[:,0]
    x=[];g=[];long=[]
    for i,j in ids:
        r=rows[i];l,h,_=r['clusters'][j]
        a,b=features(r['x'],l,h);x.append(a);g.append(b)
        v=np.fromiter(('AUCG'.find(c) for c in r['x'][l:h]),dtype=int)
        if len(v)>=4:
            w=np.lib.stride_tricks.sliding_window_view(v,4)
            q=w[(w>=0).all(1)]@np.array([1,4,16,64])
        else:q=np.array([],int)
        long.append(np.bincount(q,minlength=256)/max(len(q),1))
    ar=np.load('results/ring_stats.npz')
    index={(i,j):a for a,(i,j) in enumerate(ids)}
    pairs=ar['match_all'][:,:3].astype(int);fold=np.array([r['fold'] for r in rows])
    ai=[];bi=[];u=[];v=[];pi=[]
    for pair,(i,j,k) in enumerate(pairs):
        a=index[i,j];b=index[i,k]
        for s,t in itertools.product(np.flatnonzero(targets[a]>targets[b]),np.flatnonzero(targets[a]<targets[b])):
            ai.append(a);bi.append(b);u.append(s);v.append(t);pi.append(pair)
    ai,bi,u,v,pi=map(np.asarray,(ai,bi,u,v,pi))
    assert len(ai)==306034
    ring,inv,cnt=np.unique(pairs[:,0],return_inverse=True,return_counts=True)
    def calc(scores):
        m=(scores[ai,u]-scores[bi,u])-(scores[ai,v]-scores[bi,v])
        per_pair=np.bincount(pi,weights=.5+.5*np.sign(m))/np.bincount(pi)
        per_ring=np.bincount(inv,weights=per_pair)/cnt
        return per_ring,per_pair
    cases={k:np.column_stack([np.array(z) for z in arr]).astype(float) for k,arr in {
        'geometry':[g],'kmer3':[x],'kmer4':[x,long],'segment':[emb['segment']],'half':[emb['half']],'raw':[emb['raw']],
        'kmer3_raw':[x,emb['raw']],'kmer3_segment':[x,emb['segment']]}.items()}
    def center(x):
        means=np.add.reduceat(x,np.r_[0,np.where(np.diff(rid)!=0)[0]+1],axis=0)
        _,i,n=np.unique(rid,return_inverse=True,return_counts=True)
        return x-means[i]/n[i,None]
    y=targets.copy();alphas=np.array([.001,.01,.1,1.,10.])
    out={'H4':data['scores'][0]};log={}
    for kind,x in cases.items():
        for centered in [False,True]:
            mat=center(x) if centered else x
            label=center(y) if centered else y
            key=kind+('_within' if centered else '')
            pred=np.zeros_like(y);log[key]=[]
            for f in range(5):
                val=(f+1)%5;tr=(fold[rid]!=f)&(fold[rid]!=val);te=fold[rid]==f
                mu=mat[tr].mean(0);sd=np.maximum(mat[tr].std(0),1e-6);A=(mat[tr]-mu)/sd;B=label[tr]
                test=(mat-mu)/sd
                eigen,V=np.linalg.eigh(A.T@A/len(A));proj=V.T@(A.T@B/len(A));valmask=fold[ring]==val
                scores=[]
                for alpha in alphas:
                    coef=V@(proj/(eigen[:,None]+alpha))
                    scores.append(calc(test@coef)[0][valmask].mean())
                win=np.argmax(scores)
                pred[te]=test[te]@(V@(proj/(eigen[:,None]+alphas[win])))
                log[key].append(dict(test=f,val=val,selected=alphas[win],grid=scores))
            out[key]=pred
            print(key,calc(pred)[0].mean(),[d['selected'] for d in log[key]],flush=True)
    write(dict(alphas=alphas.tolist(),arms=log),'nested_selection')
    # Compare each arm against raw uncentered in the same resamples.
    result={}
    keys=['raw']+[q for q in out if q!='raw']
    all_pairs=np.stack([calc(out[k])[1] for k in keys],axis=1)
    assert np.allclose(all_pairs[:,keys.index('H4')],ar['match_all'][:,4])
    for name in ['all','edge','interior','comparable','edge_comparable']:
        ss={tuple(row) for row in ar['match_'+name][:,:3].astype(int)}
        sel=np.array([tuple(item) in ss for item in pairs]);assert sel.sum()==len(ss)
        idx,rev,counts=np.unique(pairs[sel,0],return_inverse=True,return_counts=True)
        z=np.zeros((len(idx),len(keys)));np.add.at(z,rev,all_pairs[sel]);z/=counts[:,None]
        result[name]=summarize(z,[rows[i]['host'] for i in idx],keys)
        result[name]['fold_scores']={k:[z[fold[idx]==f,j].mean() for f in range(5)] for j,k in enumerate(keys)}
        for base in ['kmer3','kmer4','segment','raw_within']:
            idx0=keys.index(base)
            result[name]['relative_to_'+base]=summarize(z[:,[idx0]+list(range(len(keys)))],[rows[i]['host'] for i in idx],['reference']+keys)['scores']
    write(result,'fair')
    np.savez_compressed('results/fair_pairs.npz',scores=all_pairs,cols=keys,ids=pairs)
if __name__=='__main__':main()
