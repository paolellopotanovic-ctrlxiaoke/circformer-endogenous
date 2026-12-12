"""Train tiny linear baselines on published training folds. Candidate locations are given to all methods."""
import json
import numpy as np
from common import load,write
from paired import summarize
def features(x,l,r):
    seg=x[l:r];v=np.fromiter(('AUCG'.find(c) for c in seg),dtype=int)
    assert set(seg)<=set('AUCNG')
    # Relative frequencies of 1-,2-,3-mers confined to the supplied cluster.
    out=[]
    for k in (1,2,3):
        idx=sum(v[j:len(v)-k+j+1]*4**j for j in range(k)) if len(v)>=k else np.array([],int)
        if len(idx) and v.min()<0:idx=idx[(np.lib.stride_tricks.sliding_window_view(v,k)>=0).all(1)]
        out.extend(np.bincount(idx,minlength=4**k)/max(len(idx),1))
    n=len(x)
    geo=np.array([np.log1p(n),np.log1p(l),np.log1p(n-r),np.log1p(r-l),l/n,r/n,(r-l)/n,np.log1p(min(l,n-r)),l<13,n-r<13,l<100,n-r<100])
    return out,geo
def fit(x,y,fold):
    z=np.zeros_like(y,dtype=float)
    for f in range(5):
        tr=(fold!=f)&(fold!=(f+1)%5);te=fold==f
        mu=x[tr].mean(0);sigma=x[tr].std(0)
        v=(x-mu)/np.maximum(sigma,1e-6)
        a=v[tr];b=y[tr]
        coef=np.linalg.solve(a.T@a+len(a)*.01*np.eye(x.shape[1]),a.T@b)
        z[te]=v[te]@coef+b.mean(0)
    return z
def run():
    rows,y,off,dr,p,rid,t,n,edge=load()
    x=[];z=[];target=[];f=[];index={};m1=[];labels=[]
    for i,r in enumerate(rows):
        for j,(l,h,ts) in enumerate(r['clusters']):
            index[i,j]=len(x)
            a,b=features(r['x'],l,h);x.append(a);z.append(b)
            target.append(np.isin(np.arange(1,31),ts));f.append(r['fold'])
            m1.append(p['raw'][off[i]+l:off[i]+h,1:].mean(0,dtype='d'))
            labels.append([i,j])
    x=np.array(x);z=np.array(z);target=np.array(target,dtype=float);f=np.array(f)
    names=['raw','geometry','kmer','geometry_kmer']
    score=np.stack([np.asarray(m1)]+[fit(q,target,f) for q in [z,x,np.c_[z,x]]])
    np.savez_compressed('work/cluster_predictions.npz',scores=score,ids=labels,names=names,truth=target)
    # Joint pairing accuracy with constant protein and cluster biases removed.
    orig=np.load('results/ring_stats.npz');result={}
    for group in ['all','comparable','edge','edge_comparable','interior']:
        vals=[];arr=orig['match_'+group]
        for row in arr:
            i,j,k=map(int,row[:3]);a=index[i,j];b=index[i,k]
            u=np.flatnonzero(target[a]>target[b]);v=np.flatnonzero(target[b]>target[a])
            diff=score[:,a]-score[:,b];margin=diff[:,u,None]-diff[:,None,v]
            vals.append(((margin>0)+.5*(margin==0)).mean((1,2)))
        assert np.allclose(np.array(vals)[:,0],arr[:,4])
        idx,inv,cnt=np.unique(arr[:,0].astype(int),return_inverse=True,return_counts=True)
        scores=np.zeros((len(idx),len(names)))
        np.add.at(scores,inv,vals);scores/=cnt[:,None]
        result[group]=summarize(scores,[rows[q]['host'] for q in idx],names)
        print(group,len(idx),scores.mean(0),flush=True)
    write(result,'match_baseline')
if __name__=='__main__':run()
