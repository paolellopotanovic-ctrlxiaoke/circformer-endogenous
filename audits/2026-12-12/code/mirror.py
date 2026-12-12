"""Rank two positions equidistant from the designated junction, conditional on unequal track annotation."""
import json,numpy as np
from paired import summarize
from common import load,write
def mirror():
    rows,y,off,dr,p,rid,t,n,edge=load()
    prior=np.load('work/prior.npy')
    result={};allstats={}
    for key,lo,hi in [('edge',0,13),('band',13,100),('far',100,100000),('full',0,100000)]:
        vals=[];hosts=[];indexes=[];nrt=0;cases=0
        cols=['raw','half','open','swap','mean30','position_only','distance_only']
        for i,r in enumerate(rows):
            if not r['r']:continue
            d=np.arange(lo,min(n[i]//2,hi));a=off[i]+d;b=off[i+1]-1-d
            if not len(a):continue
            diff=y[a,1:].astype(int)-y[b,1:]
            m=(diff!=0).sum(0);ok=m>0
            if not ok.any():continue
            def compare(k):return p[k][a,1:]-p[k][b,1:]
            ix=2*np.searchsorted(np.r_[np.arange(64),79,95,127,159,191,255,383,511,767,1023,1535,2047],d)
            prior_delta=prior[r['fold'],ix]-prior[r['fold'],ix+1]
            delta=np.stack([compare(k) for k in cols[:4]]+[np.broadcast_to(compare('raw').mean(1,keepdims=True),diff.shape),prior_delta,np.zeros_like(diff)])
            value=.5+.5*np.sign(delta)*diff
            auc=(((value*(diff!=0)).sum(1))[:,ok]/m[ok]).mean(1)
            vals.append(auc);hosts.append(r['host']);indexes.append(i);nrt+=ok.sum();cases+=m.sum()
        result[key]=summarize(vals,hosts,cols)
        result[key].update(informative_ring_tracks=nrt,base_pairs=cases)
        allstats[key]=np.c_[indexes,vals]
        print(key,len(vals),cases,np.mean(vals,axis=0),flush=True)
        write(result,'mirror')
    np.savez_compressed('results/mirror.npz',**allstats,cols=['index']+cols)
if __name__=='__main__':mirror()
