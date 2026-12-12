"""Baselines using only distances to the file ends. Training hosts fixed by the historical splits."""
import numpy as np,json
from common import write
from paired import summarize
from score import auc_ap
from scipy.stats import rankdata
def main():
    rows=json.load(open('work/dataset.json'))
    lab=np.load('work/labels.npz'); raw=lab['y'][:,1:]; offs=lab['offset']
    n=np.diff(offs); fold=np.array([r['fold'] for r in rows]);ok=np.array([r['r'] for r in rows])
    rid=np.repeat(np.arange(len(n)),n);pos=np.arange(len(rid))-offs[rid]
    dist=np.minimum(pos,n[rid]-1-pos)
    # One bin per nt to 63, then coarser bins and a terminal category.
    binid=np.searchsorted(np.r_[np.arange(64),79,95,127,159,191,255,383,511,767,1023,1535,2047],dist)
    side=(pos>=n[rid]/2).astype(int)
    group=binid*2+side; K=int(group.max()+1)
    counts=np.zeros((5,K,31),float)
    for i in np.flatnonzero(ok):
        sl=slice(offs[i],offs[i+1])
        u=group[sl]
        np.add.at(counts[fold[i],:,0],u,1)
        np.add.at(counts[fold[i],:,1:],u,raw[sl])
    prob=np.empty_like(counts[:,:,1:])
    for f in range(5):
        v=sum(counts[k] for k in range(5) if k not in (f,(f+1)%5))
        prob[f]=(v[:,1:]+1)/(v[:,:1]+2)
    a=prob[fold[rid],group].astype('f')
    s=np.concatenate([np.load(f'work/out{k}.npz')['raw'][:,1:] for k in range(5)])
    rep={}
    for name,mask in [('edge',dist<13),('full',dist>=0),('far200',dist>=200)]:
        keep=mask&ok[rid]
        vals=[];hosts=[]
        for i in np.flatnonzero(ok):
            idx=offs[i]+np.flatnonzero(mask[offs[i]:offs[i+1]])
            if not len(idx):continue
            y=raw[idx]; cnt=y.sum(0).astype(float)
            use=(cnt>0)&(cnt<len(idx))
            if not use.any():continue
            yy=y[:,use];c=cnt[use]
            z=np.stack([s[idx][:,use],a[idx][:,use],np.broadcast_to(dist[idx,None],yy.shape)])
            rr=rankdata(z,axis=1)
            vals.append((((rr*yy).sum(1)-c*(c+1)/2)/(c*(len(idx)-c))).mean(1));hosts.append(rows[i]['host'])
        rep[name]=summarize(vals,hosts,['raw','position_only','distance_only'])
        print(name,len(vals),np.mean(vals,axis=0),flush=True)
        dat=np.array([auc_ap(raw[keep,i],a[keep,i]) for i in range(30)])
        rep[name]['position_pooled_auc_ap']=dat.mean(0).tolist()
        print('pooled',dat.mean(0),flush=True)
        write(rep,'position')
    np.save('work/prior.npy',prob)
if __name__=='__main__':main()
