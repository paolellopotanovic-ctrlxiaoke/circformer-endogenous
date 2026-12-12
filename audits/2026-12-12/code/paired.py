"""Local discrimination and protein-by-region matching. Cluster resampling by host."""
from common import load,write
import numpy as np, itertools,json
from scipy.special import expit
from scipy.stats import rankdata
def summarize(x,host,cols):
    x=np.asarray(x); host=np.asarray(host)
    uni,idx=np.unique(host,return_inverse=True)
    group=np.zeros((len(uni),x.shape[1]+1),float)
    np.add.at(group,idx,np.c_[x,np.ones(len(x))])
    rng=np.random.default_rng(20261212)
    boot=np.vstack([group[rng.integers(len(uni),size=(100,len(uni)))].sum(axis=1) for _ in range(20)])
    boot=boot[:,:-1]/boot[:,-1:]
    ci=lambda a:np.percentile(a,[2.5,97.5]).tolist()
    m=x.mean(0)
    return dict(n=len(x),hosts=len(uni),scores={k:dict(mean=m[j],ci=ci(boot[:,j]),raw_minus=m[0]-m[j],delta_ci=ci(boot[:,0]-boot[:,j])) for j,k in enumerate(cols)})
def paired():
    rows,y,off,dr,p,rid,t,n,edge=load()
    res={};sums={};saved={}
    g=p['raw'][:,1:].mean(1)
    p['avg2']=(expit(p['raw'])+expit(p['half']))/2
    for key,mask in [('edge',edge),('full',np.ones(len(y),bool)),('far200',np.minimum(t,n[rid]-1-t)>=200)]:
        for task in ['RBP','DRACH']:
            cols=['raw','half','avg2']+(['swap','open'] if key=='edge' else [])+(['mean30','others29'] if task=='RBP' else [])
            vals=[];hosts=[];ii=[];npairs=0
            for i,r in enumerate(rows):
                if not r['r' if task=='RBP' else 'm']:continue
                sl=slice(off[i],off[i+1]);keep=mask[sl] if task=='RBP' else mask[sl]&dr[sl]
                ids=np.where(keep)[0]+off[i]
                if len(ids)<2:continue
                yy=y[ids];cnt=yy.sum(0).astype(float)
                ok=np.flatnonzero((cnt>0)&(cnt<len(ids)))
                ok=ok[ok>0] if task=='RBP' else ok[ok==0]
                if not len(ok):continue
                npairs+=len(ok)
                idx=np.ix_(ids,ok)
                z=np.stack([np.broadcast_to(g[ids,None],(len(ids),len(ok))) if k=='mean30' else ((g[ids,None]*30-p['raw'][idx])/29 if k=='others29' else p[k][idx]) for k in cols])
                rank=rankdata(z,axis=1)
                a=cnt[ok];b=len(ids)-a
                auc=((rank*yy[None,:,ok]).sum(1)-a*(a+1)/2)/(a*b)
                vals.append(auc.mean(1));hosts.append(r['host']);ii.append(i)
            name=key+'_'+task
            res[name]=summarize(vals,hosts,cols);res[name]['informative_ring_tracks']=npairs
            saved[name]=np.c_[ii,vals];saved[name+'_cols']=np.array(['index']+cols)
            print(name,len(vals),np.mean(vals,axis=0),flush=True)
            write(res,'within')
    # Match two annotated clusters from the same circle against two proteins.
    # Every protein must have an annotation on one side, no annotation on the other.
    names=['raw','half','avg2','open','swap']
    x={k:[] for k in ('all','comparable','edge','edge_comparable','interior')}
    for i,r in enumerate(rows):
        clusters=r['clusters']
        if len(clusters)<2:continue
        z=np.stack([[p[q][off[i]+a:off[i]+b].mean(0,dtype=np.float64) for a,b,ts in clusters] for q in names])
        for j,k in itertools.combinations(range(len(clusters)),2):
            a,b,js=clusters[j];c,d,ks=clusters[k]
            assert b<=c or d<=a
            u=sorted(set(js)-set(ks));v=sorted(set(ks)-set(js))
            if not u or not v:continue
            diff=z[:,j]-z[:,k]
            margin=diff[:,u,None]-diff[:,None,v]
            value=((margin>0)+.5*(margin==0)).mean((1,2))
            comparable=max(b-a,d-c)<=2*min(b-a,d-c) and abs(len(js)-len(ks))<=2
            boundary=min(a,c,n[i]-b,n[i]-d)<13
            for group,ok in [('all',True),('comparable',comparable),('edge',boundary),('edge_comparable',boundary and comparable),('interior',not boundary)]:
                if ok:x[group].append([i,j,k,len(u)*len(v),*value])
    res2={}
    for key,arr in x.items():
        arr=np.asarray(arr);idx,inv,cnt=np.unique(arr[:,0].astype(int),return_inverse=True,return_counts=True)
        scores=np.zeros((len(idx),len(names)))
        np.add.at(scores,inv,arr[:,4:]);scores/=cnt[:,None]
        res2[key]=summarize(scores,[rows[i]['host'] for i in idx],names)
        res2[key].update(pairs=len(arr),quadruples=int(arr[:,3].sum()))
        saved['match_'+key]=arr
        print(key,len(idx),len(arr),scores.mean(0),flush=True)
    saved['match_cols']=np.array(['index','j','k','quadruples']+names)
    write(res2,'match');np.savez_compressed('results/ring_stats.npz',**saved)
    m=np.array([len(c[2]) for r in rows for c in r['clusters']]);l=np.array([c[1]-c[0] for r in rows for c in r['clusters']])
    write(dict(n=len(m),multi=(m>1).sum(),fraction_multi=(m>1).mean(),median_width=np.median(l),median_tracks=np.median(m),multi_positive_fraction=((m>1)*m*l).sum()/(m*l).sum(),positive_cells=y[:,1:].sum(),edge_cells=edge.sum(),rbp_edge_cells=edge[np.array([r['r'] for r in rows])[rid]].sum()),'geometry')
if __name__=='__main__':paired()
