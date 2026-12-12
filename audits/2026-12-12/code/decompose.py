"""What fraction of the pooled positive/negative pairs actually share a ring?"""
import json,numpy as np
from common import write
from score import auc_ap
from concurrent.futures import ThreadPoolExecutor
rows=json.load(open('work/dataset.json'))
lab=np.load('work/labels.npz');y=lab['y'][:,1:];off=lab['offset']
s=np.vstack([np.load(f'work/out{i}.npz')['raw'][:,1:] for i in range(5)])
n=np.diff(off);rid=np.repeat(np.arange(len(n)),n);t=np.arange(len(rid))-off[rid]
d=np.minimum(t,n[rid]-1-t)
ok=np.array([r['r'] for r in rows])[rid];res={}
for key,keep in [('edge13',ok&(d<13)),('all',ok)]:
    length=np.add.reduceat(keep.astype(int),off[:-1])
    def calc(i):
        positive=np.add.reduceat(y[:,i]*keep,off[:-1],dtype=np.int64)
        negative=length-positive
        within=float(positive@negative)/(positive.sum()*negative.sum())
        ring_mean=np.add.reduceat(s[:,i]*keep,off[:-1],dtype=np.float64)/np.maximum(1,length)
        target=y[keep,i]
        return [within,*auc_ap(target,d[keep].astype(float)),*auc_ap(target,ring_mean[rid[keep]])]
    with ThreadPoolExecutor(4) as ex:out=np.array(list(ex.map(calc,range(30))))
    res[key]=dict(labels=['same_ring_fraction','distance_auc','distance_ap','ring_constant_auc','ring_constant_ap'],macro=out.mean(0).tolist(),by_track=out.tolist())
    print(key,out.mean(0),flush=True)
write(res,'decomposition')
