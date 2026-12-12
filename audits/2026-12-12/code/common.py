import numpy as np,json
from pathlib import Path
def load():
    global rows
    rows=json.load(open('work/dataset.json'))
    lab=np.load('work/labels.npz'); y=lab['y']; off=lab['offset']; dr=lab['dr']
    files=[np.load(f'work/out{f}.npz') for f in range(5)]
    assert list(np.concatenate([v['ids'] for v in files]))==[r['id'] for r in rows]
    pred={k:np.concatenate([v[k] for v in files]) for k in ['raw','half','open','swap']}
    for f in files:f.close()
    n=np.diff(off); rid=np.repeat(np.arange(len(rows)),n);t=np.arange(len(y))-off[rid]
    edge=np.minimum(t,n[rid]-1-t)<13
    for k in ('open','swap'):
        v=pred['raw'].copy();v[edge]=pred[k];pred[k]=v
    return rows,y,off,dr,pred,rid,t,n,edge
def write(obj,name):
    with open('results/'+name+'.json','w') as f:json.dump(obj,f,indent=2,allow_nan=False,default=lambda x:x.item())
