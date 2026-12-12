"""Budget-matched batches for the 2,235-ring assignment task. Prepared GPU inputs."""
import time,json,torch,numpy as np
from embed import Frozen
from infer import data,DEVICE
def pack(items,max_batch):
    items=sorted(items,key=lambda row:row['length']);out=[]
    start=0
    while start<len(items):
        end=start+1
        while end<len(items) and end-start<max_batch and (end-start+1)*items[end]['length']<=6144:end+=1
        batch=items[start:end];start=end
        x,n,_,_=data(batch)
        loc=torch.tensor([[i,l,r] for i,v in enumerate(batch) for l,r in v['cl']],device=DEVICE).T
        out.append((x,n,loc))
    return out
@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.035)
    net=Frozen()
    rows=json.load(open('work/dataset.json'))
    ix=np.unique(np.load('results/fair_pairs.npz')['ids'][:,0])
    full=[];seg=[]
    for i in ix:
        r=rows[i];full.append(dict(x=r['x'],length=r['length'],cl=[(l,h) for l,h,ts in r['clusters']]))
        for l,h,ts in r['clusters']:seg.append(dict(x=r['x'][l:h],length=h-l,cl=[(0,h-l)]))
    def work(batch):
        x,n,(i,a,b)=batch
        h=net.encoder(x,n)
        cum=torch.cumsum(h,1)
        return (cum[i,b-1]-(a>0)[:,None]*cum[i,(a-1).clamp(min=0)])/(b-a)[:,None]
    res={'ring_count':len(ix),'cluster_count':len(seg),'gpu':torch.cuda.get_device_name()}
    for bs in (8,64):
        b={'full':pack(full,bs),'segment':pack(seg,bs)}
        stat={}
        for name,p in b.items():
            for xx in p[:8]+p[-3:]:assert torch.isfinite(work(xx)).all()
            stat[name]=dict(calls=len(p),tokens=sum(int(z['length']) for z in (full if name=='full' else seg)),padded=sum(x[0].numel() for x in p),seconds=[],peak_bytes=[])
        for k in range(3):
            for name in (['full','segment'] if k%2==0 else ['segment','full']):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();s=time.perf_counter()
                for part in b[name]:work(part)
                torch.cuda.synchronize()
                stat[name]['seconds'].append(time.perf_counter()-s)
                stat[name]['peak_bytes'].append(torch.cuda.max_memory_allocated())
                print(bs,name,stat[name]['seconds'],flush=True)
        res[str(bs)]=stat
    json.dump(res,open('results/fair_benchmark.json','w'),indent=2)
if __name__=='__main__':main()
