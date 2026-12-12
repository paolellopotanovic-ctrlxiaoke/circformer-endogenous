"""Extract frozen M1 CPT representations for supplied candidate intervals.
No downstream adapter, topology tags or annotation identities enter the encoder."""
from infer import *
class Frozen(M1):
    def __init__(self):
        parent=next(R.glob('*/M1_Clean_15k_backbone_inference.pt'))
        self.w={k:v.to(DEVICE) for k,v in checkpoint(parent)['backbone_state_dict'].items()}
        self.fp=torch.bfloat16 if 'cuda' in DEVICE else torch.float32
        self.frozen=True
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.035)
    model=Frozen()
    rows=json.load(open('work/dataset.json'))
    index=[]
    for i,r in enumerate(rows):
        r['i']=i
        for j,(a,b,_) in enumerate(r['clusters']):index.append((i,j))
    full=[r for r in rows if r['clusters']]
    local=[]
    for i,j in index:
        r=rows[i];a,b,_=r['clusters'][j]
        local.append(dict(x=r['x'][a:b],length=b-a,i=i,clusters=[(0,b-a,[])],j=j))
    results={'index':np.array(index)};bench={}
    for key,rr in [('raw',full),('half',full),('segment',local)]:
        rr=sorted(rr,key=lambda r:r['length']);store={};start=time.perf_counter()
        for batch in batches(rr):
            x,n,t,ind=data(batch)
            if key=='half':
                sh=n[:,None]//2;h=model.encoder(x[ind,(t+sh)%n[:,None]],n)[ind,(t-sh)%n[:,None]]
            else:h=model.encoder(x,n)
            z=[];keys=[]
            for i,r in enumerate(batch):
                for j,(a,b,_) in enumerate(r['clusters']):
                    z.append(h[i,a:b].mean(0));keys.append((r['i'],r.get('j',j)))
            store.update(zip(keys,torch.stack(z).cpu().numpy()))
        assert len(store)==len(index)
        results[key]=np.stack([store[idx] for idx in index]);assert np.isfinite(results[key]).all()
        bench[key]=dict(elapsed=time.perf_counter()-start,tokens=sum(u['length'] for u in rr),items=len(rr))
        print(key,results[key].shape,bench[key],flush=True)
    write=Path('work/emb.tmp.npz');np.savez(write,**results);write.replace('work/emb.npz')
    json.dump(bench,open('results/extract.json','w'),indent=2)
if __name__=='__main__':main()
