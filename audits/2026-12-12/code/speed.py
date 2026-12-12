from infer import *
@torch.inference_mode()
def test():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.035)
    model=M1(0)
    rows=[r for r in json.load(open('work/dataset.json')) if r['fold']==0]
    baked=[data(x) for x in batches(rows)]
    def predict(d,arm):
        x,n,t,b=d
        def forward(z,mode='wrap'):return model.head(model.encoder(z,n),n,mode).sigmoid()
        if arm=='open':return forward(x,'open')
        pr=forward(x)
        if arm=='raw':return pr
        shift=n[:,None]//2
        rr=forward(x[b,(t+shift)%n[:,None]])
        return (pr+rr[b,(t-shift)%n[:,None]])/2
    arms=['raw','open','avg2']
    for d in baked[:6]:
        for a in arms:assert torch.isfinite(predict(d,a)).all()
    torch.cuda.synchronize()
    res={a:[] for a in arms}
    for k in range(5):
        for a in arms[k%3:]+arms[:k%3]:
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            for d in baked:predict(d,a)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            res[a].append(dict(rings_s=len(rows)/elapsed,seconds=elapsed,peak=torch.cuda.max_memory_allocated()))
            print(k,a,len(rows)/elapsed,flush=True)
    j=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,n=len(rows),batches=len(baked),results=res,median={k:float(np.median([z['rings_s'] for z in v])) for k,v in res.items()})
    json.dump(j,open('results/benchmark.json','w'),indent=2);print(j['median'])
if __name__=='__main__':test()
